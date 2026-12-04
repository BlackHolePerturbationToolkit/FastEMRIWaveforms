"""1PAT1R trajectory model, its flux interpolant, and its JIT kernels.

The 1PAT1R model of `arXiv:2510.16113 <https://arxiv.org/abs/2510.16113>`_ describes
quasi-circular, equatorial inspirals at first post-adiabatic (1PA) order, with a slowly spinning
primary (to linear order in its spin) and a spinning secondary. It also includes the 1PA
corrections due to the evolution of the primary's mass and spin.
"""

from typing import Optional

import h5py
import numpy as np
from multispline.spline import CubicSpline
from scipy.optimize import brentq

from ...core.citations import REFERENCE
from ...core.deprecation import _warn_renamed
from ...core.jit import jit
from ...numerics.splines import cubic_deriv, cubic_eval, pack_cubic_spline
from ...numerics.tolerance import edge_tol_jit
from ...parameters.mappings.common import chi_to_chit
from ...parameters.models.circular1pat1r import Circular1PAT1RModelParameters
from ..geodesic import get_separatrix
from .base import InspiralPEXBase, InterpolantWithOptionalFallback
from .kernels import (
    BOUNDS_OK,
    BOUNDS_OUT_FALLBACK,
    BOUNDS_OUT_NO_FALLBACK,
    RHS_KERNEL_FAILURE,
    RHS_KERNEL_SUCCESS,
    _clamp_to_outer_edge,
    _fill_nan,
    _flux_kernel_supported,
)

FLUX_KEYS = (
    "Flux/Energy/0PA/Infinity",
    "Flux/Energy/0PA/Horizon",
    "Flux/Energy/1PA/d2G",
    "Flux/Energy/1PA/E1h1",
    "Flux/Energy/1PA/Slowtime",
    "Flux/Energy/1PAchi1/Infinity",
    "Flux/Energy/1PAchi1/Horizon",
    "Flux/Energy/1PAchi2/Infinity",
    "Flux/Energy/1PAchi2/Horizon",
)
"""The flux datasets of the 1PAT1R trajectory data, in the order the JIT kernels take them. Each
is tabulated on a uniform grid in ``1 / p`` and divided by ``32/5 p^-k``, with ``k`` the
attribute ``"k"`` of the dataset."""

ENERGY_KEY = "Energy/1PA/dEdOmega"
"""The 1PA correction to the derivative of the binding energy with respect to the orbital
frequency, tabulated on a uniform grid in ``p``."""

INTERPOLATION_KEYS = FLUX_KEYS + (ENERGY_KEY,)
"""Every dataset interpolated by :class:`Circular1PAT1RFluxInterpolant`."""

TOTAL_0PA_FLUX_KEY = "Flux/Energy/0PA/Total"
"""Key of the spline of the total normalised 0PA flux, built from the two 0PA datasets; only its
derivative is used."""

KERNEL_SPLINE_KEYS = INTERPOLATION_KEYS + (TOTAL_0PA_FLUX_KEY,)
"""The splines handed to the JIT kernels, in order."""

ENERGY_SPLINE_INDEX = KERNEL_SPLINE_KEYS.index(ENERGY_KEY)
"""Position of the spline of :data:`ENERGY_KEY` among the kernel splines."""

P_ISCO_SCHW = 6.0
"""The Schwarzschild innermost stable circular orbit, where the 0PA rate of change of ``p``
diverges. The 1PA flux contains terms proportional to that rate, which the data hold multiplied
by ``p - 6``."""


@jit
def dEdOmega0PA(p):
    """Derivative of the specific binding energy with respect to the orbital frequency at
    adiabatic order, for a circular orbit in a Schwarzschild background: the derivative of the
    binding energy of Eq. (108a) of arXiv:2510.16113; ``p = Omega_phi^(-2/3)``."""
    return p ** (1.0 / 2.0) * (-1.0 + 6.0 / p) / (3.0 * (1.0 - 3.0 / p) ** (3.0 / 2.0))


@jit
def dEdOmega_1PA_chit1(p):
    """Coefficient of the reduced primary spin ``chit1`` in the 1PA expansion of
    ``dE/dOmega_phi``, at fixed symmetric mass ratio and total mass: the derivative of the
    binding energy of Eq. (108c) of arXiv:2510.16113."""
    return -2.0 / p * (10.0 - 33.0 / p + 36.0 / p**2.0) / (9.0 * (1.0 - 3.0 / p) ** (5.0 / 2.0))


@jit
def dEdOmega_1PA_chit2(p):
    """Coefficient of the reduced secondary spin ``chit2`` in the 1PA expansion of
    ``dE/dOmega_phi``, at fixed symmetric mass ratio and total mass: the derivative of the
    binding energy of Eq. (108e) of arXiv:2510.16113."""
    return (12.0 / p - 5.0) / (3.0 * p * (1.0 - 3.0 / p) ** (3.0 / 2.0))


@jit
def dOmegadp(p):
    """Derivative of the orbital frequency ``Omega_phi = p^(-3/2)`` with respect to ``p``."""
    return -3.0 / 2.0 * p ** (-5.0 / 2.0)


@jit
def dEdeltaMdOmega(p):
    """Coefficient of ``deltaM`` in the 1PA expansion of ``dE/dOmega_phi``, from the evolution
    of the primary's mass: the derivative of the binding energy of Eq. (108d) of
    arXiv:2510.16113."""
    return (
        p ** (1.0 / 2.0)
        * (-2.0 + 21.0 / p - 18.0 / p**2.0)
        / (9.0 * (1.0 - 3.0 / p) ** (5.0 / 2.0))
    )


@jit
def EdeltaM(p):
    """Coefficient of ``deltaM`` in the 1PA binding energy, Eq. (108d) of arXiv:2510.16113."""
    return -(1 - 6.0 / p) / (3.0 * p * (1.0 - 3.0 / p) ** (3.0 / 2.0))


@jit
def Echi1(p):
    """Coefficient of ``chit1`` in the 1PA binding energy, Eq. (108c) of arXiv:2510.16113."""
    return -2.0 * (-3.0 + 2.0 * p) / (3.0 * (-3.0 + p) ** (3.0 / 2.0) * p**2.0)


@jit
def _circular_1pat1r_bounds_status(p, p_min, p_max):
    """Directional grid-bounds test for the 1PAT1R data (indexed by ``p`` directly). Returns a
    :data:`~few.trajectory.models.kernels.BOUNDS_OK`-family code: below the inner edge (or on
    the pole of the 1PA flux at ``p = 6``) is no-fallback, beyond the outer edge is the
    recoverable out-of-bounds status."""
    if p < p_min - edge_tol_jit(p_min) or p <= P_ISCO_SCHW:
        return BOUNDS_OUT_NO_FALLBACK
    if p > p_max + edge_tol_jit(p_max):
        return BOUNDS_OUT_FALLBACK
    return BOUNDS_OK


@jit
def _circular_1pat1r_grid_point(p, p_min, p_max, outer_margin):
    """Test ``p`` against the 1PAT1R data, returning ``(status, p_grid)``: the point at which to
    evaluate the model. A point beyond the outer edge by at most ``outer_margin`` (relative to
    the edge) is clamped onto it and reported as in-grid."""
    status = _circular_1pat1r_bounds_status(p, p_min, p_max)
    if status == BOUNDS_OUT_FALLBACK and outer_margin > 0.0:
        p = _clamp_to_outer_edge(p, p_max, outer_margin * p_max)
        status = _circular_1pat1r_bounds_status(p, p_min, p_max)
    elif status == BOUNDS_OK and p > p_max:
        # within the edge tolerance: evaluate on the edge rather than extrapolate
        p = p_max
    return status, p


@jit
def _circular_1pat1r_balance_law_numerator(p, nu, chit1, chit2, deltaM, powers, splines):
    """Total 1PA numerator of the flux-balance law, Eq. (84) of arXiv:2510.16113, plus a
    correction to the ``deltaM`` term that is missing from that equation.

    Returns ``(numerator, horizon_flux)``, where ``horizon_flux`` is the normalised 0PA energy
    flux through the horizon (the flux is ``32/5 p^-9`` times it), which also drives the
    evolution of the primary. No bounds are checked here.

    The 1PA energy flux to infinity is held in three pieces, each divided by ``32/5 p^-k``:
    ``d2G``, and ``E1h1`` and ``Slowtime``, the terms proportional to the 0PA rate of change of
    ``p`` (which diverges at ``p = 6``) times ``p - 6``, so that the pole stays out of the
    interpolated data::

        F_1PA = 32/5 [p^-k_d2G d2G + (p^-k_E1h1 E1h1 + p^-k_Slowtime Slowtime) / (p - 6)].

    Arguments:
        p: Semi-latus rectum, ``p = Omega_phi^(-2/3)``.
        nu: Symmetric mass ratio.
        chit1: Reduced primary spin.
        chit2: Reduced secondary spin.
        deltaM: Change in the mass of the primary, ``(m1(t) - m1) / (nu (m1 + m2))``.
        powers: The powers ``k`` of the datasets in :data:`FLUX_KEYS`, in order.
        splines: The packed splines of :data:`KERNEL_SPLINE_KEYS`, in order: those of
            :data:`FLUX_KEYS`, that of :data:`ENERGY_KEY` (unused here) and that of the total
            normalised 0PA flux (see
            :meth:`Circular1PAT1RFluxInterpolant._build_kernel_data`).
    """
    (
        s_0PA_inf,
        s_0PA_hor,
        s_d2G,
        s_E1h1,
        s_slowtime,
        s_chi1_inf,
        s_chi1_hor,
        s_chi2_inf,
        s_chi2_hor,
        _s_dEdOmega_1PA,  # not a flux: used by _circular_1pat1r_core
        s_0PA_total,
    ) = splines
    (
        k_0PA_inf,
        k_0PA_hor,
        k_d2G,
        k_E1h1,
        k_slowtime,
        k_chi1_inf,
        k_chi1_hor,
        k_chi2_inf,
        k_chi2_hor,
    ) = powers

    x = 1.0 / p
    c = 32.0 / 5.0

    F0_inf = cubic_eval(s_0PA_inf, x)
    F0_hor = cubic_eval(s_0PA_hor, x)
    # total normalised 0PA flux, F = 32/5 p^-5 F0_norm with F0_norm = F0_inf + x^4 F0_hor, and
    # the x-derivative of (the interpolant of) F0_norm
    F0_norm = F0_inf + p ** (k_0PA_inf - k_0PA_hor) * F0_hor
    dF0_norm = cubic_deriv(s_0PA_total, x)

    flux_0PA = c * (p**-k_0PA_inf * F0_inf + p**-k_0PA_hor * F0_hor)
    flux_1PA_inf = c * (
        p**-k_d2G * cubic_eval(s_d2G, x)
        + (p**-k_E1h1 * cubic_eval(s_E1h1, x) + p**-k_slowtime * cubic_eval(s_slowtime, x))
        / (p - P_ISCO_SCHW)
    )
    flux_chi1 = c * (
        p**-k_chi1_inf * cubic_eval(s_chi1_inf, x) + p**-k_chi1_hor * cubic_eval(s_chi1_hor, x)
    )
    flux_chi2 = c * (
        p**-k_chi2_inf * cubic_eval(s_chi2_inf, x) + p**-k_chi2_hor * cubic_eval(s_chi2_hor, x)
    )

    numerator = (
        flux_0PA
        + chit1 * flux_chi1
        + chit2 * flux_chi2
        + nu
        * (
            flux_1PA_inf
            - 2.0 * deltaM * c * p**-k_0PA_inf * F0_norm
            # -deltaM (2/3 p) dF/dp, with dF/dp = 32/5 (-5 p^-6 F0_norm - p^-7 dF0_norm/dx)
            - deltaM
            * (2.0 / 3.0 * p)
            * c
            * (-k_0PA_inf * p ** -(k_0PA_inf + 1.0) * F0_norm - p ** -(k_0PA_inf + 2.0) * dF0_norm)
            + EdeltaM(p) * c * p**-k_0PA_hor * F0_hor
            # horizon angular momentum flux = horizon energy flux / Omega_phi (circular orbits)
            + Echi1(p) * c * p ** -(k_0PA_hor - 1.5) * F0_hor
        )
    )
    return numerator, F0_hor


@jit
def _circular_1pat1r_core(p, nu, chit1, chit2, deltaM, outer_margin, p_min, p_max, powers, splines):
    """The 1PAT1R evolution equations, written once for both the Python interpolant and the
    jitted RHS kernel: grid-bounds -> flux-balance law.

    Returns ``(status, pdot, deltaMdot, chit1dot)``, the derivatives with respect to time (in
    units of the total mass) of ``p`` and of the changes in the primary's mass and reduced
    spin. ``status`` is a :data:`~few.trajectory.models.kernels.BOUNDS_OK`-family code;
    on a non-OK status the derivatives are zero. Beyond the outer edge by at most
    ``outer_margin`` (relative to the edge), the model is evaluated on the edge.
    """
    status, p = _circular_1pat1r_grid_point(p, p_min, p_max, outer_margin)
    if status != BOUNDS_OK:
        return status, 0.0, 0.0, 0.0

    numerator, F0_hor = _circular_1pat1r_balance_law_numerator(
        p, nu, chit1, chit2, deltaM, powers, splines
    )

    # derivative with respect to the orbital frequency of the 1PA binding energy of Eq. (108) of
    # arXiv:2510.16113
    s_dEdOmega_1PA = splines[ENERGY_SPLINE_INDEX]
    dEdOmega = (
        dEdOmega0PA(p)
        + chit1 * dEdOmega_1PA_chit1(p)
        + chit2 * dEdOmega_1PA_chit2(p)
        + nu * (deltaM * dEdeltaMdOmega(p) + cubic_eval(s_dEdOmega_1PA, p))
    )

    k_0PA_hor = powers[1]
    horizon_flux = 32.0 / 5.0 * p**-k_0PA_hor * F0_hor

    pdot = -nu * numerator / dEdOmega / dOmegadp(p)
    deltaMdot = nu * horizon_flux
    # horizon angular momentum flux = horizon energy flux / Omega_phi (circular orbits)
    chit1dot = nu * nu * p**1.5 * horizon_flux
    return status, pdot, deltaMdot, chit1dot


@jit
def circular_1pat1r_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.Circular1PAT1R`.

    State vector: ``(p, Phi_phi, deltaM, delta_chit1)``.

    Args tuple:
    ``(nu, chit1, chit2, evolve_primary, outer_margin, p_min, p_max, powers, splines)``, with
    ``chit1`` the initial reduced primary spin, and ``powers`` and ``splines`` as for
    :func:`_circular_1pat1r_core`, with which the Python model shares the evolution equations.
    """
    (
        nu,
        chit1,
        chit2,
        evolve_primary,
        outer_margin,
        p_min,
        p_max,
        powers,
        splines,
    ) = args

    p = y[0]
    status, pdot, deltaMdot, chit1dot = _circular_1pat1r_core(
        p, nu, chit1 + y[3], chit2, y[2], outer_margin, p_min, p_max, powers, splines
    )
    if status != BOUNDS_OK:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    ydot[0] = pdot
    ydot[1] = p**-1.5
    if evolve_primary:
        ydot[2] = deltaMdot
        ydot[3] = chit1dot
    else:
        ydot[2] = 0.0
        ydot[3] = 0.0
    return RHS_KERNEL_SUCCESS


class Circular1PAT1RFluxInterpolant(InterpolantWithOptionalFallback):
    """Interpolant of the 1PAT1R flux and binding-energy data (``Trajectory1PAT1R_v2.h5``).

    Every flux is tabulated on a uniform grid in ``x = 1 / p`` (``x = 0`` being
    ``p = infinity``) and divided by its leading post-Newtonian behaviour ``32/5 x^k``; the 1PA
    correction to ``dE/dOmega_phi`` is tabulated on a uniform grid in ``p``.

    Arguments:
        downsample: Dictionary of integer downsampling factors for each dataset, keyed by the
            names in :data:`INTERPOLATION_KEYS`. Useful for testing convergence. Defaults to
            ``None`` (no downsampling); :attr:`default_downsample` gives the full dictionary.
        **kwargs: Passed to :class:`InterpolantWithOptionalFallback`. This model has no
            out-of-grid fallback, so supplying one raises :class:`ValueError`.

    Raises:
        ValueError: If a downsampling factor is not an integer, a downsampling key is not a
            dataset name, the data contain NaN values, or a fallback is supplied.
    """

    filename = "Trajectory1PAT1R_v2.h5"
    """Name of the data file."""

    default_downsample = {key: 1 for key in INTERPOLATION_KEYS}
    """The downsampling factors used when none are given."""

    def __init__(self, downsample: Optional[dict[str, int]] = None, **kwargs):
        if kwargs.get("fallback") is not None:
            raise ValueError(
                "The 1PAT1R model has no out-of-grid fallback: its state includes the "
                "evolution of the primary, which a flux fallback cannot supply."
            )
        super().__init__(**kwargs)

        from ...core.globals import get_file_manager

        if downsample is None:
            downsample = dict(self.default_downsample)
        else:
            if not all(key in self.default_downsample for key in downsample):
                raise ValueError(
                    "(Circular1PAT1RFluxInterpolant) Downsample keys must be in "
                    f"{list(self.default_downsample)}."
                )
            downsample = {**self.default_downsample, **downsample}
        if not all(isinstance(v, (int, np.integer)) and v > 0 for v in downsample.values()):
            raise ValueError(
                "(Circular1PAT1RFluxInterpolant) All downsample values must be positive integers."
            )
        self.downsample = downsample

        self.splines: dict[str, CubicSpline] = {}
        """The interpolant of each dataset, and of the total normalised 0PA flux (under the key
        ``"Flux/Energy/0PA/Total"``), whose derivative enters the ``deltaM`` terms."""

        self.flux_power: dict[str, float] = {}
        """The power ``k`` by which each flux dataset is scaled."""

        p_min = 0.0
        p_max = np.inf
        file_path = get_file_manager().get_file(self.filename)
        with h5py.File(file_path, "r") as data:
            for key in INTERPOLATION_KEYS:
                grid = data[key.rsplit("/", 1)[0] + "/Grid"][:: downsample[key]]
                value = data[key][()][:: downsample[key]]
                if np.isnan(grid).any() or np.isnan(value).any():
                    raise ValueError(
                        f"(Circular1PAT1RFluxInterpolant) nans in the grid or values of {key}."
                    )
                if key == ENERGY_KEY:
                    p_min = max(p_min, grid[0])
                    p_max = min(p_max, grid[-1])
                else:
                    p_min = max(p_min, 1.0 / grid[-1])
                    p_max = min(p_max, np.inf if grid[0] == 0 else 1.0 / grid[0])
                    self.flux_power[key] = float(data[key].attrs["k"])
                self.splines[key] = CubicSpline(grid, value)

            # the total normalised 0PA flux, F_inf + x^(k_hor - k_inf) F_hor
            step = max(downsample[FLUX_KEYS[0]], downsample[FLUX_KEYS[1]])
            grid = data["Flux/Energy/0PA/Grid"][::step]
            power = self.flux_power[FLUX_KEYS[1]] - self.flux_power[FLUX_KEYS[0]]
            value = data[FLUX_KEYS[0]][()][::step] + grid**power * data[FLUX_KEYS[1]][()][::step]
            self.splines[TOTAL_0PA_FLUX_KEY] = CubicSpline(grid, value)

        self.p_min = float(p_min)
        """Inner edge of the data: the smallest ``p`` covered by every dataset."""
        self.p_max = float(p_max)
        """Outer edge of the data: the largest ``p`` covered by every dataset."""

    @property
    def powers(self) -> tuple:
        """The powers ``k`` of the flux datasets, in the order of :data:`FLUX_KEYS`."""
        return tuple(self.flux_power[key] for key in FLUX_KEYS)

    def _build_kernel_data(self) -> tuple:
        return tuple(pack_cubic_spline(self.splines[key]) for key in KERNEL_SPLINE_KEYS)

    def interpolate(
        self,
        p: float,
        nu: float,
        chit1: float,
        chit2: float,
        deltaM: float,
        outer_margin: float = 0.0,
    ) -> tuple[float, float, float]:
        """The rates of change ``(pdot, deltaMdot, chit1dot)`` at ``p``, with respect to time in
        units of the total mass. Beyond the outer edge of the data by at most ``outer_margin``
        (relative to the edge) they are evaluated on the edge."""
        status, pdot, deltaMdot, chit1dot = _circular_1pat1r_core(
            p,
            nu,
            chit1,
            chit2,
            deltaM,
            outer_margin,
            self.p_min,
            self.p_max,
            self.powers,
            self.get_kernel_data(),
        )
        self._raise_for_status(status)
        return pdot, deltaMdot, chit1dot

    def balance_law_numerator(
        self, p: float, nu: float, chit1: float, chit2: float, deltaM: float
    ) -> float:
        """Total 1PA numerator of the flux-balance law, Eq. (84) of arXiv:2510.16113 (plus a
        correction to the ``deltaM`` term that is missing from that equation). No bounds are
        checked."""
        return _circular_1pat1r_balance_law_numerator(
            p, nu, chit1, chit2, deltaM, self.powers, self.get_kernel_data()
        )[0]

    def p_flux_cancel(self, nu: float, chit1: float, chit2: float) -> float:
        """The ``p``, just above ``p = 6``, at which the total 1PA flux-balance numerator
        vanishes.

        The 1PA flux contains the 0PA rate of change of the orbital radius, which diverges as
        ``1 / (p - 6)``, so for ``p -> 6`` it grows without bound and cancels the 0PA flux at
        some ``p_c > 6`` (with ``p_c - 6 ~ nu``): there ``pdot = 0`` and the 1PAT1R expansion
        has broken down. Like the stopping condition of WaSABI's 1PAT1R model, it is evaluated
        with ``deltaM = 0``.

        Returns:
            ``p_c``, or the inner edge of the data if the numerator does not change sign
            between there and ``p = 7``.
        """

        def f(p):
            return self.balance_law_numerator(p, nu, chit1, chit2, 0.0)

        p_hi = 7.0
        # scan inwards, geometrically in p - 6, for the first sign change
        for p_lo in P_ISCO_SCHW + np.geomspace(1.0, 1e-12, 241)[1:]:
            if p_lo < self.p_min:
                break
            if not f(p_lo) > 0:
                return brentq(f, p_lo, p_hi, xtol=1e-12, rtol=1e-12)
            p_hi = p_lo
        return self.p_min


class Circular1PAT1R(InspiralPEXBase):
    """Trajectory of the first-post-adiabatic, slowly-spinning circular inspiral model 1PAT1R of
    `arXiv:2510.16113 <https://arxiv.org/abs/2510.16113>`_.

    Circular equatorial inspiral of a spinning secondary (``chi2``) around a slowly spinning
    primary (``chi1``, to linear order), at first post-adiabatic order. The model also includes
    the 1PA corrections due to the evolution of the primary's mass and spin.

    The state vector has four components::

        y = [p, Phi_phi, deltaM, delta_chit1]

    where ``p = Omega_phi^(-2/3)`` (with ``Omega_phi`` the orbital frequency in units of the
    total mass ``M = m1 + m2``), and ``deltaM`` and ``delta_chit1`` are the changes from their
    initial values of the primary's mass, ``deltaM = (m1(t) - m1) / (nu M)``, and of its reduced
    spin ``chit1 = chi1 m1 / M``. The eccentricity and inclination are implicitly ``e = 0`` and
    ``x = 1``.

    Trajectories end a buffer above the largest of the inner edge of the data (``p = 6``), the
    innermost stable circular orbit of the primary, and the radius :attr:`p_flux_cancel` at
    which the 1PA flux cancels the 0PA flux.

    Arguments:
        downsample: Dictionary of integer downsampling factors for each dataset; see
            :class:`Circular1PAT1RFluxInterpolant`.
        evolve_primary: Whether to evolve the primary's mass and spin. Defaults to ``True``. If
            ``False``, ``deltaM`` and ``delta_chit1`` are held at their initial values.
        **kwargs: Additional keyword arguments passed to the base class.
    """

    model_parameters_class = Circular1PAT1RModelParameters
    """The model parameters class describing this family of models."""

    state_vector_coordinates = "pex"

    chit1: Optional[float] = None
    """Initial reduced primary spin for the current parameters."""

    chit2: Optional[float] = None
    """Reduced secondary spin for the current parameters."""

    r_isco: Optional[float] = None
    """Innermost stable circular orbit of the primary for the current parameters."""

    p_flux_cancel: Optional[float] = None
    """The ``p`` at which the 1PA flux cancels the 0PA flux for the current parameters (see
    :meth:`Circular1PAT1RFluxInterpolant.p_flux_cancel`)."""

    def __init__(
        self,
        *args,
        downsample: Optional[dict[str, int]] = None,
        evolve_primary: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.evolve_primary = bool(evolve_primary)
        self.flux_interpolant = Circular1PAT1RFluxInterpolant(
            downsample=downsample,
            model_parameters=self.model_parameters,
            **kwargs,
        )
        domain = self.model_parameters.domain
        if domain is not None:
            # the range of p is that of the data (which downsampling can narrow)
            domain.p_min = self.flux_interpolant.p_min
            domain.p_max = self.flux_interpolant.p_max

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.CIRC_1PAT1R]

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi"]

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], 0.0, 1.0

    def set_parameters(self, parameters: dict):
        super().set_parameters(parameters)
        nu = float(self.parameters["nu"])
        chi1 = float(self.parameters["chi1"])
        chit1, chit2 = chi_to_chit(chi1, float(self.parameters["chi2"]), nu)
        self.chit1 = float(chit1)
        self.chit2 = float(chit2)
        # the ISCO; a negative chi1 is a retrograde orbit
        self.r_isco = float(get_separatrix(chi1, 0.0, 1.0))
        self.p_flux_cancel = float(self.flux_interpolant.p_flux_cancel(nu, self.chit1, self.chit2))

    def get_separatrix_cache(self, state_vector: np.ndarray) -> float:
        # circular orbits: the separatrix is the ISCO of the primary, fixed along a trajectory
        self.p_sep_cache = self.r_isco
        self._p_sep_cache_ex = (0.0, 1.0)
        return self.r_isco

    @property
    def edge_buffer(self) -> float:
        """Distance from the inner edge at which trajectories are stopped."""
        domain = self.model_parameters.domain
        return domain.edge_buffer if domain is not None else 0.0

    def get_min_p(self, e: float = 0.0, x: float = 1.0, apply_edge_buffer: bool = True) -> float:
        """The smallest semi-latus rectum at which this model is valid for the current
        parameters: the largest of the inner edge of the domain (the data, and the innermost
        stable circular orbit of the primary) and :attr:`p_flux_cancel`, plus the domain's edge
        buffer if ``apply_edge_buffer`` is set."""
        domain = self.model_parameters.domain
        if domain is None:
            edge = self.flux_interpolant.p_min
        else:
            edge = domain.min_p(
                chi1=self.parameters["chi1"],
                p_sep=self.r_isco,
                apply_edge_buffer=False,
            )
        edge = max(edge, self.p_flux_cancel)
        return edge + self.edge_buffer if apply_edge_buffer else edge

    def distance_to_forward_boundary(self, state_vector: np.ndarray) -> float:
        return state_vector[0] - self.get_min_p()

    def distance_to_backward_boundary(self, state_vector: np.ndarray) -> float:
        domain = self.model_parameters.domain
        p_max = domain.p_max if domain is not None else self.flux_interpolant.p_max
        return p_max - state_vector[0]

    def get_state_element_bounds(
        self,
        state_vector,
        label: str,
        apply_edge_buffer: bool = True,
    ):
        bounds = super().get_state_element_bounds(
            state_vector, label, apply_edge_buffer=apply_edge_buffer
        )
        if label == "p" and bounds is not None and self.p_flux_cancel is not None:
            bounds = (
                max(bounds[0], self.get_min_p(apply_edge_buffer=apply_edge_buffer)),
                bounds[1],
            )
        return bounds

    def check_state_element_bounds(self, state_vector, apply_edge_buffer: bool = True):
        super().check_state_element_bounds(state_vector, apply_edge_buffer=apply_edge_buffer)
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)
        if self.model_parameters.domain is None:
            return
        p = state_vector[0]
        p_min = self.get_min_p(apply_edge_buffer=apply_edge_buffer)
        if p < p_min - 1e-12 * (1.0 + abs(p_min)):
            raise ValueError(
                f"Parameter 'p' with value {p!r} lies below the smallest value {p_min} at "
                "which the 1PAT1R model is valid for these masses and spins: the 1PA flux "
                f"cancels the 0PA flux at p = {self.p_flux_cancel}."
            )

    def recommended_bounds_p0_from_nu(
        self, nu: float, Delta_phip: float = 0.1
    ) -> tuple[float, float]:
        """
        The recommended range of the initial semi-latus rectum (for forwards integration) as a
        function of the symmetric mass ratio, for a target phase precision::

            pmin = 6 + 1.5 nu^(1/4)      [from the breakdown frequency of Eq. (30) of arXiv:2208.01049]
            pmax = 2.2 (Delta_phip/nu)^2 [from Eq. (7.3) of the 1PAT1R technical document]

        Arguments:
            nu: Symmetric mass ratio.
            Delta_phip: Target (absolute) precision of the azimuthal phase. Default 0.1.

        Returns:
            The smallest and largest recommended values of the initial ``p``.

        Raises:
            ValueError: If ``nu`` is outside its valid range.
        """
        self.model_parameters.from_template("nu").check_bounds(nu)
        return 6.0 + 1.5 * nu**0.25, 2.2 * (Delta_phip / nu) ** 2

    def recommended_bounds_chi1_from_nu(self, nu: float) -> tuple[float, float]:
        """
        The recommended range of the initial primary spin ``chi1`` as a function of the
        symmetric mass ratio, obtained by assessing when the terms quadratic in the spin in the
        flux (as computed from 0PA Kerr fluxes) become comparable to the 1PA flux.

        Arguments:
            nu: Symmetric mass ratio.

        Returns:
            The smallest and largest recommended values of the initial ``chi1``.

        Raises:
            ValueError: If ``nu`` is outside its valid range.
        """
        self.model_parameters.from_template("nu").check_bounds(nu)
        return -25.0 * nu, 25.0 * nu

    def recommended_bounds_a0_from_nu(self, nu: float) -> tuple[float, float]:
        """Deprecated FEW v2 name of :meth:`recommended_bounds_chi1_from_nu`."""
        _warn_renamed(
            "Circular1PAT1R.recommended_bounds_a0_from_nu",
            "Circular1PAT1R.recommended_bounds_chi1_from_nu",
            stacklevel=2,
        )
        return self.recommended_bounds_chi1_from_nu(nu)

    def get_rhs_kernel(self):
        if not _flux_kernel_supported(self):
            return None
        return circular_1pat1r_rhs

    def get_rhs_kernel_args(self) -> tuple:
        return (
            float(self.parameters["nu"]),
            self.chit1,
            self.chit2,
            self.evolve_primary,
            float(self.flux_outer_edge_margin),
            self.flux_interpolant.p_min,
            self.flux_interpolant.p_max,
            self.flux_interpolant.powers,
            self.flux_interpolant.get_kernel_data(),
        )

    def evaluate_rhs(
        self,
        ydot: np.ndarray[tuple[int], np.dtype[np.float64]],
        y: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        p = y[0]
        pdot, deltaMdot, chit1dot = self.flux_interpolant(
            p,
            self.parameters["nu"],
            self.chit1 + y[3],
            self.chit2,
            y[2],
            outer_margin=self.flux_outer_edge_margin,
        )
        ydot[0] = pdot
        ydot[1] = p**-1.5
        if self.evolve_primary:
            ydot[2] = deltaMdot
            ydot[3] = chit1dot
        else:
            ydot[2] = 0.0
            ydot[3] = 0.0
