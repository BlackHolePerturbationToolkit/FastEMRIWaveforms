import numpy as np
from multispline.spline import BicubicSpline

from ...core.jit import jit, jit_no_cache
from ...numerics.splines import bicubic_eval, pack_bicubic_spline
from ...numerics.tolerance import edge_tol_jit
from ...parameters.mappings.jacobian import ELdot_to_PEdot_Jacobian_inner
from ...parameters.mappings.schwarzeccentric import (
    DPMIN_SCHW,
    EMAX_SCHW,
    PMAX_SCHW,
    _pmin_of_p_sep,
)
from ...parameters.models.schwarzeccentric import (
    SchwarzEccentricDomain,
    SchwarzEccentricModelParameters,
)
from ..geodesic import (
    ELQ_to_pex,
    _ELQ_to_pex_kernel_inner,
    _get_separatrix_kernel_inner,
    _KerrGeoCoordinateFrequencies_kernel_inner,
    get_fundamental_frequencies,
)
from .base import InspiralPEXBase, InterpolantWithOptionalFallback
from .common import _ELdot_PN
from .kernels import (
    BOUNDS_OK,
    BOUNDS_OUT_FALLBACK,
    BOUNDS_OUT_NO_FALLBACK,
    RHS_KERNEL_FAILURE,
    RHS_KERNEL_SUCCESS,
    SEPARATRIX_TOL,
    _clamp_to_outer_edge,
    _fill_nan,
    _flux_kernel_supported,
)


class SchwarzEccentric0PAFluxInterpolant(InterpolantWithOptionalFallback):
    def __init__(
        self,
        **kwargs,
    ):
        super().__init__(**kwargs)  # call parent constructor to set up fallback
        from ...core.globals import get_file_manager

        fp = "FluxNewMinusPNScaled_fixed_y_order.dat"
        data = np.loadtxt(get_file_manager().get_file(fp))
        x = np.unique(data[:, 0])
        y = np.unique(data[:, 1])

        self.Edot_interp = BicubicSpline(x, y, data[:, 2].reshape(33, 50).T)
        self.Ldot_interp = BicubicSpline(x, y, data[:, 3].reshape(33, 50).T)

    def interpolate(
        self,
        p: float,
        e: float,
        Omega_phi: float,
        convention: str = "pe",
        outer_margin: float = 0.0,
    ) -> tuple[float, float]:
        """The fluxes at ``(p, e)`` in ``convention``. Beyond an outer grid edge by at most
        ``outer_margin`` (relative to the edge) the spline is evaluated on the edge."""
        status, p_grid, e_grid = _schwarz_flux_grid_point(p, e, outer_margin)
        self._raise_for_status(status)

        splines = self.get_kernel_data()
        Edot, Ldot = _schwarz_flux_interpolate(
            p, e, p_grid, e_grid, Omega_phi, *splines
        )

        if convention == "EL":
            return Edot, Ldot
        elif convention == "pe":
            return ELdot_to_PEdot_Jacobian_inner(0.0, p, e, 1.0, Edot, Ldot)
        else:
            raise ValueError(
                f"Unsupported convention {convention} for flux output. Supported conventions are 'EL' and 'pe'."
            )

    def _build_kernel_data(self) -> tuple:
        # both conventions interpolate the same fluxes; the pe conversion happens afterwards
        return (
            pack_bicubic_spline(self.Edot_interp),
            pack_bicubic_spline(self.Ldot_interp),
        )


@jit
def _schwarz_flux_bounds_status(p, e):
    """Directional grid-bounds test for the Schwarzschild flux grid (indexed by ``p``/``e``
    directly). Returns a :data:`~few.trajectory.models.kernels.BOUNDS_OK`-family code: below the
    inner ``p``/``e`` edge is no-fallback, beyond the outer edge permits the fallback."""
    if e < -edge_tol_jit(0.0):
        return BOUNDS_OUT_NO_FALLBACK
    if e > EMAX_SCHW + edge_tol_jit(EMAX_SCHW):
        return BOUNDS_OUT_FALLBACK
    p_lo = 6 + 2 * e + DPMIN_SCHW
    if p < p_lo - edge_tol_jit(p_lo):
        return BOUNDS_OUT_NO_FALLBACK
    p_hi = PMAX_SCHW + 2.0 * e
    if p > p_hi + edge_tol_jit(p_hi):
        return BOUNDS_OUT_FALLBACK
    return BOUNDS_OK


@jit
def _schwarz_flux_grid_point(p, e, outer_margin):
    """Test ``(p, e)`` against the Schwarzschild grid, returning ``(status, p_grid, e_grid)``:
    the point at which to evaluate the splines. A point beyond an outer edge by at most
    ``outer_margin`` (relative to the edge) is clamped onto it and reported as in-grid."""
    status = _schwarz_flux_bounds_status(p, e)
    if status == BOUNDS_OUT_FALLBACK and outer_margin > 0.0:
        e = _clamp_to_outer_edge(e, EMAX_SCHW, outer_margin * EMAX_SCHW)
        p_hi = PMAX_SCHW + 2.0 * e
        p = _clamp_to_outer_edge(p, p_hi, outer_margin * p_hi)
        status = _schwarz_flux_bounds_status(p, e)
    return status, p, e


@jit
def _schwarz_flux_interpolate(p, e, p_grid, e_grid, Omega_phi, Edot_spl, Ldot_spl):
    """The Schwarzschild flux algorithm (``EL`` convention), written once for both the Python
    interpolant and the jitted RHS kernels. Operates on packed bicubic splines; the ``pe``
    convention applies :func:`ELdot_to_PEdot_Jacobian_inner` to the result afterwards.

    The splines are evaluated at ``(p_grid, e_grid)`` (from :func:`_schwarz_flux_grid_point`,
    which differs from ``(p, e)`` only when clamped onto an outer edge); the PN terms at the
    physical point."""
    y1 = np.log((p_grid - 2.0 * e_grid - 2.1))
    yPN = Omega_phi ** (2 / 3)

    Edot_PN, Ldot_PN = _ELdot_PN(e, yPN)

    Edot = -(bicubic_eval(Edot_spl, y1, e_grid) * yPN**6 + Edot_PN)
    Ldot = -(bicubic_eval(Ldot_spl, y1, e_grid) * yPN ** (9 / 2) + Ldot_PN)
    return Edot, Ldot


@jit
def schwarz_eccentric_0pa_flux_pex_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.SchwarzEccentric0PAFluxPEX`.

    State vector: ``(p, e, Phi_phi, Phi_r)``.

    Args tuple: ``(nu, outer_margin, Edot_spl, Ldot_spl)``.
    """
    nu, outer_margin, Edot_spl, Ldot_spl = args

    p = y[0]
    e = y[1]

    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(0.0, p, e, 1.0)

    status, p_grid, e_grid = _schwarz_flux_grid_point(p, e, outer_margin)
    if status != BOUNDS_OK:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    Edot, Ldot = _schwarz_flux_interpolate(
        p, e, p_grid, e_grid, Omega_phi, Edot_spl, Ldot_spl
    )
    y1dot, y2dot = ELdot_to_PEdot_Jacobian_inner(0.0, p, e, 1.0, Edot, Ldot)

    ydot[0] = y1dot * nu
    ydot[1] = y2dot * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS


@jit
def schwarz_eccentric_0pa_flux_elq_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.SchwarzEccentric0PAFluxELQ`.

    State vector: ``(E, L, Phi_phi, Phi_r)``.

    Args tuple: ``(nu, outer_margin, Edot_spl, Ldot_spl)``.
    """
    nu, outer_margin, Edot_spl, Ldot_spl = args

    p, e, _ = _ELQ_to_pex_kernel_inner(0.0, y[0], y[1], 0.0)

    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(0.0, p, e, 1.0)

    status, p_grid, e_grid = _schwarz_flux_grid_point(p, e, outer_margin)
    if status != BOUNDS_OK:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    y1dot, y2dot = _schwarz_flux_interpolate(
        p, e, p_grid, e_grid, Omega_phi, Edot_spl, Ldot_spl
    )

    ydot[0] = y1dot * nu
    ydot[1] = y2dot * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS


# not cached: it calls the separatrix root-finder, which numba cannot cache
@jit_no_cache
def _schwarz_eccentric_boundary_distance(p, e, x, chi1, edge_buffer, integrate_backwards):
    """The boundary distance of the Schwarzschild eccentric models at the point ``(p, e, x)``:
    the jitted equivalent of `generic_distance_to_forward_boundary` (or, if
    `integrate_backwards`, `generic_distance_to_backward_boundary`) on a
    :class:`~few.parameters.models.schwarzeccentric.SchwarzEccentricDomain`.
    """
    if not integrate_backwards:
        # the separatrix as cached by `get_separatrix_cache` (6 + 2e, for chi1 = 0)
        p_sep = _get_separatrix_kernel_inner(chi1, e, x, SEPARATRIX_TOL)
        return p - (_pmin_of_p_sep(p_sep) + edge_buffer)

    # the outer edges alone, which carry no buffer
    d_p = (PMAX_SCHW + 2.0 * e) - p
    d_e = EMAX_SCHW - e
    nearest = min(abs(d_p), abs(d_e))
    if d_p < 0 or d_e < 0:
        return -nearest
    return nearest


@jit_no_cache
def schwarz_eccentric_pex_boundary_distance(y, integrate_backwards, args):
    """Boundary kernel for :class:`few.trajectory.models.SchwarzEccentric0PAFluxPEX`.

    State vector: ``(p, e, Phi_phi, Phi_r)``.

    Args tuple: ``(chi1, edge_buffer)``.
    """
    chi1, edge_buffer = args
    return _schwarz_eccentric_boundary_distance(
        y[0], y[1], 1.0, chi1, edge_buffer, integrate_backwards
    )


@jit_no_cache
def schwarz_eccentric_elq_boundary_distance(y, integrate_backwards, args):
    """Boundary kernel for :class:`few.trajectory.models.SchwarzEccentric0PAFluxELQ`.

    State vector: ``(E, L, Phi_phi, Phi_r)``.

    Args tuple: ``(chi1, edge_buffer)``.
    """
    chi1, edge_buffer = args
    p, e, x = _ELQ_to_pex_kernel_inner(0.0, y[0], y[1], 0.0)
    return _schwarz_eccentric_boundary_distance(p, e, x, chi1, edge_buffer, integrate_backwards)


class _SchwarzEccentric0PAFluxBase(InspiralPEXBase):
    """
    Schwarzschild eccentric flux ODE base class.
    """

    model_parameters_class = SchwarzEccentricModelParameters
    """The model parameters class describing this family of models."""

    flux_convention: str = "pe"
    """The flux output convention this variant integrates in (``"pe"`` or ``"EL"``). Set per
    coordinate variant, alongside :attr:`state_vector_coordinates` and :meth:`get_pex`."""

    _fallback_convention: str = "peY"
    """The convention passed to the out-of-grid fallback, matching :attr:`flux_convention`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # construct the BicubicSpline object from the expected file
        self.flux_interpolant = SchwarzEccentric0PAFluxInterpolant(
            model_parameters=self.model_parameters, **kwargs
        )

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_r"]

    def get_forcing_functions(
        self, p: float, e: float, Omega_phi: float
    ) -> tuple[float, ...]:
        y1dot, y2dot = self.flux_interpolant(
            p,
            e,
            Omega_phi,
            convention=self.flux_convention,
            outer_margin=self.flux_outer_edge_margin,
            fallback_args=(0.0, p, e, 1.0),
            fallback_kwargs={
                "convention": self._fallback_convention,
                "p_sep": 6 + 2 * e,
            },
        )
        return y1dot * self.parameters["nu"], y2dot * self.parameters["nu"]

    def get_rhs_kernel(self):
        if not _flux_kernel_supported(self):
            return None
        if self.flux_convention == "EL":
            return schwarz_eccentric_0pa_flux_elq_rhs
        return schwarz_eccentric_0pa_flux_pex_rhs

    def get_rhs_kernel_args(self) -> tuple:
        splines = self.flux_interpolant.get_kernel_data()
        return (
            float(self.parameters["nu"]),
            float(self.flux_outer_edge_margin),
            *splines,
        )

    _boundary_domain_class = SchwarzEccentricDomain

    def get_boundary_kernel_args(self) -> tuple:
        return (
            float(self.parameters.get("chi1", 0.0)),
            float(self.model_parameters.domain.edge_buffer),
        )

    def evaluate_rhs(
        self,
        ydot: np.ndarray[tuple[int], np.dtype[np.float64]],
        y: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        p, e, _ = self.get_pex(y)
        Omega_phi, _, Omega_r = get_fundamental_frequencies(0.0, p, e, 1.0)  # type: ignore
        y1dot, y2dot = self.get_forcing_functions(p, e, Omega_phi)  # type: ignore
        ydot[0] = y1dot
        ydot[1] = y2dot
        ydot[2] = Omega_phi
        ydot[3] = Omega_r


class SchwarzEccentric0PAFluxPEX(_SchwarzEccentric0PAFluxBase):
    state_vector_coordinates = "pex"
    flux_convention = "pe"
    _fallback_convention = "peY"
    _boundary_kernel = staticmethod(schwarz_eccentric_pex_boundary_distance)

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], 1.0


class SchwarzEccentric0PAFluxELQ(_SchwarzEccentric0PAFluxBase):
    """
    Evolves ``(E, L)``. Bounds are checked on the equivalent ``(p, e, x)`` point, which the
    model parameters' ELQ state adapter supplies to the domain.
    """

    state_vector_coordinates = "elq"
    flux_convention = "EL"
    _fallback_convention = "ELQ"
    _boundary_kernel = staticmethod(schwarz_eccentric_elq_boundary_distance)

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return ELQ_to_pex(0.0, y[0], y[1], 0.0)  # type: ignore
