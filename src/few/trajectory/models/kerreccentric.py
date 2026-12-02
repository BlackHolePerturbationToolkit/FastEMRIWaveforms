"""Kerr eccentric equatorial flux trajectory model, its interpolant, and its JIT kernels."""

from typing import Optional

import h5py
import numpy as np
from multispline.spline import TricubicSpline

from ...core.jit import jit, jit_no_cache
from ...numerics.splines import pack_tricubic_spline, tricubic_eval
from ...numerics.tolerance import GRID_ATOL, within_grid_jit
from ...parameters.mappings.jacobian import ELdot_to_PEdot_Jacobian
from ...parameters.mappings.kerreccentric import _kerrecceq_flux_forward_map
from ...parameters.mappings.kerreccentric import z_of_a as _z_of_a_ecceq
from ...parameters.models import KerrEccentricModelParameters
from ...parameters.models.kerreccentric import (
    KerrEccentricDomain,
    _min_p_grid_edge_kernel,
    _outer_max_e_kernel,
)
from ...parameters.symmetries import RetrogradeSpinFlip
from ..geodesic import (
    ELQ_to_pex,
    _ELQ_to_pex_kernel_inner,
    _get_separatrix_kernel_inner,
    _KerrGeoCoordinateFrequencies_kernel_inner,
    get_fundamental_frequencies,
    get_separatrix,
)
from .base import InspiralPEXBase, InterpolantWithOptionalFallback
from .common import (
    _edot_PN,
    _pdot_PN,
    _PN_alt,
)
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


class KerrEccentric0PAFluxInterpolant(InterpolantWithOptionalFallback):
    """Flux interpolant over the KerrEccentric grid, which covers prograde orbits of signed spin.

    Retrograde orbits are recovered with the domain's
    :class:`~few.parameters.symmetries.RetrogradeSpinFlip`: points are reduced before the grid
    is evaluated, and the outputs (named by :attr:`output_names`) restored by their parity.
    """

    OUTPUT_NAMES = {"pe": ("pdot", "edot"), "EL": ("Edot", "Ldot")}
    """The quantities each flux convention returns, in order."""

    def __init__(
        self,
        downsample: Optional[list[tuple[int, int, int]]] = None,
        flux_convention: str = "pe",
        **kwargs,
    ):
        super().__init__(**kwargs)  # call parent constructor to set up fallback

        # the grid nodes come from the domain's backward map; a grid interpolant needs one
        self._domain = self.model_parameters.domain
        if self._domain is None:
            raise ValueError(
                "KerrEccentric0PAFluxInterpolant requires model parameters with a grid domain "
                "(construct the model with bounded=True)."
            )

        from ...core.globals import get_file_manager

        fp = "KerrEccEqFluxData.h5"

        if downsample is None:
            downsample = [(1, 1, 1), (1, 1, 1)]

        downsample_inner = downsample[0]
        downsample_outer = downsample[1]

        fm = get_file_manager()
        file_path = fm.get_file(fp)

        self.y1dot_spl = None
        self.y2dot_spl = None
        self.flux_convention = flux_convention
        self._set_rhs_kernel(flux_convention)
        self.symmetry = self._domain.symmetry
        self.output_names = self.OUTPUT_NAMES[flux_convention]
        self.output_parities = tuple(
            self.symmetry.parity(name) for name in self.output_names
        )
        """Parity of each output under :attr:`symmetry`, passed to the jitted kernels."""

        with h5py.File(file_path, "r") as fluxData:
            self._set_interpolants_for_region(
                fluxData["regionA"],
                downsample_inner,
                flux_convention=flux_convention,
                regionA=True,
            )

            self._set_interpolants_for_region(
                fluxData["regionB"],
                downsample_outer,
                flux_convention=flux_convention,
                regionA=False,
            )

    def _set_rhs_kernel(self, convention: str = "pe"):
        # rhs_kernel: the (t, y, ydot, args) RHS used by the integrator.
        # _flux_core: the (status, y1dot, y2dot)-returning numba core used by `interpolate`.
        if convention == "pe":
            self.rhs_kernel = kerr_eccentric_0pa_flux_pex_rhs
            self._flux_core = _kerr_flux_pe_core
        elif convention == "EL":
            self.rhs_kernel = kerr_eccentric_0pa_flux_elq_rhs
            self._flux_core = _kerr_flux_el_core
        else:
            raise ValueError(
                f"Unsupported convention {convention} for flux output. Supported conventions are 'EL' and 'pe'."
            )

    def _set_interpolants_for_region(
        self,
        fluxRegion: h5py.Group,
        downsample: list[tuple[int, int, int]],
        flux_convention: str = "pe",
        regionA: bool = True,
    ):
        u = np.linspace(0, 1, fluxRegion.attrs["NU"])[:: downsample[0]]
        w = np.linspace(0, 1, fluxRegion.attrs["NW"])[:: downsample[1]]
        z = np.linspace(0, 1, fluxRegion.attrs["NZ"])[:: downsample[2]]

        ugrid, wgrid, zgrid = np.asarray(np.meshgrid(u, w, z, indexing="ij")).reshape(
            3, -1
        )

        # unit-cube grid nodes -> physical apex, via the domain's backward map
        agrid, pgrid, egrid, xgrid = self._domain.backward_map(
            ugrid, wgrid, np.ones_like(zgrid), zgrid, regionA=regionA
        )

        Edot = fluxRegion["Edot"][()][
            :: downsample[0],
            :: downsample[1],
            :: downsample[2],
        ]
        Ldot = fluxRegion["Ldot"][()][
            :: downsample[0],
            :: downsample[1],
            :: downsample[2],
        ]

        if regionA:
            key = "regionA"
        else:
            key = "regionB"

        if self.y1dot_spl is None:
            self.y1dot_spl = {}
            self.y2dot_spl = {}

        if flux_convention == "EL":
            EdotPN, LdotPN = _PN_alt(pgrid, egrid)
            EdotPN = EdotPN.reshape(u.size, w.size, z.size)
            LdotPN = LdotPN.reshape(u.size, w.size, z.size)
            y1dotNorm = Edot / EdotPN
            y2dotNorm = Ldot / LdotPN
        elif flux_convention == "pe":
            # calculate pdot and edot from Edot and Ldot, at the equivalent point of
            # non-negative spin (the nodes have x = 1 and signed spin)
            Edothere = (Edot).flatten()
            s = np.where(agrid < 0, -1.0, 1.0)
            agrid, pgrid, egrid, xgrid = self.symmetry.apply(
                agrid, pgrid, egrid, xgrid, s
            )
            Ldothere = self.symmetry.restore("Ldot", Ldot.flatten(), s)

            pdot_out, edot_out = ELdot_to_PEdot_Jacobian(
                agrid,
                pgrid,
                egrid,
                xgrid,
                Edothere,
                Ldothere,
            )

            # check whether there are no nans in the output and Edot and Ldot
            if (
                np.isnan(pdot_out).any()
                or np.isnan(edot_out).any()
                or np.isnan(Edot).any()
                or np.isnan(Ldot).any()
            ):
                raise ValueError("Interpolation: nans in pdot, edot or Edot, Ldot.")

            pdot = pdot_out.reshape(u.size, w.size, z.size)
            edot = edot_out.reshape(u.size, w.size, z.size)

            risco = get_separatrix(
                agrid.flatten(), np.zeros_like(agrid.flatten()), xgrid.flatten()
            )
            psep = get_separatrix(agrid.flatten(), egrid.flatten(), xgrid.flatten())
            pdot_pn = _pdot_PN(pgrid.flatten(), egrid.flatten(), risco, psep).reshape(
                u.size, w.size, z.size
            )
            edot_pn = _edot_PN(pgrid.flatten(), egrid.flatten(), risco, psep).reshape(
                u.size, w.size, z.size
            )

            y1dotNorm = pdot / pdot_pn
            y2dotNorm = edot / edot_pn
        else:
            raise ValueError(
                f"Unsupported convention {flux_convention} for flux output. Supported conventions are 'EL' and 'pe'."
            )

        self.y1dot_spl[key] = TricubicSpline(u, w, z, y1dotNorm)
        self.y2dot_spl[key] = TricubicSpline(u, w, z, y2dotNorm)

    def _build_kernel_data(self) -> tuple:
        splines = (
            self.y1dot_spl["regionA"],
            self.y2dot_spl["regionA"],
            self.y1dot_spl["regionB"],
            self.y2dot_spl["regionB"],
        )
        return tuple(pack_tricubic_spline(spline) for spline in splines)

    def interpolate(
        self,
        a: float,
        p: float,
        e: float,
        x: float,
        p_sep: Optional[float] = None,
        r_isco: Optional[float] = None,
        outer_margin: float = 0.0,
    ) -> tuple[float, float]:
        """The fluxes at ``(a, p, e, x)``, in :attr:`flux_convention`. Beyond an outer grid edge
        by at most ``outer_margin`` (grid units) they are evaluated on the edge."""
        if p_sep is None:
            p_sep = get_separatrix(a, e, x)
        if r_isco is None:
            r_isco = get_separatrix(a, 0.0, x)

        # evaluate the grid at the reduced (prograde) point, then restore the outputs
        a_r, _, _, x_r, s = self.symmetry.reduce(a, p, e, x)
        splines = self.get_kernel_data()
        status, y1dot, y2dot = self._flux_core(
            a_r, p, e, p_sep, r_isco, outer_margin, *splines
        )

        self._raise_for_status(status)
        return tuple(
            self.symmetry.restore(name, value, s)
            for name, value in zip(self.output_names, (y1dot, y2dot))
        )


@jit
def _kerr_flux_bounds_status(u, w, z):
    """Directional grid-bounds test in unit-cube coordinates, shared by the flux cores.

    Returns one of :data:`~few.trajectory.models.kernels.BOUNDS_OK`,
    :data:`~few.trajectory.models.kernels.BOUNDS_OUT_FALLBACK` (beyond an outer edge in ``u``
    or ``w``) or :data:`~few.trajectory.models.kernels.BOUNDS_OUT_NO_FALLBACK` (below an inner
    edge, or out of range in ``z``)."""
    if u < -GRID_ATOL:
        return BOUNDS_OUT_NO_FALLBACK
    if u > 1 + GRID_ATOL:
        return BOUNDS_OUT_FALLBACK
    if w < -GRID_ATOL:
        return BOUNDS_OUT_NO_FALLBACK
    if w > 1 + GRID_ATOL:
        return BOUNDS_OUT_FALLBACK
    if not within_grid_jit(z):
        return BOUNDS_OUT_NO_FALLBACK
    return BOUNDS_OK


@jit
def _kerr_flux_grid_point(a, p, e, p_sep, outer_margin):
    """Forward-map ``(a, p, e)`` onto the unit cube and test it against the grid, returning
    ``(status, u, w, z, in_region_A)``. A point beyond an outer edge (``u`` or ``w`` above one) by
    at most ``outer_margin`` is clamped onto that edge and reported as in-grid (see
    :func:`~few.trajectory.models.kernels._clamp_to_outer_edge`)."""
    u, w, _, z, in_region_A = _kerrecceq_flux_forward_map(a, p, e, 1.0, p_sep)
    status = _kerr_flux_bounds_status(u, w, z)
    if status == BOUNDS_OUT_FALLBACK and outer_margin > 0.0:
        u = _clamp_to_outer_edge(u, 1.0, outer_margin)
        w = _clamp_to_outer_edge(w, 1.0, outer_margin)
        status = _kerr_flux_bounds_status(u, w, z)
    return status, u, w, z, in_region_A


@jit_no_cache
def _kerr_flux_pe_core(a, p, e, p_sep, risco, outer_margin, pdotA, edotA, pdotB, edotB):
    """The KerrEccentric flux algorithm in the ``pe`` convention, written once for both the Python
    interpolant and the jitted RHS kernel: forward-map -> grid-bounds -> PN-scaled spline eval.

    ``risco`` (the separatrix at zero eccentricity, a function of the spin alone) is supplied by
    the caller so the kernel path can precompute it once per trajectory. Operates on packed
    tricubic splines and returns ``(status, pdot, edot)`` where ``status`` is a
    :data:`~few.trajectory.models.kernels.BOUNDS_OK`-family code and the derivatives are the
    pre-``nu`` fluxes. On a non-OK status the derivatives are zero. Beyond an outer edge by at
    most ``outer_margin`` (in grid units), the flux is evaluated on the edge."""
    status, u, w, z, in_region_A = _kerr_flux_grid_point(a, p, e, p_sep, outer_margin)
    if status != BOUNDS_OK:
        return status, 0.0, 0.0

    pdotPN = _pdot_PN(p, e, risco, p_sep)
    edotPN = _edot_PN(p, e, risco, p_sep)
    if in_region_A:
        return (
            status,
            -tricubic_eval(pdotA, u, w, z) * pdotPN,
            -tricubic_eval(edotA, u, w, z) * edotPN,
        )
    return (
        status,
        -tricubic_eval(pdotB, u, w, z) * pdotPN,
        -tricubic_eval(edotB, u, w, z) * edotPN,
    )


@jit_no_cache
def _kerr_flux_el_core(a, p, e, p_sep, risco, outer_margin, EdotA, LdotA, EdotB, LdotB):
    """The KerrEccentric flux algorithm in the ``EL`` convention (scaled by ``_PN_alt``), shared by
    the Python interpolant and the jitted RHS kernel. See :func:`_kerr_flux_pe_core`; returns
    ``(status, Edot, Ldot)``."""
    status, u, w, z, in_region_A = _kerr_flux_grid_point(a, p, e, p_sep, outer_margin)
    if status != BOUNDS_OK:
        return status, 0.0, 0.0

    EdotPN, LdotPN = _PN_alt(p, e)
    if in_region_A:
        return (
            status,
            -tricubic_eval(EdotA, u, w, z) * EdotPN,
            -tricubic_eval(LdotA, u, w, z) * LdotPN,
        )
    return (
        status,
        -tricubic_eval(EdotB, u, w, z) * EdotPN,
        -tricubic_eval(LdotB, u, w, z) * LdotPN,
    )


@jit
def _orientation(x):
    """The sign of the RetrogradeSpinFlip taking ``x`` onto the grid's ``x = +1``."""
    return -1.0 if x < 0 else 1.0


@jit
def _restore(value, s, parity):
    """Map a flux evaluated at the reduced point back to the physical point: ``s**parity``,
    with the parities taken from :class:`~few.parameters.symmetries.RetrogradeSpinFlip` and
    passed in the kernel args."""
    return value * s if parity else value


# The Kerr kernels call `_get_separatrix_kernel_inner`, whose Brent root-finder numba cannot
# cache (it passes the separatrix polynomials as first-class functions, which materialise as
# dynamic globals). Requesting caching here would only emit a NumbaWarning on every compile, so
# these kernels are compiled without it.
@jit_no_cache
def kerr_eccentric_0pa_flux_pex_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.KerrEccentric0PAFluxPEX`.

    State vector: ``(p, e, Phi_phi, Phi_r)``.

    Args tuple:
    ``(a, x, nu, risco, outer_margin, parity1, parity2, pdot_splA, edot_splA, pdot_splB, edot_splB)``.

    ``x = +/-1`` is the (fixed) orientation of the orbit. The flux is evaluated on the grid at the
    reduced prograde point ``(a * s, p, e, 1)`` and restored by the output parities; the
    frequencies are evaluated at the physical point. `risco` is the separatrix at zero
    eccentricity of the reduced point, constant over a trajectory and so precomputed in
    `get_rhs_kernel_args`. The flux comes from `_kerr_flux_pe_core`, shared with the Python
    interpolant.
    """
    (
        a,
        x,
        nu,
        risco,
        outer_margin,
        parity1,
        parity2,
        pdot_splA,
        edot_splA,
        pdot_splB,
        edot_splB,
    ) = args

    p = y[0]
    e = y[1]
    s = _orientation(x)

    p_sep = _get_separatrix_kernel_inner(a, e, x, SEPARATRIX_TOL)
    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(a, p, e, x)

    status, y1dot, y2dot = _kerr_flux_pe_core(
        a * s,
        p,
        e,
        p_sep,
        risco,
        outer_margin,
        pdot_splA,
        edot_splA,
        pdot_splB,
        edot_splB,
    )
    if status != BOUNDS_OK:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    ydot[0] = _restore(y1dot, s, parity1) * nu
    ydot[1] = _restore(y2dot, s, parity2) * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS


@jit_no_cache
def kerr_eccentric_0pa_flux_elq_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.KerrEccentric0PAFluxELQ`.

    State vector: ``(E, L, Phi_phi, Phi_r)``.

    Args tuple: as for `kerr_eccentric_0pa_flux_pex_rhs`, so that both models share one argument
    builder. Here the orientation comes from the sign of ``L`` (the args ``x`` is unused), and
    `risco` is unused: the `EL` convention scales by `_PN_alt`, which does not involve it. The
    flux comes from `_kerr_flux_el_core`, shared with the Python interpolant.
    """
    (
        a,
        _,
        nu,
        risco,
        outer_margin,
        parity1,
        parity2,
        Edot_splA,
        Ldot_splA,
        Edot_splB,
        Ldot_splB,
    ) = args

    p, e, x = _ELQ_to_pex_kernel_inner(a, y[0], y[1], 0.0)
    s = _orientation(x)

    p_sep = _get_separatrix_kernel_inner(a, e, x, SEPARATRIX_TOL)
    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(a, p, e, x)

    status, y1dot, y2dot = _kerr_flux_el_core(
        a * s,
        p,
        e,
        p_sep,
        risco,
        outer_margin,
        Edot_splA,
        Ldot_splA,
        Edot_splB,
        Ldot_splB,
    )
    if status != BOUNDS_OK:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    ydot[0] = _restore(y1dot, s, parity1) * nu
    ydot[1] = _restore(y2dot, s, parity2) * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS


@jit_no_cache
def kerr_eccentric_pex_boundary_distance(y, integrate_backwards, args):
    """Boundary kernel for :class:`few.trajectory.models.KerrEccentric0PAFluxPEX`, the jitted
    equivalent of its `distance_to_forward_boundary` / `distance_to_backward_boundary`.

    Args tuple: ``(chi1, x, chi1_r, x_r, alpha, beta, edge_buffer, max_p)``, with ``chi1_r``
    and ``x_r`` the spin and orientation reduced by the domain's symmetry, and the remaining
    entries the domain's grid tuning and edges.

    Forwards, the boundary is the buffered inner edge ``min_p``; backwards, the outer edges
    alone (``max_p`` and ``outer_max_e``, which carry no buffer).
    """
    chi1, x, chi1_r, x_r, alpha, beta, edge_buffer, max_p = args
    p = y[0]
    e = y[1]
    if not integrate_backwards:
        # the separatrix at the physical point, as cached by `get_separatrix_cache`
        p_sep = _get_separatrix_kernel_inner(chi1, e, x, SEPARATRIX_TOL)
        z = _z_of_a_ecceq(chi1_r * x_r)
        return p - (_min_p_grid_edge_kernel(e, z, p_sep, alpha, beta) + edge_buffer)

    e_max = _outer_max_e_kernel(p, x_r, chi1_r, alpha, beta)
    if np.isnan(e_max):
        return np.nan
    d_p = max_p - p
    d_e = e_max - e
    nearest = min(abs(d_p), abs(d_e))
    if d_p < 0 or d_e < 0:
        return -nearest
    return nearest


class _KerrEccentric0PAFluxBase(InspiralPEXBase):
    """
    Kerr eccentric equatorial flux ODE class.

    Args:
        downsample: List of two 3-tuples of integers to downsample the flux grid in u, w, z. The first list element
        refers to the inner grid, the second to the outer. Useful for testing error convergence. Defaults to None (no downsampling).
        **kwargs: Additional keyword arguments passed to the base class.

    """

    model_parameters_class = KerrEccentricModelParameters
    """The model parameters class describing this family of models."""

    flux_convention: str = "pe"
    """The flux output convention this variant integrates in (``"pe"`` or ``"EL"``). Set per
    coordinate variant, alongside :attr:`state_vector_coordinates` and :meth:`get_pex`."""

    _fallback_convention: str = "peY"
    """The convention passed to the out-of-grid fallback, matching :attr:`flux_convention`."""

    r_isco: Optional[float] = None
    """The separatrix at zero eccentricity (the ISCO) for the current parameters. It depends
    only on the spin and orientation, so is fixed for a trajectory: it is computed once when
    the parameters are set, and shared by the Python and jitted RHS paths. The orientation is
    that of the ``x`` parameter (default prograde); the ``EL`` convention does not use it."""

    def __init__(
        self,
        *args,
        downsample=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.flux_interpolant = KerrEccentric0PAFluxInterpolant(
            downsample=downsample,
            flux_convention=self.flux_convention,
            model_parameters=self.model_parameters,
            **kwargs,
        )

    def set_parameters(self, parameters: dict):
        super().set_parameters(parameters)
        a_r, _, _, x_r, _ = self.flux_interpolant.symmetry.reduce(
            float(self.parameters["chi1"]),
            None,
            None,
            float(self.parameters.get("x", 1.0)),
        )
        self.r_isco = _get_separatrix_kernel_inner(a_r, 0.0, x_r, SEPARATRIX_TOL)
        self._boundary_kernel_args_cache = None

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_r"]

    def get_forcing_functions(
        self,
        a: float,
        p: float,
        e: float,
        x: float,
        p_sep: Optional[float] = None,
        r_isco: Optional[float] = None,
    ) -> tuple[float, float]:
        y1dot, y2dot = self.flux_interpolant(
            a,
            p,
            e,
            x,
            p_sep=p_sep,
            r_isco=r_isco,
            outer_margin=self.flux_outer_edge_margin,
            fallback_args=(a, p, e, x),
            fallback_kwargs={"convention": self._fallback_convention, "p_sep": p_sep},
        )
        return y1dot * self.parameters["nu"], y2dot * self.parameters["nu"]

    def get_rhs_kernel(self):
        if not _flux_kernel_supported(self):
            return None
        return self.flux_interpolant.rhs_kernel

    def get_rhs_kernel_args(self) -> tuple:
        splines = self.flux_interpolant.get_kernel_data()
        return (
            float(self.parameters["chi1"]),
            float(self.parameters.get("x", 1.0)),
            float(self.parameters["nu"]),
            self.r_isco,
            float(self.flux_outer_edge_margin),
            *self.flux_interpolant.output_parities,
            *splines,
        )

    _boundary_kernel = None
    """The jitted boundary kernel for this coordinate variant, if it has one."""

    def get_boundary_kernel(self):
        if self._boundary_kernel is None or not self._boundary_kernel_supported():
            return None
        return self._boundary_kernel

    def _boundary_kernel_supported(self) -> bool:
        """Whether the boundary kernel reproduces this model's boundary distances: it mirrors
        the stock edges of `KerrEccentricDomain`, so it is not used if the domain or any method
        the Python distances go through has been replaced."""
        domain = self.model_parameters.domain
        if type(domain) is not KerrEccentricDomain:
            return False
        if type(domain.symmetry) is not RetrogradeSpinFlip:
            return False
        if self.fallback_covers_outer_edges:
            return False
        for name in (
            "distance_to_forward_boundary",
            "distance_to_backward_boundary",
            "parameter_interval",
            "get_min_p",
            "get_separatrix_cache",
            "get_pex",
        ):
            # the kernel mirrors the methods of the stock PEX variant
            if getattr(type(self), name) is not getattr(KerrEccentric0PAFluxPEX, name):
                return False
        return True

    _boundary_kernel_args_cache = None
    """``(key, args)`` for the boundary kernel, rebuilt when the parameters or domain change."""

    def _boundary_distance_from_kernel(
        self, state_vector: np.ndarray, integrate_backwards: bool
    ) -> Optional[float]:
        """The boundary distance from the jitted kernel, or None where the kernel is unavailable
        or returns NaN (where the Python methods raise), so the caller falls back to them."""
        kernel = self.get_boundary_kernel()
        if kernel is None:
            return None
        domain = self.model_parameters.domain
        key = (
            self.parameters["chi1"],
            self.parameters.get("x", 1.0),
            id(domain),
            domain.edge_buffer,
            domain.tuning,
        )
        cache = self._boundary_kernel_args_cache
        if cache is None or cache[0] != key:
            cache = self._boundary_kernel_args_cache = (key, self.get_boundary_kernel_args())
        distance = kernel(
            np.ascontiguousarray(state_vector, dtype=np.float64), integrate_backwards, cache[1]
        )
        return None if np.isnan(distance) else float(distance)

    def distance_to_forward_boundary(self, state_vector: np.ndarray) -> float:
        # the boundary kernel evaluates the domain edges with the same kernels as the domain,
        # so this agrees bit-for-bit with the generic implementation, which it skips the Python
        # overheads of
        distance = self._boundary_distance_from_kernel(state_vector, False)
        if distance is None:
            return super().distance_to_forward_boundary(state_vector)
        return distance

    def distance_to_backward_boundary(self, state_vector: np.ndarray) -> float:
        distance = self._boundary_distance_from_kernel(state_vector, True)
        if distance is None:
            return super().distance_to_backward_boundary(state_vector)
        return distance

    def get_boundary_kernel_args(self) -> tuple:
        domain = self.model_parameters.domain
        chi1 = float(self.parameters["chi1"])
        x = float(self.parameters.get("x", 1.0))
        chi1_r, _, _, x_r, _ = domain.symmetry.reduce(chi1, None, None, x)
        return (
            chi1,
            x,
            float(chi1_r),
            float(x_r),
            float(domain.alpha),
            float(domain.beta),
            float(domain.edge_buffer),
            float(domain.max_p(None, x_r, chi1_r)),
        )

    def evaluate_rhs(
        self,
        ydot: np.ndarray[tuple[int], np.dtype[np.float64]],
        y: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        a = self.parameters["chi1"]
        p, e, x = self.get_pex(y)
        Omega_phi, _, Omega_r = get_fundamental_frequencies(a, p, e, x)
        y1dot, y2dot = self.get_forcing_functions(
            a, p, e, x, p_sep=self.get_separatrix_cache(y), r_isco=self.r_isco
        )
        ydot[0] = y1dot
        ydot[1] = y2dot
        ydot[2] = Omega_phi
        ydot[3] = Omega_r


class KerrEccentric0PAFluxPEX(_KerrEccentric0PAFluxBase):
    state_vector_coordinates = "pex"
    flux_convention = "pe"
    _fallback_convention = "peY"
    _boundary_kernel = staticmethod(kerr_eccentric_pex_boundary_distance)

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], self.parameters.get("x", 1.0)


class KerrEccentric0PAFluxELQ(_KerrEccentric0PAFluxBase):
    """
    Evolves ``(E, L)``. Bounds are checked on the equivalent ``(p, e, x)`` point, which the
    model parameters' ELQ state adapter supplies to the domain.
    """

    state_vector_coordinates = "elq"
    flux_convention = "EL"
    _fallback_convention = "ELQ"

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return ELQ_to_pex(self.parameters["chi1"], y[0], y[1], 0.0)
