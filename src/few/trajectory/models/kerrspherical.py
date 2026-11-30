"""Kerr spherical flux trajectory model and its interpolant."""

from typing import Optional

import h5py
import numpy as np
from multispline.spline import TricubicSpline

from ...core.jit import jit
from ...numerics.splines import pack_tricubic_spline, tricubic_eval
from ...numerics.tolerance import GRID_ATOL, within_grid_jit
from ...parameters.mappings.kerrspherical import (
    A_MIN_NONZERO as A_MIN_NONZERO_KERRSPHERICAL,
)
from ...parameters.mappings.kerrspherical import _kerrspherical_flux_forward_map
from ...parameters.models import KerrSphericalModelParameters
from ..geodesic import get_fundamental_frequencies, get_separatrix
from .base import InspiralPEXBase, InterpolantWithOptionalFallback
from .kernels import (
    BOUNDS_OK,
    BOUNDS_OUT_FALLBACK,
    BOUNDS_OUT_NO_FALLBACK,
    _clamp_to_outer_edge,
)


@jit
def _rdot_PN_scaling(p):
    return p ** (-3)


@jit
def _xdot_PN_scaling(p):
    return p ** (-5.5)


@jit
def _Edot_PN_scaling(p):
    return p ** (-5)


@jit
def _Ldot_PN_scaling(p):
    return p ** (-7 / 2)


class KerrSpherical0PAFluxInterpolant(InterpolantWithOptionalFallback):
    def __init__(
        self,
        downsample: Optional[list[tuple[int, int, int]]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)  # call parent constructor to set up fallback

        # the grid nodes come from the domain's backward map; a grid interpolant needs one
        self._domain = self.model_parameters.domain
        if self._domain is None:
            raise ValueError(
                "KerrSpherical0PAFluxInterpolant requires model parameters with a grid domain "
                "(construct the model with bounded=True)."
            )

        from ...core.globals import get_file_manager

        fp = "KerrSphericalFluxData_v2.h5"

        if downsample is None:
            downsample = [(1, 1, 1), (1, 1, 1)]

        downsample_inner = downsample[0]
        downsample_outer = downsample[1]

        fm = get_file_manager()
        file_path = fm.get_file(fp)

        with h5py.File(file_path, "r") as fluxData:
            self._set_interpolants_for_region(
                fluxData["regionA"], downsample_inner, regionA=True
            )

            self._set_interpolants_for_region(
                fluxData["regionB"], downsample_outer, regionA=False
            )

    def _set_interpolants_for_region(
        self,
        fluxRegion: h5py.Group,
        downsample: list[tuple[int, int, int]],
        regionA: bool = True,
    ):
        u = np.linspace(0, 1, fluxRegion.attrs["NU"])[:: downsample[0]]
        y = np.linspace(0, 1, fluxRegion.attrs["NY"])[:: downsample[1]]
        z = np.linspace(0, 1, fluxRegion.attrs["NZ"])[:: downsample[2]]

        ugrid, ygrid, zgrid = np.asarray(np.meshgrid(u, y, z, indexing="ij")).reshape(
            3, -1
        )

        # unit-cube grid nodes -> physical apex, via the domain's backward map (e = 0 here)
        agrid, pgrid, egrid, xgrid = self._domain.backward_map(
            ugrid, np.zeros_like(zgrid), ygrid, zgrid, regionA=regionA
        )

        pdot = fluxRegion["pdot"][()]
        xdot = fluxRegion["xdot_norm"][()]
        Edot = fluxRegion["Edot"][()]
        Ldot = fluxRegion["Ldot"][()]

        psepgrid = get_separatrix(agrid, egrid, xgrid)
        norm = (pgrid - psepgrid).reshape(pdot.shape)
        pdot_norm = norm * pdot / _rdot_PN_scaling(pgrid).reshape(pdot.shape)
        xdot_norm = xdot / _xdot_PN_scaling(pgrid).reshape(xdot.shape)

        Edot_norm = Edot / _Edot_PN_scaling(pgrid).reshape(Edot.shape)
        Ldot_norm = Ldot / _Ldot_PN_scaling(pgrid).reshape(Ldot.shape)

        if regionA:
            self.Edot_splA = TricubicSpline(u, y, z, Edot_norm)
            self.Ldot_splA = TricubicSpline(u, y, z, Ldot_norm)
        else:
            self.Edot_splB = TricubicSpline(u, y, z, Edot_norm)
            self.Ldot_splB = TricubicSpline(u, y, z, Ldot_norm)

        if regionA:
            self.pdot_splA = TricubicSpline(u, y, z, pdot_norm)
            self.xdot_splA = TricubicSpline(u, y, z, xdot_norm)
        else:
            self.pdot_splB = TricubicSpline(u, y, z, pdot_norm)
            self.xdot_splB = TricubicSpline(u, y, z, xdot_norm)

    def _Qdot_from_ELdot(self, a, En, Lz, Qc, p, Edot, Ldot):
        # Common sub-expressions to simplify the calculation
        term_a_en_lz = -a * En + Lz
        term_a_lz_en = -a * Lz + En * (a**2 + p**2)
        term_circ = -(a**2) + 2 * p - p**2
        term_q_comp = -(term_a_en_lz**2) - p**2 - Qc

        # The repeating large polynomial term
        poly_const = (
            -2 * a**2
            + 2 * a**2 * En**2
            - 2 * Lz**2
            + 12 * p
            - 12 * p**2
            + 12 * En**2 * p**2
            - 2 * Qc
        )

        # Common Denominator
        # Mathematica: -((2-2p)*(2p*term_circ + 4*En*p*term_a_lz_en - 2*term_q_comp + 2*p*term_q_comp)) + term_circ*poly_const
        denom = (
            -(
                (2 - 2 * p)
                * (
                    2 * p * term_circ
                    + 4 * En * p * term_a_lz_en
                    - 2 * term_q_comp
                    + 2 * p * term_q_comp
                )
            )
            + term_circ * poly_const
        )

        # Numerator for Ldot term
        num_ldot = (2 * term_a_en_lz * (2 - 2 * p) - 4 * a * En * p) * (
            -2 * p * term_circ
            - 4 * En * p * term_a_lz_en
            + 2 * term_q_comp
            - 2 * p * term_q_comp
        ) + (2 * term_a_en_lz * term_circ - 2 * a * term_a_lz_en) * poly_const

        # Numerator for Edot term
        num_edot = (
            -2 * a * term_a_en_lz * (2 - 2 * p)
            + 4 * En * p * (a**2 + p**2)
            + 4 * p * term_a_lz_en
        ) * (
            -2 * p * term_circ
            - 4 * En * p * term_a_lz_en
            + 2 * term_q_comp
            - 2 * p * term_q_comp
        ) + (
            -2 * a * term_a_en_lz * term_circ + 2 * (a**2 + p**2) * term_a_lz_en
        ) * poly_const

        return -(Ldot * num_ldot / denom) - (Edot * num_edot / denom)

    def interpolate(
        self,
        a: float,
        p: float,
        e: float,
        x: float,
        p_sep: Optional[float] = None,
        convention: str = "pex",
        outer_margin: float = 0.0,
    ) -> tuple[float, float]:
        """The fluxes ``(pdot, xdot)`` at ``(a, p, x)``. Beyond an outer grid edge by at most
        ``outer_margin`` (grid units) they are evaluated on the edge."""
        if p_sep is None:
            p_sep = get_separatrix(a, e, x)

        splines = self.get_kernel_data()
        status, y1dot, y2dot = _kerrspherical_flux_core(
            a, p, x, p_sep, outer_margin, *splines
        )
        self._raise_for_status(status)
        return y1dot, y2dot

    def _build_kernel_data(self) -> tuple:
        return tuple(
            pack_tricubic_spline(spline)
            for spline in (
                self.pdot_splA,
                self.xdot_splA,
                self.pdot_splB,
                self.xdot_splB,
            )
        )


@jit
def _kerrspherical_flux_bounds_status(u, y, z):
    """Directional grid-bounds test in unit-cube coordinates for the KerrSpherical grid.
    Returns a :data:`~few.trajectory.models.kernels.BOUNDS_OK`-family code."""
    if u < -GRID_ATOL:
        return BOUNDS_OUT_NO_FALLBACK
    if u > 1 + GRID_ATOL:
        return BOUNDS_OUT_FALLBACK
    if y < -GRID_ATOL:
        return BOUNDS_OUT_NO_FALLBACK
    if y > 1 + GRID_ATOL:
        return BOUNDS_OUT_FALLBACK
    if not within_grid_jit(z):
        return BOUNDS_OUT_NO_FALLBACK
    return BOUNDS_OK


@jit
def _kerrspherical_flux_core(a, p, x, p_sep, outer_margin, pdotA, xdotA, pdotB, xdotB):
    """The KerrSpherical flux algorithm (``pex`` convention), written once for both the Python
    interpolant and any jitted RHS kernel: forward-map -> grid-bounds -> PN-scaled spline eval.

    Operates on packed tricubic splines and returns ``(status, pdot, xdot)`` (pre-``nu``). Beyond
    an outer edge (``u`` or ``y`` above one) by at most ``outer_margin``, the spline is evaluated
    on the edge."""
    u, _, y, z, in_region_A = _kerrspherical_flux_forward_map(a, p, 0.0, x, p_sep)
    status = _kerrspherical_flux_bounds_status(u, y, z)
    if status == BOUNDS_OUT_FALLBACK and outer_margin > 0.0:
        u = _clamp_to_outer_edge(u, 1.0, outer_margin)
        y = _clamp_to_outer_edge(y, 1.0, outer_margin)
        status = _kerrspherical_flux_bounds_status(u, y, z)
    if status != BOUNDS_OK:
        return status, 0.0, 0.0

    if in_region_A:
        pdot = -tricubic_eval(pdotA, u, y, z) / (p - p_sep) * _rdot_PN_scaling(p)
        xdot = -tricubic_eval(xdotA, u, y, z) * (1.0 - x * x) * _xdot_PN_scaling(p)
    else:
        pdot = -tricubic_eval(pdotB, u, y, z) / (p - p_sep) * _rdot_PN_scaling(p)
        xdot = -tricubic_eval(xdotB, u, y, z) * (1.0 - x * x) * _xdot_PN_scaling(p)
    return status, pdot, xdot


class _KerrSpherical0PAFluxBase(InspiralPEXBase):
    """
    Kerr spherical flux ODE class.

    .. warning::
        This model is not available yet. Its flux data is not distributed with FEW, so
        constructing it raises :class:`NotImplementedError`. The class is kept so the spherical
        framework (parameters, domains and mappings) stays in place for a future release.

    Args:
        downsample: List of two 3-tuples of integers to downsample the flux grid in u, y, z. The first list element
        refers to the inner grid, the second to the outer. Useful for testing error convergence. Defaults to None (no downsampling).
        **kwargs: Additional keyword arguments passed to the base class.

    """

    model_parameters_class = KerrSphericalModelParameters
    """The model parameters class describing this family of models."""

    _fallback_convention: str = "pex"
    """The convention passed to the out-of-grid fallback. Not implemented by
    :class:`~few.trajectory.models.PN5Fallback`, so a PN5 fallback does not extend this model
    beyond its grid (see :attr:`fallback_covers_outer_edges`)."""

    def __init__(
        self,
        *args,
        downsample=None,
        **kwargs,
    ):
        # The Kerr spherical model is not released yet and its data file is not in the file
        # registry. Remove this guard (and restore the registry entry) to enable the model.
        raise NotImplementedError(
            f"{type(self).__name__} is not available yet: the Kerr spherical model has not "
            "been released and its flux data is not distributed with FEW."
        )
        super().__init__(*args, **kwargs)
        self.flux_interpolant = KerrSpherical0PAFluxInterpolant(
            downsample=downsample,
            model_parameters=self.model_parameters,
            **kwargs,
        )

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_theta"]

    def check_static_parameter_bounds(self, parameters: dict):
        super().check_static_parameter_bounds(parameters)
        a = parameters.get("chi1", None)
        if a is not None and 0 < a < A_MIN_NONZERO_KERRSPHERICAL:
            raise ValueError(
                f"a = {a} is below {A_MIN_NONZERO_KERRSPHERICAL}, where the "
                "equatorial separatrix bracket collapses at inclined x. Use "
                "a = 0 for a Schwarzschild background, or "
                f"a >= {A_MIN_NONZERO_KERRSPHERICAL} for a small nonzero spin."
            )

    def get_forcing_functions(
        self,
        a: float,
        p: float,
        e: float,
        x: float,
        p_sep: Optional[float] = None,
    ) -> tuple[float, float]:
        y1dot, y2dot = self.flux_interpolant(
            a,
            p,
            e,
            x,
            p_sep=p_sep,
            convention="pex",
            outer_margin=self.flux_outer_edge_margin,
            fallback_args=(a, p, e, x),
            fallback_kwargs={"convention": self._fallback_convention, "p_sep": p_sep},
        )
        return (y1dot * self.parameters["nu"], y2dot * self.parameters["nu"])

    def evaluate_rhs(
        self,
        ydot: np.ndarray[tuple[int], np.dtype[np.float64]],
        y: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        a = self.parameters["chi1"]
        p, e, x = self.get_pex(y)
        Omega_phi, Omega_theta, _ = get_fundamental_frequencies(a, p, e, x)

        if x < 0:
            Omega_phi += 2.0 * Omega_theta

        y1dot, y2dot = self.get_forcing_functions(
            a, p, e, x, p_sep=self.get_separatrix_cache(y)
        )
        ydot[0] = y1dot
        ydot[1] = y2dot
        ydot[2] = Omega_phi
        ydot[3] = Omega_theta

    def boyer_lindquist_angles(
        self, state_vector: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the Kerr Boyer-Lindquist action angles ``(Phi_phi, Phi_theta, Phi_r)`` for the phases
        evolved by this model.

        For retrograde orbits (``x < 0``) this model evolves the azimuthal phase with frequency
        ``Omega_phi + 2 Omega_theta`` (see :meth:`evaluate_rhs`), i.e. its azimuthal phase is
        ``Phi_phi + 2 Phi_theta`` in terms of the Boyer-Lindquist action angles. This is undone
        here. The relabelling is applied pointwise according to the sign of ``x``.

        See :meth:`InspiralPEXBase.boyer_lindquist_angles` for the arguments and return values.
        """
        Phi_phi, Phi_theta, Phi_r = super().boyer_lindquist_angles(state_vector)
        _, _, x = self.get_pex(np.asarray(state_vector))
        Phi_phi = np.where(np.asarray(x) < 0, Phi_phi - 2.0 * Phi_theta, Phi_phi)
        return Phi_phi, Phi_theta, Phi_r


class KerrSpherical0PAFluxPEX(_KerrSpherical0PAFluxBase):
    state_vector_coordinates = "pex"

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], 0, y[1]
