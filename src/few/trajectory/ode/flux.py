from typing import Optional

import numpy as np

from ...trajectory.geodesic import (
    _get_separatrix_kernel_inner,
    get_fundamental_frequencies,
    get_separatrix,
)

from ...utils.mappings.kerrecceq import DELTAPMIN as DELTAPMIN_KERRECCEQ
from ...utils.mappings.kerrspherical import DELTAPMIN as DELTAPMIN_KERRSPHERICAL
from ...utils.mappings.kerrspherical import XMIN as XMIN_KERRSPHERICAL
from ...utils.mappings.kerrspherical import A_MIN_NONZERO as A_MIN_NONZERO_KERRSPHERICAL

from ...utils.numba import jit_no_cache
from ...utils.utility import _brentq_jit
from .base import InspiralBase
from .interpolant import (
    KerrEccEqFluxInterpolant, 
    SchwarzEccFluxInterpolant,
    KerrSphericalFluxInterpolant
)
from .kernels import (
    SEPARATRIX_TOL,
    kerr_ecc_eq_flux_elq_rhs,
    kerr_ecc_eq_flux_pex_rhs,
    schwarz_ecc_flux_elq_rhs,
    schwarz_ecc_flux_pex_rhs,
)

PISCO_MIN_SCHW = get_separatrix(0, 0, 1) + 1e-5
PMAX_SCHW = 47.6
EMAX_SCHW = 0.755


def _flux_kernel_supported(model) -> bool:
    """Whether the flux model `model` can be evaluated by a JIT-compiled kernel.

    The kernels evaluate the interpolants alone: they implement neither the optional
    out-of-bounds fallback nor the optional per-evaluation error-bound checks, so either of
    those disables the jitted path.
    """
    if model.flux_interpolant.fallback is not None:
        return False
    return not model.check_error_bounds


def _flux_kernel_convention(model) -> str:
    """The flux output convention used by `model`, matching `get_forcing_functions`."""
    return "EL" if "E" in model.state_vector_labels else "pe"


class _SchwarzEccFluxBase(InspiralBase):
    """
    Schwarzschild eccentric flux ODE base class.
    """

    def __init__(self, *args, separatrix_buffer_dist=0.1, **kwargs):
        super().__init__(*args, separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)
        # construct the BicubicSpline object from the expected file
        self.flux_interpolant = SchwarzEccFluxInterpolant(
            separatrix_buffer_dist=self.separatrix_buffer_dist, **kwargs
        )

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_r"]

    def get_parameter_bounds(self, parameters: dict) -> dict:
        bounds = {
            "m1": (0.0, np.inf),
            "m2": (0.0, np.inf),
        }
        return bounds

    def distance_to_backward_boundary(
        self, state_vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> float:
        if self.flux_interpolant.fallback is not None:
            p, e, x = self.get_pex(state_vector)
            dist_p = 3.817 - np.log((p - 2.0 * e - 2.1))
            dist_e = 0.75 - e

            if dist_p < 0 or dist_e < 0:
                mult = -1
            else:
                mult = 1

            dist = mult * min(abs(dist_p), abs(dist_e))
            return dist
        else:
            return 1e100

    def get_forcing_functions(
        self, p: float, e: float, Omega_phi: float
    ) -> tuple[float, ...]:
        if "E" in self.state_vector_labels:
            y1dot, y2dot = self.flux_interpolant(
                p,
                e,
                Omega_phi,
                convention="EL",
                fallback_args=(0.0, p, e, 1.0),
                fallback_kwargs={"convention": "ELQ", "p_sep": 6 + 2 * e},
            )
        else:
            y1dot, y2dot = self.flux_interpolant(
                p,
                e,
                Omega_phi,
                convention="pe",
                fallback_args=(0.0, p, e, 1.0),
                fallback_kwargs={"convention": "peY", "p_sep": 6 + 2 * e},
            )

        return y1dot * self.parameters["nu"], y2dot * self.parameters["nu"]

    def get_rhs_kernel(self):
        if not _flux_kernel_supported(self):
            return None
        if _flux_kernel_convention(self) == "EL":
            return schwarz_ecc_flux_elq_rhs
        return schwarz_ecc_flux_pex_rhs

    def get_rhs_kernel_args(self) -> tuple:
        splines = self.flux_interpolant.get_kernel_data(_flux_kernel_convention(self))
        return (
            float(self.parameters["nu"]),
            *splines,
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

from ...utils.mappings.kerrecceq import u_of_p_flux as u_of_p_flux_ecceq
from ...utils.mappings.kerrecceq import w_of_euz_flux as w_of_euz_flux_ecceq

@jit_no_cache
def _emax_w(e, args):
    """
    Function for root-finding the maximum e-value on the domain for a given a, p, x = 1.
    """

    a = args[0]
    p = args[1]
    z = args[2]
    psep = _get_separatrix_kernel_inner(a, e, 1, 1e-13)
    u = u_of_p_flux_ecceq(p, psep)
    w = w_of_euz_flux_ecceq(e, u, z)
    return w - 1


@jit_no_cache
def _emax_sep(e, args):
    """
    Function for foot-finding the e-value on the separatrix for a given a, p, x.
    """
    a = args[0]
    p = args[1]
    x = args[2]
    psep = _get_separatrix_kernel_inner(a, e, x, 1e-13)
    return p - psep


class _KerrEccEqFluxBase(InspiralBase):
    """
    Kerr eccentric equatorial flux ODE class.

    Args:
        downsample: List of two 3-tuples of integers to downsample the flux grid in u, w, z. The first list element
        refers to the inner grid, the second to the outer. Useful for testing error convergence. Defaults to None (no downsampling).
        separatrix_buffer_dist: Distance from the separatrix to enforce as a buffer zone. Defaults to `2e-3`.
        **kwargs: Additional keyword arguments passed to the base class.

    """

    def __init__(
        self, *args, downsample=None, separatrix_buffer_dist=2 * DELTAPMIN_KERRECCEQ, **kwargs
    ):
        super().__init__(*args, separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)
        self.flux_interpolant = KerrEccEqFluxInterpolant(
            downsample=downsample,
            separatrix_buffer_dist=self.separatrix_buffer_dist,
            **kwargs,
        )

    @property
    def parameter_labels(self) -> list[str]:
        return super().parameter_labels + [
            "a",
        ]

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_r"]

    def get_parameter_bounds(
        self, parameters: dict[str, float]
    ) -> dict[str, tuple[float, float]]:
        from ...utils.mappings.kerrecceq import AMAX
        bounds = {
            "m1": (0.0, np.inf),
            "m2": (0.0, np.inf),
            "a": (-AMAX, AMAX),
        }
        return bounds

    def _min_p(
        self,
        e: float,
        x: float,
        a: float,
        p_sep: Optional[float] = None,
        grid_bound: bool = False,
    ) -> float:
        from ...utils.mappings.kerrecceq import (
            p_of_u_flux,
            u_where_w_is_unity,
            w_of_euz_flux,
            z_of_a,
        )
        if grid_bound:
            sep_buffer = self.flux_interpolant.separatrix_buffer_dist_grid
        else:
            sep_buffer = self.separatrix_buffer_dist

        z = z_of_a(a * x)
        if p_sep is None:
            p_sep = get_separatrix(a, e, x)

        if w_of_euz_flux(e, 0.0, z) > 1:
            u_min = u_where_w_is_unity(e, z, kind="flux")
        else:
            u_min = 0.0

        return max(p_of_u_flux(u_min, p_sep), p_sep + sep_buffer)

    def _max_e(self, p: float, x: float, a: float, grid_bound: bool = False) -> float:
        from ...utils.mappings.kerrecceq import EMAX, z_of_a
        if grid_bound:
            sep_buffer = self.flux_interpolant.separatrix_buffer_dist_grid
        else:
            sep_buffer = self.separatrix_buffer_dist

        p_sep_min_buffer = get_separatrix(a, 0, x) + sep_buffer
        if p < p_sep_min_buffer:
            raise ValueError(
                f"Interpolation: p out of bounds. Must be greater than innermost stable circular orbit + buffer = {p_sep_min_buffer}."
            )

        p_min = self._min_p(EMAX, x, a)
        if p > p_min:
            emax = EMAX
        else:
            tol = 1e-13
            z = z_of_a(a)
            emax = _brentq_jit(_emax_w, 0, EMAX, (a, p, z), tol)

            # if you lie below the separatrix, then you are limited by the max e-value on the separatrix
            if get_separatrix(a, emax, x) > p:
                emax = _brentq_jit(_emax_sep, 0, emax, (a, p - sep_buffer, x), tol)
        return emax

    def distance_to_backward_boundary(self, state_vector):
        from ...utils.mappings.kerrecceq import PMAX_REGIONB as PMAX
        if self.flux_interpolant.fallback is not None:
            p, e, x = self.get_pex(state_vector)
            e_max = self._max_e(p, x, self.parameters["a"])

            # Subtract a small value to avoid numerical issues at the boundary
            dist_p = (PMAX - 1e-9) - p
            dist_e = (e_max - 1e-9) - e

            if dist_p < 0 or dist_e < 0:
                mult = -1
            else:
                mult = 1

            dist = mult * min(abs(dist_p), abs(dist_e))
            return dist
        else:
            return 1e100

    def get_forcing_functions(
        self,
        a: float,
        p: float,
        e: float,
        x: float,
        p_sep: Optional[float] = None,
    ) -> tuple[float, float]:
        if "E" in self.state_vector_labels:
            y1dot, y2dot = self.flux_interpolant(
                a,
                p,
                e,
                x,
                p_sep=p_sep,
                convention="EL",
                fallback_args=(a, p, e, x),
                fallback_kwargs={"convention": "ELQ", "p_sep": p_sep},
            )
        else:
            y1dot, y2dot = self.flux_interpolant(
                a,
                p,
                e,
                x,
                p_sep=p_sep,
                convention="pe",
                fallback_args=(a, p, e, x),
                fallback_kwargs={"convention": "peY", "p_sep": p_sep},
            )

        return y1dot * self.parameters["nu"], y2dot * self.parameters["nu"]

    def get_rhs_kernel(self):
        if not _flux_kernel_supported(self):
            return None
        if _flux_kernel_convention(self) == "EL":
            return kerr_ecc_eq_flux_elq_rhs
        return kerr_ecc_eq_flux_pex_rhs

    def get_rhs_kernel_args(self) -> tuple:
        splines = self.flux_interpolant.get_kernel_data(_flux_kernel_convention(self))
        a = float(self.parameters["a"])
        # risco depends only on the spin, so precompute it here for fast path
        risco = _get_separatrix_kernel_inner(a, 0.0, 1.0, SEPARATRIX_TOL)
        return (
            a,
            float(self.parameters["nu"]),
            risco,
            *splines,
        )

    def evaluate_rhs(
        self,
        ydot: np.ndarray[tuple[int], np.dtype[np.float64]],
        y: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        a = self.parameters["a"]
        p, e, x = self.get_pex(y)
        Omega_phi, _, Omega_r = get_fundamental_frequencies(a, p, e, x)
        y1dot, y2dot = self.get_forcing_functions(a, p, e, x, p_sep=self.p_sep_cache)
        ydot[0] = y1dot
        ydot[1] = y2dot
        ydot[2] = Omega_phi
        ydot[3] = Omega_r


class _KerrSphericalFluxBase(InspiralBase):
    """
    Kerr spherical flux ODE class.

    Args:
        downsample: List of two 3-tuples of integers to downsample the flux grid in u, y, z. The first list element
        refers to the inner grid, the second to the outer. Useful for testing error convergence. Defaults to None (no downsampling).
        separatrix_buffer_dist: Distance from the separatrix to enforce as a buffer zone. Defaults to
        `2 * DELTAPMIN_KERRSPHERICAL` (2e-5).
        **kwargs: Additional keyword arguments passed to the base class.

    """

    def __init__(
        self,
        *args,
        downsample=None,
        separatrix_buffer_dist=2 * DELTAPMIN_KERRSPHERICAL,
        **kwargs
    ):
        super().__init__(*args, separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)
        self.flux_interpolant = KerrSphericalFluxInterpolant(
            downsample=downsample,
            separatrix_buffer_dist=self.separatrix_buffer_dist,
            **kwargs,
        )

    @property
    def parameter_labels(self) -> list[str]:
        return super().parameter_labels + [
            "a",
        ]

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_theta"]

    def get_parameter_bounds(
        self, parameters: dict[str, float]
    ) -> dict[str, tuple[float, float]]:
        from ...utils.mappings.kerrspherical import AMAX, AMIN
        bounds = {
            "m1": (0.0, np.inf),
            "m2": (0.0, np.inf),
            "a": (AMIN, AMAX),
        }
        return bounds

    def check_parameter_bounds(self, parameters: dict):
        super().check_parameter_bounds(parameters)
        a = parameters.get("a", None)
        if a is not None and 0 < a < A_MIN_NONZERO_KERRSPHERICAL:
            raise ValueError(
                f"a = {a} is below {A_MIN_NONZERO_KERRSPHERICAL}, where the "
                "equatorial separatrix bracket collapses at inclined x. Use "
                "a = 0 for a Schwarzschild background, or "
                f"a >= {A_MIN_NONZERO_KERRSPHERICAL} for a small nonzero spin."
            )

    def cache(self, state_vector: np.ndarray):
        _, _, x = self.get_pex(state_vector)
        if not (XMIN_KERRSPHERICAL <= x <= 1.0):
            raise ValueError(
                f"The KerrSpherical model requires x in "
                f"[{XMIN_KERRSPHERICAL}, 1]; got x = {x}."
            )
        super().cache(state_vector)

    def _min_p(
            self,
            e: float,
            x: float,
            a: float,
            p_sep: Optional[float] = None,
            grid_bound: bool = False,
        ) -> float:

            if grid_bound:
                sep_buffer = self.flux_interpolant.separatrix_buffer_dist_grid
            else:
                sep_buffer = self.separatrix_buffer_dist

            p_sep = get_separatrix(a, e, x)
    
            return p_sep + sep_buffer

    def _max_e(self, p: float, x: float, a: float, grid_bound: bool = False) -> float:

        return 0.0

    def distance_to_outer_grid_boundary(self, state_vector):
        from ...utils.mappings.kerrspherical import PMAX_REGIONB as PMAX
        if self.flux_interpolant.fallback is not None:
            p, e, x = self.get_pex(state_vector)

            # Subtract a small value to avoid numerical issues at the boundary
            dist_p = (PMAX - 1e-9) - p

            if dist_p < 0:
                mult = -1
            else:
                mult = 1

            dist = mult * abs(dist_p)
            return dist
        else:
            return 1e100
        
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
            fallback_args=(a, p, e, x),
            fallback_kwargs={"convention": "pex", "p_sep": p_sep},
        )
        return (
            y1dot * self.parameters["nu"], 
            y2dot * self.parameters["nu"]
            )
            
    def evaluate_rhs(
        self,
        ydot: np.ndarray[tuple[int], np.dtype[np.float64]],
        y: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        a = self.parameters["a"]
        p, e, x = self.get_pex(y)
        Omega_phi, Omega_theta, _ = get_fundamental_frequencies(a, p, e, x)

        if x < 0:
            Omega_phi += 2.0 * Omega_theta

        y1dot, y2dot = self.get_forcing_functions(a, p, e, x, p_sep=self.p_sep_cache)
        ydot[0] = y1dot
        ydot[1] = y2dot
        ydot[2] = Omega_phi
        ydot[3] = Omega_theta