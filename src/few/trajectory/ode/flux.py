from typing import Optional

import numpy as np

from ...trajectory.geodesic import (
    ELQ_to_pex,
    _get_separatrix_kernel_inner,
    get_fundamental_frequencies,
    get_separatrix,
)
from ...utils.mappings.kerrecceq import (
    AMAX,
    DELTAPMIN,
    EMAX,
    PMAX_REGIONB,
    p_of_u_flux,
    u_of_p_flux,
    u_where_w_is_unity,
    w_of_euz_flux,
    z_of_a,
)
from ...utils.numba import jit_no_cache
from ...utils.utility import _brentq_jit
from .base import InspiralBase
from .interpolant import KerrEccEqFluxInterpolant, SchwarzEccFluxInterpolant

PMAX = PMAX_REGIONB
PISCO_MIN = get_separatrix(AMAX, 0, 1)

PISCO_MIN_SCHW = get_separatrix(0, 0, 1) + 1e-5
PMAX_SCHW = 47.6
EMAX_SCHW = 0.755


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

    def distance_to_outer_grid_boundary(self, state_vector):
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

    def evaluate_rhs(self, ydot: np.ndarray, y: np.ndarray) -> None:
        p, e, _ = self.get_pex(y)
        Omega_phi, _, Omega_r = get_fundamental_frequencies(0.0, p, e, 1.0)  # type: ignore
        y1dot, y2dot = self.get_forcing_functions(p, e, Omega_phi)  # type: ignore
        ydot[0] = y1dot
        ydot[1] = y2dot
        ydot[2] = Omega_phi
        ydot[3] = Omega_r


class SchwarzEccFluxPEX(_SchwarzEccFluxBase):
    @property
    def state_vector_labels(self) -> list[str]:
        return ["p", "e", "Phi_phi", "Phi_r"]

    def get_state_element_error_bounds(
        self, state_vector: np.ndarray, label: str
    ) -> Optional[tuple[float, float]]:
        if self.flux_interpolant.fallback is None:
            if label == "p":
                e = state_vector[self.state_element_index("e")]
                return (
                    6 + 2 * e + self.flux_interpolant.separatrix_buffer_dist_grid,
                    PMAX_SCHW + 2.0 * e,
                )
            elif label == "e":
                return (0.0, EMAX_SCHW)
            else:
                return None

    def get_state_element_domain_of_validity_bounds(
        self, state_vector: np.ndarray, label: str
    ) -> Optional[tuple[float, float]]:
        if self.flux_interpolant.fallback is None:
            bounds = self.get_state_element_error_bounds(state_vector, label)
            if label == "p":
                bounds = (
                    bounds[0]  #  type: ignore
                    - self.flux_interpolant.separatrix_buffer_dist_grid
                    + self.separatrix_buffer_dist,
                    bounds[1],  # type: ignore
                )
                if self.integrate_backwards:
                    bounds = (
                        bounds[0] - 1e-5,  # type: ignore
                        bounds[1],
                    )
            return bounds

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], 1.0


class SchwarzEccFluxELQ(_SchwarzEccFluxBase):
    """
    N.B. Bounds checking is not performed for ELQ coordinates.
    """

    @property
    def state_vector_labels(self) -> list[str]:
        return ["E", "L", "Phi_phi", "Phi_r"]

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return ELQ_to_pex(0.0, y[0], y[1], 0.0)  # type: ignore


@jit_no_cache
def _emax_w(e, args):
    """
    Function for root-finding the maximum e-value on the domain for a given a, p, x = 1.
    """
    a = args[0]
    p = args[1]
    z = args[2]
    psep = _get_separatrix_kernel_inner(a, e, 1, 1e-13)
    u = u_of_p_flux(p, psep)
    w = w_of_euz_flux(e, u, z)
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
        self, *args, downsample=None, separatrix_buffer_dist=2 * DELTAPMIN, **kwargs
    ):
        super().__init__(*args, separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)
        self.flux_interpolant = KerrEccEqFluxInterpolant(
            downsample=downsample,
            separatrix_buffer_dist=self.separatrix_buffer_dist,
            **kwargs,
        )

    @property
    def default_values(self) -> dict[str, float]:
        return super().default_values | {"x": 1.0, "a": 0.0}

    @property
    def parameter_labels(self) -> list[str]:
        return super().parameter_labels + ["a", "x"]

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_r"]

    def get_parameter_bounds(
        self, parameters: dict[str, float]
    ) -> dict[str, tuple[float, float]]:
        bounds = {
            "m1": (0.0, np.inf),
            "m2": (0.0, np.inf),
            "a": (-AMAX, AMAX),
            "x": (1.0, 1.0),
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

    def distance_to_outer_grid_boundary(self, state_vector):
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

    def evaluate_rhs(self, ydot: np.ndarray, y: np.ndarray) -> None:
        a = self.parameters["a"]
        p, e, x = self.get_pex(y)
        Omega_phi, _, Omega_r = get_fundamental_frequencies(a, p, e, x)
        y1dot, y2dot = self.get_forcing_functions(a, p, e, x, p_sep=self.p_sep_cache)
        ydot[0] = y1dot
        ydot[1] = y2dot
        ydot[2] = Omega_phi
        ydot[3] = Omega_r


class KerrEccEqFluxPEX(_KerrEccEqFluxBase):
    @property
    def state_vector_labels(self) -> list[str]:
        return ["p", "e", "Phi_phi", "Phi_r"]

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], self.parameters["x"]

    def _error_bounds(
        self, state_vector: np.ndarray, label: str, grid: bool = False
    ) -> Optional[tuple[float, float]]:
        p, e, x = self.get_pex(state_vector)
        a = self.parameters["a"]

        if label == "p":
            min_p = self._min_p(e, x, a, grid_bound=grid)
            return (min_p + 1e-8, PMAX)

        elif label == "e":
            emax = self._max_e(p, x, a, grid_bound=grid)
            return (0.0, emax)

        elif label == "x":
            return (1.0, 1.0)
        else:
            return None

    def get_state_element_error_bounds(
        self, state_vector: np.ndarray, label: str
    ) -> Optional[tuple[float, float]]:
        if self.flux_interpolant.fallback is None:
            return self._error_bounds(state_vector, label, grid=True)

    def get_state_element_domain_of_validity_bounds(
        self, state_vector: np.ndarray, label: str
    ) -> Optional[tuple[float, float]]:
        if self.flux_interpolant.fallback is None:
            bounds = self._error_bounds(state_vector, label, grid=False)
            if label == "p" and self.integrate_backwards and bounds is not None:
                bounds = (bounds[0] - 1e-5, bounds[1])
            return bounds


class KerrEccEqFluxELQ(_KerrEccEqFluxBase):
    """
    N.B. Bounds checking is not performed for ELQ coordinates.
    """

    @property
    def state_vector_labels(self) -> list[str]:
        return ["E", "L", "Phi_phi", "Phi_r"]

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return ELQ_to_pex(self.parameters["a"], y[0], y[1], 0.0)
