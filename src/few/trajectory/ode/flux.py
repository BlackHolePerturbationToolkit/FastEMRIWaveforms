from typing import Optional

import numpy as np

from ...parameters.mappings.kerrecceq import DELTAPMIN as DELTAPMIN_KERRECCEQ
from ...parameters.mappings.kerrspherical import (
    A_MIN_NONZERO as A_MIN_NONZERO_KERRSPHERICAL,
)
from ...parameters.mappings.kerrspherical import DELTAPMIN as DELTAPMIN_KERRSPHERICAL
from ...parameters.specifications import (  # noqa: F401
    EMAX_SCHW,
    PMAX_SCHW,
    KerrEccEqSpecification,
    KerrSphericalSpecification,
    SchwarzEccSpecification,
)
from ...trajectory.geodesic import (
    _get_separatrix_kernel_inner,
    get_fundamental_frequencies,
    get_separatrix,
)
from .base import InspiralBase
from .interpolant import (
    KerrEccEqFluxInterpolant,
    KerrSphericalFluxInterpolant,
    SchwarzEccFluxInterpolant,
)
from .kernels import (
    SEPARATRIX_TOL,
    kerr_ecc_eq_flux_elq_rhs,
    kerr_ecc_eq_flux_pex_rhs,
    schwarz_ecc_flux_elq_rhs,
    schwarz_ecc_flux_pex_rhs,
)

PISCO_MIN_SCHW = get_separatrix(0, 0, 1) + 1e-5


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

    specification_class = SchwarzEccSpecification
    """The specification class describing this family of models."""

    coordinates: str = "pex"
    """The coordinates in which this model's state vector is evolved."""

    def __init__(self, *args, separatrix_buffer_dist=0.1, **kwargs):
        super().__init__(*args, separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)
        # construct the BicubicSpline object from the expected file
        self.flux_interpolant = SchwarzEccFluxInterpolant(
            separatrix_buffer_dist=self.separatrix_buffer_dist, **kwargs
        )
        self.specification = self.build_specification()

    def build_specification(self):
        """
        Construct the parameter specification for this model.

        The specification is built once the flux interpolant exists, as the bounds it
        declares depend on how close to the separatrix the grid can be evaluated, and on
        whether an out-of-bounds fallback is in place (in which case no bounds apply).
        """
        return self.specification_class(
            kind="trajectory",
            coordinates=self.coordinates,
            separatrix_buffer_dist=self.separatrix_buffer_dist,
            separatrix_buffer_dist_grid=self.flux_interpolant.separatrix_buffer_dist_grid,
            bounded=self.flux_interpolant.fallback is None,
        )

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_r"]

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


class _KerrEccEqFluxBase(InspiralBase):
    """
    Kerr eccentric equatorial flux ODE class.

    Args:
        downsample: List of two 3-tuples of integers to downsample the flux grid in u, w, z. The first list element
        refers to the inner grid, the second to the outer. Useful for testing error convergence. Defaults to None (no downsampling).
        separatrix_buffer_dist: Distance from the separatrix to enforce as a buffer zone. Defaults to `2e-3`.
        **kwargs: Additional keyword arguments passed to the base class.

    """

    specification_class = KerrEccEqSpecification
    """The specification class describing this family of models."""

    coordinates: str = "pex"
    """The coordinates in which this model's state vector is evolved."""

    def __init__(
        self,
        *args,
        downsample=None,
        separatrix_buffer_dist=2 * DELTAPMIN_KERRECCEQ,
        **kwargs,
    ):
        super().__init__(*args, separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)
        self.flux_interpolant = KerrEccEqFluxInterpolant(
            downsample=downsample,
            separatrix_buffer_dist=self.separatrix_buffer_dist,
            **kwargs,
        )
        self.specification = self.build_specification()

    build_specification = _SchwarzEccFluxBase.build_specification

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_r"]

    def distance_to_backward_boundary(self, state_vector):
        from ...parameters.mappings.kerrecceq import PMAX_REGIONB as PMAX

        if self.flux_interpolant.fallback is not None:
            p, e, x = self.get_pex(state_vector)
            e_max = self.specification.max_e(p, x, self.parameters["a"])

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

    specification_class = KerrSphericalSpecification
    """The specification class describing this family of models."""

    coordinates: str = "pex"
    """The coordinates in which this model's state vector is evolved."""

    def __init__(
        self,
        *args,
        downsample=None,
        separatrix_buffer_dist=2 * DELTAPMIN_KERRSPHERICAL,
        **kwargs,
    ):
        super().__init__(*args, separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)
        self.flux_interpolant = KerrSphericalFluxInterpolant(
            downsample=downsample,
            separatrix_buffer_dist=self.separatrix_buffer_dist,
            **kwargs,
        )
        self.specification = self.build_specification()

    build_specification = _SchwarzEccFluxBase.build_specification

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_theta"]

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

    def distance_to_outer_grid_boundary(self, state_vector):
        from ...parameters.mappings.kerrspherical import PMAX_REGIONB as PMAX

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
        return (y1dot * self.parameters["nu"], y2dot * self.parameters["nu"])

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
