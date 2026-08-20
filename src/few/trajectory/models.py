"""
In-built trajectory models.
"""

from typing import TYPE_CHECKING, Optional, Type

import numpy as np

from ..utils.mappings.jacobian import ELdot_to_PEdot_Jacobian
from ..utils.mappings.pn import Y_to_x
from .geodesic import (
    ELQ_to_pex,
    get_fundamental_frequencies,
    get_separatrix,
)
from .ode.base import InspiralBase
from .ode.flux import (
    EMAX_SCHW,
    PMAX_SCHW,
    _KerrEccEqFluxBase,
    _KerrSphericalFluxBase,
    _SchwarzEccFluxBase,
)
from .ode.kernels import pn5_rhs
from .ode.pn5 import (
    dEdt8H_5PNe10,
    dedt8H_5PNe10,
    dLdt8H_5PNe10,
    dpdt8H_5PNe10,
    dYdt8H_5PNe10,
)

if TYPE_CHECKING:
    from .ode.base import ODEBase


class SchwarzEccFluxPEX(_SchwarzEccFluxBase):
    @property
    def state_vector_labels(self) -> list[str]:
        return ["p", "e", "Phi_phi", "Phi_r"]

    def get_state_element_error_bounds(
        self, state_vector: np.ndarray | dict[str, float], label: str
    ) -> Optional[tuple[float, float]]:
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)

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
        self, state_vector: np.ndarray | dict[str, float], label: str
    ) -> Optional[tuple[float, float]]:
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)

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


class KerrEccEqFluxPEX(_KerrEccEqFluxBase):
    @property
    def state_vector_labels(self) -> list[str]:
        return ["p", "e", "Phi_phi", "Phi_r"]

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], 1.0

    def _error_bounds(
        self, state_vector: np.ndarray, label: str, grid: bool = False
    ) -> Optional[tuple[float, float]]:
        from ..utils.mappings.kerrecceq import PMAX_REGIONB
        p, e, x = self.get_pex(state_vector)
        a = self.parameters["a"]

        if label == "p":
            min_p = self._min_p(e, x, a, grid_bound=grid)
            return (min_p + 1e-8, PMAX_REGIONB)

        elif label == "e":
            emax = self._max_e(p, x, a, grid_bound=grid)
            return (0.0, emax)
        else:
            return None

    def get_state_element_error_bounds(
        self, state_vector: np.ndarray | dict[str, float], label: str
    ) -> Optional[tuple[float, float]]:
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)

        if self.flux_interpolant.fallback is None:
            return self._error_bounds(state_vector, label, grid=True)

    def get_state_element_domain_of_validity_bounds(
        self, state_vector: np.ndarray | dict[str, float], label: str
    ) -> Optional[tuple[float, float]]:
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)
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


class KerrSphericalFluxPEX(_KerrSphericalFluxBase):
    @property
    def state_vector_labels(self) -> list[str]:
        return ["p", "x", "Phi_phi", "Phi_theta"]

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], 0, y[1]

    def _error_bounds(
        self, state_vector: np.ndarray, label: str, grid: bool = False
    ) -> Optional[tuple[float, float]]:
        from ..utils.mappings.kerrspherical import PMAX_REGIONB
        p, e, x = self.get_pex(state_vector)
        a = self.parameters["a"]

        if label == "p":
            min_p = self._min_p(e, x, a, grid_bound=grid)
            return (min_p + 1e-8, PMAX_REGIONB)

        elif label == "e":
            emax = self._max_e(p, x, a, grid_bound=grid)
            return (0.0, emax)
        else:
            return None

    def get_state_element_error_bounds(
        self, state_vector: np.ndarray | dict[str, float], label: str
    ) -> Optional[tuple[float, float]]:
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)

        if self.flux_interpolant.fallback is None:
            return self._error_bounds(state_vector, label, grid=True)

    def get_state_element_domain_of_validity_bounds(
        self, state_vector: np.ndarray | dict[str, float], label: str
    ) -> Optional[tuple[float, float]]:
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)
        if self.flux_interpolant.fallback is None:
            bounds = self._error_bounds(state_vector, label, grid=False)
            if label == "p" and self.integrate_backwards and bounds is not None:
                bounds = (bounds[0] - 1e-5, bounds[1])
            return bounds


# class KerrSphericalFluxELQ(_KerrSphericalFluxBase):
#     """
#     N.B. Bounds checking is not performed for ELQ coordinates.
#     """

#     @property
#     def state_vector_labels(self) -> list[str]:
#         return ["E", "L", "Phi_phi", "Phi_r"]

#     def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
#         return ELQ_to_pex(self.parameters["a"], y[0], y[1], y[2])


class PN5(InspiralBase):
    def get_state_element_error_bounds(self, state_vector, label):
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)

        if label == "p":
            e = state_vector[self.state_element_index("e")]
            a = self.parameters["a"]
            p = state_vector[self.state_element_index("p")]
            x = Y_to_x(a, p, e, state_vector[self.state_element_index("Y")])
            return (
                get_separatrix(a, e, x),
                np.inf,
            )
        elif label == "e":
            return (0.0, 1.0)
        elif label == "Y":
            return (-1.0, 1.0)
        elif "Phi" in label:
            return (-np.inf, np.inf)
        else:
            return None

    def get_state_element_domain_of_validity_bounds(self, state_vector, label):
        bounds = self.get_state_element_error_bounds(state_vector, label)
        if label == "p":
            bounds = (
                bounds[0] + self.separatrix_buffer_dist,
                1e6,
            )  # large but finite number for initial condition root-finding to converge
            if self.integrate_backwards:
                bounds = (
                    bounds[0] - 1e-5,  # type: ignore
                    bounds[1],
                )
        return bounds

    def set_parameters(self, parameters: dict):
        if self.check_domain_bounds or self.check_error_bounds:
            self.check_parameter_bounds(parameters)
        if parameters["a"] < 1e-6:
            from few import get_logger

            get_logger().warning(
                "Our model with spin breaks near a = 0. Adjusting to a = 1e-6."
            )
            parameters["a"] = 1e-6
        self.parameters.update(parameters)

    @property
    def parameter_labels(self) -> list[str]:
        return ["m1", "m2", "a"]

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_theta", "Phi_r"]

    @property
    def state_vector_labels(self) -> list[str]:
        return ["p", "e", "Y", "Phi_phi", "Phi_theta", "Phi_r"]

    def get_rhs_kernel(self):
        if self.check_error_bounds:
            return None
        return pn5_rhs

    def get_rhs_kernel_args(self) -> tuple:
        return (float(self.parameters["a"]), float(self.parameters["nu"]))

    def evaluate_rhs(self, ydot: np.ndarray, y: np.ndarray) -> None:
        p, e, Y = y[:3]
        a = self.parameters["a"]
        x = Y_to_x(a, p, e, Y)
        if Y == 1:
            Edot = dEdt8H_5PNe10(a, p, e, Y, 10, 10)
            Lzdot = dLdt8H_5PNe10(a, p, e, Y, 10, 10)

            pdot, edot = ELdot_to_PEdot_Jacobian(abs(a), p, e, np.sign(a), Edot, Lzdot)
            Ydot = 0

        else:
            pdot = dpdt8H_5PNe10(a, p, e, Y, 10, 10)
            edot = dedt8H_5PNe10(a, p, e, Y, 10, 8)
            Ydot = dYdt8H_5PNe10(a, p, e, Y, 7, 10)

        ydot[0] = pdot * self.parameters["nu"]
        ydot[1] = edot * self.parameters["nu"]
        ydot[2] = Ydot * self.parameters["nu"]
        ydot[3:6] = get_fundamental_frequencies(a, p, e, x)

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], Y_to_x(self.parameters["a"], y[0], y[1], y[2])


STOCK_TRAJECTORY_OPTIONS: dict[str, Type["ODEBase"]] = {
    "SchwarzEccFluxPEX": SchwarzEccFluxPEX,
    "SchwarzEccFluxELQ": SchwarzEccFluxELQ,
    "KerrEccEqFluxPEX": KerrEccEqFluxPEX,
    "KerrEccEqFluxELQ": KerrEccEqFluxELQ,
    "KerrSphericalFluxPEX": KerrSphericalFluxPEX,
    # "KerrSphericalFluxELQ": KerrSphericalFluxELQ,
    "PN5": PN5,
}
