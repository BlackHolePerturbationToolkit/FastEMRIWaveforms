"""
In-built trajectory models.
"""

from typing import TYPE_CHECKING, Type

import numpy as np

from ..parameters.mappings.jacobian import ELdot_to_PEdot_Jacobian
from ..parameters.specifications import PN5Specification
from .geodesic import ELQ_to_pex, Y_to_x, get_fundamental_frequencies
from .ode.base import InspiralBase
from .ode.flux import (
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
    coordinates = "pex"

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], 1.0


class SchwarzEccFluxELQ(_SchwarzEccFluxBase):
    """
    N.B. Bounds checking is not performed for ELQ coordinates.
    """

    coordinates = "elq"

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return ELQ_to_pex(0.0, y[0], y[1], 0.0)  # type: ignore


class KerrEccEqFluxPEX(_KerrEccEqFluxBase):
    coordinates = "pex"

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], 1.0


class KerrEccEqFluxELQ(_KerrEccEqFluxBase):
    """
    N.B. Bounds checking is not performed for ELQ coordinates.
    """

    coordinates = "elq"

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return ELQ_to_pex(self.parameters["a"], y[0], y[1], 0.0)


class KerrSphericalFluxPEX(_KerrSphericalFluxBase):
    coordinates = "pex"

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], 0, y[1]


# class KerrSphericalFluxELQ(_KerrSphericalFluxBase):
#     """
#     N.B. Bounds checking is not performed for ELQ coordinates.
#     """

#     coordinates = "elq"

#     def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
#         return ELQ_to_pex(self.parameters["a"], y[0], y[1], y[2])


class PN5(InspiralBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.specification = PN5Specification(
            separatrix_buffer_dist=self.separatrix_buffer_dist
        )

    def set_parameters(self, parameters: dict):
        parameters = dict(parameters)
        if parameters.get("a", 0.0) < 1e-6:
            from few import get_logger

            get_logger().warning(
                "Our model with spin breaks near a = 0. Adjusting to a = 1e-6."
            )
            parameters["a"] = 1e-6
        super().set_parameters(parameters)

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_theta", "Phi_r"]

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
