"""5PN analytic trajectory model and its JIT kernel."""

import numpy as np

from ...core.jit import jit, jit_no_cache
from ...odeint.base import RHS_KERNEL_SUCCESS
from ...parameters.domains import SeparatrixDomain
from ...parameters.mappings.jacobian import ELdot_to_PEdot_Jacobian_inner
from ...parameters.models import PN5ModelParameters
from ..geodesic import (
    Y_to_x,
    _get_separatrix_kernel_inner,
    _KerrGeoCoordinateFrequencies_kernel_inner,
    _Y_to_x_kernel_inner,
    get_fundamental_frequencies,
)
from ._pn5_e10_series import (
    dEdt8H_5PNe10,
    dedt8H_5PNe10,
    dLdt8H_5PNe10,
    dpdt8H_5PNe10,
    dYdt8H_5PNe10,
)
from .base import InspiralPEXBase
from .kernels import SEPARATRIX_TOL

PN5_NO_BACKWARD_BOUNDARY = 1e100
"""Distance returned for the backward boundary: PN5 is analytic, with no outer edge."""


@jit
def _pn5_fluxes(a, p, e, Y):
    """``(pdot, edot, Ydot)`` from the 5PN series, for either sign of the spin.

    The series are evaluated at the equivalent orbit of non-negative spin: ``(a, Y)`` and
    ``(-a, -Y)`` describe the same orbit, under which ``pdot`` and ``edot`` are even and ``Ydot``
    is odd. Equatorial prograde orbits (``Y = 1`` at the reduced point) go via ``Edot``,
    ``Lzdot`` and the Jacobian to ``(p, e)``.
    """
    s = -1.0 if a < 0 else 1.0
    a_f = a * s
    Y_f = Y * s

    if Y_f == 1:
        Edot = dEdt8H_5PNe10(a_f, p, e, Y_f, 10, 10)
        Lzdot = dLdt8H_5PNe10(a_f, p, e, Y_f, 10, 10)
        pdot, edot = ELdot_to_PEdot_Jacobian_inner(a_f, p, e, 1.0, Edot, Lzdot)
        Ydot = 0.0
    else:
        pdot = dpdt8H_5PNe10(a_f, p, e, Y_f, 10, 10)
        edot = dedt8H_5PNe10(a_f, p, e, Y_f, 10, 8)
        Ydot = s * dYdt8H_5PNe10(a_f, p, e, Y_f, 7, 10)
    return pdot, edot, Ydot


@jit
def pn5_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.PN5`.

    State vector: ``(p, e, Y, Phi_phi, Phi_theta, Phi_r)``.

    Args tuple: ``(a, nu)``.
    """
    a, nu = args

    p = y[0]
    e = y[1]
    Y = y[2]

    x = _Y_to_x_kernel_inner(a, p, e, Y)

    pdot, edot, Ydot = _pn5_fluxes(a, p, e, Y)

    ydot[0] = pdot * nu
    ydot[1] = edot * nu
    ydot[2] = Ydot * nu

    Omega_phi, Omega_theta, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(
        a, p, e, x
    )
    ydot[3] = Omega_phi
    ydot[4] = Omega_theta
    ydot[5] = Omega_r
    return RHS_KERNEL_SUCCESS


# not cached: it calls the separatrix root-finder, which numba cannot cache
@jit_no_cache
def pn5_boundary_distance(y, integrate_backwards, args):
    """Boundary kernel for :class:`few.trajectory.models.PN5`: the jitted equivalent of its
    `distance_to_forward_boundary` on a :class:`~few.parameters.domains.SeparatrixDomain` (the
    separatrix plus the edge buffer), and of its `distance_to_backward_boundary` (no boundary).

    State vector: ``(p, e, Y, Phi_phi, Phi_theta, Phi_r)``.

    Args tuple: ``(a, edge_buffer)``.
    """
    if integrate_backwards:
        return PN5_NO_BACKWARD_BOUNDARY
    a, edge_buffer = args
    p = y[0]
    e = y[1]
    x = _Y_to_x_kernel_inner(a, p, e, y[2])
    return p - (_get_separatrix_kernel_inner(a, e, x, SEPARATRIX_TOL) + edge_buffer)


class PN5(InspiralPEXBase):
    """5PN analytic inspiral model for generic (spinning, eccentric, inclined) orbits.

    The series break down at ``chi1 = 0`` exactly, so ``|chi1|`` is raised to at
    least ``1e-6``.
    """

    model_parameters_class = PN5ModelParameters

    _boundary_kernel = staticmethod(pn5_boundary_distance)
    _boundary_domain_class = SeparatrixDomain

    def distance_to_backward_boundary(self, state_vector) -> float:
        # Analytic model with no outer grid edge, so no backward boundary is enforced.
        return PN5_NO_BACKWARD_BOUNDARY

    def get_boundary_kernel_args(self) -> tuple:
        return (
            float(self.parameters["chi1"]),
            float(self.model_parameters.domain.edge_buffer),
        )

    def set_parameters(self, parameters: dict):
        parameters = dict(parameters)
        # the PN series break down at a = 0 exactly; negative spin is supported (see
        # _pn5_fluxes), so only the magnitude is raised, keeping the sign
        chi1 = parameters.get("chi1", 0.0)
        if abs(chi1) < 1e-6:
            from few import get_logger

            get_logger().warning(
                "Our model with spin breaks near a = 0. Adjusting to |a| = 1e-6."
            )
            parameters["chi1"] = -1e-6 if chi1 < 0 else 1e-6
        super().set_parameters(parameters)

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_theta", "Phi_r"]

    def get_rhs_kernel(self):
        if self.check_bounds_every_step or not self.rhs_kernel_matches_python_rhs:
            return None
        return pn5_rhs

    def get_rhs_kernel_args(self) -> tuple:
        return (float(self.parameters["chi1"]), float(self.parameters["nu"]))

    def evaluate_rhs(self, ydot: np.ndarray, y: np.ndarray) -> None:
        p, e, Y = y[:3]
        a = self.parameters["chi1"]
        x = Y_to_x(a, p, e, Y)
        pdot, edot, Ydot = _pn5_fluxes(float(a), float(p), float(e), float(Y))

        ydot[0] = pdot * self.parameters["nu"]
        ydot[1] = edot * self.parameters["nu"]
        ydot[2] = Ydot * self.parameters["nu"]
        ydot[3:6] = get_fundamental_frequencies(a, p, e, x)

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], Y_to_x(self.parameters["chi1"], y[0], y[1], y[2])
