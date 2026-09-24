"""
5PN analytic model parameters, built on a :class:`~few.parameters.domains.Domain`.

Generic (spinning, eccentric, inclined) and grid-less: the only inner edge is the separatrix
plus a buffer, so it uses a :class:`~few.parameters.domains.SeparatrixDomain`. It evolves the
alternative inclination ``Y``, so its state adapter maps ``Y -> x`` (:data:`PEXY`).
"""

from typing import Optional

from ..base import VacuumGRModelParameters, ParameterRole
from ..coordinates import PEXY
from ..domains import SeparatrixDomain

STATE = ParameterRole.STATE


class PN5ModelParameters(VacuumGRModelParameters):
    """5PN analytic trajectory model parameters (trajectory only; no grid, no amplitude)."""

    def __init__(
        self,
        kind: str = "trajectory",
        state_vector_coordinates: str = "pex",
        bounded: bool = True,
        domain_buffer: Optional[float] = None,
        pmax: float = 1e6,
    ):
        if domain_buffer is None:
            domain_buffer = 0.05

        self.state = PEXY
        self.domain = (
            SeparatrixDomain(validity_buffer=domain_buffer, p_max=pmax) if bounded else None
        )
        super().__init__(self._declare())

    def _declare(self):
        return [
            self.from_template("m1"),
            self.from_template("m2"),
            self.from_template("chi1", bounds=(-1.0, 1.0)),
            self.from_template("p", role=STATE),  # domain-constrained
            self.from_template("e", role=STATE, bounds=(0.0, 1.0)),
            self.from_template("Y", role=STATE, bounds=(-1.0, 1.0)),
            self.from_template("Phi_phi"),
            self.from_template("Phi_theta"),
            self.from_template("Phi_r"),
        ]
