"""
Schwarzschild eccentric model parameters, built on a :class:`~few.parameters.domains.Domain`.

Non-spinning (``chi1 = 0``), prograde-equatorial (``x = 1``). The grid is indexed directly by
``(y, e)`` rather than a unit-square map, so the domain is a plain :class:`PEXDomain` whose
``contains`` is interval-based; its ``p`` edge is defined relative to the Schwarzschild
separatrix ``6 + 2e``.
"""

from ..base import VacuumGRModelParameters, ParameterRole
from ..coordinates import ELQ, PEX
from ..domains import PEXDomain
from ..mappings import schwarzecc as schwarzecc_map

STATE = ParameterRole.STATE


class SchwarzEccDomain(PEXDomain):
    """Schwarzschild eccentric domain. ``p`` and ``e`` are constrained; both edges depend on
    ``e`` (inner via the separatrix ``6 + 2e``, outer via the grid extent)."""

    mapping = schwarzecc_map
    constrains = ("p", "e")

    def __init__(self, validity_buffer: float = 0.1):
        self.validity_buffer = validity_buffer

    def min_p(self, e, x=1.0, chi1=0.0, p_sep=None, *, error_bounds=False):
        if p_sep is None:
            p_sep = 6.0 + 2.0 * e
        edge = self.mapping._pmin_of_p_sep(p_sep)
        return edge if error_bounds else edge + self.validity_buffer

    def max_e(self, p, x=1.0, chi1=0.0, p_sep=None, *, error_bounds=False):
        return self.mapping.EMAX_SCHW

    def interval(self, name, context, *, error_bounds=False):
        if name == "p":
            e = context.get("e")
            return (
                self.min_p(e, error_bounds=error_bounds),
                self.mapping.PMAX_SCHW + 2.0 * e,
            )
        return super().interval(name, context, error_bounds=error_bounds)


class SchwarzEccModelParameters(VacuumGRModelParameters):
    """Schwarzschild eccentric model parameters (trajectory or amplitude)."""

    def __init__(
        self,
        kind: str = "trajectory",
        state_vector_coordinates: str = "pex",
        bounded: bool = True,
        domain_buffer: float = 0.1,
    ):
        self.state = PEX if state_vector_coordinates == "pex" else ELQ
        self.domain = SchwarzEccDomain(validity_buffer=domain_buffer) if bounded else None
        super().__init__(self._declare(kind, state_vector_coordinates))

    def _declare(self, kind, coordinates):
        # chi1 (= 0) and x (= 1) stay implicit
        if coordinates == "pex":
            # p and e are domain-constrained, so carry no per-parameter interval
            orbital = [
                self.from_template("p", role=STATE),
                self.from_template("e", role=STATE),
            ]
        else:  # elq
            orbital = [
                self.from_template("E", role=STATE),
                self.from_template("L", role=STATE),
            ]
        if kind == "amplitude":
            return orbital
        return [
            self.from_template("m1"),
            self.from_template("m2"),
            *orbital,
            self.from_template("Phi_phi"),
            self.from_template("Phi_r"),
        ]
