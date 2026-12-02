"""
Schwarzschild eccentric model parameters, built on a :class:`~few.parameters.domains.Domain`.

Non-spinning (``chi1 = 0``), prograde-equatorial (``x = 1``). The grid is indexed directly by
``(y, e)`` rather than a unit-square map, so the domain is a plain :class:`PEXDomain` whose
``contains`` is interval-based; its ``p`` edge is defined relative to the Schwarzschild
separatrix ``6 + 2e``.
"""

import numpy as np

from ..base import ParameterRole, VacuumGRModelParameters
from ..coordinates import ELQ, PEX
from ..domains import PEXDomain
from ..mappings import schwarzeccentric as schwarzeccentric_map

STATE = ParameterRole.STATE


class SchwarzEccentricDomain(PEXDomain):
    """Schwarzschild eccentric domain. ``p`` and ``e`` are constrained; both edges depend on
    ``e`` (inner via the separatrix ``6 + 2e``, outer via the grid extent)."""

    mapping = schwarzeccentric_map
    constrains = ("p", "e")

    def __init__(self, edge_buffer: float = 0.1):
        self.edge_buffer = edge_buffer

    def min_p(self, e, x=1.0, chi1=0.0, p_sep=None, *, apply_edge_buffer=True):
        if p_sep is None:
            p_sep = 6.0 + 2.0 * e
        edge = self.mapping._pmin_of_p_sep(p_sep)
        return edge + self.edge_buffer if apply_edge_buffer else edge

    def max_p(self, e, x=1.0, chi1=0.0, p_sep=None, *, apply_edge_buffer=True):
        # outer grid edge grows with eccentricity
        return self.mapping.PMAX_SCHW + 2.0 * e

    def max_e(self, p, x=1.0, chi1=0.0, p_sep=None, *, apply_edge_buffer=True):
        buffer = self.edge_buffer if apply_edge_buffer else 0.0
        p_min_circular = self.mapping._pmin_of_p_sep(6.0) + buffer
        if np.any(np.asarray(p) < p_min_circular):
            raise ValueError(
                "Interpolation: p out of bounds. Must be greater than innermost stable "
                f"circular orbit + buffer = {p_min_circular}."
            )
        e_inner = (p - p_min_circular) / 2.0
        return np.minimum(self.mapping.EMAX_SCHW, e_inner)

    def outer_max_e(self, p, x=1.0, chi1=0.0, p_sep=None):
        # the grid's eccentricity extent alone, without max_e's coupling to the inner edge
        return self.mapping.EMAX_SCHW


class SchwarzEccentricModelParameters(VacuumGRModelParameters):
    """Schwarzschild eccentric model parameters (trajectory or amplitude)."""

    def __init__(
        self,
        kind: str = "trajectory",
        state_vector_coordinates: str = "pex",
        bounded: bool = True,
        edge_buffer: float = 0.1,
    ):
        self.state = PEX if state_vector_coordinates == "pex" else ELQ
        self.domain = (
            SchwarzEccentricDomain(edge_buffer=edge_buffer) if bounded else None
        )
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
