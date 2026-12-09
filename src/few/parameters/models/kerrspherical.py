"""
Kerr spherical model parameters, built on a :class:`~few.parameters.domains.Domain`.

Zero eccentricity, inclined (evolves ``p`` and ``x``). Retrograde orbits are covered by
negative ``x`` rather than negative spin, so the spin is bounded below by zero. Backed by the
KerrSpherical grid map: ``contains`` is the exact unit-cube test, ``min_p`` the scalar edge.
"""

from typing import Optional

from ..base import ParameterRole, VacuumGRModelParameters
from ..coordinates import PEX
from ..domains import TwoRegionGridDomain
from ..mappings import kerrspherical as kerrspherical_map

STATE = ParameterRole.STATE
STATIC = ParameterRole.STATIC


class KerrSphericalDomain(TwoRegionGridDomain):
    """Kerr spherical domain of validity. Only ``p`` is constrained (``e = 0``)."""

    mapping = kerrspherical_map
    coordinate_constraints = {"u": "p", "y": "x", "z": "chi1"}
    constrains = ("p",)

    def max_p(self, e, x, chi1, p_sep=None, *, apply_edge_buffer=True):
        return self.mapping.PMAX_REGIONB

    def min_p(self, e, x, chi1, p_sep=None, *, apply_edge_buffer=True):
        from ...trajectory.geodesic import get_separatrix

        buffer = self.edge_buffer if apply_edge_buffer else 0.0
        if p_sep is None:
            p_sep = get_separatrix(chi1, e, x)
        edge = self.mapping.p_of_u(0.0, p_sep, self.alpha)
        return edge + buffer

    def max_e(self, p, x, chi1, p_sep=None, *, apply_edge_buffer=True):
        return 0.0


class KerrSphericalModelParameters(VacuumGRModelParameters):
    """Kerr spherical model parameters (trajectory or amplitude)."""

    def __init__(
        self,
        kind: str = "trajectory",
        state_vector_coordinates: str = "pex",
        bounded: bool = True,
        edge_buffer: Optional[float] = None,
    ):
        if edge_buffer is None:
            edge_buffer = kerrspherical_map.DELTAPMIN

        tuning = "amplitude" if kind == "amplitude" else "flux"
        self.state = PEX
        self.domain = (
            KerrSphericalDomain(tuning=tuning, edge_buffer=edge_buffer)
            if bounded
            else None
        )
        super().__init__(self._declare(kind))

    def _declare(self, kind):
        spin = self.from_template(
            "chi1", bounds=(kerrspherical_map.AMIN, kerrspherical_map.AMAX)
        )
        orbital = [
            self.from_template("p", role=STATE),  # domain-constrained
            self.from_template("x", role=STATE, bounds=(kerrspherical_map.XMIN, 1.0)),
        ]
        if kind == "amplitude":
            e_pinned = self.from_template(
                "e", role=STATIC, default=0.0, restricted_to=(0.0,)
            )
            return [spin, orbital[0], e_pinned, orbital[1]]
        return [
            self.from_template("m1"),
            self.from_template("m2"),
            spin,
            *orbital,
            self.from_template("Phi_phi"),
            self.from_template("Phi_theta"),
        ]
