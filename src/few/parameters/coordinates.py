"""
State-coordinate adapters: map a model's evolved state variables onto a domain's canonical
coordinates, so the SAME domain check applies regardless of which coordinates the model
integrates in. An ELQ model is bounds-checked by mapping (E, L, Q) -> (p, e, x) and using the
one domain — not by turning checking off.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping


class StateCoordinates(ABC):
    """Adapter from a model's evolved state variables to a domain's canonical coordinates."""

    orbital_names: tuple[str, ...]
    """The orbital state variables this coordinate system evolves, e.g. ('p','e','x')."""

    @abstractmethod
    def to_canonical(self, values: Mapping[str, float]) -> dict[str, float]:
        """Return the domain's canonical coordinates from a mapping of state/parameter values.

        Missing spin/inclination fall back to their implicit values (chi1=0, x=1) so
        equatorial / Schwarzschild models need not carry them explicitly.
        """


class _PEXCoordinates(StateCoordinates):
    orbital_names = ("p", "e", "x")

    def to_canonical(self, values):
        # ``p`` may legitimately be absent (e.g. when querying p's own interval); leave it
        # None so the joint domain check is skipped until the full point is known.
        return {
            "chi1": values.get("chi1", 0.0),
            "p": values.get("p"),
            "e": values.get("e", 0.0),
            "x": values.get("x", 1.0),
        }


class _ELQCoordinates(StateCoordinates):
    orbital_names = ("E", "L", "Q")

    def to_canonical(self, values):
        from ..trajectory.geodesic import ELQ_to_pex

        chi1 = values.get("chi1", 0.0)
        E, L = values.get("E"), values.get("L")
        if E is None or L is None:
            # incomplete ELQ state -> canonical p/e unknown; joint check will be skipped
            return {"chi1": chi1, "p": None, "e": None, "x": values.get("x", 1.0)}
        p, e, x = ELQ_to_pex(chi1, E, L, values.get("Q", 0.0))
        return {"chi1": chi1, "p": p, "e": e, "x": x}


class _PEXYCoordinates(StateCoordinates):
    """Quasi-Keplerian with the alternative inclination ``Y`` (used by the PN models); maps
    ``Y -> x`` for the canonical coordinates."""

    orbital_names = ("p", "e", "Y")

    def to_canonical(self, values):
        from ..trajectory.geodesic import Y_to_x

        chi1 = values.get("chi1", 0.0)
        p, e, Y = values.get("p"), values.get("e", 0.0), values.get("Y", 1.0)
        if p is None:
            return {"chi1": chi1, "p": None, "e": e, "x": None}
        return {"chi1": chi1, "p": p, "e": e, "x": Y_to_x(chi1, p, e, Y)}


PEX = _PEXCoordinates()
ELQ = _ELQCoordinates()
PEXY = _PEXYCoordinates()
