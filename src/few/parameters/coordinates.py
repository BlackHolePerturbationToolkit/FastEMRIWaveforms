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

    implicit_values: dict[str, float] = {}
    """Values taken by orbital variables a model need not carry (e.g. ``x = 1`` when equatorial)."""

    @abstractmethod
    def to_canonical(self, values: Mapping[str, float]) -> dict[str, float]:
        """Return the domain's canonical coordinates from a mapping of state/parameter values.

        Missing spin/inclination fall back to their implicit values (chi1=0, x=1) so
        equatorial / Schwarzschild models need not carry them explicitly.
        """

    @abstractmethod
    def from_canonical(self, values: Mapping[str, float]) -> dict[str, float]:
        """The inverse of :meth:`to_canonical`: return this system's orbital variables from a
        complete canonical point ``{'chi1', 'p', 'e', 'x'}``.

        Together with :meth:`to_canonical` this converts between any two coordinate systems,
        e.g. ``ELQ.from_canonical(PEXY.to_canonical(values))`` maps (p, e, Y) to (E, L, Q).
        """

    def convert_to(
        self, other: "StateCoordinates", values: Mapping[str, float]
    ) -> dict[str, float]:
        """Map this system's orbital variables (plus ``chi1``, and any implicit values) in
        ``values`` onto the orbital variables of ``other``."""
        if other is self:
            return {
                name: values.get(name, self.implicit_values.get(name))
                for name in self.orbital_names
            }
        return other.from_canonical(self.to_canonical(values))


class _PEXCoordinates(StateCoordinates):
    orbital_names = ("p", "e", "x")
    implicit_values = {"e": 0.0, "x": 1.0}

    def to_canonical(self, values):
        # ``p`` may legitimately be absent (e.g. when querying p's own interval); leave it
        # None so the joint domain check is skipped until the full point is known.
        return {
            "chi1": values.get("chi1", 0.0),
            "p": values.get("p"),
            "e": values.get("e", 0.0),
            "x": values.get("x", 1.0),
        }

    def from_canonical(self, values):
        return {"p": values["p"], "e": values["e"], "x": values["x"]}


class _ELQCoordinates(StateCoordinates):
    orbital_names = ("E", "L", "Q")
    implicit_values = {"Q": 0.0}

    def to_canonical(self, values):
        from ..trajectory.geodesic import ELQ_to_pex

        chi1 = values.get("chi1", 0.0)
        E, L = values.get("E"), values.get("L")
        if E is None or L is None:
            # incomplete ELQ state -> canonical p/e unknown; joint check will be skipped
            return {"chi1": chi1, "p": None, "e": None, "x": values.get("x", 1.0)}
        p, e, x = ELQ_to_pex(chi1, E, L, values.get("Q", 0.0))
        return {"chi1": chi1, "p": p, "e": e, "x": x}

    def from_canonical(self, values):
        from ..trajectory.geodesic import get_kerr_geo_constants_of_motion

        E, L, Q = get_kerr_geo_constants_of_motion(
            values["chi1"], values["p"], values["e"], values["x"]
        )
        return {"E": E, "L": L, "Q": Q}


class _PEXYCoordinates(StateCoordinates):
    """Quasi-Keplerian with the alternative inclination ``Y`` (used by the PN models); maps
    ``Y -> x`` for the canonical coordinates."""

    orbital_names = ("p", "e", "Y")
    implicit_values = {"e": 0.0, "Y": 1.0}

    def to_canonical(self, values):
        from ..trajectory.geodesic import Y_to_x

        chi1 = values.get("chi1", 0.0)
        p, e, Y = values.get("p"), values.get("e", 0.0), values.get("Y", 1.0)
        if p is None:
            return {"chi1": chi1, "p": None, "e": e, "x": None}
        return {"chi1": chi1, "p": p, "e": e, "x": Y_to_x(chi1, p, e, Y)}

    def from_canonical(self, values):
        from ..trajectory.geodesic import x_to_Y

        chi1, p, e = values["chi1"], values["p"], values["e"]
        return {"p": p, "e": e, "Y": x_to_Y(chi1, p, e, values["x"])}


PEX = _PEXCoordinates()
ELQ = _ELQCoordinates()
PEXY = _PEXYCoordinates()

COORDINATE_SYSTEMS: dict[str, StateCoordinates] = {
    "pex": PEX,
    "elq": ELQ,
    "pey": PEXY,
    "pexy": PEXY,
}
"""Lookup of the coordinate adapters by (case-insensitive) name."""


def get_state_coordinates(coordinates: "str | StateCoordinates") -> StateCoordinates:
    """Return the coordinate adapter named by ``coordinates`` (or ``coordinates`` itself, if it
    already is one)."""
    if isinstance(coordinates, StateCoordinates):
        return coordinates
    try:
        return COORDINATE_SYSTEMS[coordinates.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown coordinate system {coordinates!r}; expected one of "
            f"{sorted(COORDINATE_SYSTEMS)} or a StateCoordinates instance."
        ) from None
