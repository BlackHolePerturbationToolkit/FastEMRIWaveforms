"""
Domains: the single source of truth for where a model family can be evaluated.

A :class:`Domain` owns the coupled physical region of validity, expressed in a family's
canonical coordinates. Scalar interval bounds (``min_p``/``max_e``), the vectorised in-domain
check (``contains``), ODE termination and amplitude gating all derive from ONE ``Domain``. A
model developer implements or configures one of these per family; they never write
per-parameter bounds lambdas or a separate forward-map object.

Every edge comes in two versions, selected by ``apply_edge_buffer``:
  - ``apply_edge_buffer=True``  : the domain of validity (where the model is trusted), which sits
                                  the domain's ``edge_buffer`` inside the hard edge;
  - ``apply_edge_buffer=False`` : the hard edge itself, i.e. the wider region where the model can
                                  be evaluated at all (the grid edge, or the separatrix).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import partial
from typing import Mapping, Optional

import numpy as np

from ..numerics.tolerance import within_array, within_grid_array
from .symmetries import ParameterSymmetry


class Domain(ABC):
    """Coordinate-generic domain of validity.

    Speaks a fixed set of ``canonical_names`` and, in those coordinates, answers:

      - ``contains(canonical)``     : vectorised boolean, are these points inside?
      - ``interval(name, context)`` : the ``(lo, hi)`` range of one constrained coordinate.
    """

    canonical_names: tuple[str, ...]
    """The coordinates this domain is expressed in, e.g. ``('chi1', 'p', 'e', 'x')``."""

    constrains: tuple[str, ...] = ()
    """Canonical names for which this domain supplies an interval via :meth:`interval`."""

    inner_edge_coordinate: Optional[str] = None
    """The coordinate corresponding to the inner edge, if any. Another coordinate's edge
    may be coupled to it (e.g. a ``max_e`` that inverts ``min_p``), making it the same surface;
    scalar checks test the surface once, in this coordinate, so that one tolerance applies.
    ``None``: test every coordinate against its full interval."""

    @abstractmethod
    def contains(
        self,
        canonical: Mapping[str, "float | np.ndarray"],
        *,
        apply_edge_buffer: bool = True,
        xp=np,
    ) -> "bool | np.ndarray":
        """Whether the given canonical points lie inside the domain (elementwise for arrays)."""

    @abstractmethod
    def interval(
        self,
        name: str,
        context: Mapping[str, float],
        *,
        apply_edge_buffer: bool = True,
        outer_edges: bool = True,
        inner_edges: bool = True,
    ) -> Optional[tuple[float, float]]:
        """The ``(lo, hi)`` bounds of canonical coordinate ``name`` given the others in
        ``context``. ``None`` if ``name`` is not constrained by this domain.

        ``outer_edges=False`` replaces the upper (outer) edges of the grid with the physical
        ceilings, for a model whose fallback covers the region beyond them.

        ``inner_edges=False`` keeps only the outer edges: the lower (inner) edges are replaced
        by the physical floors, and an upper edge that is coupled to the inner edge (e.g. a
        ``max_e`` that inverts ``min_p``) is replaced by the outer edge alone. This is the
        boundary that backwards-in-time integration runs into; a point on the inner edge (where
        a forward integration ends) must not lie on it."""

    def check(
        self,
        canonical: Mapping[str, "float | np.ndarray"],
        *,
        apply_edge_buffer: bool = True,
        xp=np,
    ) -> None:
        """Raise :class:`ValueError` if any point lies outside the domain.

        The domain geometry (separatrix, forward maps) is CPU-only, so device arrays are
        copied to the host first; ``xp`` is accepted for signature compatibility.
        TODO: relax this in future?
        """
        canonical = {
            name: value.get() if hasattr(value, "get") else value
            for name, value in canonical.items()
        }
        inside = self.contains(canonical, apply_edge_buffer=apply_edge_buffer, xp=np)
        if not bool(np.all(inside)):
            raise ValueError(
                f"Parameters lie outside the domain of {type(self).__name__}."
            )


class PEXDomain(Domain):
    """A domain whose canonical coordinates are quasi-Keplerian ``(chi1, p, e, x)``.

    Supplies the scalar edges :meth:`min_p`/:meth:`max_p` and :meth:`max_e` as the concrete
    meaning of ``interval('p', ...)`` and ``interval('e', ...)``. Subclasses implement the
    actual edges; the defaults are the physical ceilings (``max_p = inf``, ``max_e = 1``).

    If the family's grid covers only a reduced region of parameter space, it declares the
    :attr:`symmetry` recovering the rest; points are reduced before any edge or map is
    evaluated, so the edges only ever see reduced coordinates.
    """

    canonical_names = ("chi1", "p", "e", "x")
    constrains = ("p", "e")
    inner_edge_coordinate = "p"

    symmetry: ParameterSymmetry = ParameterSymmetry()
    """Symmetry mapping physical points onto the region the edges/grid are expressed in."""

    edge_buffer: float = 0.0
    """Distance the domain of validity sits inside the hard edge (the grid edge, or the
    separatrix). Applied when ``apply_edge_buffer=True``, the default."""

    @abstractmethod
    def min_p(self, e, x, chi1, p_sep=None, *, apply_edge_buffer=True) -> float:
        """Innermost p for the given ``(e, x, chi1)``."""

    def max_p(self, e, x, chi1, p_sep=None, *, apply_edge_buffer=True) -> float:
        """Outermost p for the given ``(e, x, chi1)``. Default: no outer edge (``inf``).
        Families with a finite grid override this (constant, or e-dependent as for
        Schwarzschild)."""
        return np.inf

    def min_e(self, p, x, chi1, p_sep=None, *, apply_edge_buffer=True) -> float:
        """Smallest e for the given ``(p, x, chi1)``. Default: the physical floor of 0.0
        (circular). Families needing a nonzero eccentricity floor override this."""
        return 0.0

    def max_e(self, p, x, chi1, p_sep=None, *, apply_edge_buffer=True) -> float:
        """Largest e for the given ``(p, x, chi1)``. Default: the physical ceiling of 1.0."""
        return 1.0

    def outer_max_e(self, p, x, chi1, p_sep=None) -> float:
        """Largest e allowed by the *outer* edges alone (the grid's eccentricity extent),
        ignoring any coupling of :meth:`max_e` to the inner edge; used by
        ``interval(..., inner_edges=False)``. Outer edges carry no ``edge_buffer``.

        Default: :meth:`max_e` without the buffer, which is correct only when ``max_e`` has no
        inner-edge coupling. A family whose ``max_e`` inverts ``min_p`` must override this."""
        return self.max_e(p, x, chi1, p_sep=p_sep, apply_edge_buffer=False)

    def interval(
        self,
        name,
        context,
        *,
        apply_edge_buffer=True,
        outer_edges=True,
        inner_edges=True,
    ):
        chi1, _, _, x, _ = self.symmetry.reduce(
            context.get("chi1", 0.0), None, None, context.get("x", 1.0)
        )
        p_sep = context.get("p_sep")
        # the outer edges without a grid are PEXDomain's own physical ceilings
        max_p = self.max_p if outer_edges else partial(PEXDomain.max_p, self)
        if not outer_edges:
            max_e = partial(PEXDomain.max_e, self)
        elif not inner_edges:
            # the outer edge alone, which carries no buffer
            def max_e(p, x, chi1, p_sep=None, *, apply_edge_buffer=True):
                return self.outer_max_e(p, x, chi1, p_sep=p_sep)
        else:
            max_e = self.max_e
        if name == "p":
            lo = (
                self.min_p(
                    context.get("e"),
                    x,
                    chi1,
                    p_sep=p_sep,
                    apply_edge_buffer=apply_edge_buffer,
                )
                if inner_edges
                else 0.0
            )
            return (
                lo,
                max_p(
                    context.get("e"),
                    x,
                    chi1,
                    p_sep=p_sep,
                    apply_edge_buffer=apply_edge_buffer,
                ),
            )
        if name == "e":
            return (
                self.min_e(
                    context.get("p"),
                    x,
                    chi1,
                    p_sep=p_sep,
                    apply_edge_buffer=apply_edge_buffer,
                ),
                max_e(
                    context.get("p"),
                    x,
                    chi1,
                    p_sep=p_sep,
                    apply_edge_buffer=apply_edge_buffer,
                ),
            )
        return None

    def contains(self, canonical, *, apply_edge_buffer=True, xp=np):
        """Default: p within ``[min_p, max_p]`` and e within ``[0, max_e]``. Grid subclasses
        override with the exact vectorised unit-cube map test."""
        p = canonical["p"]
        e = canonical["e"]
        p_lo, p_hi = self.interval("p", canonical, apply_edge_buffer=apply_edge_buffer)
        # e's upper edge without its coupling to the inner edge: that surface is p's inner
        # edge, already tested (with p's tolerance) by the p interval
        e_lo, e_hi = self.interval(
            "e", canonical, apply_edge_buffer=apply_edge_buffer, inner_edges=False
        )
        return within_array(p, p_lo, p_hi, xp=xp) & within_array(e, e_lo, e_hi, xp=xp)


class TwoRegionGridDomain(PEXDomain):
    """A PEX domain backed by a two-region ("close" A / "far" B) interpolation grid.

    The grid map is the ONE primitive, and this domain owns applying it: :meth:`forward_map`
    (physical -> unit-cube, returning a region-A mask) and :meth:`backward_map` (unit-cube ->
    physical, per region) wrap the family's ``mapping`` module at this domain's ``tuning``, so
    callers never import the raw map functions. :meth:`contains` is the exact unit-cube test
    built on ``forward_map``, and :meth:`min_p`/:meth:`max_p`/:meth:`max_e` (family specific,
    inverting the same map) are the scalar edges. A family sets ``mapping`` and, if it wants
    named error messages, ``coordinate_constraints``.

    The ``mapping`` module is also the source of tuning-specific constants, looked up by the
    tuning's suffix (``FLUX`` / ``AMP``): ``ALPHA_*`` / ``BETA_*``, and optionally
    ``GRID_EDGES_*``, a ``{coordinate: (lo, hi)}`` table narrowing the unit-cube edges used by
    :meth:`contains`. Numerical slack is not set here: :meth:`contains` widens every edge by
    :data:`~few.numerics.tolerance.GRID_ATOL`, and the map snaps its singular arguments.
    """

    mapping = None
    """Module exposing ``forward_map``/``backward_map`` and the scalar-edge helpers used by
    ``min_p``/``max_e``."""

    grid_coordinates = ("u", "w", "y", "z")
    """Names of the unit-cube coordinates returned by :meth:`forward_map`, in order."""

    coordinate_constraints: Mapping[str, str] = {}
    """Grid coordinate -> parameter it constrains, for error messages
    (e.g. ``{'u': 'p', 'w': 'e', 'z': 'chi1'}``)."""

    def __init__(self, tuning: str = "flux", edge_buffer: float = 0.0):
        self.tuning = tuning  # "flux" (trajectory) | "amplitude"
        self.edge_buffer = edge_buffer

    _TUNING_SUFFIX = {"flux": "FLUX", "amplitude": "AMP"}
    """Suffix of the mapping module's ``ALPHA_*``/``BETA_*`` constants for each tuning."""

    @property
    def alpha(self):
        return getattr(self.mapping, f"ALPHA_{self._TUNING_SUFFIX[self.tuning]}")

    @property
    def beta(self):
        return getattr(self.mapping, f"BETA_{self._TUNING_SUFFIX[self.tuning]}")

    @property
    def grid_edges(self) -> Mapping[str, tuple[float, float]]:
        """Unit-cube edges per grid coordinate for this tuning: ``[0, 1]`` unless the mapping
        narrows them via ``GRID_EDGES_*``."""
        edges = dict.fromkeys(self.grid_coordinates, (0.0, 1.0))
        edges.update(
            getattr(self.mapping, f"GRID_EDGES_{self._TUNING_SUFFIX[self.tuning]}", {})
        )
        return edges

    def forward_map(self, chi1, p, e, x, *, p_sep=None, return_mask=False):
        """Apply the family's forward map (physical ``(chi1, p, e, x)`` -> unit-cube grid
        coordinates) at this domain's ``tuning``, after reducing the point by the domain's
        :attr:`symmetry`. Returns ``(u, w, y, z)``, plus a region-A mask when ``return_mask``
        is set."""
        chi1, p, e, x, _ = self.symmetry.reduce(chi1, p, e, x)
        return self.mapping.forward_map(
            chi1, p, e, x, pLSO=p_sep, return_mask=return_mask, kind=self.tuning
        )

    def backward_map(self, u, w, y, z, *, regionA=True):
        """Apply the family's backward map (unit-cube grid coordinates -> physical apex
        ``(a, p, e, x)``) at this domain's ``tuning``, for the given grid region."""
        return self.mapping.backward_map(u, w, y, z, regionA=regionA, kind=self.tuning)

    def contains(self, canonical, *, apply_edge_buffer=True, xp=np):
        # The forward map indexes its inputs with a shared mask, so a scalar sitting alongside
        # arrays (e.g. a single spin against a trajectory's p/e/x arrays) must be broadcast up.
        chi1, p, e, x = xp.broadcast_arrays(
            *[
                xp.atleast_1d(xp.asarray(canonical[name]))
                for name in ("chi1", "p", "e", "x")
            ]
        )
        return self._inside(self.forward_map(chi1, p, e, x), xp=xp)

    def _inside(self, coords, xp=np):
        """Whether the unit-cube coordinates ``coords`` (``(u, w, y, z)``) lie inside the grid."""
        edges = self.grid_edges
        inside = None
        for name, c in zip(self.grid_coordinates, coords):
            lo, hi = edges[name]
            c = xp.asarray(c)
            ok = within_grid_array(c, lo, hi, xp=xp)  # False for nan
            inside = ok if inside is None else (inside & ok)
        return inside

    def checked_forward_map(self, chi1, p, e, x):
        """:meth:`forward_map` (with the region-A mask) of host arrays, raising
        :class:`ValueError` as :meth:`check` does if any point lies outside the domain.

        For evaluators that need the grid coordinates anyway: the domain test then reuses them
        rather than mapping the points a second time."""
        u, w, y, z, region_mask = self.forward_map(chi1, p, e, x, return_mask=True)
        if not bool(np.all(self._inside((u, w, y, z)))):
            raise ValueError(
                f"Parameters lie outside the domain of {type(self).__name__}."
            )
        return u, w, y, z, region_mask


class SeparatrixDomain(PEXDomain):
    """A grid-less PEX domain: the only inner edge is the separatrix plus a buffer (e.g. PN5).

    ``e`` is unconstrained beyond its per-parameter range, so only ``p`` is constrained.
    """

    constrains = ("p",)

    def __init__(self, edge_buffer: float = 0.05, p_max: float = 1e6):
        self.edge_buffer = edge_buffer
        self._max_p = p_max

    def min_p(self, e, x, chi1, p_sep=None, *, apply_edge_buffer=True):
        from ..trajectory.geodesic import get_separatrix

        if p_sep is None:
            p_sep = get_separatrix(chi1, e, x)
        return p_sep + self.edge_buffer if apply_edge_buffer else p_sep

    def max_p(self, e, x, chi1, p_sep=None, *, apply_edge_buffer=True):
        return self._max_p

    def contains(self, canonical, *, apply_edge_buffer=True, xp=np):
        # only p is constrained (no grid on e/x); check it alone
        p = canonical["p"]
        lo, hi = self.interval("p", canonical, apply_edge_buffer=apply_edge_buffer)
        return within_array(p, lo, hi, xp=xp)
