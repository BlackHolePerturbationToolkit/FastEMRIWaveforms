"""
Kerr eccentric equatorial model parameters, built on a :class:`~few.parameters.domains.Domain`.

The family is one ``Domain`` (the physics/grid) plus a thin ``ModelParameters`` that declares
its parameters and composes that domain. No per-parameter bounds lambdas, no separate
``DomainMap``, no ``kind``-threaded base: the trajectory and amplitude variants differ only in
the grid tuning of the shared domain and in which parameters they declare.
"""

from typing import Optional

from ...core.jit import jit_no_cache
from ...trajectory.geodesic import _get_separatrix_kernel_inner
from ..base import ParameterRole, VacuumGRModelParameters
from ..coordinates import ELQ, PEX
from ..domains import TwoRegionGridDomain
from ..mappings import kerreccentric as kerreccentric_map
from ..mappings.kerreccentric import u_of_p as _u_of_p_ecceq
from ..mappings.kerreccentric import w_of_euz as _w_of_euz_ecceq
from ..symmetries import RetrogradeSpinFlip

STATE = ParameterRole.STATE
STATIC = ParameterRole.STATIC
TOLERANCE = 1e-13


@jit_no_cache
def _emax_w(e, args):
    """Root-finding target for the maximum e on the domain, for a given (a, p), x = 1."""
    a, p, z, alpha, beta = args
    psep = _get_separatrix_kernel_inner(a, e, 1, TOLERANCE)
    u = _u_of_p_ecceq(p, psep, alpha)
    w = _w_of_euz_ecceq(e, u, z, beta)
    return w - 1


@jit_no_cache
def _emax_sep(e, args):
    """Root-finding target for the e-value on the separatrix, for a given (a, p, x)."""
    a, p, x = args
    psep = _get_separatrix_kernel_inner(a, e, x, TOLERANCE)
    return p - psep


class KerrEccentricDomain(TwoRegionGridDomain):
    """The Kerr eccentric-equatorial domain of validity, backed by the KerrEccentric grid map.

    ``contains`` is the exact unit-cube forward-map test (inherited from
    ``TwoRegionGridDomain``); ``min_p`` / ``max_p`` / ``max_e`` are the scalar edges obtained by
    inverting the same map. The grid edge is ``p_of_u`` (already a small distance above the
    separatrix); the domain-of-validity edge floors that by ``edge_buffer``.

    The grid covers prograde orbits (``x = 1``) of signed spin; retrograde orbits are recovered
    by :class:`~few.parameters.symmetries.RetrogradeSpinFlip`, so the edges below only ever see
    ``x = 1``.
    """

    mapping = kerreccentric_map
    coordinate_constraints = {"u": "p", "w": "e", "z": "chi1"}
    symmetry = RetrogradeSpinFlip()

    def max_p(self, e, x, chi1, p_sep=None, *, apply_edge_buffer=True):
        return self.mapping.PMAX_REGIONB

    def min_p(self, e, x, chi1, p_sep=None, *, apply_edge_buffer=True):
        from ...trajectory.geodesic import get_separatrix

        buffer = self.edge_buffer if apply_edge_buffer else 0.0
        if p_sep is None:
            p_sep = get_separatrix(chi1, e, x)

        z = self.mapping.z_of_a(chi1 * x)
        if self.mapping.w_of_euz(e, 0.0, z, self.beta) > 1:
            u_min = self.mapping.u_where_w_is_unity(e, z, kind=self.tuning)
        else:
            u_min = 0.0

        edge = self.mapping.p_of_u(u_min, p_sep, self.alpha)
        return edge + buffer

    def max_e(self, p, x, chi1, p_sep=None, *, apply_edge_buffer=True):
        from ...trajectory.geodesic import get_separatrix

        # max_e inverts min_p: the domain-of-validity edge sits `buffer` inside the grid edge, so
        # the grid edge is inverted at p - buffer
        buffer = self.edge_buffer if apply_edge_buffer else 0.0
        p_sep_min_buffer = get_separatrix(chi1, 0, x) + self.mapping.DELTAPMIN + buffer
        if p < p_sep_min_buffer:
            raise ValueError(
                "Interpolation: p out of bounds. Must be greater than innermost stable "
                f"circular orbit + buffer = {p_sep_min_buffer}."
            )

        # The inner edge (u = 0) caps e at e_sep. On [0, e_sep] u >= 0, where w increases
        # monotonically with e, so the w = 1 edge there is the unique root
        p_grid = p - buffer
        e_sep = self._e_on_inner_edge(p_grid, x, chi1)
        return self._w_edge_in(0.0, e_sep, p_grid, chi1)

    def outer_max_e(self, p, x, chi1, p_sep=None):
        # the w = 1 edge of the grid alone; max_e additionally limits it by the separatrix
        # (the inner edge), which is not a boundary for backwards integration
        e_sep = self._e_on_inner_edge(p, x, chi1)
        e_w = self._w_edge_in(0.0, e_sep, p, chi1)
        if e_w < e_sep:
            # the w = 1 edge meets this p on the grid (u >= 0)
            return e_w
        # The edge lies past the inner edge (u < 0), where the map is extrapolated: for even
        # beta, w is not monotonic in e there, so search only beyond e_sep
        return self._w_edge_in(e_sep, self.mapping.EMAX, p, chi1)

    def _e_on_inner_edge(self, p_grid, x, chi1):
        """The eccentricity at which the grid's inner edge (``u = 0``, one ``DELTAPMIN`` above
        the separatrix) reaches ``p_grid``, capped to ``[0, EMAX]``."""
        from ...numerics.roots import _brentq_jit
        from ...trajectory.geodesic import get_separatrix

        emax = self.mapping.EMAX
        p_target = p_grid - self.mapping.DELTAPMIN
        if get_separatrix(chi1, emax, x) <= p_target:
            return emax
        if get_separatrix(chi1, 0.0, x) >= p_target:
            return 0.0
        return _brentq_jit(_emax_sep, 0.0, emax, (chi1, p_target, x), TOLERANCE)

    def _w_edge_in(self, e_lo, e_hi, p_grid, chi1):
        """The grid's eccentricity edge ``w = 1`` at ``p_grid``, searched in ``[e_lo, e_hi]``
        (where ``w <= 1`` at ``e_lo``); ``e_hi`` if ``w`` does not reach 1 below it."""
        from ...numerics.roots import _brentq_jit

        z = self.mapping.z_of_a(chi1)
        args = (chi1, p_grid, z, self.alpha, self.beta)
        if e_hi <= e_lo or _emax_w(e_hi, args) <= 0.0:
            return e_hi
        return _brentq_jit(_emax_w, e_lo, e_hi, args, TOLERANCE)


class KerrEccentricModelParameters(VacuumGRModelParameters):
    """Kerr eccentric equatorial model parameters (trajectory or amplitude).

    Declares its parameters and composes a :class:`KerrEccentricDomain`. Constructed uniformly as
    ``(kind, state_vector_coordinates, bounded)`` by both the trajectory ODE model and the
    amplitude model.
    """

    def __init__(
        self,
        kind: str = "trajectory",
        state_vector_coordinates: str = "pex",
        bounded: bool = True,
        edge_buffer: Optional[float] = None,
    ):
        if edge_buffer is None:
            edge_buffer = kerreccentric_map.DELTAPMIN

        tuning = "amplitude" if kind == "amplitude" else "flux"
        self.state = PEX if state_vector_coordinates == "pex" else ELQ
        # bounded=False (out-of-grid fallback in place) -> no domain, no state bounds enforced
        self.domain = (
            KerrEccentricDomain(tuning=tuning, edge_buffer=edge_buffer)
            if bounded
            else None
        )

        super().__init__(self._declare(kind, state_vector_coordinates))

    def _declare(self, kind, coordinates):
        amax = kerreccentric_map.AMAX
        spin = self.from_template("chi1", bounds=(-amax, amax))

        if coordinates == "pex":
            # p, e are constrained by the domain, so carry no per-parameter interval
            orbital = [
                self.from_template("p", role=STATE),
                self.from_template("e", role=STATE),
                # prograde (+1) or retrograde (-1): held fixed along an equatorial inspiral
                self.from_template(
                    "x", role=STATIC, default=1.0, restricted_to=(-1.0, 1.0)
                ),
            ]
        else:  # elq
            orbital = [
                self.from_template("E", role=STATE),
                self.from_template("L", role=STATE),
            ]

        if kind == "amplitude":
            return [spin, *orbital]
        return [
            self.from_template("m1"),
            self.from_template("m2"),
            spin,
            *orbital,
            self.from_template("Phi_phi"),
            self.from_template("Phi_r"),
        ]
