"""
1PAT1R model parameters, built on a :class:`~few.parameters.domains.Domain`.

The 1PAT1R model of `arXiv:2510.16113 <https://arxiv.org/abs/2510.16113>`_ describes
quasi-circular (``e = 0``), equatorial (``x = 1``) inspirals at first post-adiabatic order, with
a slowly spinning primary (``chi1``, kept to linear order) and a spinning secondary (``chi2``).
Besides the orbital separation and phase it evolves the deviations ``deltaM`` and
``delta_chit1`` of the primary's mass and of its reduced spin from their initial values.

Its data are tabulated against ``1 / p`` alone, so the domain is a plain
:class:`~few.parameters.domains.PEXDomain` constraining only ``p``.
"""

import numpy as np

from ...core.citations import REFERENCE
from ...numerics.tolerance import within_array
from ..base import Parameter, ParameterRole, VacuumGRModelParameters
from ..coordinates import PEX
from ..domains import PEXDomain

STATE = ParameterRole.STATE

DPMIN_1PAT1R = 0.01
"""Distance from the inner edge of the domain at which 1PAT1R trajectories are stopped."""


class Circular1PAT1RDomain(PEXDomain):
    """Domain of the 1PAT1R model: only ``p`` is constrained.

    The inner edge is the largest of the inner edge of the data, the innermost stable circular
    orbit of the primary, and the radius :attr:`p_flux_cancel` at which the first post-adiabatic
    flux cancels the adiabatic one; the outer edge is the outer edge of the data. That radius
    depends on the masses and spins, so the trajectory model that owns the domain
    (:class:`~few.trajectory.models.Circular1PAT1R`) updates it whenever its parameters are set.

    Args:
        edge_buffer: Distance the domain of validity sits inside the inner edge.
        p_min: Inner edge of the data. The model that owns the domain sets it from its data
            file once that is read; until then the data place no lower limit.
        p_max: Outer edge of the data, set in the same way.
        use_isco: Whether the inner edge is limited by the innermost stable circular orbit of
            the primary (as for trajectories), or by the data alone (as for amplitudes).
    """

    constrains = ("p",)

    def __init__(
        self,
        edge_buffer: float = DPMIN_1PAT1R,
        p_min: float = 0.0,
        p_max: float = np.inf,
        use_isco: bool = True,
    ):
        self.edge_buffer = edge_buffer
        self.p_min = p_min
        self.p_max = p_max
        self.use_isco = use_isco
        self.p_flux_cancel = 0.0
        """Radius at which the 1PA flux cancels the 0PA flux, for the masses and spins the
        trajectory model that owns the domain currently has (it sets this with its parameters).
        Zero until then, and for amplitude models."""

    def min_p(self, e=0.0, x=1.0, chi1=0.0, p_sep=None, *, apply_edge_buffer=True):
        edge = max(self.p_min, self.p_flux_cancel)
        if self.use_isco:
            if p_sep is None:
                from ...trajectory.geodesic import get_separatrix

                # the ISCO; a negative chi1 is a retrograde orbit
                p_sep = get_separatrix(chi1, 0.0, 1.0)
            edge = np.maximum(edge, p_sep)
        return edge + self.edge_buffer if apply_edge_buffer else edge

    def max_p(self, e=0.0, x=1.0, chi1=0.0, p_sep=None, *, apply_edge_buffer=True):
        return self.p_max

    def contains(self, canonical, *, apply_edge_buffer=True, xp=np):
        # only p is constrained; e and x are fixed by the model's implicit assumptions
        p = canonical["p"]
        lo, hi = self.interval("p", canonical, apply_edge_buffer=apply_edge_buffer)
        return within_array(p, lo, hi, xp=xp)


class Circular1PAT1RModelParameters(VacuumGRModelParameters):
    """1PAT1R model parameters (trajectory or amplitude).

    A trajectory model declares the component masses and spins, and evolves
    ``(p, Phi_phi, deltaM, delta_chit1)``. An amplitude model is evaluated on
    ``(chi1, chi2, nu, p, deltaM, delta_chit1)``. In both cases ``e = 0`` and ``x = 1`` are
    implicit.

    Args:
        kind: ``"trajectory"`` or ``"amplitude"``.
        state_vector_coordinates: Only ``"pex"`` is supported.
        bounded: If True, attach the :class:`Circular1PAT1RDomain`; if False, no domain.
        edge_buffer: Distance the domain of validity sits inside the inner edge. Defaults to
            :data:`DPMIN_1PAT1R` for a trajectory model and to zero for an amplitude model
            (which can be evaluated anywhere on the data).
    """

    template = VacuumGRModelParameters.template + (
        Parameter("nu", bounds=(0.0, 0.25)),
        Parameter("deltaM", role=STATE, default=0.0, bounds=(-np.inf, np.inf)),
        Parameter("delta_chit1", role=STATE, default=0.0, bounds=(-np.inf, np.inf)),
    )

    def __init__(
        self,
        kind: str = "trajectory",
        state_vector_coordinates: str = "pex",
        bounded: bool = True,
        edge_buffer: float | None = None,
    ):
        if state_vector_coordinates != "pex":
            raise ValueError(
                "The 1PAT1R model only supports state_vector_coordinates='pex', got "
                f"{state_vector_coordinates!r}."
            )
        amplitude = kind == "amplitude"
        if edge_buffer is None:
            edge_buffer = 0.0 if amplitude else DPMIN_1PAT1R

        self.state = PEX
        self.domain = (
            Circular1PAT1RDomain(edge_buffer=edge_buffer, use_isco=not amplitude)
            if bounded
            else None
        )
        super().__init__(self._declare(kind))

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.CIRC_1PAT1R] + super().module_references()

    def _declare(self, kind):
        # e (= 0) and x (= 1) stay implicit
        spins = [
            self.from_template("chi1", bounds=(-1.0, 1.0)),
            # no implicit value once declared: the secondary spin must always be supplied
            self.from_template("chi2", bounds=(-1.0, 1.0)),
        ]
        # p is domain-constrained, so carries no per-parameter interval
        p = self.from_template("p", role=STATE)
        if kind == "amplitude":
            return [
                *spins,
                self.from_template("nu"),
                p,
                self.from_template("deltaM"),
                self.from_template("delta_chit1"),
            ]
        return [
            self.from_template("m1"),
            self.from_template("m2"),
            *spins,
            p,
            self.from_template("Phi_phi"),
            self.from_template("deltaM"),
            self.from_template("delta_chit1"),
        ]
