"""
Parameter specifications for the stock trajectory and amplitude models.

Each specification class covers one family of physics and is specialised at construction time
via keyword arguments, so a single class serves both the trajectory and the amplitude model
built on the same underlying grid. Both go through the same
:meth:`~_MappedSpecificationBase.declare_parameters` method; the ``kind`` argument decides
only whether the component masses and orbital phases come along, and which tuning of the
family's grid mapping (its ``"flux"`` or ``"amplitude"`` variant) is used for domain checking
and for the interval bounds derived from it.
"""

from functools import partial
from typing import Mapping, Optional

import numpy as np

from ..trajectory.geodesic import _get_separatrix_kernel_inner
from ..utils.numba import jit_no_cache
from .base import (
    DomainMap,
    Parameter,
    ParameterRole,
    ParameterSpecification,
    VanillaGRParameterSpecification,
)
from .mappings import kerrecceq as kerrecceq_map
from .mappings import kerrspherical as kerrspherical_map
from .mappings.kerrecceq import u_of_p as _u_of_p_ecceq
from .mappings.kerrecceq import w_of_euz as _w_of_euz_ecceq

STATE = ParameterRole.STATE

PMAX_SCHW = 47.6
"""Maximum semi-latus rectum of the Schwarzschild eccentric flux grid, at zero eccentricity."""

EMAX_SCHW = 0.755
"""Maximum eccentricity of the Schwarzschild eccentric flux grid."""

MAP_KINDS = {"trajectory": "flux", "amplitude": "amplitude"}
"""Which tuning of a family's grid mapping applies to each kind of model."""


class _MappedSpecificationBase(VanillaGRParameterSpecification):
    """
    Shared construction logic for the specifications of models built on an interpolation grid.

    Args:
        kind: ``"trajectory"`` for a model which evolves a state vector, or ``"amplitude"``
            for a model evaluated pointwise on its orbital parameters. Selects both which
            parameters are declared and which tuning of the family's grid mapping applies.
        coordinates: For a trajectory, the coordinates of the evolving state vector. Interval
            bounds are only declared for models evolved in quasi-Keplerian (``"pex"``)
            coordinates.
        separatrix_buffer_dist: Distance from the separatrix defining the model's domain of
            validity.
        separatrix_buffer_dist_grid: Minimum distance from the separatrix at which the
            underlying grid can be evaluated at all. Defines the (wider) error bounds.
        bounded: Whether bounds should be enforced at all. Models which fall back to an
            analytic prescription outside the grid set this to False.
    """

    mapping = None
    """The module of grid mappings for this family, or ``None`` if it is backed by no grid."""

    domain_coordinates: tuple[str, ...] = ("u", "w", "y", "z")
    """Names of the coordinates returned by the family's forward map, in return order."""

    domain_constrains: Mapping[str, str] = {}
    """Which parameter each checked grid coordinate expresses the domain of."""

    phase_names: tuple[str, ...] = ("Phi_phi", "Phi_r")
    """The orbital phases evolved by trajectory models of this family."""

    elq_names: tuple[str, ...] = ("E", "L")
    """The orbital elements evolved in ELQ coordinates."""

    models_spin: bool = False
    """Whether this family models a spinning primary, and so declares ``a`` as a parameter."""

    def __init__(
        self,
        kind: str = "trajectory",
        coordinates: str = "pex",
        separatrix_buffer_dist: float = 0.0,
        separatrix_buffer_dist_grid: float = 0.0,
        bounded: bool = True,
    ):
        if kind not in MAP_KINDS:
            raise ValueError(
                f"Unknown specification kind '{kind}'; expected one of {list(MAP_KINDS)}."
            )

        self.kind = kind
        self.coordinates = coordinates
        self.separatrix_buffer_dist = separatrix_buffer_dist
        self.separatrix_buffer_dist_grid = separatrix_buffer_dist_grid
        self.bounded = bounded

        self.map_kind = MAP_KINDS[kind]
        """Which tuning of this family's grid mapping applies: ``"flux"`` or ``"amplitude"``."""

        if self.mapping is not None:
            is_flux = self.map_kind == "flux"
            self.alpha = getattr(self.mapping, "ALPHA_FLUX" if is_flux else "ALPHA_AMP")
            """Radial grid mapping exponent for this kind of model."""

            self.beta = getattr(self.mapping, "BETA_FLUX" if is_flux else "BETA_AMP")
            """Eccentricity grid mapping exponent for this kind of model."""

        super().__init__(self.declare_parameters())

        if self.checks_bounds and self.mapping is not None:
            self.domain_map = DomainMap(
                function=partial(
                    self.mapping.forward_map, return_mask=False, kind=self.map_kind
                ),
                inputs=("a", "p", "e", "x"),
                coordinates=self.domain_coordinates,
                constrains=self.domain_constrains,
            )

    # -- parameter declaration ---------------------------------------------------------

    def declare_parameters(self) -> list[Parameter]:
        """
        Declare this model's parameters, in model order.

        Both kinds of model come through here: the orbital parameters returned by
        :meth:`orbital_parameters` are the same physics either way, and ``kind`` decides only
        whether the component masses lead and the orbital phases follow — which is what
        distinguishes a state vector to be integrated from a point to be evaluated at.
        """
        if self.kind == "amplitude":
            return self.orbital_parameters()

        return [
            self.from_template("m1"),
            self.from_template("m2"),
            *self.orbital_parameters(),
            *[self.from_template(name) for name in self.phase_names],
        ]

    @property
    def evolves_in_elq(self) -> bool:
        """Whether this model integrates in ELQ coordinates, for which no bounds are checked."""
        return self.kind == "trajectory" and self.coordinates == "elq"

    @property
    def checks_bounds(self) -> bool:
        """
        Whether this model checks bounds at all. Models integrating in ELQ coordinates do not,
        nor do those carrying a fallback for evaluation outside their grid.
        """
        return self.bounded and not self.evolves_in_elq

    def orbital_parameters(self) -> list[Parameter]:
        """
        The orbital parameters of this family, shared by its trajectory and amplitude models.

        Subclasses implement :meth:`bounded_orbital_parameters` to describe the fully-bounded
        quasi-Keplerian case; this method handles the two ways that is relaxed, namely
        integration in ELQ coordinates (where no bounds are checked) and models carrying an
        out-of-grid fallback (where none apply).
        """
        if self.evolves_in_elq:
            # the spin is still a parameter of the model, it is just the evolved elements
            # whose bounds cannot be expressed in these coordinates
            return [
                *([self.spin()] if self.models_spin else []),
                *[self.from_template(name, role=STATE) for name in self.elq_names],
            ]

        parameters = self.bounded_orbital_parameters()
        if not self.bounded:
            # a fallback extends the model past the edge of its grid, so the bounds on the
            # evolved elements no longer apply. The spin remains bounded either way: no
            # fallback makes an over-extremal primary meaningful.
            parameters = [
                parameter.with_overrides(
                    bounds=None, dynamic_bounds=None, dynamic_error_bounds=None
                )
                if parameter.role is STATE
                else parameter
                for parameter in parameters
            ]
        return parameters

    def bounded_orbital_parameters(self) -> list[Parameter]:
        """The orbital parameters of this family, with all of their bounds declared."""
        raise NotImplementedError

    # -- bounds helpers ----------------------------------------------------------------

    def buffer(self, error_bounds: bool) -> float:
        """The separatrix buffer distance applying at the requested bounds level."""
        return (
            self.separatrix_buffer_dist_grid
            if error_bounds
            else self.separatrix_buffer_dist
        )

    def spin(self) -> Parameter:
        """The primary spin, bounded by the extent of this family's grid."""
        amax = self.mapping.AMAX
        return self.from_template("a", bounds=(-amax, amax))


# ---------------------------------------------------------------------------------------
# Schwarzschild eccentric
# ---------------------------------------------------------------------------------------


class SchwarzEccSpecification(_MappedSpecificationBase):
    """
    Specification for the Schwarzschild eccentric models.

    The primary spin is not modelled and is implicitly zero, as is the inclination
    (``x = 1``, prograde equatorial). The semi-latus rectum is bounded dynamically, as both
    the inner (separatrix) and outer edges of the grid depend on the eccentricity.

    This family's grid is indexed directly by ``(y, e)`` rather than through a mapping onto
    the unit square, so it declares no domain map and relies on its interval bounds alone.
    """

    def __init__(self, separatrix_buffer_dist: float = 0.1, **kwargs):
        super().__init__(separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)

    def _p_bounds(self, context: Mapping[str, float], error_bounds: bool):
        e = context["e"]
        return (
            6.0 + 2.0 * e + self.buffer(error_bounds),
            PMAX_SCHW + 2.0 * e,
        )

    def bounded_orbital_parameters(self) -> list[Parameter]:
        return [
            self.from_template(
                "p",
                role=STATE,
                dynamic_bounds=lambda ctx, spec: spec._p_bounds(ctx, False),
                dynamic_error_bounds=lambda ctx, spec: spec._p_bounds(ctx, True),
            ),
            self.from_template("e", role=STATE, bounds=(0.0, EMAX_SCHW)),
        ]


# ---------------------------------------------------------------------------------------
# Kerr eccentric equatorial
# ---------------------------------------------------------------------------------------


@jit_no_cache
def _emax_w(e, args):
    """
    Function for root-finding the maximum e-value on the domain for a given a, p, x = 1.
    """
    a, p, z, alpha, beta = args
    psep = _get_separatrix_kernel_inner(a, e, 1, 1e-13)
    u = _u_of_p_ecceq(p, psep, alpha)
    w = _w_of_euz_ecceq(e, u, z, beta)
    return w - 1


@jit_no_cache
def _emax_sep(e, args):
    """
    Function for root-finding the e-value on the separatrix for a given a, p, x.
    """
    a, p, x = args
    psep = _get_separatrix_kernel_inner(a, e, x, 1e-13)
    return p - psep


class KerrEccEqSpecification(_MappedSpecificationBase):
    """
    Specification for the Kerr eccentric equatorial models.

    Both bounded orbital elements have joint dependencies: the minimum semi-latus rectum
    depends on the eccentricity, inclination and spin (through the separatrix and the grid
    mapping), and the maximum eccentricity depends on the semi-latus rectum, inclination and
    spin. Scalar callers get these as intervals from :meth:`min_p` and :meth:`max_e`; array
    callers get the same constraints, exactly and without root-finding, from the
    :attr:`~few.parameters.base.ParameterSpecification.domain_map` built from this family's
    forward map.
    """

    mapping = kerrecceq_map
    domain_constrains = {"u": "p", "w": "e", "z": "a"}
    models_spin = True

    def __init__(self, separatrix_buffer_dist: Optional[float] = None, **kwargs):
        if separatrix_buffer_dist is None:
            separatrix_buffer_dist = 2 * kerrecceq_map.DELTAPMIN
        kwargs.setdefault("separatrix_buffer_dist_grid", 0.0)
        super().__init__(separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)

    # -- dynamic bound implementations ---------------------------------------------

    def min_p(
        self,
        e: float,
        x: float,
        a: float,
        p_sep: Optional[float] = None,
        error_bounds: bool = False,
    ) -> float:
        """
        The smallest semi-latus rectum this model can be evaluated at, for the given
        eccentricity, inclination and spin.
        """
        from ..trajectory.geodesic import get_separatrix

        sep_buffer = self.buffer(error_bounds)

        z = kerrecceq_map.z_of_a(a * x)
        if p_sep is None:
            p_sep = get_separatrix(a, e, x)

        if kerrecceq_map.w_of_euz(e, 0.0, z, self.beta) > 1:
            u_min = kerrecceq_map.u_where_w_is_unity(e, z, kind=self.map_kind)
        else:
            u_min = 0.0

        return max(kerrecceq_map.p_of_u(u_min, p_sep, self.alpha), p_sep + sep_buffer)

    def max_e(self, p: float, x: float, a: float, error_bounds: bool = False) -> float:
        """
        The largest eccentricity this model can be evaluated at, for the given semi-latus
        rectum, inclination and spin.
        """
        from ..trajectory.geodesic import get_separatrix
        from ..utils.utility import _brentq_jit

        sep_buffer = self.buffer(error_bounds)

        p_sep_min_buffer = get_separatrix(a, 0, x) + sep_buffer
        if p < p_sep_min_buffer:
            raise ValueError(
                "Interpolation: p out of bounds. Must be greater than innermost stable "
                f"circular orbit + buffer = {p_sep_min_buffer}."
            )

        emax = kerrecceq_map.EMAX
        p_min = self.min_p(emax, x, a)
        if p > p_min:
            return emax

        tol = 1e-13
        z = kerrecceq_map.z_of_a(a)
        emax = _brentq_jit(_emax_w, 0, emax, (a, p, z, self.alpha, self.beta), tol)

        # if you lie below the separatrix, then you are limited by the max e-value there
        if get_separatrix(a, emax, x) > p:
            emax = _brentq_jit(_emax_sep, 0, emax, (a, p - sep_buffer, x), tol)
        return emax

    def _p_bounds(self, context: Mapping[str, float], error_bounds: bool):
        return (
            self.min_p(
                context["e"], context["x"], context["a"], error_bounds=error_bounds
            )
            + 1e-8,
            kerrecceq_map.PMAX_REGIONB,
        )

    def _e_bounds(self, context: Mapping[str, float], error_bounds: bool):
        return (
            0.0,
            self.max_e(
                context["p"], context["x"], context["a"], error_bounds=error_bounds
            ),
        )

    # -- parameter declaration ------------------------------------------------------

    def bounded_orbital_parameters(self) -> list[Parameter]:
        parameters = [
            self.spin(),
            self.from_template(
                "p",
                role=STATE,
                dynamic_bounds=lambda ctx, spec: spec._p_bounds(ctx, False),
                dynamic_error_bounds=lambda ctx, spec: spec._p_bounds(ctx, True),
            ),
            self.from_template(
                "e",
                role=STATE,
                dynamic_bounds=lambda ctx, spec: spec._e_bounds(ctx, False),
                dynamic_error_bounds=lambda ctx, spec: spec._e_bounds(ctx, True),
            ),
        ]

        if self.kind == "amplitude":
            # the amplitude models accept either sign of x, mapping retrograde inputs onto
            # prograde ones via (a, x) -> (-a, |x|). A trajectory is evolved at x = 1 alone,
            # with retrograde inspirals described by a negative spin, so it leaves x implicit.
            parameters.append(
                self.from_template("x", role=STATE, default=1.0, bounds=(-1.0, 1.0))
            )
        return parameters


# ---------------------------------------------------------------------------------------
# Kerr spherical
# ---------------------------------------------------------------------------------------


class KerrSphericalSpecification(_MappedSpecificationBase):
    """
    Specification for the Kerr spherical (zero eccentricity, inclined) models.

    Eccentricity is not modelled and is implicitly zero. The semi-latus rectum is bounded
    dynamically, as the separatrix depends jointly on inclination and spin.
    """

    mapping = kerrspherical_map
    domain_constrains = {"u": "p", "y": "x", "z": "a"}
    phase_names = ("Phi_phi", "Phi_theta")
    models_spin = True

    def __init__(self, separatrix_buffer_dist: Optional[float] = None, **kwargs):
        if separatrix_buffer_dist is None:
            separatrix_buffer_dist = 2 * kerrspherical_map.DELTAPMIN
        kwargs.setdefault("separatrix_buffer_dist_grid", 0.0)
        super().__init__(separatrix_buffer_dist=separatrix_buffer_dist, **kwargs)

    def spin(self) -> Parameter:
        """The primary spin. This family covers retrograde orbits through negative x
        rather than negative a, so the spin is bounded below by zero."""
        return self.from_template(
            "a", bounds=(kerrspherical_map.AMIN, kerrspherical_map.AMAX)
        )

    def min_p(self, e: float, x: float, a: float, error_bounds: bool = False) -> float:
        """The smallest semi-latus rectum this model can be evaluated at."""
        from ..trajectory.geodesic import get_separatrix

        return get_separatrix(a, e, x) + self.buffer(error_bounds)

    def max_e(self, p: float, x: float, a: float, error_bounds: bool = False) -> float:
        """Spherical orbits are circular, so the eccentricity is pinned to zero."""
        return 0.0

    def _p_bounds(self, context: Mapping[str, float], error_bounds: bool):
        return (
            self.min_p(
                context["e"], context["x"], context["a"], error_bounds=error_bounds
            )
            + 1e-8,
            kerrspherical_map.PMAX_REGIONB,
        )

    def bounded_orbital_parameters(self) -> list[Parameter]:
        return [
            self.spin(),
            self.from_template(
                "p",
                role=STATE,
                dynamic_bounds=lambda ctx, spec: spec._p_bounds(ctx, False),
                dynamic_error_bounds=lambda ctx, spec: spec._p_bounds(ctx, True),
            ),
            self.from_template("x", role=STATE, bounds=(kerrspherical_map.XMIN, 1.0)),
        ]


# ---------------------------------------------------------------------------------------
# 5PN
# ---------------------------------------------------------------------------------------


class PN5Specification(VanillaGRParameterSpecification):
    """
    Specification for the 5PN analytic trajectory model, which is generic (spinning primary,
    eccentric, inclined) and is backed by no grid: the only bounds are physical ones, and
    there is no forward map against which a domain could be checked.

    Args:
        separatrix_buffer_dist: Distance from the separatrix defining the domain of validity.
        pmax: A large but finite upper bound on the semi-latus rectum, so that root-finding
            for initial conditions converges.
    """

    def __init__(self, separatrix_buffer_dist: float = 0.05, pmax: float = 1e6):
        self.separatrix_buffer_dist = separatrix_buffer_dist
        self.pmax = pmax

        super().__init__(
            [
                self.from_template("m1"),
                self.from_template("m2"),
                self.from_template("a", bounds=(-1.0, 1.0)),
                self.from_template(
                    "p",
                    role=STATE,
                    dynamic_bounds=lambda ctx, spec: spec._p_bounds(ctx, False),
                    dynamic_error_bounds=lambda ctx, spec: spec._p_bounds(ctx, True),
                ),
                self.from_template("e", role=STATE, bounds=(0.0, 1.0)),
                self.from_template("Y", role=STATE, bounds=(-1.0, 1.0)),
                self.from_template("Phi_phi"),
                self.from_template("Phi_theta"),
                self.from_template("Phi_r"),
            ]
        )

    def _p_bounds(self, context: Mapping[str, float], error_bounds: bool):
        from ..trajectory.geodesic import Y_to_x, get_separatrix

        a = context["a"]
        p = context["p"]
        e = context["e"]
        x = Y_to_x(a, p, e, context["Y"])
        p_sep = get_separatrix(a, e, x)

        if error_bounds:
            return (p_sep, np.inf)
        return (p_sep + self.separatrix_buffer_dist, self.pmax)


STOCK_SPECIFICATIONS: dict[str, type[ParameterSpecification]] = {
    "SchwarzEcc": SchwarzEccSpecification,
    "KerrEccEq": KerrEccEqSpecification,
    "KerrSpherical": KerrSphericalSpecification,
    "PN5": PN5Specification,
}
