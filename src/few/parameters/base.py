"""
Core machinery for model parameters.

A :class:`ModelParameters` is the single source of truth for a model's parameters:
which parameters it declares, in what order, what their default values are, what values it
implicitly assumes for the parameters it does *not* declare, and what bounds each parameter
must satisfy (either statically, or dynamically as a function of the other parameters).
"""

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Iterable, Mapping, Optional, Union

import numpy as np

from ..core.citations import Citable
from ..numerics.tolerance import (
    clamp_within,
    clamp_within_array,
    is_close,
    snap_to_allowed,
    snap_to_allowed_array,
    within,
    within_array,
)
from .definitions import COMMON_DEFINITIONS


class ParameterRole(str, Enum):
    """Whether a parameter is held fixed by a model, or evolves as part of its state vector."""

    STATIC = "static"
    """A parameter held fixed during ODE integration, e.g. the component masses."""

    STATE = "state"
    """A component of the state vector, e.g. the semi-latus rectum or an orbital phase."""


@dataclass(frozen=True)
class Parameter:
    """
    Dataclass defining a single model parameter.

    Attributes:
        name: The parameter label, e.g. ``"m1"``.
        role: Whether this parameter is static (:attr:`ParameterRole.STATIC`) or a component
            of the model state vector (:attr:`ParameterRole.STATE`) which evolves over inspiral.
        default: Value used when the parameter is absent from user input. ``None`` marks
            the parameter as required; if the model explicitly declares a parameter with
            no default, an error will be raised if it is not provided.
        implicit: The value this parameter should be assumed to take by a model that does not
            declare it. For example, a circular model does not have ``e`` as a
            parameter, and so should implicitly assume ``e = 0``. If a different value
            to that which is explicitly assumed is passed to the model, an error will
            be raised. ``None`` means an undeclaring model assumes nothing about it (e.g. an
            orbital phase), so any value supplied is ignored.
        bounds: Static domain-of-validity bounds. ``None`` means unbounded. Coupled bounds
            (those with a joint dependence, e.g. ``p`` and ``e``) are handled by the model's
            :attr:`~ModelParameters.domain` instead.
        restricted_to: If set, restrict this parameter to a discrete set of allowed values,
            e.g. ``(-1.0, 1.0)`` for an equatorial inclination or ``(0.0,)`` for a circular
            eccentricity. ``None`` means unrestricted. Enforced by :meth:`check_bounds`.
        description: Human-readable description, used in reprs and error messages.
            If not provided, will attempt to pull from the common definitions
            (`few.parameters.definitions.COMMON_DEFINITIONS`).
    """

    name: str
    role: ParameterRole = ParameterRole.STATIC
    default: Optional[float] = None
    implicit: Optional[float] = None
    bounds: Optional[tuple[float, float]] = None
    restricted_to: Optional[tuple[float, ...]] = None
    description: str = field(default="")

    def __post_init__(self):
        if self.description == "":
            object.__setattr__(
                self, "description", COMMON_DEFINITIONS.get(self.name, "")
            )

    @property
    def required(self) -> bool:
        """Whether a value must be supplied by the user."""
        return self.default is None

    def with_overrides(self, **overrides) -> "Parameter":
        """Return a copy of this parameter with the given fields replaced."""
        # description is recomputed from the name unless explicitly overridden
        if "name" in overrides and "description" not in overrides:
            overrides["description"] = ""
        return replace(self, **overrides)

    def resolve_bounds(self) -> Optional[tuple[float, float]]:
        """
        The static bounds applying to this parameter.

        Returns:
            A ``(lo, hi)`` tuple, or ``None`` if this parameter is unbounded. Coupled bounds
            are not returned here; they live on the model's
            :attr:`~ModelParameters.domain`.
        """
        return self.bounds

    def check_bounds(self, values, xp=np) -> None:
        """
        Raise a :class:`ValueError` if ``values`` lies outside this parameter's bounds.

        ``values`` may be a scalar or an array; the scalar path is kept free of array
        machinery as it is on the per-step path of the ODE solver.
        """
        bounds = self.resolve_bounds()
        if bounds is not None:
            if hasattr(values, "__len__"):
                check_array_in_bounds(self.name, values, bounds, xp=xp)
            else:
                check_value_in_bounds(self.name, values, bounds)

        if self.restricted_to is not None:
            if hasattr(values, "__len__"):
                check_array_in_set(self.name, values, self.restricted_to, xp=xp)
            else:
                check_value_in_set(self.name, values, self.restricted_to)

    def normalise(self, values, xp=np):
        """
        Move ``values`` that :meth:`check_bounds` tolerates, but which lie just outside this
        parameter's bounds or just off one of its allowed values, exactly onto that edge or
        value. Others are returned unchanged.

        The bounds and set tests accept values within an edge tolerance
        (:mod:`few.numerics.tolerance`), so an accepted value such as ``x = 1 + 1e-13`` can
        still lie where a function of it is undefined (``sqrt(1 - x * x)``). Normalise values
        before storing or evaluating them.
        """
        is_array = hasattr(values, "__len__")
        bounds = self.resolve_bounds()
        if bounds is not None:
            lo, hi = bounds
            if is_array:
                values = clamp_within_array(values, lo, hi, xp=xp)
            else:
                values = clamp_within(values, lo, hi)
        if self.restricted_to is not None:
            if is_array:
                values = snap_to_allowed_array(values, self.restricted_to, xp=xp)
            else:
                values = snap_to_allowed(values, self.restricted_to)
        return values


def check_value_in_bounds(name: str, value: float, bounds: tuple[float, float]) -> None:
    """
    Scalar bounds check. Raises :class:`ValueError` if ``value`` is outside ``bounds``.

    Kept as a free function so that the hot per-element path in the ODE solver has no
    attribute lookups beyond the call itself.
    """
    lo, hi = bounds
    if not within(value, lo, hi):
        raise ValueError(
            f"Parameter '{name}' with value {value!r} is out of bounds ({lo}, {hi})."
        )


def check_array_in_bounds(
    name: str, values, bounds: tuple[float, float], xp=np
) -> None:
    """
    Array-oriented bounds check. Raises :class:`ValueError` naming the first offending
    element if any element of ``values`` lies outside ``bounds``.
    """
    lo, hi = bounds
    values = xp.asarray(values)
    outside = ~within_array(values, lo, hi, xp=xp)
    if bool(xp.any(outside)):
        bad_index = int(xp.argmax(outside))
        bad_value = values.reshape(-1)[bad_index] if values.ndim else values
        raise ValueError(
            f"Parameter '{name}' has {int(xp.count_nonzero(outside))} value(s) outside "
            f"of bounds ({lo}, {hi}); first offender at index "
            f"{bad_index} with value {bad_value}."
        )


def check_value_in_set(name: str, value: float, allowed: tuple[float, ...]) -> None:
    """Scalar membership check. Raises :class:`ValueError` if ``value`` is not one of ``allowed``."""
    if not any(bool(is_close(value, a)) for a in allowed):
        raise ValueError(
            f"Parameter '{name}' with value {value!r} is not one of the allowed values {allowed}."
        )


def check_array_in_set(name: str, values, allowed: tuple[float, ...], xp=np) -> None:
    """Array membership check. Raises :class:`ValueError` naming the first offending element if any
    element of ``values`` is not one of ``allowed``."""
    values = xp.asarray(values)
    inside = xp.zeros(values.shape, dtype=bool)
    for a in allowed:
        inside = inside | is_close(values, a, xp=xp)
    outside = ~inside
    if bool(xp.any(outside)):
        bad_index = int(xp.argmax(outside))
        bad_value = values.reshape(-1)[bad_index] if values.ndim else values
        raise ValueError(
            f"Parameter '{name}' has {int(xp.count_nonzero(outside))} value(s) not in the allowed "
            f"set {allowed}; first offender at index {bad_index} with value {bad_value}."
        )


def _lookup(inputs, label):
    """
    Fetch ``label`` from ``inputs``, returning ``None`` if it is absent.

    Written in terms of ``__getitem__`` alone so that mapping-like objects which do not
    implement ``__contains__`` (such as :class:`few.trajectory.result.TrajectoryResult`) can
    be passed wherever a dictionary of parameters is accepted.
    """
    try:
        return inputs[label]
    except (KeyError, IndexError, TypeError, ValueError):
        return None


class ModelParameters(Citable):
    """
    Class responsible for handling bounds checking, default values and parameter definitions
    for a trajectory / amplitude model.

    ModelParameters are backed by a class-level ``template`` containing the full set of parameters relevant
    to models, each carrying the value it is *implicitly* assumed to take by a model that does not declare it.
    A specific set of model parameters then declares the subset of those parameters that a model actually accepts, in the
    order the model expects them. Any templated parameter left undeclared becomes an implicit assumption:
    supplying it with a value other than its implicit value raises an error.

    Subclasses are expected to assemble their parameter tuple inside ``__init__``, so that a
    single model parameters class can serve several models that differ only in construction
    arguments (e.g. an amplitude and a trajectory model sharing a grid, but enforcing
    different distances from the separatrix).

    Args:
        parameters: The parameters declared by this model, in the order the model expects
            them. Each entry may be a :class:`Parameter`, or the name of a parameter in the
            class-level ``template`` to be taken unmodified.
    """

    template: tuple[Parameter, ...] = ()
    """The full set of parameters known to this family of models, with their implicit values."""

    parameters: tuple[Parameter, ...]
    """The parameters declared by this model, in model order."""

    implicit_parameters: tuple[Parameter, ...]
    """Templated parameters this model does not declare, and so assumes an implicit value for."""

    domain = None
    """Optional :class:`~few.parameters.domains.Domain` owning the coupled physical region of
    validity. When set, the coupled bounds (e.g. ``p``, ``e``) come from it and ``min_p`` /
    ``bounds`` / ``check_bounds`` route through it. ``None`` for fully-unbounded models."""

    state = None
    """Optional :class:`~few.parameters.coordinates.StateCoordinates` adapter mapping the
    evolved state variables onto the domain's canonical coordinates. ``None`` means the
    declared names are already canonical."""

    def _domain_edge(self, name, side, context, apply_edge_buffer):
        """One edge (``side`` 0 = lower, 1 = upper) of coordinate ``name``, via
        :meth:`Domain.interval` so that the domain's symmetry is applied."""
        if self.domain is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no domain and does not define the edges of {name}."
            )
        interval = self.domain.interval(
            name, context, apply_edge_buffer=apply_edge_buffer
        )
        if interval is None:
            raise NotImplementedError(
                f"The domain of {type(self).__name__} ({type(self.domain).__name__}) does not "
                f"constrain {name}, so it has no edges for it."
            )
        return interval[side]

    def min_p(self, e, x=1.0, chi1=0.0, p_sep=None, apply_edge_buffer=True) -> float:
        """The innermost semi-latus rectum, delegated to this model's :attr:`domain`.
        ``x`` and ``chi1`` default to their implicit values (equatorial, non-spinning)."""
        return self._domain_edge(
            "p", 0, dict(e=e, x=x, chi1=chi1, p_sep=p_sep), apply_edge_buffer
        )

    def max_p(self, e, x=1.0, chi1=0.0, p_sep=None, apply_edge_buffer=True) -> float:
        """The outermost semi-latus rectum, delegated to this model's :attr:`domain`.
        ``x`` and ``chi1`` default to their implicit values (equatorial, non-spinning)."""
        return self._domain_edge(
            "p", 1, dict(e=e, x=x, chi1=chi1, p_sep=p_sep), apply_edge_buffer
        )

    def min_e(self, p, x=1.0, chi1=0.0, p_sep=None, apply_edge_buffer=True) -> float:
        """The smallest eccentricity, delegated to this model's :attr:`domain`.
        ``x`` and ``chi1`` default to their implicit values (equatorial, non-spinning)."""
        return self._domain_edge(
            "e", 0, dict(p=p, x=x, chi1=chi1, p_sep=p_sep), apply_edge_buffer
        )

    def max_e(self, p, x=1.0, chi1=0.0, p_sep=None, apply_edge_buffer=True) -> float:
        """The largest eccentricity, delegated to this model's :attr:`domain`.
        ``x`` and ``chi1`` default to their implicit values (equatorial, non-spinning)."""
        return self._domain_edge(
            "e", 1, dict(p=p, x=x, chi1=chi1, p_sep=p_sep), apply_edge_buffer
        )

    def _to_canonical(self, values: Mapping[str, float]) -> dict:
        """Map values onto the domain's canonical coordinates via the state adapter."""
        if self.state is not None:
            return self.state.to_canonical(values)
        return dict(values)

    def __init__(self, parameters: Iterable[Union[Parameter, str]]):
        resolved: list[Parameter] = []
        for entry in parameters:
            if isinstance(entry, str):
                entry = self.from_template(entry)
            resolved.append(entry)

        names = [parameter.name for parameter in resolved]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ValueError(
                f"{type(self).__name__} declares duplicate parameters: {sorted(duplicates)}."
            )

        self.parameters = tuple(resolved)

        self.implicit_parameters = tuple(
            parameter
            for parameter in self.template
            if parameter.name not in names and parameter.implicit is not None
        )

        self.indices = {
            parameter.name: k for k, parameter in enumerate(self.parameters)
        }
        """Dictionary mapping declared parameter names to positional indices."""

        self._by_name: dict[str, Parameter] = {
            parameter.name: parameter
            for parameter in (*self.parameters, *self.implicit_parameters)
        }

    @classmethod
    def from_template(cls, name: str, **overrides) -> Parameter:
        """
        Fetch the templated parameter ``name``, optionally replacing some of its fields.

        This is the intended way for subclasses to declare parameters, so that shared
        properties (implicit values, descriptions) are defined once on the template.
        """
        for parameter in cls.template:
            if parameter.name == name:
                return parameter.with_overrides(**overrides) if overrides else parameter
        raise KeyError(
            f"'{name}' is not a parameter known to {cls.__name__}. Known parameters: "
            f"{[parameter.name for parameter in cls.template]}."
        )

    # -- introspection ---------------------------------------------------------------

    def __contains__(self, name: str) -> bool:
        return name in self.indices

    def __getitem__(self, name: str) -> Parameter:
        parameter = self._by_name.get(name)
        if parameter is None or parameter.name not in self.indices:
            raise KeyError(f"'{name}' is not declared by {type(self).__name__}.")
        return parameter

    def __len__(self) -> int:
        return len(self.parameters)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(parameters={self.names}, "
            f"implicit={ {p.name: p.implicit for p in self.implicit_parameters} })"
        )

    def index(self, name: str) -> int:
        """The positional index of a declared parameter."""
        return self.indices[name]

    @property
    def names(self) -> list[str]:
        """Names of all declared parameters, in model order."""
        return [parameter.name for parameter in self.parameters]

    def names_with_role(self, role: ParameterRole) -> list[str]:
        """Names of all declared parameters with the given role, in model order."""
        return [
            parameter.name for parameter in self.parameters if parameter.role is role
        ]

    @property
    def static_names(self) -> list[str]:
        """Names of the declared static parameters, in model order."""
        return self.names_with_role(ParameterRole.STATIC)

    @property
    def state_names(self) -> list[str]:
        """Names of the declared state vector elements, in state vector order."""
        return self.names_with_role(ParameterRole.STATE)

    @property
    def defaults(self) -> dict[str, float]:
        """Default values of every declared parameter that has one."""
        return {
            parameter.name: parameter.default
            for parameter in self.parameters
            if parameter.default is not None
        }

    @property
    def required_names(self) -> list[str]:
        """Names of the declared parameters which the user must supply."""
        return [parameter.name for parameter in self.parameters if parameter.required]

    @property
    def implicit_values(self) -> dict[str, float]:
        """The values assumed for templated parameters this model does not declare."""
        return {
            parameter.name: parameter.implicit for parameter in self.implicit_parameters
        }

    # -- input handling --------------------------------------------------------------

    def check_implicit_parameters(self, inputs: Mapping[str, float]) -> None:
        """
        Raise a :class:`ValueError` if the user supplied a value for a parameter this model
        does not support, unless that value matches the value the model implicitly assumes.

        Args:
            inputs: Mapping of user-supplied parameter labels to values.
        """
        for parameter in self.implicit_parameters:
            # every implicit value is a physical assumption of the model (e.g. chi1 = 0 for a
            # Schwarzschild model, or x = 1 for an equatorial one)
            value = _lookup(inputs, parameter.name)
            if value is None:
                continue
            if not np.all(np.asarray(value) == parameter.implicit):
                raise ValueError(
                    f"Parameter '{parameter.name}' was supplied with value {value!r}, but "
                    f"{type(self).__name__} does not model this parameter and implicitly "
                    f"assumes {parameter.name} = {parameter.implicit}. Either omit it, "
                    f"supply {parameter.implicit}, or use a model which supports it."
                )

    def resolve(
        self,
        inputs: Mapping[str, float],
        check_implicit: bool = True,
        role: Optional[ParameterRole] = None,
    ) -> dict[str, float]:
        """
        Map user inputs onto this model's declared parameters.

        Defaults are filled in for absent parameters, and implicit parameters are
        validated. Input labels which these
        model parameters do not know about are ignored, so that dictionaries carrying extra
        quantities (e.g. derived mass parameters) can be passed through unchanged.

        Args:
            inputs: Mapping of user-supplied parameter labels to values.
            check_implicit: Whether to validate parameters this model does not declare.
            role: If given, resolve only the declared parameters with this role. Useful for
                handling the static parameters of a model separately from its state vector.

        Returns:
            A dictionary of declared parameter name to value.

        Raises:
            ValueError: If a required parameter is missing, or an unsupported parameter was
                supplied with a value other than the one implicitly assumed.
        """
        if check_implicit:
            self.check_implicit_parameters(inputs)

        resolved: dict[str, float] = {}
        missing: list[str] = []
        for parameter in self.parameters:
            if role is not None and parameter.role is not role:
                continue
            value = _lookup(inputs, parameter.name)
            if value is not None:
                resolved[parameter.name] = value
            elif parameter.required:
                missing.append(parameter.name)
            else:
                resolved[parameter.name] = parameter.default

        if missing:
            raise ValueError(
                f"{type(self).__name__} requires the following parameters, which were not "
                f"provided and have no default value: {missing}."
            )
        return resolved

    def values_in_order(
        self, inputs: Mapping[str, float], names: Optional[Iterable[str]] = None
    ) -> tuple:
        """
        Return the values of ``names`` (default: all declared parameters) as a tuple in model
        order, filling in defaults for any that are absent from ``inputs``. Names which this
        model does not declare but does implicitly assume resolve to their implicit value, so
        that a model may ask for a fixed calling signature (e.g. ``(a, p, e, x)``) regardless
        of which of those parameters it actually models.
        """
        resolved = self.resolve(inputs)
        if names is None:
            names = self.names
        implicit = self.implicit_values
        out = []
        for name in names:
            if name in resolved:
                out.append(resolved[name])
            elif name in implicit:
                out.append(implicit[name])
            else:
                raise KeyError(
                    f"'{name}' is neither declared nor implicitly assumed by "
                    f"{type(self).__name__}."
                )
        return tuple(out)

    # -- bounds ----------------------------------------------------------------------

    def parameter_values(
        self, values: Optional[Mapping[str, float]] = None
    ) -> dict[str, float]:
        """
        Build the mapping passed to dynamic bounds callables.

        This is the supplied values layered over this model's implicit assumptions, so that a
        dynamic bound may depend on a parameter the model does not itself evolve (e.g. the
        inclination of an equatorial model, implicitly ``x = 1``).
        """
        merged = self.implicit_values
        if values:
            merged.update(values)
        return merged

    def bounds(
        self,
        name: str,
        parameter_values: Optional[Mapping[str, float]] = None,
        apply_edge_buffer: bool = True,
        outer_edges: bool = True,
    ) -> Optional[tuple[float, float]]:
        """
        The bounds on parameter ``name``. Coupled parameters (those in the model's
        :attr:`domain`) are evaluated against ``parameter_values``; all others return their
        static bounds.

        Args:
            name: The parameter label to get bounds for.
            parameter_values: Mapping of currently-known parameter values, layered over this
                model's implicit assumptions. Used to evaluate coupled (domain) bounds.
            apply_edge_buffer: If True (default), return the domain-of-validity bounds; if False,
                the hard edges, without the domain's edge buffer (coupled parameters only).
            outer_edges: If False, the domain's outer edges are replaced by the physical
                ceilings (coupled parameters only), for a model with a fallback beyond them.

        Returns:
            A ``(lo, hi)`` tuple, or ``None`` if the parameter is unbounded.
        """
        merged = self.parameter_values(parameter_values)
        if self.domain is not None and name in self.domain.constrains:
            return self.domain.interval(
                name,
                self._to_canonical(merged),
                apply_edge_buffer=apply_edge_buffer,
                outer_edges=outer_edges,
            )
        return self[name].resolve_bounds()

    def all_bounds(
        self,
        role: Optional[ParameterRole] = None,
    ) -> dict[str, tuple[float, float]]:
        """
        Static bounds for every declared parameter (optionally restricted to a single role)
        which is bounded. Coupled parameters (those owned by the :attr:`domain`) are not
        included; query :meth:`bounds` for those.
        """
        return {
            parameter.name: bounds
            for parameter in self.parameters
            if (role is None or parameter.role is role)
            and (bounds := parameter.resolve_bounds()) is not None
        }

    def check_bounds(
        self,
        values: Mapping[str, float],
        names: Optional[Iterable[str]] = None,
        parameter_values: Optional[Mapping[str, float]] = None,
        apply_edge_buffer: bool = True,
        domain: bool = True,
        xp=np,
    ) -> None:
        """
        Check that the supplied values lie within bounds, raising :class:`ValueError` if not.

        Two layers run: the per-parameter static bounds (masses, spin, phases, ...), and — if
        this model owns a :attr:`domain` — the coupled domain test over the canonical
        coordinates (e.g. ``p`` versus ``e``). The coupled test runs only once every canonical
        coordinate is available; the ODE's per-step path hands partial state, in which case it
        is skipped.

        Args:
            values: Mapping of parameter name to value (scalar or array).
            names: Restrict the per-parameter check to these parameters. Defaults to every
                declared parameter present in ``values``.
            parameter_values: Mapping layered over the model's implicit assumptions to form the
                canonical point for the coupled domain test. Defaults to ``values``.
            apply_edge_buffer: If True (default), check against the domain of validity; if
                False, against the hard edges (coupled domain only).
            domain: Whether to additionally run the coupled :attr:`domain` test.
            xp: Array namespace used for the array-valued path.
        """
        merged = self.parameter_values(
            parameter_values if parameter_values is not None else values
        )
        if names is None:
            names = [name for name in self.names if _lookup(values, name) is not None]

        for name in names:
            value = _lookup(values, name)
            if value is None:
                continue
            self[name].check_bounds(value, xp=xp)

        # coupled domain: run once the full canonical point is available (the ODE's per-step
        # path hands partial state, in which case the joint test is skipped)
        if domain and self.domain is not None:
            canonical = self._to_canonical(merged)
            if all(
                canonical.get(name) is not None for name in self.domain.canonical_names
            ):
                self.domain.check(canonical, apply_edge_buffer=apply_edge_buffer, xp=xp)

    def normalise(
        self,
        values: Mapping[str, float],
        names: Optional[Iterable[str]] = None,
        xp=np,
    ) -> dict:
        """
        Return a copy of ``values`` with each declared parameter moved onto the edge of its
        bounds, or onto the allowed value, that :meth:`check_bounds` tolerated it against (see
        :meth:`Parameter.normalise`).

        Args:
            values: Mapping of parameter name to value (scalar or array).
            names: Restrict normalisation to these parameters. Defaults to every declared
                parameter present in ``values``.
            xp: Array namespace used for the array-valued path.
        """
        out = dict(values)
        if names is None:
            names = self.names
        for name in names:
            if name not in self:
                continue
            value = _lookup(values, name)
            if value is None:
                continue
            out[name] = self[name].normalise(value, xp=xp)
        return out

    def check_domain_intervals(
        self,
        values: Mapping[str, float],
        apply_edge_buffer: bool = True,
        outer_edges: bool = True,
    ) -> None:
        """
        Check a single point against the :attr:`domain`'s scalar edges, one constrained
        coordinate at a time, raising :class:`ValueError` naming the coordinate if it lies
        outside. This is the scalar counterpart of the vectorised :meth:`Domain.check` run by
        :meth:`check_bounds`, and unlike it can relax the outer edges.

        Skipped if this model has no domain, or the canonical point is incomplete.

        Args:
            values: Mapping of parameter and state names to (scalar) values; state
                coordinates are mapped onto the domain's canonical ones.
            apply_edge_buffer: If True (default), check against the domain of validity; if
                False, against the hard edges.
            outer_edges: If False, only the inner edges are enforced (the outer ones are
                replaced by the physical ceilings), for a model with a fallback beyond them.
        """
        if self.domain is None:
            return
        canonical = self._to_canonical(self.parameter_values(values))
        if any(canonical.get(name) is None for name in self.domain.canonical_names):
            return
        owner = self.domain.inner_edge_coordinate
        for name in self.domain.constrains:
            # an upper edge coupled to the inner edge (a max_e inverting min_p) is the same
            # surface as the inner edge's owner's: check it once, there, so one tolerance applies
            lo, hi = self.domain.interval(
                name,
                canonical,
                apply_edge_buffer=apply_edge_buffer,
                outer_edges=outer_edges,
                inner_edges=(owner is None or name == owner),
            )
            value = canonical[name]
            if not within(value, lo, hi):
                raise ValueError(
                    f"Parameter '{name}' with value {value!r} lies outside the domain of "
                    f"{type(self.domain).__name__}, which requires {lo} <= {name} <= {hi}."
                )

    # -- display ---------------------------------------------------------------------

    def _repr_html_(self):
        def rows(parameters, implicit=False):
            out = ""
            for parameter in parameters:
                extra = []
                if implicit:
                    extra.append(f"implicitly assumed to be {parameter.implicit}")
                else:
                    extra.append(f"role: {parameter.role.value}")
                    if parameter.default is not None:
                        extra.append(f"default: {parameter.default}")
                    else:
                        extra.append("required")
                    if parameter.bounds is not None:
                        extra.append(f"bounds: {parameter.bounds}")
                out += (
                    f"<li><code>{parameter.name}</code> : "
                    f"{parameter.description or 'Not defined'} "
                    f"<strong>({'; '.join(extra)})</strong></li>"
                )
            return out

        html = (
            f"<h3><i>{type(self).__name__}</i>: "
            f"{len(self.parameters)} model parameters.</h3>Declared parameters:<ol>"
            + rows(self.parameters)
            + "</ol>"
        )
        if self.implicit_parameters:
            html += (
                "Implicit parameters:<ol>"
                + rows(self.implicit_parameters, implicit=True)
                + "</ol>"
            )
        return html


class VacuumGRModelParameters(ModelParameters):
    """
    A base `ModelParameters` with standard GR binary parameters set,
    with conservative defaults assumed on omitted parameters.
    """

    template = (
        # Masses have no sensible default (always required)
        Parameter("m1", bounds=(0.0, np.inf)),
        Parameter("m2", bounds=(0.0, np.inf)),
        # Spins
        Parameter("chi1", implicit=0.0, bounds=(-1.0, 1.0)),
        Parameter("chi2", implicit=0.0, bounds=(-1.0, 1.0)),
        # Quasi-Keplerian parameters
        Parameter("p", role=ParameterRole.STATE),
        Parameter("e", role=ParameterRole.STATE, implicit=0.0, bounds=(0.0, 1.0)),
        Parameter("x", role=ParameterRole.STATE, implicit=1.0, bounds=(-1.0, 1.0)),
        # Alternative definition of inclination, used by PN models
        Parameter("Y", role=ParameterRole.STATE, implicit=1.0, bounds=(-1.0, 1.0)),
        # Mechanical parameters: energy, angular momentum, Carter constant
        Parameter("E", role=ParameterRole.STATE),
        Parameter("L", role=ParameterRole.STATE),
        Parameter("Q", role=ParameterRole.STATE, implicit=0.0),
        # Frequency parameters: radial, polar, azimuthal
        Parameter("Omega_r", role=ParameterRole.STATE),
        Parameter("Omega_theta", role=ParameterRole.STATE),
        Parameter("Omega_phi", role=ParameterRole.STATE),
        # Phases: default zero; no implicit value, as a model that does not declare them assumes nothing
        Parameter(
            "Phi_phi",
            role=ParameterRole.STATE,
            default=0.0,
            bounds=(-np.inf, np.inf),
        ),
        Parameter(
            "Phi_theta",
            role=ParameterRole.STATE,
            default=0.0,
            bounds=(-np.inf, np.inf),
        ),
        Parameter(
            "Phi_r",
            role=ParameterRole.STATE,
            default=0.0,
            bounds=(-np.inf, np.inf),
        ),
    )
