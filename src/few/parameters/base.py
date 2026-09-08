"""
Core machinery for model parameter specifications.

A :class:`ParameterSpecification` is the single source of truth for a model's parameters:
which parameters it declares, in what order, what their default values are, what values it
implicitly assumes for the parameters it does *not* declare, and what bounds each parameter
must satisfy (either statically, or dynamically as a function of the other parameters).
"""

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Iterable, Mapping, Optional, Union

import numpy as np

from ..utils.citations import Citable
from .definitions import COMMON_DEFINITIONS

BoundsCallable = Callable[
    [Mapping[str, float], "ParameterSpecification"], tuple[float, float]
]
"""
Signature of a dynamic bounds callable: ``fn(context, specification) -> (lo, hi)``.

``context`` is a mapping of every currently-known parameter value (both static parameters and
state vector elements), so that bounds with a joint dependence (e.g. a spin- and
semi-latus-rectum-dependent maximum eccentricity) can be expressed.
"""


class ParameterRole(str, Enum):
    """Whether a parameter is held fixed by a model, or evolves as part of its state vector."""

    PARAMETER = "parameter"
    """A parameter held constant during ODE integration, e.g. the component masses."""

    STATE = "state"
    """A component of the state vector, e.g. the semi-latus rectum or an orbital phase."""


@dataclass(frozen=True)
class Parameter:
    """
    Dataclass defining a single model parameter.

    Attributes:
        name: The parameter label, e.g. ``"m1"``.
        role: Whether this parameter is static (:attr:`ParameterRole.PARAMETER`) or a component
            of the model state vector (:attr:`ParameterRole.STATE`) which evolves over inspiral.
        default: Value used when the parameter is absent from user input. ``None`` marks
            the parameter as required; if the model explicitly declares a parameter with
            no default, an error will be raised if it is not provided.
        implicit: The value this parameter should be assumed to take by a model that does not
            declare it. For example, a circular model does not have ``e`` as a
            parameter, and so should implicitly assume ``e = 0``. If a different value
            to that which is explicitly assumed is passed to the model, an error will
            be raised.
        bounds: Static domain-of-validity bounds. ``None`` means unbounded, unless
            ``dynamic_bounds`` is supplied.
        error_bounds: Static error bounds. Falls back to ``bounds`` when ``None`` and no
            ``dynamic_error_bounds`` are supplied.
        dynamic_bounds: Callable returning domain-of-validity bounds as a function of the
            other parameter values, see :data:`BoundsCallable`. Takes precedence over
            ``bounds``.
        dynamic_error_bounds: Callable returning error bounds as a function of the other
            parameter values. Falls back to ``dynamic_bounds`` when ``None``.
        description: Human-readable description, used in reprs and error messages.
            If not provided, will attempt to pull from the common definitions
            (`few.parameters.definitions.COMMON_DEFINITIONS`).
    """

    name: str
    role: ParameterRole = ParameterRole.PARAMETER
    default: Optional[float] = None
    implicit: Optional[float] = None
    bounds: Optional[tuple[float, float]] = None
    error_bounds: Optional[tuple[float, float]] = None
    dynamic_bounds: Optional[BoundsCallable] = None
    dynamic_error_bounds: Optional[BoundsCallable] = None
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

    def resolve_bounds(
        self,
        context: Optional[Mapping[str, float]] = None,
        specification: Optional["ParameterSpecification"] = None,
        error_bounds: bool = False,
    ) -> Optional[tuple[float, float]]:
        """
        The bounds applying to this parameter, evaluating any dynamic bounds callable.

        Args:
            context: Mapping (e.g. dict) of currently-known parameter values, which will be
            passed to the dynamic parameter bounds if any exist.
            specification: The specification this parameter belongs to, passed to any
                dynamic bounds callable.
            error_bounds: If True, return the (typically wider) error bounds rather than the
                domain-of-validity bounds. Error bounds fall back to the domain-of-validity
                bounds if none are declared.

        Returns:
            A ``(lo, hi)`` tuple, or ``None`` if this parameter is unbounded.
        """
        if error_bounds:
            if self.dynamic_error_bounds is not None:
                return self.dynamic_error_bounds(context or {}, specification)
            if self.error_bounds is not None:
                return self.error_bounds

        if self.dynamic_bounds is not None:
            return self.dynamic_bounds(context or {}, specification)
        return self.bounds

    def check_bounds(
        self,
        values,
        context: Optional[Mapping[str, float]] = None,
        specification: Optional["ParameterSpecification"] = None,
        error_bounds: bool = False,
        xp=np,
    ) -> None:
        """
        Raise a :class:`ValueError` if ``values`` lies outside this parameter's bounds.

        ``values`` may be a scalar or an array; the scalar path is kept free of array
        machinery as it is on the per-step path of the ODE solver.
        """
        bounds = self.resolve_bounds(
            context=context,
            specification=specification,
            error_bounds=error_bounds,
        )
        if bounds is None:
            return
        if hasattr(values, "__len__"):
            check_array_in_bounds(self.name, values, bounds, xp=xp)
        else:
            check_value_in_bounds(self.name, values, bounds)


def check_value_in_bounds(name: str, value: float, bounds: tuple[float, float]) -> None:
    """
    Scalar bounds check. Raises :class:`ValueError` if ``value`` is outside ``bounds``.

    Kept as a free function so that the hot per-element path in the ODE solver has no
    attribute lookups beyond the call itself.
    """
    lo, hi = bounds
    if not (lo <= value <= hi):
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
    outside = (values < lo) | (values > hi)
    if bool(xp.any(outside)):
        bad_index = int(xp.argmax(outside))
        bad_value = values.reshape(-1)[bad_index] if values.ndim else values
        raise ValueError(
            f"Parameter '{name}' has {int(xp.count_nonzero(outside))} value(s) outside "
            f"of bounds ({lo}, {hi}); first offender at index "
            f"{bad_index} with value {bad_value}."
        )


@dataclass(frozen=True)
class DomainMap:
    """
    A vectorised map from a model's physical parameters onto the interpolation coordinates of
    the grid underlying it.

    Interpolated models are built on grids whose coordinates are confined to the unit
    interval, so mapping a set of parameters forward and checking that every coordinate
    landed inside that interval is an exact, vectorised test of whether those parameters lie
    within the model's domain. It captures constraints with a joint dependence that no
    per-parameter interval can express — the maximum eccentricity depending on both spin and
    semi-latus rectum, for instance — and does so for whole arrays at once, without the
    root-finding a scalar interval bound would require.

    Attributes:
        function: The forward map. Called with the values of ``inputs`` as positional
            arguments and must return one array per entry of ``coordinates``.
        inputs: Names of the parameters passed to ``function``, in call order. Names which
            the model does not declare are supplied from its implicit values.
        coordinates: Names of the coordinates returned by ``function``, in return order.
        constrains: Maps a coordinate name onto the parameter whose domain it primarily
            expresses, and thereby the parameter blamed when that coordinate lands out of
            range. Coordinates absent from this mapping are not checked.
        bounds: The interval every checked coordinate must lie within.
    """

    function: Callable
    inputs: tuple[str, ...]
    coordinates: tuple[str, ...]
    constrains: Mapping[str, str]
    bounds: tuple[float, float] = (0.0, 1.0)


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


class ParameterSpecification(Citable):
    """
    Class responsible for handling bounds checking, default values and parameter definitions
    for a trajectory / amplitude model.

    Specifications are backed by a class-level ``template`` containing the full set of parameters relevant
    to models, each carrying the value it is *implicitly* assumed to take by a model that does not declare it.
    A specifc specification then declares the subset of those parameters that a model actually accepts, in the
    order the model expects them. Any templated parameter left undeclared becomes an implicit assumption:
    supplying it with a value other than its implicit value raises an error.

    Subclasses are expected to assemble their parameter tuple inside ``__init__``, so that a
    single specification class can serve several models that differ only in construction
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

    domain_map: Optional[DomainMap] = None
    """
    Vectorised map onto this model's grid coordinates, used by :meth:`check_domain` to
    validate whole arrays of parameters at once. ``None`` for models with no such grid, whose
    bounds are then only those declared per parameter.
    """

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
    def parameter_names(self) -> list[str]:
        """Names of the declared static parameters, in model order."""
        return self.names_with_role(ParameterRole.PARAMETER)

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
        validated. Input labels which this
        specification does not know about are ignored, so that dictionaries carrying extra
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

    def context(self, values: Optional[Mapping[str, float]] = None) -> dict[str, float]:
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
        context: Optional[Mapping[str, float]] = None,
        error_bounds: bool = False,
    ) -> Optional[tuple[float, float]]:
        """
        The bounds on parameter ``name``, evaluating any dynamic bounds callable against
        ``context``.

        Args:
            name: The parameter label to get bounds for.
            context: Mapping of currently-known parameter values, layered over this model's
                implicit assumptions. A dynamic bound whose dependencies are missing from the
                result raises a :class:`KeyError` from the callable itself.
            error_bounds: If True, return error bounds rather than domain-of-validity bounds.
            dynamic: If False, only statically declared bounds are considered.

        Returns:
            A ``(lo, hi)`` tuple, or ``None`` if the parameter is unbounded.
        """
        return self[name].resolve_bounds(
            context=self.context(context),
            specification=self,
            error_bounds=error_bounds,
        )

    def all_bounds(
        self,
        context: Optional[Mapping[str, float]] = None,
        role: Optional[ParameterRole] = None,
        error_bounds: bool = False,
    ) -> dict[str, tuple[float, float]]:
        """
        Bounds for every declared parameter (optionally restricted to a single role) which is
        bounded, evaluated against ``context``.
        """
        merged = self.context(context)
        return {
            parameter.name: bounds
            for parameter in self.parameters
            if (role is None or parameter.role is role)
            and (
                bounds := parameter.resolve_bounds(
                    context=merged,
                    specification=self,
                    error_bounds=error_bounds,
                )
            )
            is not None
        }

    def check_bounds(
        self,
        values: Mapping[str, float],
        names: Optional[Iterable[str]] = None,
        context: Optional[Mapping[str, float]] = None,
        error_bounds: bool = False,
        domain: bool = True,
        xp=np,
    ) -> None:
        """
        Check that the supplied values lie within bounds, raising :class:`ValueError` if not.

        Args:
            values: Mapping of parameter name to value (scalar or array).
            names: Restrict the check to these parameters. Defaults to every declared
                parameter present in ``values``.
            context: Mapping used to evaluate dynamic bounds. Defaults to ``values``.
            error_bounds: If True, check against error bounds rather than domain-of-validity
                bounds.
            dynamic: If False, per-parameter dynamic bounds callables are skipped. These are
                scalar-valued, so array-valued callers should either leave them out or rely
                on ``domain`` instead.
            domain: Whether to additionally run the vectorised :meth:`check_domain` test.
            xp: Array namespace used for the array-valued path.
        """
        merged = self.context(context if context is not None else values)
        if names is None:
            names = [name for name in self.names if _lookup(values, name) is not None]

        for name in names:
            value = _lookup(values, name)
            if value is None:
                continue
            self[name].check_bounds(
                value,
                context=merged,
                specification=self,
                error_bounds=error_bounds,
                xp=xp,
            )

        # check_bounds validates whatever it was handed, skipping absent parameters; the
        # domain map needs its full set of inputs, so it only runs once they are all present
        if domain and self.can_check_domain(values):
            self.check_domain(values, xp=xp)

    def can_check_domain(self, values: Mapping[str, float]) -> bool:
        """
        Whether :meth:`check_domain` has everything it needs to run against ``values``: a
        declared domain map, and a value for each of its inputs (or an implicit assumption
        standing in for one).
        """
        if self.domain_map is None:
            return False
        implicit = self.implicit_values
        return all(
            name in implicit or _lookup(values, name) is not None
            for name in self.domain_map.inputs
        )

    def check_domain(self, values: Mapping[str, float], xp=np) -> None:
        """
        Check values against this model's :attr:`domain_map`, raising a :class:`ValueError`
        naming the first offending point if any lies outside the model's domain.

        This is the vectorised counterpart to the per-parameter bounds checks: it evaluates
        the model's forward map once for the whole input and tests the resulting
        interpolation coordinates, so it handles arrays and joint parameter dependencies that
        a per-parameter interval cannot. Does nothing if this specification declares no map.

        Args:
            values: Mapping of parameter name to value (scalar or array). Parameters this
                model does not declare are taken from its implicit values.
            xp: Array namespace used for the check.
        """
        domain_map = self.domain_map
        if domain_map is None:
            return

        context = self.context(values)
        try:
            arguments = [context[name] for name in domain_map.inputs]
        except KeyError as exc:
            raise KeyError(
                f"{type(self).__name__} cannot check its domain without a value for "
                f"{exc}; the map requires {list(domain_map.inputs)}."
            ) from exc

        # forward maps index their inputs with a shared mask, so a defaulted scalar sitting
        # alongside arrays has to be broadcast up before the call
        arguments = xp.broadcast_arrays(
            *[xp.atleast_1d(xp.asarray(argument)) for argument in arguments]
        )

        outputs = domain_map.function(*arguments)
        lo, hi = domain_map.bounds
        blamed = dict(zip(domain_map.inputs, arguments))

        violations = []
        for name, output in zip(domain_map.coordinates, outputs):
            parameter = domain_map.constrains.get(name)
            if parameter is None:
                continue

            output = xp.asarray(output)
            outside = (output < lo) | (output > hi) | xp.isnan(output)
            if not bool(xp.any(outside)):
                continue

            index = int(xp.argmax(outside))
            violations.append(
                f"'{parameter}' has {int(xp.count_nonzero(outside))} value(s) out of "
                f"domain; first at index {index} with value {blamed[parameter][index]}, "
                f"mapping to {name} = {output[index]} outside ({lo}, {hi})"
            )

        if violations:
            # the map's coordinates constrain each other, so a single bad point can show up
            # against more than one parameter; report every one of them rather than guessing
            raise ValueError(
                f"Parameters lie outside the domain of {type(self).__name__}: "
                + "; ".join(violations)
                + "."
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
                    elif parameter.dynamic_bounds is not None:
                        extra.append("bounds: dynamic")
                out += (
                    f"<li><code>{parameter.name}</code> : "
                    f"{parameter.description or 'Not defined'} "
                    f"<strong>({'; '.join(extra)})</strong></li>"
                )
            return out

        html = (
            f"<h3><i>{type(self).__name__}</i>: specification of "
            f"{len(self.parameters)} parameters.</h3>Declared parameters:<ol>"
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


class VanillaGRParameterSpecification(ParameterSpecification):
    """
    A base `ParameterSpecification` with standard GR binary parameters set,
    with conservative defaults assumed on omitted parameters.
    """

    template = (
        # Masses have no sensible default (always required)
        Parameter("m1", bounds=(0.0, np.inf)),
        Parameter("m2", bounds=(0.0, np.inf)),
        # Spins, eccentricity inclination
        # Minimal configuration is circular Schwarzschild with nonspinning secondary
        # Any more complicated models will relax some of these assumptions
        Parameter("a", implicit=0.0, bounds=(-1.0, 1.0)),
        Parameter("chi2", implicit=0.0, bounds=(-1.0, 1.0)),
        Parameter("e", role=ParameterRole.STATE, implicit=0.0, bounds=(0.0, 1.0)),
        Parameter("x", role=ParameterRole.STATE, implicit=1.0, bounds=(-1.0, 1.0)),
        # Orbital elements
        Parameter("p", role=ParameterRole.STATE),
        Parameter("Y", role=ParameterRole.STATE, implicit=1.0, bounds=(-1.0, 1.0)),
        Parameter("E", role=ParameterRole.STATE),
        Parameter("L", role=ParameterRole.STATE),
        Parameter("Q", role=ParameterRole.STATE, implicit=0.0),
        # Phases: always assumed to be zero, whether the model requires them or not
        Parameter(
            "Phi_phi",
            role=ParameterRole.STATE,
            default=0.0,
            implicit=0.0,
            bounds=(-np.inf, np.inf),
        ),
        Parameter(
            "Phi_theta",
            role=ParameterRole.STATE,
            default=0.0,
            implicit=0.0,
            bounds=(-np.inf, np.inf),
        ),
        Parameter(
            "Phi_r",
            role=ParameterRole.STATE,
            default=0.0,
            implicit=0.0,
            bounds=(-np.inf, np.inf),
        ),
    )
