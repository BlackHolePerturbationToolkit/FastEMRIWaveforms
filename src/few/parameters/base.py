from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..utils.baseclasses import Citable
from .definitions import COMMON_DEFINITIONS


@dataclass
class Parameter:
    """
    Dataclass defining a single model parameter.

    Attributes:
        name: The parameter label, e.g. ``"m1"``.
        default: Value used when the parameter is absent from user input. ``None`` marks
            the parameter as required; if the model explicitly declares a parameter with
            no default, an error will be raised if it is not provided.
        implicit: The value this parameter should be assumed to take by a model that does not
            declare it. For example, a circular model does not have ``e`` as a
            parameter, and so should implicitly assume ``e = 0``. If a different value
            to that which is explicitly assumed is passed to the model, an error will
            be raised.
        bounds: Static domain-of-validity bounds. ``None`` means unbounded, or that
            bounds are to be supplied dynamically by the parameter specification.
        error_bounds: Static error bounds. Falls back to ``bounds`` when ``None``.
        description: Human-readable description, used in reprs and error messages.
            If not provided, will attempt to pull from the common definitions
            (`few.parameters.definitions.COMMON_DEFINITIONS`).
    """

    name: str
    default: Optional[float] = None
    implicit: Optional[float] = None
    bounds: Optional[tuple[float, float]] = None
    error_bounds: Optional[tuple[float, float]] = None
    description: str = field(default="", init=False)

    def __post_init__(self):
        if self.description == "" and self.name in COMMON_DEFINITIONS:
            self.description = COMMON_DEFINITIONS[self.name]

    @property
    def required(self) -> bool:
        """Whether a value must be supplied by the user."""
        return self.default is None

    def static_bounds(
        self, error_bounds: bool = False
    ) -> Optional[tuple[float, float]]:
        """The statically-declared bounds at ``level``, if any."""
        if error_bounds:
            return self.error_bounds if self.error_bounds is not None else self.bounds
        return self.bounds

    def check_bounds(self, values, error_bounds: bool = False, xp=np) -> None:
        bounds = self.static_bounds(error_bounds=error_bounds)
        if bounds is None:
            return
        if not hasattr(values, "__len__"):
            check_value_in_bounds(self.name, values, bounds)
        check_array_in_bounds(self.name, values, bounds, xp=xp)


def check_value_in_bounds(name: str, value: float, bounds: tuple[float, float]) -> None:
    """
    Scalar bounds check. Raises :class:`ValueError` if ``value`` is outside ``bounds``.

    Kept as a free function so that the hot per-element path in the ODE solver has no
    attribute lookups beyond the call itself.
    """
    lo, hi = bounds
    if not (lo <= value <= hi):
        raise ValueError(
            f"Parameter '{name}' with value {value!r} is out of bounds."
            f"bounds ({lo}, {hi})."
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


class ParameterSpecification(Citable):
    """
    Class responsible for handling bounds checking, default values and parameter definitions
    for a trajectory / amplitude model.
    """

    parameters: tuple[Parameter, ...]
    default_parameters: tuple[Parameter, ...] | None

    def __init__(self):
        self.indices = {par: k for k, par in enumerate(self.parameters)}
        """Dictionary mapping model parameters to positional indices."""

    def bounds(self, parameter):
        return self.parameters[self.indices[parameter]].bounds

    def _to_value(self, parameter, value):
        if isinstance(value, dict):
            return value[parameter]
        return value

    def check_bounds(self, parameter, value, error_bounds=False, xp=np):
        if self.bounds(parameter) is not None:
            value = self._to_value(parameter, value)
            self.parameters[self.indices[parameter]].check_bounds(
                value, error_bounds=error_bounds, xp=xp
            )
        else:
            self._check_dynamic_bounds(parameter, value)

    def _check_dynamic_bounds(self, parameter, values):
        pass


class VanillaGRParameterSpecification(ParameterSpecification):
    """
    A base `ParameterSpecification` with standard GR binary parameters set,
    with conservative defaults assumed on omitted parameters.
    """

    default_parameters = (
        # Masses have no sensible default (always required)
        Parameter("m1"),
        Parameter("m2"),
        # Spins, eccentricity inclination
        # Minimal configuration is circular Schwarzschild with nonspinning secondary
        # Any more complicated models will relax some of these assumptions
        Parameter("chi1", implicit=0.0),
        Parameter("chi2", implicit=0.0),
        Parameter("e", implicit=0.0),
        Parameter("x", implicit=1.0),
        # Phases: always assumed to be zero, whether the model requires them or not
        Parameter("Phi_phi", default=0.0, implicit=0.0),
        Parameter("Phi_theta", default=0.0, implicit=0.0),
        Parameter("Phi_r", default=0.0, implicit=0.0),
    )
