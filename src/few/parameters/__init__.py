"""
The `few.parameters` module provides a standardised interface for parameter bounds-checking
and default specification for different trajectory / amplitude (and hence waveform) models.

A model exposes its :class:`~few.parameters.base.ParameterSpecification` as its
``specification`` attribute. The specification is the single source of truth for which
parameters the model declares, in what order, their default values, the values it implicitly
assumes for the parameters it does not model, and the bounds each parameter must satisfy.
"""

from .base import (
    Parameter,
    ParameterRole,
    ParameterSpecification,
    VanillaGRParameterSpecification,
    check_array_in_bounds,
    check_value_in_bounds,
)
from .definitions import COMMON_DEFINITIONS
from .specifications import (
    STOCK_SPECIFICATIONS,
    KerrEccEqSpecification,
    KerrSphericalSpecification,
    PN5Specification,
    SchwarzEccSpecification,
)

__all__ = [
    "COMMON_DEFINITIONS",
    "STOCK_SPECIFICATIONS",
    "KerrEccEqSpecification",
    "KerrSphericalSpecification",
    "PN5Specification",
    "Parameter",
    "ParameterRole",
    "ParameterSpecification",
    "SchwarzEccSpecification",
    "VanillaGRParameterSpecification",
    "check_array_in_bounds",
    "check_value_in_bounds",
]
