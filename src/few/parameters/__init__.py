"""
The `few.parameters` module provides a standardised interface for parameter bounds-checking
and default model parameters for different trajectory / amplitude (and hence waveform) models.

A model exposes its :class:`~few.parameters.base.ModelParameters` as its
``model_parameters`` attribute. The model parameters are the single source of truth for which
parameters the model declares, in what order, their default values, the values it implicitly
assumes for the parameters it does not model, and the bounds each parameter must satisfy.
"""

from .angles import Frame, AngleParameters, STOCK_ANGLE_PARAMETERS
from .base import (
    Parameter,
    ParameterRole,
    ModelParameters,
    VacuumGRModelParameters,
    check_array_in_bounds,
    check_value_in_bounds,
)
from .definitions import COMMON_DEFINITIONS
from .models import (
    STOCK_MODEL_PARAMETERS,
    Circular1PAT1RModelParameters,
    KerrEccentricModelParameters,
    KerrSphericalModelParameters,
    PN5ModelParameters,
    SchwarzEccentricModelParameters,
)
from .models import _RENAMED as _RENAMED_MODELS
from ..core.deprecation import renamed_attributes

__getattr__ = renamed_attributes(__name__, globals(), _RENAMED_MODELS)

__all__ = [
    "AngleParameters",
    "COMMON_DEFINITIONS",
    "Frame",
    "STOCK_ANGLE_PARAMETERS",
    "STOCK_MODEL_PARAMETERS",
    "Circular1PAT1RModelParameters",
    "KerrEccentricModelParameters",
    "KerrSphericalModelParameters",
    "PN5ModelParameters",
    "Parameter",
    "ParameterRole",
    "ModelParameters",
    "SchwarzEccentricModelParameters",
    "VacuumGRModelParameters",
    "check_array_in_bounds",
    "check_value_in_bounds",
]
