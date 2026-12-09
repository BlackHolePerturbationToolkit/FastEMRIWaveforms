"""Deprecated: the contents of this module have moved.

- :func:`populate_dict_with_mass_parameters` and the mass labels -> :mod:`few.parameters.masses`
- :func:`to_SSB_frame` and the SSB angle helpers -> :mod:`few.parameters.angles`
"""

import warnings

from ..parameters.angles import (
    get_source_frame_viewing_angles,
    polarisation_angle,
    populate_dict_with_angular_parameters,
    to_SSB_frame,
)
from ..parameters.masses import (
    MASS_PARAMETERS_LABELS,
    MASS_RATIO_LABELS,
    populate_dict_with_mass_parameters,
)

# Re-exported for backwards compatibility.
__all__ = [
    "MASS_PARAMETERS_LABELS",
    "MASS_RATIO_LABELS",
    "get_source_frame_viewing_angles",
    "polarisation_angle",
    "populate_dict_with_angular_parameters",
    "populate_dict_with_mass_parameters",
    "to_SSB_frame",
]

warnings.warn(
    "few.utils.inputs is deprecated and will be removed in a future release; import from "
    "few.parameters.masses or few.parameters.angles instead.",
    DeprecationWarning,
    stacklevel=2,
)
