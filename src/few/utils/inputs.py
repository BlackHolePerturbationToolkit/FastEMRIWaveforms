"""Deprecated: the contents of this module have moved.

- :func:`populate_dict_with_mass_parameters` and the mass labels -> :mod:`few.parameters.masses`
- :func:`to_SSB_frame` and the SSB angle helpers -> :mod:`few.parameters.angles`
"""

import warnings

warnings.warn(
    "few.utils.inputs is deprecated and will be removed in a future release; import from "
    "few.parameters.masses or few.parameters.angles instead.",
    DeprecationWarning,
    stacklevel=2,
)
