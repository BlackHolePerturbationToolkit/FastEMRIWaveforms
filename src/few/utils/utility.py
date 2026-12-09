"""Deprecated: the contents of this module have moved.

- :func:`get_overlap`, :func:`get_mismatch` -> :mod:`few.utils.analysis`
- :func:`parameter_getter`, :func:`dataclass_to_dict` -> :mod:`few.parameters.containers`
- :func:`unique_rows` -> :mod:`few.numerics.arrays`
- ``_solveCubic``, ``_brentq_jit`` -> :mod:`few.numerics.roots`
- :func:`wrapper`, :func:`pointer_adjust` -> :mod:`few.cutils.wrappers`
"""

import warnings

warnings.warn(
    "few.utils.utility is deprecated and will be removed in a future release; see its "
    "docstring for the new location of each function.",
    DeprecationWarning,
    stacklevel=2,
)
