"""Deprecated: the contents of this module have moved.

- :func:`get_overlap`, :func:`get_mismatch` -> :mod:`few.utils.analysis`
- :func:`parameter_getter`, :func:`dataclass_to_dict` -> :mod:`few.parameters.containers`
- :func:`unique_rows` -> :mod:`few.numerics.arrays`
- ``_solveCubic``, ``_brentq_jit`` -> :mod:`few.numerics.roots`
- :func:`wrapper`, :func:`pointer_adjust` -> :mod:`few.cutils.wrappers`
"""

import warnings

from ..cutils.wrappers import pointer_adjust, wrapper
from ..numerics.arrays import unique_rows
from ..numerics.roots import _brentq_jit, _solveCubic
from ..parameters.containers import dataclass_to_dict, parameter_getter
from .analysis import get_mismatch, get_overlap

# Re-exported for backwards compatibility.
__all__ = [
    "_brentq_jit",
    "_solveCubic",
    "dataclass_to_dict",
    "get_mismatch",
    "get_overlap",
    "parameter_getter",
    "pointer_adjust",
    "unique_rows",
    "wrapper",
]

warnings.warn(
    "few.utils.utility is deprecated and will be removed in a future release; see its "
    "docstring for the new location of each function.",
    DeprecationWarning,
    stacklevel=2,
)
