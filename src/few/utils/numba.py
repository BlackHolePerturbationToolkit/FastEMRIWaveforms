"""Deprecated alias of :mod:`few.core.jit`."""

import sys
import warnings

import few.core.jit as _module

warnings.warn(
    "few.utils.numba is deprecated and will be removed in a future release; "
    "import from few.core.jit instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
