"""Deprecated alias of :mod:`few.constants`."""

import sys
import warnings

import few.constants as _module

warnings.warn(
    "few.utils.constants is deprecated and will be removed in a future release; "
    "import from few.constants instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
