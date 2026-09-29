"""Deprecated alias of :mod:`few.parameters.frame`."""

import sys
import warnings

import few.parameters.frame as _module

warnings.warn(
    "few.utils.frame is deprecated and will be removed in a future release; "
    "import from few.parameters.frame instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
