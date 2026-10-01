"""Deprecated alias of :mod:`few.core.globals`."""

import sys
import warnings

import few.core.globals as _module

warnings.warn(
    "few.utils.globals is deprecated and will be removed in a future release; "
    "import from few.core.globals instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
