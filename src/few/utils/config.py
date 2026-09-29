"""Deprecated alias of :mod:`few.core.config`."""

import sys
import warnings

import few.core.config as _module

warnings.warn(
    "few.utils.config is deprecated and will be removed in a future release; "
    "import from few.core.config instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
