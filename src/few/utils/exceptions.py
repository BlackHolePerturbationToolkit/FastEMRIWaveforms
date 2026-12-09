"""Deprecated alias of :mod:`few.core.exceptions`."""

import sys
import warnings

import few.core.exceptions as _module

warnings.warn(
    "few.utils.exceptions is deprecated and will be removed in a future release; "
    "import from few.core.exceptions instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
