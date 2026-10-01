"""Deprecated alias of :mod:`few.numerics.elliptic`."""

import sys
import warnings

import few.numerics.elliptic as _module

warnings.warn(
    "few.utils.elliptic is deprecated and will be removed in a future release; "
    "import from few.numerics.elliptic instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
