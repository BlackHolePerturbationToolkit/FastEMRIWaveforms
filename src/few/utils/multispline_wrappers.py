"""Deprecated alias of :mod:`few.numerics.splines`."""

import sys
import warnings

import few.numerics.splines as _module

warnings.warn(
    "few.utils.multispline_wrappers is deprecated and will be removed in a future release; "
    "import from few.numerics.splines instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
