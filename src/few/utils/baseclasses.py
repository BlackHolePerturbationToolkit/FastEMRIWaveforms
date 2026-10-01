"""Deprecated alias of :mod:`few.core.modules`."""

import sys
import warnings

import few.core.modules as _module

warnings.warn(
    "few.utils.baseclasses is deprecated and will be removed in a future release; "
    "import from few.core.modules instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
