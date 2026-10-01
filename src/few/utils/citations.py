"""Deprecated alias of :mod:`few.core.citations`."""

import sys
import warnings

import few.core.citations as _module

warnings.warn(
    "few.utils.citations is deprecated and will be removed in a future release; "
    "import from few.core.citations instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
