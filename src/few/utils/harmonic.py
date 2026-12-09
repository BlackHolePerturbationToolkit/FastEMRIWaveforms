"""Deprecated alias of :mod:`few.numerics.harmonics`."""

import sys
import warnings

import few.numerics.harmonics as _module

warnings.warn(
    "few.utils.harmonic is deprecated and will be removed in a future release; "
    "import from few.numerics.harmonics instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__] = _module
