"""Deprecated alias of :mod:`few.core.files`."""

import sys
import warnings

import few.core.files as _module
import few.core.files.manager as _manager
import few.core.files.registry as _registry

warnings.warn(
    "few.files is deprecated and will be removed in a future release; "
    "import from few.core.files instead.",
    DeprecationWarning,
    stacklevel=2,
)

sys.modules[__name__ + ".manager"] = _manager
sys.modules[__name__ + ".registry"] = _registry
sys.modules[__name__] = _module
