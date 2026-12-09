"""Fast and accurate EMRI Waveforms."""

# ruff: noqa: E402
try:
    from few._version import (  # pylint: disable=E0401,E0611
        __version__,
        __version_tuple__,
    )

except ModuleNotFoundError:
    from importlib.metadata import PackageNotFoundError, version  # pragma: no cover

    try:
        __version__ = version(__name__)
        __version_tuple__ = tuple(__version__.split("."))
    except PackageNotFoundError:  # pragma: no cover
        __version__ = "unknown"
        __version_tuple__ = (0, 0, 0, "unknown")
    finally:
        del version, PackageNotFoundError

_is_editable: bool
try:
    from . import _editable

    _is_editable = True
    del _editable
except (ModuleNotFoundError, ImportError):
    _is_editable = False

from . import amplitude, core, cutils, numerics, summation, trajectory, utils, waveform
from .core.globals import (
    clear_file_registries,
    get_backend,
    get_config,
    get_config_setter,
    get_file_manager,
    get_logger,
    has_backend,
    register_file_registry,
    unregister_file_registry,
)

__all__ = [
    "__version__",
    "__version_tuple__",
    "_is_editable",
    "amplitude",
    "core",
    "cutils",
    "numerics",
    "summation",
    "trajectory",
    "utils",
    "waveform",
    "get_logger",
    "get_config",
    "get_config_setter",
    "get_backend",
    "get_file_manager",
    "has_backend",
    "register_file_registry",
    "unregister_file_registry",
    "clear_file_registries",
]


def __getattr__(name):
    if name == "files":
        import warnings

        warnings.warn(
            "few.files is deprecated and will be removed in a future release; "
            "use few.core.files instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return core.files
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
