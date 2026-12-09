"""Helpers that keep renamed public names working, with a warning, for a deprecation period."""

import warnings
from typing import Any, Callable, Mapping


def _warn_renamed(old: str, new: str, stacklevel: int) -> None:
    warnings.warn(
        f"{old} is deprecated and will be removed in a future release; use {new} instead.",
        DeprecationWarning,
        stacklevel=stacklevel + 1,
    )


def renamed_attributes(
    module_name: str, namespace: Mapping[str, Any], renames: Mapping[str, str]
) -> Callable[[str], Any]:
    """Build a module-level ``__getattr__`` that resolves old attribute names to new ones.

    args:
        module_name: ``__name__`` of the module the ``__getattr__`` is installed in.
        namespace: that module's ``globals()``, looked up lazily so later definitions resolve.
        renames: mapping from each old name to its new name.
    """

    def __getattr__(name: str) -> Any:
        if name in renames:
            new = renames[name]
            _warn_renamed(f"{module_name}.{name}", f"{module_name}.{new}", stacklevel=2)
            return namespace[new]
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    return __getattr__


class RenamedKeyDict(dict):
    """A ``dict`` that still accepts renamed keys, warning when an old key is looked up.

    Only the new keys are stored, so iteration, ``keys()`` and ``len()`` list the current names.
    """

    def __init__(self, data: Mapping, renames: Mapping[str, str]):
        super().__init__(data)
        self._renames = dict(renames)

    def _resolve(self, key):
        if not dict.__contains__(self, key) and key in self._renames:
            new = self._renames[key]
            _warn_renamed(f"Key {key!r}", repr(new), stacklevel=3)
            return new
        return key

    def __getitem__(self, key):
        return super().__getitem__(self._resolve(key))

    def __contains__(self, key) -> bool:
        return dict.__contains__(self, key) or key in self._renames

    def get(self, key, default=None):
        return super().get(self._resolve(key), default)
