"""Helpers for reading values uniformly from the different parameter containers."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any, Callable


def parameter_getter(params: Any) -> Callable[[str, Any], Any]:
    """Return a ``get(key, default)`` callable that works uniformly across parameter containers.

    Handles plain ``dict`` / mappings (positional-default ``.get``), objects whose ``.get`` does
    not follow the ``dict`` signature (e.g. :class:`~few.trajectory.result.TrajectoryResult`,
    whose ``.get`` takes ``default`` only as a keyword and raises on a missing key), and plain
    objects / dataclasses (attribute access).

    Args:
        params: The parameter container.

    Returns:
        A callable ``get(key, default=None)`` returning the value or the default.
    """
    if isinstance(params, Mapping):
        return params.get

    getter = getattr(params, "get", None)
    if callable(getter):

        def _get(key: str, default: Any = None) -> Any:
            try:
                return getter(key, default=default)
            except TypeError:
                # a dict-style ``.get(key, default)`` that has no ``default`` keyword
                return getter(key, default)
            except (KeyError, ValueError):
                return default

        return _get

    return lambda key, default=None: getattr(params, key, default)


def dataclass_to_dict(obj: Any) -> dict:
    """Return a shallow ``dict`` of a dataclass instance's fields.

    Unlike :func:`dataclasses.asdict`, this does not recurse into nested
    dataclasses and does not deep-copy field values, so large array fields are
    referenced rather than duplicated.

    Args:
        obj: A dataclass instance, a mapping, or any object with ``__dict__``.

    Returns:
        A new ``dict`` mapping field/key names to their values.

    Raises:
        TypeError: If ``obj`` is a dataclass type (not an instance), or has no
            usable attributes.
    """
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, type):
        raise TypeError("dataclass_to_dict expects an instance, not a class.")
    if is_dataclass(obj):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    raise TypeError(f"Cannot convert object of type {type(obj).__name__} to a dict.")
