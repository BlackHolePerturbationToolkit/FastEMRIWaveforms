"""Reporting of keyword arguments that are passed but never used.

Many FEW functions accept ``**kwargs`` and pass them down to lower layers for modularity. A
misspelt option can be silently dropped, so to guard against it we call
:func:`check_unused_kwargs` and the ``unused_kwargs``
configuration option decides what happens:

- ``"raise"`` (default): raise a :class:`TypeError`, as Python does for an unexpected keyword
  argument;
- ``"warn"``: log a warning, once per location and set of keys;
- ``"ignore"``: do nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

_reported: set[tuple[str, frozenset[str]]] = set()
"""Locations and keys already warned about, so that repeated calls warn only once."""


def _action() -> str:
    from .globals import get_config

    return get_config().unused_kwargs


def check_unused_kwargs(
    kwargs: Mapping[str, Any], where: str, ignore: Iterable[str] = ()
) -> None:
    """Report keyword arguments that were passed to ``where`` but are not used.

    Arguments:
        kwargs: The keyword arguments left over once those used have been removed.
        where: Name of the function or method the arguments were passed to, used in the message.
        ignore: Keys that are passed on purpose although they are not used (for example options
            common to all implementations of an interface), which are not reported.
    """
    ignore = set(ignore)
    unused = sorted(key for key in kwargs if key not in ignore)
    if not unused:
        return

    action = _action()
    if action == "ignore":
        return

    names = ", ".join(map(repr, unused))
    if action == "raise":
        raise TypeError(
            f"{where} got unexpected keyword argument(s) {names}. "
            "(Set the 'unused_kwargs' configuration option to 'warn' or 'ignore' to allow them.)"
        )
    message = (
        f"{where} got unused keyword argument(s) {names}, which are ignored. "
        "Check them for typos. (Set the 'unused_kwargs' configuration option to 'raise' "
        "to make this an error, or 'ignore' to silence it.)"
    )

    key = (where, frozenset(unused))
    if key in _reported:
        return
    _reported.add(key)

    from .globals import get_logger

    get_logger().warning(message)
