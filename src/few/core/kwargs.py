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


def report_ignored(
    where: str,
    names: Iterable[str],
    error: str,
    warning: str,
    exception: type[Exception] = TypeError,
) -> None:
    """Apply the ``unused_kwargs`` configuration option to inputs that would be ignored.

    Arguments:
        where: What the inputs were passed to. A warning is given once per ``where`` and set
            of ``names``.
        names: The names of the inputs that would be ignored.
        error: Message of the exception raised if the option is ``"raise"``.
        warning: Message logged if the option is ``"warn"``.
        exception: Type of the exception raised.
    """
    action = _action()
    if action == "ignore":
        return
    if action == "raise":
        raise exception(
            f"{error} (Set the 'unused_kwargs' configuration option to 'warn' or 'ignore' "
            "to allow them.)"
        )

    key = (where, frozenset(names))
    if key in _reported:
        return
    _reported.add(key)

    from .globals import get_logger

    get_logger().warning(
        f"{warning} (Set the 'unused_kwargs' configuration option to 'raise' to make this "
        "an error, or 'ignore' to silence it.)"
    )


def check_unused_kwargs(
    kwargs: Mapping[str, Any],
    where: str,
    ignore: Iterable[str] = (),
    known: Iterable[str] | None = None,
) -> None:
    """Report keyword arguments that were passed to ``where`` but are not used.

    Arguments:
        kwargs: The keyword arguments left over once those used have been removed.
        where: Name of the function or method the arguments were passed to, used in the message.
        ignore: Keys that are passed on purpose although they are not used (for example options
            common to all implementations of an interface), which are not reported.
        known: The keyword arguments that ``where`` does use, if they can be listed. The message
            then suggests the one a misspelt key resembles.
    """
    ignore = set(ignore)
    unused = sorted(key for key in kwargs if key not in ignore)
    if not unused:
        return

    if known is None:
        names = ", ".join(map(repr, unused))
    else:
        from ..parameters.inputs import describe_unknown_names

        names = describe_unknown_names(unused, known)
    report_ignored(
        where,
        unused,
        error=f"{where} got unexpected keyword argument(s) {names}.",
        warning=(
            f"{where} got unused keyword argument(s) {names}, which are ignored. "
            "Check them for typos."
        ),
    )
