"""
Deferred values for result objects.

A result field declared with :class:`LazyField` accepts either a value or a :class:`Lazy`, a
deferred computation. A `Lazy` is evaluated once, when the field is first read, and replaced by
its value. This lets a module return results whose costly, rarely needed fields are only
computed if someone reads them. :func:`peek_lazy` reads the stored value without evaluating
it, e.g. to pass a deferred value on to another result unevaluated.
"""

_PREFIX = "_lazy_"
"""Prefix of the instance attribute holding a lazy field's stored value."""


class Lazy:
    """A deferred value: ``fn(*args)``, evaluated when the result field holding it is first read.

    `fn` and `args` should be picklable (module-level functions and arrays) so that results
    holding a `Lazy` stay picklable.
    """

    def __init__(self, fn, *args):
        self.fn = fn
        self.args = args

    def __call__(self):
        return self.fn(*self.args)


class LazyField:
    """Data descriptor for a dataclass field that may be given as a :class:`Lazy` value.

    Declare it on a dataclass that inherits the field (with a default of None) from a base
    dataclass, e.g. ``mode_frequencies = LazyField()``: the generated ``__init__`` then stores
    the value through the descriptor, and reading the field evaluates a stored `Lazy` once.
    """

    def __set_name__(self, owner, name):
        self.key = _PREFIX + name

    def __get__(self, obj, objtype=None):
        if obj is None:
            return None  # the field's class-level default
        value = obj.__dict__.get(self.key)
        if isinstance(value, Lazy):
            value = value()
            obj.__dict__[self.key] = value
        return value

    def __set__(self, obj, value):
        obj.__dict__[self.key] = value


def peek_lazy(obj, name: str):
    """The stored value of lazy field `name` of `obj`, without evaluating it if it is deferred."""
    return obj.__dict__.get(_PREFIX + name)
