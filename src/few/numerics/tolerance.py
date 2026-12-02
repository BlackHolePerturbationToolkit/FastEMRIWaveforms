"""
Floating-point tolerances for bounds and domain tests, defined once for the whole package.

Every edge test in FEW (a parameter interval, a domain's ``contains``, a flux kernel's grid-bounds
status, the start of an integration) compares a computed value against a computed edge. Both
sides carry rounding error -- and edges obtained by root-finding carry the root-finder's
tolerance -- so an exact ``lo <= v <= hi`` misclassifies points that sit on an edge. This module
is the single place that decides how close to an edge counts as *on* it.

The tolerances live in **physical** coordinates (``p``, ``e``, ``x``, ``chi1`` ...), where the
errors are small and uniform. The interpolation-grid coordinates are not a good place to set a
tolerance: the grid maps take fractional powers (``c ** alpha`` with ``alpha = 1/2, 1/3``) and
``acos`` of quantities that vanish at an edge, turning an ``O(1e-16)`` error in ``c`` into an
``O(1e-16 ** alpha)`` error in the grid coordinate. Maps therefore *snap* such arguments onto
their valid range (:func:`snap_to_zero`, :func:`snap_into`) using a tolerance propagated from the
physical one, after which the grid coordinates carry only linear-order errors and a single
:data:`GRID_ATOL` applies to every unit-cube edge.

These are *numerical* tolerances only. Physical margins chosen for modelling reasons (a domain's
``edge_buffer``, a map's ``DELTAPMIN``) are a separate thing and stay where they are.
"""

import numpy as np

from ..core.jit import jit

EDGE_RTOL = 1e-12
"""Relative tolerance of an edge in physical coordinates."""

EDGE_ATOL = 1e-12
"""Absolute tolerance of an edge in physical coordinates (dominates for edges at or near zero,
such as ``e >= 0``). Must exceed the tolerance of any root-finder used to compute an edge
(currently ``1e-13``)."""

GRID_ATOL = 1e-10
"""Absolute tolerance of a unit-cube grid edge, valid once a map has snapped its singular
arguments (see the module docstring). Grid coordinates are ``O(1)``, so this is a few orders of
magnitude above :data:`EDGE_ATOL` to absorb the conditioning of the maps."""

OUTER_EDGE_MARGIN = 1e-3
"""How far (in grid units) a backward integration may step beyond an outer grid edge, when no fallback
is defined: within this margin a flux is evaluated at the edge (the coordinate clamped onto it) rather than
failing. This lets the step that crosses the outer edge complete, so that the backward boundary event can
locate the crossing on the step's dense output."""


# Scalar helpers come in two flavours with identical semantics: a plain-Python one for Python
# callers (calling a numba dispatcher from Python costs several times a bare comparison, and some
# of these sit on the ODE solver's per-step path) and a ``_jit`` one for use inside numba kernels.


def edge_tol(bound):
    """The tolerance of an edge at ``bound`` (physical coordinates)."""
    return EDGE_ATOL + EDGE_RTOL * abs(bound)


def within(value, lo, hi):
    """Scalar ``lo <= value <= hi``, with each edge widened by its :func:`edge_tol`.
    ``nan`` is never within."""
    # edge_tol inlined: this sits on the per-step path when bounds are checked every step
    return (
        lo - EDGE_ATOL - EDGE_RTOL * abs(lo)
        <= value
        <= hi + EDGE_ATOL + EDGE_RTOL * abs(hi)
    )


edge_tol_jit = jit(edge_tol)
within_jit = jit(within)


def within_array(values, lo, hi, xp=np):
    """Elementwise :func:`within` for arrays (``lo``/``hi`` may be scalars or broadcastable)."""
    values = xp.asarray(values)
    lo_tol = EDGE_ATOL + EDGE_RTOL * xp.abs(lo)
    hi_tol = EDGE_ATOL + EDGE_RTOL * xp.abs(hi)
    return (values >= lo - lo_tol) & (values <= hi + hi_tol)


@jit
def within_grid_jit(value, lo=0.0, hi=1.0):
    """Scalar unit-cube edge test for numba kernels, ``lo - GRID_ATOL <= value <= hi + GRID_ATOL``."""
    return (value >= lo - GRID_ATOL) and (value <= hi + GRID_ATOL)


def within_grid_array(values, lo=0.0, hi=1.0, xp=np):
    """Elementwise :func:`within_grid_jit`; ``nan`` is never within."""
    values = xp.asarray(values)
    return (values >= lo - GRID_ATOL) & (values <= hi + GRID_ATOL)


def is_close(value, target, xp=np):
    """Elementwise ``value == target`` up to the edge tolerance of ``target``."""
    return xp.abs(xp.asarray(value) - target) <= EDGE_ATOL + EDGE_RTOL * xp.abs(target)


@jit
def snap_to(c, target, tol):
    """``target`` where ``|c - target| <= tol`` (on either side), else ``c``. Works on scalars and
    arrays (also under numba).

    Apply to a quantity that equals ``target`` at an edge where the function taking it is
    singular (e.g. ``acos`` near ``-1``), with ``tol`` the physical edge tolerance propagated
    into ``c``: points that are on the edge within tolerance then map exactly onto it."""
    return c + (target - c) * (np.abs(c - target) <= tol)


@jit
def snap_to_zero(c, tol):
    """``0`` where ``|c| <= tol``, else ``c``. Works on scalars and arrays (also under numba).

    Apply to a quantity that vanishes at an edge *before* taking a fractional power of it, with
    ``tol`` the physical edge tolerance propagated into ``c``."""
    return c * (np.abs(c) > tol)


@jit
def snap_into(c, lo, hi, tol):
    """Clip ``c`` onto ``[lo, hi]`` where it lies outside by at most ``tol``; values further
    outside are left untouched, so a genuinely out-of-range input still fails downstream.

    Apply to the argument of a function defined only on ``[lo, hi]`` (``acos``, ``sqrt``, a
    fractional power) that reaches an end of that range at an edge. Works on scalars and arrays
    (also under numba)."""
    below = (c < lo) & (c >= lo - tol)
    above = (c > hi) & (c <= hi + tol)
    return c + (lo - c) * below + (hi - c) * above


def clamp_within(value, lo, hi):
    """Scalar: ``lo`` (``hi``) if ``value`` lies below ``lo`` (above ``hi``) by no more than the
    edge's :func:`edge_tol`, else ``value`` unchanged."""
    if value < lo and value >= lo - EDGE_ATOL - EDGE_RTOL * abs(lo):
        return type(value)(lo) if isinstance(value, (float, np.floating)) else lo
    if value > hi and value <= hi + EDGE_ATOL + EDGE_RTOL * abs(hi):
        return type(value)(hi) if isinstance(value, (float, np.floating)) else hi
    return value


def clamp_within_array(values, lo, hi, xp=np):
    """Elementwise :func:`clamp_within` for arrays."""
    values = xp.asarray(values)
    below = (values < lo) & (values >= lo - (EDGE_ATOL + EDGE_RTOL * xp.abs(lo)))
    above = (values > hi) & (values <= hi + (EDGE_ATOL + EDGE_RTOL * xp.abs(hi)))
    return xp.where(below, lo, xp.where(above, hi, values)).astype(
        values.dtype, copy=False
    )


def snap_to_allowed(value, allowed):
    """Scalar: the member of ``allowed`` that ``value`` :func:`is_close` to, else ``value``."""
    for a in allowed:
        if abs(value - a) <= EDGE_ATOL + EDGE_RTOL * abs(a):
            return type(value)(a) if isinstance(value, (float, np.floating)) else a
    return value


def snap_to_allowed_array(values, allowed, xp=np):
    """Elementwise :func:`snap_to_allowed` for arrays."""
    values = xp.asarray(values)
    out = values
    for a in allowed:
        out = xp.where(is_close(values, a, xp=xp), a, out)
    return out.astype(values.dtype, copy=False)
