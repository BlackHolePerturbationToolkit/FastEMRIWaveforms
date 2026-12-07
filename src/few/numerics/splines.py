"""Plumbing for evaluating :mod:`multispline` splines from JIT-compiled code."""

import numpy as np
from multispline.numba import bicubic_eval_d, cubic_eval_d, tricubic_eval_d

from ..core.jit import jit

__all__ = [
    "pack_cubic_spline",
    "pack_bicubic_spline",
    "pack_tricubic_spline",
    "cubic_eval",
    "cubic_deriv",
    "bicubic_eval",
    "tricubic_eval",
]


def pack_cubic_spline(spline) -> tuple:
    """Pack a :class:`multispline.spline.CubicSpline` into a tuple for :func:`cubic_eval`.

    Arguments:
        spline: The spline to pack.

    Returns:
        Tuple of ``(coefficients, x0, dx, nx)``.
    """
    return (
        np.ascontiguousarray(spline.coefficients, dtype=np.float64),
        float(spline.x0),
        float(spline.dx),
        int(spline.nx),
    )


def pack_bicubic_spline(spline) -> tuple:
    """Pack a :class:`multispline.spline.BicubicSpline` into a tuple for :func:`bicubic_eval`.

    Arguments:
        spline: The spline to pack.

    Returns:
        Tuple of ``(coefficients, x0, dx, nx, y0, dy, ny)``.
    """
    return (
        np.ascontiguousarray(spline.coefficients, dtype=np.float64),
        float(spline.x0),
        float(spline.dx),
        int(spline.nx),
        float(spline.y0),
        float(spline.dy),
        int(spline.ny),
    )


def pack_tricubic_spline(spline) -> tuple:
    """Pack a :class:`multispline.spline.TricubicSpline` into a tuple for :func:`tricubic_eval`.

    ``TricubicSpline.coefficients`` flattens the last grid axis together with the polynomial
    orders; it is reshaped here to the ``(nx, ny, nz, 4, 4, 4)`` layout that
    :func:`multispline.numba.tricubic_eval_d` indexes, matching ``TricubicSpline.to_numba``.

    Arguments:
        spline: The spline to pack.

    Returns:
        Tuple of ``(coefficients, x0, dx, nx, y0, dy, ny, z0, dz, nz)``.
    """
    nx, ny, nz = int(spline.nx), int(spline.ny), int(spline.nz)
    return (
        np.ascontiguousarray(spline.coefficients, dtype=np.float64).reshape(
            nx, ny, nz, 4, 4, 4
        ),
        float(spline.x0),
        float(spline.dx),
        nx,
        float(spline.y0),
        float(spline.dy),
        ny,
        float(spline.z0),
        float(spline.dz),
        nz,
    )


@jit(inline="always")
def cubic_eval(spline, x):
    """Evaluate a packed cubic spline at ``x``.

    Arguments:
        spline: Tuple produced by :func:`pack_cubic_spline`.
        x: Evaluation point.

    Returns:
        The interpolated value.
    """
    coeffs, x0, dx, nx = spline
    return cubic_eval_d(coeffs, x0, dx, nx, x, 0)


@jit(inline="always")
def cubic_deriv(spline, x):
    """Evaluate the first derivative of a packed cubic spline at ``x``.

    Arguments:
        spline: Tuple produced by :func:`pack_cubic_spline`.
        x: Evaluation point.

    Returns:
        The derivative of the interpolant with respect to ``x``.
    """
    coeffs, x0, dx, nx = spline
    return cubic_eval_d(coeffs, x0, dx, nx, x, 1)


@jit(inline="always")
def bicubic_eval(spline, x, y):
    """Evaluate a packed bicubic spline at ``(x, y)``.

    Arguments:
        spline: Tuple produced by :func:`pack_bicubic_spline`.
        x: Evaluation point in the first dimension.
        y: Evaluation point in the second dimension.

    Returns:
        The interpolated value.
    """
    coeffs, x0, dx, nx, y0, dy, ny = spline
    return bicubic_eval_d(coeffs, x0, dx, nx, y0, dy, ny, x, y, 0, 0)


@jit(inline="always")
def tricubic_eval(spline, x, y, z):
    """Evaluate a packed tricubic spline at ``(x, y, z)``.

    Arguments:
        spline: Tuple produced by :func:`pack_tricubic_spline`.
        x: Evaluation point in the first dimension.
        y: Evaluation point in the second dimension.
        z: Evaluation point in the third dimension.

    Returns:
        The interpolated value.
    """
    coeffs, x0, dx, nx, y0, dy, ny, z0, dz, nz = spline
    return tricubic_eval_d(coeffs, x0, dx, nx, y0, dy, ny, z0, dz, nz, x, y, z, 0, 0, 0)
