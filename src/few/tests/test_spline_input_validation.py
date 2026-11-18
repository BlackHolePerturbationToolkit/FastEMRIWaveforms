"""Input validation for `few.interpolate.piecewise.StackedCubicSplineInterpolant`."""

import numpy as np
import pytest

from few.interpolate.piecewise import StackedCubicSplineInterpolant


def _spline(t, y):
    return StackedCubicSplineInterpolant(t, y, force_backend="cpu")


@pytest.mark.parametrize(
    "t",
    [
        np.array([0.0, 1.0, 1.0, 2.0, 3.0, 4.0]),  # repeated knot
        np.array([0.0, 1.0, 3.0, 2.0, 4.0, 5.0]),  # out-of-order knot
        np.array([5.0, 4.0, 4.0, 2.0, 1.0, 0.0]),  # repeated knot in a decreasing row
        np.array([0.0, 1.0, np.nan, 3.0, 4.0, 5.0]),  # NaN knot
        np.array([0.0, 0.0, 1.0]),  # repeated knot, short-input fallback path
    ],
)
def test_non_monotonic_knots_are_rejected(t):
    with pytest.raises(ValueError, match="strictly monotonic"):
        _spline(t, np.sin(np.arange(len(t), dtype=float)))


def test_non_monotonic_knots_are_rejected_in_any_row_of_2d_t():
    t = np.tile(np.arange(6.0), (3, 1))
    t[1, 3] = t[1, 2]
    with pytest.raises(ValueError, match="strictly monotonic"):
        _spline(t, np.ones_like(t))


def test_complex_values_are_rejected():
    t = np.arange(6.0)
    with pytest.raises(TypeError, match="real-valued"):
        _spline(t, np.exp(1j * t))


@pytest.mark.parametrize("length", [2, 3, 4, 5, 8])
def test_valid_input_is_accepted(length):
    t = np.cumsum(np.linspace(1.0, 2.0, length))
    y = np.vstack([np.sin(t), np.cos(t)])
    spl = _spline(t, y)
    assert np.allclose(spl(t[:-1]).reshape(2, -1), y[:, :-1])


@pytest.mark.parametrize("length", [2, 3, 4, 5, 8])
def test_decreasing_knots_are_accepted(length):
    """Backwards-integrated trajectories have strictly decreasing knots."""
    t = -np.cumsum(np.linspace(1.0, 2.0, length))
    y = np.vstack([np.sin(t), np.cos(t)])
    _spline(t, y)
