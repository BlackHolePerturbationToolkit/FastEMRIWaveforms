"""The cubic spline interpolant (`few.interpolate.piecewise`) and the B-spline evaluators
(`few.interpolate.bsplines`)."""

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator, make_interp_spline

from few.interpolate.bsplines import (
    StackedCubicBSplineEvaluator,
    StackedUniformBicubicBSplineEvaluator,
    StackedUniformCubicBSplineEvaluator,
    _contiguous_with_flat_view,
    build_1d_interp_coeffs,
    build_2d_interp_coeffs,
)
from few.interpolate.piecewise import MIN_SPLINE_KNOTS, StackedCubicSplineInterpolant

from ..helpers import to_host


def _spline(t, y):
    return StackedCubicSplineInterpolant(t, y, force_backend="cpu")


# --- StackedCubicSplineInterpolant --------------------------------------------------------


def test_cubic_polynomials_and_their_derivatives_are_exact():
    t = np.cumsum(np.linspace(0.05, 0.1, 40))  # non-uniform knots
    spl = _spline(t, t**3 - 2 * t)
    tn = np.linspace(t[0], t[-1], 77)[1:-1]
    for order, exact in enumerate([tn**3 - 2 * tn, 3 * tn**2 - 2, 6 * tn]):
        np.testing.assert_allclose(
            to_host(spl(tn, deriv_order=order)).ravel(), exact, atol=1e-11
        )


def test_smooth_functions_converge_at_fourth_order():
    errors = []
    for n in (20, 40, 80):
        t = np.linspace(0, 3, n)
        tn = np.linspace(0.01, 2.99, 300)
        errors.append(
            np.abs(to_host(_spline(t, np.sin(t))(tn)).ravel() - np.sin(tn)).max()
        )
    assert np.all(np.log2(np.array(errors[:-1]) / errors[1:]) > 3.5)


def test_stacked_rows_are_independent():
    t = np.linspace(0, 1, 10)
    y = np.vstack([np.sin(t), np.cos(t), t**2])
    tn = np.linspace(0, 1, 33)
    stacked = to_host(_spline(t, y)(tn)).reshape(3, -1)
    for row, values in zip(stacked, y):
        np.testing.assert_allclose(
            row, to_host(_spline(t, values)(tn)).ravel(), rtol=1e-14
        )


def _fit_backends():
    from few.core.globals import has_backend

    return ["cpu"] + (["gpu"] if has_backend("gpu") else [])


def _physically_scaled_values(seed=3):
    """Mode-amplitude-like rows on knots spanning four years in seconds: oscillating, slowly
    varying and all-zero rows, with peak magnitudes from 1e-27 to 1e-21 (as for the amplitudes of
    a source at ~1 Gpc). Unnormalised, the cubic coefficients of these rows are far below
    float32's smallest normal number (~1.2e-38)."""
    rng = np.random.default_rng(seed)
    duration = 4 * 3.15581e7
    t = np.sort(np.concatenate([[0.0, duration], rng.uniform(0.0, duration, 48)]))
    s = t / duration
    n = 64
    peak = 10.0 ** rng.uniform(-27, -21, (n, 1))
    freq = rng.uniform(0.5, 4.0, (n, 1))
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    y = peak * (np.cos(2 * np.pi * freq * s + phase) + 0.5 * s**2)
    # slowly varying rows: knot-to-knot differences are ~1e-4 of the values
    y[: n // 4] = peak[: n // 4] * (1.0 + 1e-3 * np.sin(2 * np.pi * freq[: n // 4] * s))
    y[-1] = 0.0
    return t, y


@pytest.mark.parametrize("backend", _fit_backends())
def test_single_precision_fit_matches_double_on_physical_scales(backend):
    from few.core.globals import get_backend

    xp = get_backend(backend).xp
    t, y = _physically_scaled_values()
    fits = {
        precision: StackedCubicSplineInterpolant(
            xp.asarray(t), xp.asarray(y), precision=precision, force_backend=backend
        )
        for precision in ("double", "single")
    }
    # the knot values are stored unchanged
    np.testing.assert_array_equal(to_host(fits["single"].y), y)

    tn = np.sort(
        np.concatenate([t, 0.5 * (t[1:] + t[:-1]), np.linspace(t[0], t[-1], 997)])
    )
    values = {p: to_host(f(xp.asarray(tn))) for p, f in fits.items()}
    peak = np.abs(y).max(axis=1, keepdims=True)
    error = np.abs(values["single"] - values["double"])
    assert np.all(np.isfinite(values["single"]))
    assert np.all(error <= 1e-6 * peak)
    assert np.all(error[-1] == 0)  # the zero row
    # the single fit is not merely the double one: it is computed in float32
    assert np.any(error > 0)


@pytest.mark.parametrize("precision", ["double", "single"])
@pytest.mark.parametrize("backend", _fit_backends())
def test_no_interpolants(backend, precision):
    from few.core.globals import get_backend

    xp = get_backend(backend).xp
    spl = StackedCubicSplineInterpolant(
        xp.linspace(0, 1, 10),
        xp.zeros((0, 10)),
        precision=precision,
        force_backend=backend,
    )
    assert spl.ninterps == 0 and spl.interp_array.size == 0


def test_single_precision_fit_of_short_input_is_double():
    t = np.linspace(0, 1e7, MIN_SPLINE_KNOTS - 1)
    y = 1e-22 * np.vstack([np.sin(t / 3e6), np.cos(t / 3e6)])
    single = StackedCubicSplineInterpolant(
        t, y, precision="single", force_backend="cpu"
    )
    np.testing.assert_array_equal(single.interp_array, _spline(t, y).interp_array)


def test_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="precision"):
        StackedCubicSplineInterpolant(
            np.linspace(0, 1, 10), np.zeros(10), precision="half", force_backend="cpu"
        )


@pytest.mark.parametrize("deriv_order", [0, 1, 2, 3])
@pytest.mark.parametrize("tnew_ndim", [1, 2])
def test_shared_grid_matches_one_grid_per_row(deriv_order, tnew_ndim):
    # a 1D t takes a single search for all rows; a 2D t searches row by row
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.1, 1.0, 25))
    y = rng.normal(size=(7, t.size))
    shared = _spline(t, y)
    per_row = _spline(np.tile(t, (7, 1)), y)
    assert shared.shared_t and not per_row.shared_t

    # knots (including both ends), points between them and, for the spline itself, points
    # outside the range, which are filled with edge values
    tn = np.concatenate([t, rng.uniform(t[0], t[-1], 50)])
    if deriv_order == 0:
        tn = np.concatenate([tn, [t[0] - 1.0, t[-1] + 1.0]])
    if tnew_ndim == 2:
        tn = rng.permuted(np.tile(tn, (7, 1)), axis=1)

    np.testing.assert_array_equal(
        to_host(shared(tn, deriv_order=deriv_order)),
        to_host(per_row(tn, deriv_order=deriv_order)),
    )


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
def test_short_inputs_interpolate_their_knots(length):
    """Inputs too short for the banded solve use a polynomial fallback."""
    t = np.cumsum(np.linspace(1.0, 2.0, length))
    y = np.vstack([np.sin(t), np.cos(t)])
    np.testing.assert_allclose(to_host(_spline(t, y)(t[:-1])).reshape(2, -1), y[:, :-1])


@pytest.mark.parametrize("length", [2, 3, 4, 5, 8])
def test_decreasing_knots_are_accepted(length):
    """Backwards-integrated trajectories have strictly decreasing knots."""
    t = -np.cumsum(np.linspace(1.0, 2.0, length))
    _spline(t, np.vstack([np.sin(t), np.cos(t)]))


# --- B-spline evaluators ------------------------------------------------------------------


def test_uniform_cubic_bspline_matches_scipy():
    x = np.linspace(0, 2, 21)
    y = np.stack([np.exp(1j * k * x) * (1 + x**2) for k in (1, 2, 3)])
    evaluator = StackedUniformCubicBSplineEvaluator(
        x, build_1d_interp_coeffs(x, y), force_backend="cpu"
    )
    np.testing.assert_allclose(to_host(evaluator(x)), y.T, atol=1e-14)
    xn = np.linspace(0.01, 1.99, 50)
    np.testing.assert_allclose(
        to_host(evaluator(xn)), make_interp_spline(x, y.T, k=3)(xn), atol=1e-14
    )


def test_uniform_bicubic_bspline_matches_scipy():
    x1, x2 = np.linspace(0, 2, 21), np.linspace(0, 1, 15)
    X1, X2 = np.meshgrid(x1, x2, indexing="ij")
    y = np.stack([np.exp(1j * (X1 + k * X2)) for k in (1, 2)])
    evaluator = StackedUniformBicubicBSplineEvaluator(
        x1, x2, build_2d_interp_coeffs(x1, x2, y), force_backend="cpu"
    )
    rng = np.random.default_rng(0)
    p1, p2 = rng.uniform(0, 2, 30), rng.uniform(0, 1, 30)
    reference = np.stack(
        [
            RegularGridInterpolator((x1, x2), yi, method="cubic")(np.c_[p1, p2])
            for yi in y
        ]
    )
    np.testing.assert_allclose(to_host(evaluator(p1, p2)), reference.T, atol=1e-14)


def test_contiguous_flat_view_shares_memory():
    """The evaluators hand the kernels a flat view of the coefficients, which must not be a copy:
    for the amplitude models these are several GB."""
    fortran = np.asfortranarray(np.arange(24.0).reshape(2, 3, 4))
    coeff, flat = _contiguous_with_flat_view(np, fortran)
    assert coeff.flags.c_contiguous
    assert np.shares_memory(coeff, flat)
    assert np.array_equal(flat, fortran.flatten())


def test_evaluator_flat_coefficients_are_a_view():
    nc, ns = 8, 3
    knots = np.concatenate([np.zeros(3), np.linspace(0.0, 1.0, nc - 2), np.ones(3)])
    coefficients = np.random.default_rng(0).standard_normal((ns, 2, nc))
    ev = StackedCubicBSplineEvaluator(knots, coefficients, force_backend="cpu")
    assert np.shares_memory(ev.coeff, ev.coeff_flatten)
    assert np.array_equal(ev.coeff_flatten, coefficients.flatten())
