"""The B-spline evaluators hand their coefficients to the kernels as a flat array. That array
must be a view of `coeff`, not a copy: for the amplitude models the coefficients are several GB
(a copy doubles KerrEccentricInterpAmplitude from ~4.9 GB to ~9.6 GB)."""

import numpy as np


def test_contiguous_flat_view_shares_memory():
    from few.interpolate.bsplines import _contiguous_with_flat_view

    fortran = np.asfortranarray(np.arange(24.0).reshape(2, 3, 4))
    coeff, flat = _contiguous_with_flat_view(np, fortran)
    assert coeff.flags.c_contiguous
    assert np.shares_memory(coeff, flat)
    assert np.array_equal(flat, fortran.flatten())


def test_evaluator_flat_coefficients_are_a_view():
    from few.interpolate.bsplines import StackedCubicBSplineEvaluator

    nc, ns = 8, 3
    knots = np.concatenate([np.zeros(3), np.linspace(0.0, 1.0, nc - 2), np.ones(3)])
    coefficients = np.random.default_rng(0).standard_normal((ns, 2, nc))
    ev = StackedCubicBSplineEvaluator(knots, coefficients, force_backend="cpu")
    assert np.shares_memory(ev.coeff, ev.coeff_flatten)
    assert np.array_equal(ev.coeff_flatten, coefficients.flatten())
