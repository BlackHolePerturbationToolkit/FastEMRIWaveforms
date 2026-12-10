"""Spin-weighted spherical harmonics, against closed forms and reference values."""

import numpy as np
import pytest

from few.numerics.harmonics import Yslm

THETA = np.linspace(0.1, 3.0, 7)
PHI = np.linspace(-2.0, 2.0, 7)


def test_l2_harmonics_match_closed_forms():
    c = np.cos(THETA)
    norm = np.sqrt(5 / (64 * np.pi))
    expected = {
        2: norm * (1 + c) ** 2,
        1: 2 * norm * np.sin(THETA) * (1 + c),
        0: np.sqrt(15 / (32 * np.pi)) * np.sin(THETA) ** 2,
        -1: 2 * norm * np.sin(THETA) * (1 - c),
        -2: norm * (1 - c) ** 2,
    }
    for m, modulus in expected.items():
        values = np.array([Yslm(-2, 2, m, t, p) for t, p in zip(THETA, PHI)])
        np.testing.assert_allclose(values, modulus * np.exp(1j * m * PHI), atol=1e-14)


def test_reference_values():
    np.testing.assert_allclose(
        Yslm(-2, 2, 2, 1.0, 0.3), 0.30878955111651396 + 0.2112542979501157j, rtol=1e-13
    )
    np.testing.assert_allclose(
        Yslm(-2, 4, -3, 2.0, 0.1),
        0.11564282752815112 - 0.03577251856181077j,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        Yslm(-2, 5, 2, 1.0, 0.3),
        -0.12267424266796564 - 0.08392596484459626j,
        rtol=1e-13,
    )


def test_array_inputs_match_scalar_calls():
    l = np.array([2, 3, 4, 7])
    m = np.array([2, -1, 0, -7])
    values = Yslm(-2, l, m, 0.4, 0.7)
    expected = [Yslm(-2, int(li), int(mi), 0.4, 0.7) for li, mi in zip(l, m)]
    np.testing.assert_allclose(values, expected, rtol=1e-14)


def test_poles_and_large_l_against_reference_values():
    """Values from the ``spherical`` package (v1.0.18), from which the recursion is vendored."""
    np.testing.assert_allclose(
        Yslm(-2, 2, 2, 0.0, 0.3),
        0.5206077828900294 + 0.35616694698422946j,
        rtol=1e-13,
    )
    np.testing.assert_allclose(Yslm(-2, 3, -1, np.pi, -1.2), 0.0, atol=1e-15)
    np.testing.assert_allclose(
        Yslm(-2, 40, 17, 1.3, 0.4),
        0.2914769817640796 + 0.16565802160443893j,
        rtol=1e-12,
    )


@pytest.mark.parametrize("l, m", [(2, 2), (3, -1), (5, 4), (8, 0)])
def test_reflection_symmetry(l, m):
    """-2Y_lm(pi - theta, phi) = (-1)^l conj(-2Y_l,-m(theta, phi))."""
    for t, p in zip(THETA, PHI):
        lhs = Yslm(-2, l, m, np.pi - t, p)
        rhs = (-1) ** l * np.conj(Yslm(-2, l, -m, t, p))
        np.testing.assert_allclose(lhs, rhs, atol=1e-13)
