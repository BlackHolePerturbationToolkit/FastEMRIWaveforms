"""Kerr geodesic quantities (`few.trajectory.geodesic`), against closed forms and reference
values from the KerrGeodesics Mathematica package."""

import numpy as np
import pytest

from few.trajectory.geodesic import (
    ELQ_to_pex,
    Y_to_x,
    get_fundamental_frequencies,
    get_kerr_geo_constants_of_motion,
    get_separatrix,
    x_to_Y,
)

GENERIC = [
    (0.9, 10.0, 0.3, 0.5),
    (-0.7, 12.0, 0.5, 0.9),
    (0.5, 15.0, 0.1, -0.3),
    (0.99, 4.0, 0.2, 1.0),
]


def _bardeen_isco(a):
    z1 = 1 + (1 - a**2) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = np.sqrt(3 * a**2 + z1**2)
    return 3 + z2 - np.sign(a) * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


@pytest.mark.parametrize("e, x", [(0.0, 1.0), (0.5, 0.5), (0.8, -1.0)])
def test_schwarzschild_separatrix(e, x):
    assert get_separatrix(0.0, e, x) == pytest.approx(6 + 2 * e, abs=1e-13)


@pytest.mark.parametrize("a", [0.3, 0.9, 0.99])
@pytest.mark.parametrize("x", [1.0, -1.0])
def test_circular_equatorial_separatrix_is_the_isco(a, x):
    assert get_separatrix(a, 0.0, x) == pytest.approx(_bardeen_isco(a * x), abs=1e-12)


def test_separatrix_reference_values():
    assert get_separatrix(0.9, 0.3, 0.5) == pytest.approx(4.100908189793339, abs=1e-13)
    assert get_separatrix(0.9, 0.2, 1.0) == pytest.approx(2.5007620045187697, abs=1e-13)


def test_fundamental_frequency_reference_values():
    np.testing.assert_allclose(
        get_fundamental_frequencies(0.9, 10.0, 0.3, 0.5),
        (0.028478026708595002, 0.027032450748133277, 0.020053165349083846),
        rtol=0,
        atol=1e-13,
    )


@pytest.mark.parametrize("a", [0.0, 0.6, -0.6])
def test_circular_equatorial_frequencies(a):
    p = np.linspace(8.0, 20.0, 5)
    omega_phi, omega_theta, omega_r = get_fundamental_frequencies(
        a, p, np.zeros_like(p), np.ones_like(p)
    )
    np.testing.assert_allclose(omega_phi, 1 / (p**1.5 + a), rtol=1e-12)
    if a == 0.0:
        np.testing.assert_allclose(omega_theta, omega_phi, rtol=1e-12)
        np.testing.assert_allclose(omega_r, omega_phi * np.sqrt(1 - 6 / p), rtol=1e-12)


def test_frequencies_vectorise():
    a, p, e, x = map(np.array, zip(*GENERIC))
    vectorised = np.array(get_fundamental_frequencies(a, p, e, x))
    pointwise = np.array([get_fundamental_frequencies(*args) for args in GENERIC]).T
    np.testing.assert_allclose(vectorised, pointwise, rtol=1e-14)


def test_schwarzschild_constants_of_motion():
    p, e = np.linspace(8.0, 20.0, 5), np.linspace(0.0, 0.6, 5)
    E, L, Q = get_kerr_geo_constants_of_motion(0.0, p, e, np.ones_like(p))
    np.testing.assert_allclose(
        E**2, ((p - 2) ** 2 - 4 * e**2) / (p * (p - 3 - e**2)), rtol=1e-13
    )
    np.testing.assert_allclose(L**2, p**2 / (p - 3 - e**2), rtol=1e-13)
    np.testing.assert_allclose(Q, 0.0, atol=1e-13)


@pytest.mark.parametrize("a, p, e, x", GENERIC)
def test_constants_of_motion_round_trip(a, p, e, x):
    np.testing.assert_allclose(
        ELQ_to_pex(a, *get_kerr_geo_constants_of_motion(a, p, e, x)),
        (p, e, x),
        atol=1e-10,
    )


# (a, x) -> (-a, -x) is the same orbit about a reversed z axis: Omega_phi and L change sign,
# everything else is unchanged.


@pytest.mark.parametrize("a, p, e, x", GENERIC)
def test_separatrix_under_spin_axis_reversal(a, p, e, x):
    assert get_separatrix(-a, e, -x) == pytest.approx(
        get_separatrix(a, e, x), rel=1e-13
    )


@pytest.mark.parametrize("a, p, e, x", GENERIC)
def test_frequencies_under_spin_axis_reversal(a, p, e, x):
    expected = np.array(get_fundamental_frequencies(a, p, e, x)) * [-1, 1, 1]
    np.testing.assert_allclose(
        get_fundamental_frequencies(-a, p, e, -x), expected, rtol=1e-13
    )


@pytest.mark.parametrize("a, p, e, x", GENERIC)
def test_constants_of_motion_under_spin_axis_reversal(a, p, e, x):
    expected = np.array(get_kerr_geo_constants_of_motion(a, p, e, x)) * [1, -1, 1]
    np.testing.assert_allclose(
        get_kerr_geo_constants_of_motion(-a, p, e, -x), expected, rtol=1e-13, atol=1e-15
    )


# Y_to_x inverts x_to_Y. The retrograde cases (a * x < 0) need the larger root for E^2.


@pytest.mark.parametrize("a", [0.0, 0.3, 0.9, 0.998, -0.7])
@pytest.mark.parametrize("e", [0.0, 1e-8, 0.3, 0.7])
@pytest.mark.parametrize("x", [-0.99, -0.5, -0.05, 0.05, 0.5, 0.99])
def test_Y_to_x_inverts_x_to_Y(a, e, x):
    p = get_separatrix(a, e, x) + 2.0
    assert Y_to_x(a, p, e, x_to_Y(a, p, e, x)) == pytest.approx(x, abs=1e-13)


def test_Y_to_x_inverts_x_to_Y_for_arrays():
    num = 9
    a = np.full(num, 0.9)
    p = np.linspace(11.0, 20.0, num)
    e = np.linspace(0.0, 0.6, num)
    x = np.linspace(-0.95, 0.95, num)
    np.testing.assert_allclose(Y_to_x(a, p, e, x_to_Y(a, p, e, x)), x, atol=1e-13)


def test_ELQ_to_pex_broadcasts_scalar_inputs():
    E, L, _ = get_kerr_geo_constants_of_motion(0.8, 12.0, 0.4, 1.0)
    p, e, x = ELQ_to_pex(0.8, np.full(5, E), np.full(5, L), 0.0)
    np.testing.assert_allclose(p, 12.0)
    np.testing.assert_allclose(e, 0.4, atol=1e-10)
    np.testing.assert_allclose(x, 1.0)
