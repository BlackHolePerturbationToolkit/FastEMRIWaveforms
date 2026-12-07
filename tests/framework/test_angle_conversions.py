"""Tests for the Boyer-Lindquist <-> Mino <-> Darwin phase conversions (`few.trajectory.conversions`)."""

import itertools

import numpy as np
import pytest

from few.trajectory.conversions import (
    PolarDarwinPhaseToMinoPhase,
    PolarMinoPhaseToDarwinPhase,
    RadialDarwinPhaseToMinoPhase,
    RadialMinoPhaseToDarwinPhase,
    boyer_lindquist_phases_to_darwin_phases,
    darwin_phases_to_boyer_lindquist_phases,
)
from few.trajectory.geodesic import _KerrGeoConstantsOfMotion_kernel_inner

ORBITS = [
    (0.9, 10.0, 0.3, 0.7),
    (0.5, 8.0, 0.6, -0.5),
    (0.9, 20.0, 0.9, 0.3),
    (0.99, 30.0, 0.95, 0.8),
    (0.5, 15.0, 0.95, -0.9),
    (0.0, 10.0, 0.5, 0.5),
    (0.9, 10.0, 0.3, 1.0),
    (0.9, 10.0, 0.3, -1.0),
    (0.9, 10.0, 0.0, 0.5),
]

# includes the radial/polar turning points and small negative phases
PHASES = [0.0, -1e-12, np.pi, 2 * np.pi, 0.5, -0.5, 3.0, 1234.5]


def _wrap(d):
    return (np.asarray(d) + np.pi) % (2 * np.pi) - np.pi


def _bl_to_darwin(a, p, e, x, Phi_phi, Phi_theta, Phi_r):
    out = boyer_lindquist_phases_to_darwin_phases(
        *(np.array([v], dtype=float) for v in (a, p, e, x, Phi_phi, Phi_theta, Phi_r))
    )
    return np.array([v[0] for v in out])


@pytest.mark.parametrize("a, p, e, x", ORBITS)
def test_bl_darwin_round_trip(a, p, e, x):
    for Phi_r, Phi_theta in itertools.product(PHASES, PHASES):
        darwin = _bl_to_darwin(a, p, e, x, 0.3, Phi_theta, Phi_r)
        assert np.all(np.isfinite(darwin)), (Phi_r, Phi_theta, darwin)

        back = darwin_phases_to_boyer_lindquist_phases(a, p, e, x, *darwin)
        err = np.abs(_wrap(np.array(back) - [0.3, Phi_theta, Phi_r]))
        if x * x == 1:
            err[1] = 0.0  # Phi_theta is not meaningful for equatorial orbits
        assert err.max() < 1e-10, (Phi_r, Phi_theta, err)


@pytest.mark.parametrize("a, p, e, x", [o for o in ORBITS if o[2] > 0])
def test_radial_turning_points_are_exact(a, p, e, x):
    En, L, Q = _KerrGeoConstantsOfMotion_kernel_inner(a, p, e, x)
    for k in range(-2, 3):
        q = k * np.pi
        assert RadialMinoPhaseToDarwinPhase(a, p, e, En, Q, q) == pytest.approx(
            q, abs=1e-12
        )
        assert RadialDarwinPhaseToMinoPhase(a, p, e, x, En, Q, q) == pytest.approx(
            q, abs=1e-12
        )


@pytest.mark.parametrize("a, p, e, x", [o for o in ORBITS if o[3] ** 2 < 1])
def test_polar_turning_points_are_exact(a, p, e, x):
    En, L, Q = _KerrGeoConstantsOfMotion_kernel_inner(a, p, e, x)
    for k in range(-2, 3):
        q = k * np.pi
        assert PolarMinoPhaseToDarwinPhase(a, x, En, L, Q, q) == pytest.approx(
            q, abs=1e-12
        )
        assert PolarDarwinPhaseToMinoPhase(a, x, En, L, Q, q) == pytest.approx(
            q, abs=1e-12
        )


@pytest.mark.parametrize("a, p, e, x", [o for o in ORBITS if o[2] > 0])
def test_mino_darwin_continuous_through_zero(a, p, e, x):
    """Small negative Mino phases map to small negative Darwin phases (no 2 pi jumps)."""
    En, L, Q = _KerrGeoConstantsOfMotion_kernel_inner(a, p, e, x)
    for q in [-1e-3, -1e-12, 1e-12, 1e-3]:
        psi = RadialMinoPhaseToDarwinPhase(a, p, e, En, Q, q)
        assert abs(psi) < 1e-2 and np.sign(psi) == np.sign(q)
        assert RadialDarwinPhaseToMinoPhase(a, p, e, x, En, Q, psi) == pytest.approx(
            q, abs=1e-15
        )


def test_bl_to_darwin_at_turning_point_is_finite():
    n = np.ones(3)
    psi, chi, phi = boyer_lindquist_phases_to_darwin_phases(
        np.array([0.8, 0.9, 0.0]),
        np.array([10.0, 12.0, 10.0]),
        np.array([0.3, 0.8, 0.4]),
        np.array([1.0, 0.5, -1.0]),
        0 * n,
        0 * n,
        0 * n,
    )
    assert np.all(np.isfinite([psi, chi, phi]))
    np.testing.assert_allclose(psi, 0.0, atol=1e-12)
    np.testing.assert_allclose(chi, 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "bad_index, bad_value, match",
    [
        (1, np.full(2, 10.0), "same length"),  # p shorter than Phi_phi
        (6, np.zeros(4), "same length"),  # Phi_r longer than Phi_phi
        (0, np.full((3, 1), 0.9), "1-D"),
        (2, 0.3, "1-D"),  # scalar
    ],
)
def test_bl_to_darwin_rejects_mismatched_inputs(bad_index, bad_value, match):
    inputs = [np.full(3, v) for v in (0.9, 10.0, 0.3, 0.7, 0.3, 0.5, 0.5)]
    inputs[bad_index] = bad_value
    with pytest.raises(ValueError, match=match):
        boyer_lindquist_phases_to_darwin_phases(*inputs)


@pytest.mark.parametrize(
    "a, p, e, x",
    [
        (0.8, 10.0, 0.3, 1.0),
        (0.8, 10.0, 0.3, -1.0),
        (0.8, 10.0, 0.3, -0.5),
        (0.8, 10.0, 0.0, 0.5),
    ],
)
def test_darwin_phase_round_trip(a, p, e, x):
    psi = 0.0 if e == 0 else 0.7
    chi, phi = 1.1, 2.3
    Phi = darwin_phases_to_boyer_lindquist_phases(a, p, e, x, psi, chi, phi)
    out = boyer_lindquist_phases_to_darwin_phases(
        *(np.array([v]) for v in (a, p, e, x, *Phi))
    )
    np.testing.assert_allclose([v[0] for v in out], [psi, chi, phi], atol=1e-8)
