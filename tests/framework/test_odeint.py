"""The DOPR853 integrator on toy problems with known solutions."""

import numpy as np
import pytest

from few.odeint.dopr853 import DOPR853


def integrate(ode, y0, t_end, tol=1e-11, h0=0.1):
    y0 = np.asarray(y0, dtype=np.float64)
    integrator = DOPR853(ode, state_vector_length=y0.size)
    integrator.initialise_integrator(
        abs_tol=tol, rel_tol=tol, fix_step_size=False, state_vector_length=y0.size
    )
    t, h, y = np.array(0.0), np.array(h0), y0.copy()
    ts, ys = [0.0], [y0.copy()]
    while float(t) < t_end:
        accepted, t_new, h_new = integrator.take_step_single(
            t, np.array(min(float(h), t_end - float(t))), y
        )
        if accepted:
            t = t_new
            ts.append(float(t))
            ys.append(y.copy())
        h = h_new
    return np.array(ts), np.array(ys)


def harmonic(t, y, dydt):
    dydt[0] = y[1]
    dydt[1] = -y[0]


def kepler(t, y, dydt):
    x, vx, z, vz = y
    r3 = (x * x + z * z) ** 1.5
    dydt[:] = vx, -x / r3, vz, -z / r3


def test_harmonic_oscillator_matches_the_exact_solution():
    t, y = integrate(harmonic, [1.0, 0.0], 10 * 2 * np.pi)
    np.testing.assert_allclose(
        y, np.column_stack([np.cos(t), -np.sin(t)]), atol=2e-10, rtol=0
    )
    np.testing.assert_allclose(0.5 * (y**2).sum(axis=1), 0.5, rtol=1e-10)


def test_circular_kepler_orbit_conserves_energy_and_angular_momentum():
    t, y = integrate(kepler, [1.0, 0.0, 0.0, 1.0], 10 * 2 * np.pi)
    exact = np.column_stack([np.cos(t), -np.sin(t), np.sin(t), np.cos(t)])
    np.testing.assert_allclose(y, exact, atol=1e-9, rtol=0)
    r = np.hypot(y[:, 0], y[:, 2])
    np.testing.assert_allclose(
        0.5 * (y[:, 1] ** 2 + y[:, 3] ** 2) - 1 / r, -0.5, rtol=1e-10
    )
    np.testing.assert_allclose(y[:, 0] * y[:, 3] - y[:, 2] * y[:, 1], 1.0, rtol=1e-10)


def test_eccentric_kepler_orbit_closes():
    e = 0.6  # starting at periapsis of a unit semi-major axis orbit, period 2 pi
    y0 = [1 - e, 0.0, 0.0, np.sqrt((1 + e) / (1 - e))]
    t, y = integrate(kepler, y0, 2 * np.pi)
    np.testing.assert_allclose(y[-1], y0, atol=1e-8)


@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10])
def test_error_is_controlled_by_the_tolerance(tol):
    t, y = integrate(harmonic, [1.0, 0.0], 2 * np.pi, tol=tol)
    error = np.abs(y[:, 0] - np.cos(t)).max()
    assert error < 100 * tol
    assert len(t) > 2
