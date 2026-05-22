"""Tests for the DOPR853 integrator on toy problems with known analytic solutions."""

import numpy as np
from few.trajectory.dopr853 import DOPR853

def run_dopr853(ode_func, y0, t_end, h0=0.1, abs_tol=1e-11, rel_tol=1e-11):
    y0 = np.asarray(y0, dtype=np.float64)
    state_vector_length = y0.size

    integrator = DOPR853(ode_func, state_vector_length=state_vector_length)
    integrator.initialise_integrator(
        abs_tol=abs_tol,
        rel_tol=rel_tol,
        fix_step_size=False,
        state_vector_length=state_vector_length,
    )

    t = np.array(0.0, dtype=np.float64)
    h = np.array(h0, dtype=np.float64)
    y = y0.copy()

    t_vals = [float(t)]
    y_vals = [y.copy()]

    while float(t) < t_end:
        h_try = np.array(min(float(h), t_end - float(t)), dtype=np.float64)
        if float(h_try) <= 0.0:
            break

        accepted, t_new, h_new = integrator.take_step_single(t, h_try, y)

        if accepted:
            t = t_new
            h = h_new
            t_vals.append(float(t))
            y_vals.append(y.copy())
        else:
            h = h_new

    return np.array(t_vals), np.array(y_vals)


def harmonic_ode(t, y, dydt):
    dydt[0] = y[1]
    dydt[1] = -y[0]


def harmonic_exact_solution(t, x0=1.0, v0=0.0):
    t = np.asarray(t, dtype=np.float64)
    x = x0 * np.cos(t) + v0 * np.sin(t)
    v = -x0 * np.sin(t) + v0 * np.cos(t)
    return np.column_stack([x, v])


def assert_harmonic_matches_analytic(t_num, y_num, x0=1.0, v0=0.0, atol=1e-10):
    y_ref = harmonic_exact_solution(t_num, x0=x0, v0=v0)
    max_abs_err = np.max(np.abs(y_num - y_ref))
    assert max_abs_err < atol, (
        f"Harmonic oscillator mismatch: max_abs_err={max_abs_err:.4e}, atol={atol:.4e}"
    )
    return max_abs_err


class TestHarmonicOscillator:
    y0 = np.array([1.0, 0.0], dtype=np.float64)
    T = 2 * np.pi

    def test_trajectory_accuracy(self):
        t_vals, y_vals = run_dopr853(harmonic_ode, self.y0, self.T)
        max_abs_err = assert_harmonic_matches_analytic(
            t_vals, y_vals, x0=self.y0[0], v0=self.y0[1], atol=1e-10
        )
        assert max_abs_err < 1e-10

    def test_orbit_closure(self):
        t_vals, y_vals = run_dopr853(harmonic_ode, self.y0, self.T)
        np.testing.assert_allclose(y_vals[-1], self.y0, atol=1e-10)

    def test_energy_conservation(self):
        t_vals, y_vals = run_dopr853(harmonic_ode, self.y0, 10 * self.T)
        energy = 0.5 * (y_vals[:, 0] ** 2 + y_vals[:, 1] ** 2)
        np.testing.assert_allclose(energy, energy[0], rtol=1e-10)

    def test_long_integration_accuracy(self):
        t_vals, y_vals = run_dopr853(harmonic_ode, self.y0, 10 * self.T)
        exact = harmonic_exact_solution(t_vals[-1], x0=self.y0[0], v0=self.y0[1])
        np.testing.assert_allclose(y_vals[-1], exact[0], atol=2e-10)


def kepler_ode(t, y, dydt):
    x, vx, yy, vy = y
    r = np.sqrt(x**2 + yy**2)
    r3 = r**3
    dydt[0] = vx
    dydt[1] = -x / r3
    dydt[2] = vy
    dydt[3] = -yy / r3


def kepler_exact_solution_unit_circle(t):
    t = np.asarray(t, dtype=np.float64)
    x = np.cos(t)
    vx = -np.sin(t)
    yy = np.sin(t)
    vy = np.cos(t)
    return np.column_stack([x, vx, yy, vy])


def assert_kepler_matches_analytic(t_num, y_num, atol=1e-10):
    t_num = np.asarray(t_num, dtype=np.float64)
    y_num = np.asarray(y_num, dtype=np.float64)
    if t_num.ndim == 0:
        t_num = t_num[None]
    if y_num.ndim == 1:
        y_num = y_num[None, :]

    y_ref = kepler_exact_solution_unit_circle(t_num)
    max_abs_err = np.max(np.abs(y_num - y_ref))
    assert max_abs_err < atol, (
        f"Kepler orbit mismatch: max_abs_err={max_abs_err:.4e}, atol={atol:.4e}"
    )
    return max_abs_err


class TestCircularOrbit:
    y0 = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    T = 2 * np.pi

    def test_trajectory_accuracy(self):
        t_vals, y_vals = run_dopr853(kepler_ode, self.y0, self.T)
        max_abs_err = assert_kepler_matches_analytic(t_vals, y_vals, atol=1e-10)
        assert max_abs_err < 1e-10

    def test_orbit_closure(self):
        t_vals, y_vals = run_dopr853(kepler_ode, self.y0, self.T)
        np.testing.assert_allclose(y_vals[-1], self.y0, atol=1e-10)

    def test_energy_conservation(self):
        t_vals, y_vals = run_dopr853(kepler_ode, self.y0, 10 * self.T)
        r = np.sqrt(y_vals[:, 0] ** 2 + y_vals[:, 2] ** 2)
        v2 = y_vals[:, 1] ** 2 + y_vals[:, 3] ** 2
        energy = 0.5 * v2 - 1.0 / r
        np.testing.assert_allclose(energy, -0.5, rtol=1e-10)

    def test_angular_momentum_conservation(self):
        t_vals, y_vals = run_dopr853(kepler_ode, self.y0, 10 * self.T)
        angular_momentum = y_vals[:, 0] * y_vals[:, 3] - y_vals[:, 2] * y_vals[:, 1]
        np.testing.assert_allclose(angular_momentum, 1.0, rtol=1e-10)

    def test_long_integration_accuracy(self):
        t_vals, y_vals = run_dopr853(kepler_ode, self.y0, 10 * self.T)
        exact = kepler_exact_solution_unit_circle(t_vals[-1])
        np.testing.assert_allclose(y_vals[-1], exact[0], atol=2e-10)
