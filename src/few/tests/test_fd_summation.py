"""Tests for the frequency-domain SPA mode sum (`few.summation.lmkn.LMKNInterpolatedFDModeSum`)
and the pieces it shares with the time-domain mode sum."""

import numpy as np
import pytest


def test_td_mode_sum_uses_the_shared_lmkn_base():
    from few.summation.base import InterpolatedTDSummationBase
    from few.summation.lmkn import LMKNInterpolatedModeSumBase, LMKNInterpolatedTDModeSum

    assert issubclass(LMKNInterpolatedTDModeSum, LMKNInterpolatedModeSumBase)
    assert issubclass(LMKNInterpolatedTDModeSum, InterpolatedTDSummationBase)
    assert "perform_custom_mode_grouping" in LMKNInterpolatedModeSumBase.__dict__
    assert "perform_custom_mode_grouping" not in LMKNInterpolatedTDModeSum.__dict__


import logging

PARAMS = dict(m1=1e5, m2=10.0, chi1=0.5, p=7.0, e=0.4, x=1.0, distance=1.0, theta=0.7, phi=-np.pi / 2)
DT = 4.0


@pytest.fixture(scope="module")
def generator():
    """A short eccentric inspiral that plunges at ~1.2e5 s. Its (2,2,0,0) mode chirps across many
    frequency bins, and its (2,0,0,±1) modes pass through frequency turnovers."""
    from few.waveform.models import GSFEccentricWaveform

    return GSFEccentricWaveform(force_backend="cpu")(
        dict(PARAMS), output_domain="td", output_frame="source",
        trajectory_kwargs=dict(duration=2e5),
    )


def _grid_only(generator):
    from few.summation.base import InterpolatedFDSummationBase

    class _GridOnly(InterpolatedFDSummationBase):
        @classmethod
        def supported_backends(cls):
            return cls.CPU_RECOMMENDED_WITH_GPU_SUPPORT()

        def sum(self, *args, dt=None, f_out=None, **kwargs):
            self.grid = self._setup_frequency_grid(dt=dt, f_out=f_out)

    return _GridOnly(generator.trajectory_result, generator.mode_result, "source", force_backend="cpu")


@pytest.mark.parametrize("parity", [0, 1])
def test_default_grid_matches_fftshifted_fftfreq(generator, parity):
    module = _grid_only(generator)
    for dt in np.linspace(3.9, 4.1, 41):  # find a cadence giving the requested length parity
        module(dt=dt, pad_output=False)
        n = module.num_pts + module.num_pts_pad
        if n % 2 == parity:
            break
    else:
        pytest.fail("no cadence in range gives the requested length parity")
    grid = module.grid
    assert np.allclose(grid.f, np.fft.fftshift(np.fft.fftfreq(n, dt)), rtol=0, atol=1e-15)
    assert grid.symmetric
    assert grid.inverse_sort_order is None
    zero = n // 2
    for i in (1, zero - 3, zero, n - 1):
        assert grid.mirror_inds[i] == 2 * zero - i
    if n % 2 == 0:
        assert grid.mirror_inds[0] == -1  # the unpaired Nyquist bin


def test_unsorted_f_out_is_sorted_and_warns(generator, caplog):
    module = _grid_only(generator)
    f = np.array([3e-3, -1e-3, 2e-3, 0.0])
    with caplog.at_level(logging.WARNING, logger="few"):
        module(f_out=f)
    assert "unsorted" in caplog.text
    assert np.array_equal(module.grid.f, np.sort(f))
    assert np.array_equal(module.grid.f[module.grid.inverse_sort_order], f)


def test_non_symmetric_f_out_is_flagged(generator):
    module = _grid_only(generator)
    module(f_out=np.array([-2e-3, -1e-3, 0.0, 1.5e-3, 2e-3]))
    assert not module.grid.symmetric  # -1.5e-3 is inside the grid but absent
    assert module.grid.mirror_inds.tolist() == [4, -1, 2, -1, 0]


def test_one_sided_f_out_counts_as_symmetric(generator):
    module = _grid_only(generator)
    module(f_out=np.array([1e-3, 2e-3, 3e-3]))
    assert module.grid.symmetric  # every negation lies off-grid; nothing is missing
    assert module.grid.mirror_inds.tolist() == [-1, -1, -1]


def test_grid_requires_dt_or_f_out(generator):
    module = _grid_only(generator)
    with pytest.raises(ValueError, match="dt or f_out"):
        module()


def test_empty_f_out_raises(generator):
    module = _grid_only(generator)
    with pytest.raises(ValueError, match="at least one frequency"):
        module(f_out=np.array([]))


from few.odeint.dopr853 import evaluate_dense_output_given_coefficients as _dense

PHASES = ["Phi_phi", "Phi_theta", "Phi_r"]


def _fd_module(generator, output_frame="source"):
    from few.summation.lmkn import LMKNInterpolatedFDModeSum

    return LMKNInterpolatedFDModeSum(
        generator.trajectory_result, generator.mode_result, output_frame, force_backend="cpu"
    )


def _mode_frequency(trajectory, mode, t, order=1):
    """d^order(m Phi_phi + k Phi_theta + n Phi_r)/dt^order / 2 pi, from the phase spline."""
    coeffs = trajectory.get_spline_coefficients_for_labels(PHASES)
    return _dense(np.atleast_1d(t), trajectory.t, coeffs, order=order) @ np.asarray(mode[1:], float) / (2 * np.pi)


def test_bin_ranges_cover_the_bins_each_segment_sweeps(generator):
    module = _fd_module(generator)
    trajectory = generator.trajectory_result
    t = trajectory.t
    f = np.fft.fftshift(np.fft.fftfreq(30001, DT))
    modes = np.asarray(module.mode_result.modes_arr)
    for sign in (1.0, -1.0):
        start, end = module.bin_ranges(f, sign)
        assert start.shape == end.shape == (len(modes), len(t) - 1)
        for seg in range(len(t) - 1):
            ts = np.linspace(t[seg], t[seg + 1], 2001)
            F = np.stack([_mode_frequency(trajectory, mode, ts) for mode in modes])
            lo, hi = F.min(axis=1), F.max(axis=1)
            if sign < 0:
                lo, hi = -hi, -lo
            ref_start = np.searchsorted(f, lo, side="left")
            ref_end = np.searchsorted(f, hi, side="right") - 1
            # the kernel uses a cubic Hermite frequency model; allow one bin at each edge
            assert np.abs(start[:, seg] - ref_start).max() <= 1
            assert np.abs(end[:, seg] - ref_end).max() <= 1


def _call_bin_ranges(phase, t_knots, mode_rows, f, sign=1.0):
    from few.utils.globals import get_backend

    backend = get_backend("cpu")
    mode_inds = np.ascontiguousarray(np.asarray(mode_rows, dtype=np.int32).T.flatten())
    num_modes, n_seg = len(mode_rows), len(t_knots) - 1
    start = np.zeros((num_modes, n_seg), dtype=np.int32)
    end = np.zeros((num_modes, n_seg), dtype=np.int32)
    backend.get_fd_bin_ranges_wrap(
        start, end, np.ascontiguousarray(t_knots, dtype=np.float64), np.ascontiguousarray(phase),
        mode_inds, len(t_knots), num_modes, np.ascontiguousarray(f), len(f), float(sign), -1,
    )
    return start, end


def _polynomial_phase_array(t_knots, omega, alpha=0.0, beta=0.0):
    """Phase-spline array (TD layout) for Phi_phi(t) = omega t + alpha t^2 / 2 + beta t^3 / 6,
    Phi_theta = Phi_r = 0. On each knot interval the phase is a cubic in s = (t - t_i) / h,
    a0 + a1 s + a2 s^2 + a3 s^3, whose nested 8-coefficient form is c0 = a0, c1 = a1 + a2 + a3,
    c2 = -a2 - a3, c3 = -a3 (c4..c7 = 0)."""
    n_knots = len(t_knots)
    h = np.diff(t_knots, append=2 * t_knots[-1] - t_knots[-2])
    t = t_knots
    a0 = omega * t + alpha * t**2 / 2 + beta * t**3 / 6
    a1 = (omega + alpha * t + beta * t**2 / 2) * h
    a2 = (alpha + beta * t) * h**2 / 2
    a3 = beta * h**3 / 6
    coeffs = np.zeros((n_knots, 3, 8))
    coeffs[:, 0, 0] = a0
    coeffs[:, 0, 1] = a1 + a2 + a3
    coeffs[:, 0, 2] = -a2 - a3
    coeffs[:, 0, 3] = -a3
    return np.transpose(coeffs, [2, 0, 1]).flatten()


def test_bin_ranges_for_linear_frequency_segment():
    """Constant mode frequency makes the Hermite cubic degenerate (c1 = c2 = c3 = 0). The range
    must still be the single bin at that frequency, with no NaN. Knot widths and frequencies are
    powers of two so the kernel reproduces the frequency exactly."""
    t_knots = np.array([0.0, 128.0, 384.0])
    F = 8 / 1024  # Phi_phi frequency; mode (2, 1, 0, 0) sits at F
    f = np.arange(-32, 33) / 1024  # F is f[40]
    start, end = _call_bin_ranges(_polynomial_phase_array(t_knots, 2 * np.pi * F), t_knots, [[2, 1, 0, 0]], f)
    assert start.tolist() == [[40, 40]] and end.tolist() == [[40, 40]]


def test_bin_ranges_are_empty_for_a_zero_frequency_mode():
    t_knots = np.array([0.0, 128.0, 384.0])
    f = np.arange(-32, 33) / 1024
    start, end = _call_bin_ranges(_polynomial_phase_array(t_knots, 1.0), t_knots, [[2, 0, 0, 0]], f)
    assert np.all(end < start)
