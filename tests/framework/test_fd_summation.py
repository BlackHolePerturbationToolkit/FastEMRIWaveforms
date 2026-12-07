"""Tests for the frequency-domain SPA mode sum (`few.summation.lmkn.LMKNInterpolatedFDModeSum`)
and the pieces it shares with the time-domain mode sum."""

import logging

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.signal.windows import tukey
from scipy.special import kv

from few.odeint.dopr853 import evaluate_dense_output_given_coefficients as _dense

from .shims import ShimWaveform


def test_td_mode_sum_uses_the_shared_lmkn_base():
    from few.summation.base import InterpolatedTDSummationBase
    from few.summation.lmkn import (
        LMKNInterpolatedModeSumBase,
        LMKNInterpolatedTDModeSum,
    )

    assert issubclass(LMKNInterpolatedTDModeSum, LMKNInterpolatedModeSumBase)
    assert issubclass(LMKNInterpolatedTDModeSum, InterpolatedTDSummationBase)
    assert "perform_custom_mode_grouping" in LMKNInterpolatedModeSumBase.__dict__
    assert "perform_custom_mode_grouping" not in LMKNInterpolatedTDModeSum.__dict__


PARAMS = dict(
    m1=1e5,
    m2=10.0,
    chi1=0.5,
    p=6.4,
    e=0.4,
    x=1.0,
    distance=1.0,
    theta=0.7,
    phi=-np.pi / 2,
)
DT = 4.0


@pytest.fixture(scope="module")
def generator():
    """A short eccentric inspiral that plunges at ~1.25e5 s. Its (2,2,0,0) mode chirps across
    many frequency bins, and its (2,0,0,±1) modes pass through frequency turnovers. The step size
    is capped to give a realistic number of knots (~40): the shim's fluxes are so smooth that
    the integrator would otherwise take only ~16 steps. The tolerance is pinned, as the
    accuracy thresholds below depend on the knot spacing it sets."""
    return ShimWaveform(force_backend="cpu")(
        dict(PARAMS),
        output_domain="td",
        output_frame="source",
        trajectory_kwargs=dict(duration=2e5, max_step_size=3000.0, abs_tol=1e-10),
    )


def _grid_only(generator):
    from few.summation.base import InterpolatedFDSummationBase

    class _GridOnly(InterpolatedFDSummationBase):
        @classmethod
        def supported_backends(cls):
            return cls.CPU_RECOMMENDED_WITH_GPU_SUPPORT()

        def sum(self, *args, dt=None, f_out=None, **kwargs):
            self.grid = self._setup_frequency_grid(dt=dt, f_out=f_out)

    return _GridOnly(
        generator.trajectory_result,
        generator.mode_result,
        "source",
        force_backend="cpu",
    )


@pytest.mark.parametrize("parity", [0, 1])
def test_default_grid_matches_fftshifted_fftfreq(generator, parity):
    module = _grid_only(generator)
    for dt in np.linspace(
        3.9, 4.1, 41
    ):  # find a cadence giving the requested length parity
        module(dt=dt, pad_output=False)
        n = module.num_pts + module.num_pts_pad
        if n % 2 == parity:
            break
    else:
        pytest.fail("no cadence in range gives the requested length parity")
    grid = module.grid
    assert np.allclose(
        grid.f, np.fft.fftshift(np.fft.fftfreq(n, dt)), rtol=0, atol=1e-15
    )
    assert grid.inverse_sort_order is None
    zero = n // 2
    for i in (1, zero - 3, zero, n - 1):
        assert grid.mirror_inds[i] == 2 * zero - i
    if n % 2 == 0:
        assert grid.mirror_inds[0] == -1  # the unpaired Nyquist bin
        assert grid.unpaired_inds.tolist() == [0]
    else:
        assert grid.unpaired_inds.tolist() == []


def test_unsorted_f_out_is_sorted_and_warns(generator, caplog):
    module = _grid_only(generator)
    f = np.array([3e-3, -1e-3, 2e-3, 0.0])
    with caplog.at_level(logging.WARNING, logger="few"):
        module(f_out=f)
    assert "unsorted" in caplog.text
    assert np.array_equal(module.grid.f, np.sort(f))
    assert np.array_equal(module.grid.f[module.grid.inverse_sort_order], f)


def test_sorted_f_out_with_repeats_is_not_flagged_unsorted(generator, caplog):
    """An unstable argsort permutes equal values, so sortedness must not be judged by
    comparing argsort(f) with arange."""
    module = _grid_only(generator)
    f = np.repeat(np.linspace(-1e-2, 1e-2, 50), 3)
    with caplog.at_level(logging.WARNING, logger="few"):
        module(f_out=f)
    assert "unsorted" not in caplog.text
    assert module.grid.inverse_sort_order is None
    assert np.array_equal(module.grid.f, f)


def test_unpaired_bins_are_listed(generator):
    module = _grid_only(generator)
    module(f_out=np.array([-2e-3, -1e-3, 0.0, 1.5e-3, 2e-3]))
    assert module.grid.mirror_inds.tolist() == [4, -1, 2, -1, 0]
    assert module.grid.unpaired_inds.tolist() == [
        1,
        3,
    ]  # -1.5e-3 is inside the grid but absent


def test_one_sided_f_out_has_all_bins_unpaired(generator):
    module = _grid_only(generator)
    module(f_out=np.array([1e-3, 2e-3, 3e-3]))
    assert module.grid.mirror_inds.tolist() == [-1, -1, -1]
    assert module.grid.unpaired_inds.tolist() == [
        0,
        1,
        2,
    ]  # every negation lies off-grid


def test_duplicate_f_out_matches_default_grid(generator, fd_default):
    """A duplicated f_out value must not steal its mirror partner's plus-m term: mirror
    matching by nearest-candidate search is not one-to-one, so with f_out = [f_j, f_i, f_i]
    (f_j = -f_i) both copies of f_i can match to f_j, leaving f_j double-counted and the
    second f_i with none. Compare each duplicate against the default grid's value there."""
    fd, total, f = fd_default
    zero = f.size // 2
    i, j = zero + 37, zero - 37
    assert np.isclose(
        f[j], -f[i], rtol=0, atol=1e-15
    )  # sanity: exact negation on default grid
    f_out = np.array([f[j], f[i], f[i]])
    out = fd(f_out=f_out, apply_harmonics=True)
    expected = total[[j, i, i]]
    assert np.allclose(out, expected, rtol=0, atol=1e-10 * np.abs(expected).max())


def test_all_zero_f_out_is_finite_and_consistent(generator, fd_default):
    fd, total, f = fd_default
    zero_bin = total[f.size // 2]

    out = fd(f_out=np.array([0.0, 0.0]), apply_harmonics=True)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[0], out[1], rtol=0, atol=1e-10 * np.abs(zero_bin).max())
    assert np.allclose(out, zero_bin, rtol=0, atol=1e-10 * np.abs(zero_bin).max())


def test_grid_requires_dt_or_f_out(generator):
    module = _grid_only(generator)
    with pytest.raises(ValueError, match="dt or f_out"):
        module()


def test_empty_f_out_raises(generator):
    module = _grid_only(generator)
    with pytest.raises(ValueError, match="at least one frequency"):
        module(f_out=np.array([]))


PHASES = ["Phi_phi", "Phi_theta", "Phi_r"]


def _fd_module(generator, output_frame="source"):
    from few.summation.lmkn import LMKNInterpolatedFDModeSum

    return LMKNInterpolatedFDModeSum(
        generator.trajectory_result,
        generator.mode_result,
        output_frame,
        force_backend="cpu",
    )


def _mode_frequency(trajectory, mode, t, order=1):
    """d^order(m Phi_phi + k Phi_theta + n Phi_r)/dt^order / 2 pi, from the phase spline."""
    coeffs = trajectory.get_spline_coefficients_for_labels(PHASES)
    return (
        _dense(np.atleast_1d(t), trajectory.t, coeffs, order=order)
        @ np.asarray(mode[1:], float)
        / (2 * np.pi)
    )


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
    from few.core.globals import get_backend

    backend = get_backend("cpu")
    mode_inds = np.ascontiguousarray(np.asarray(mode_rows, dtype=np.int32).T.flatten())
    num_modes, n_seg = len(mode_rows), len(t_knots) - 1
    start = np.zeros((num_modes, n_seg), dtype=np.int32)
    end = np.zeros((num_modes, n_seg), dtype=np.int32)
    backend.get_fd_bin_ranges_wrap(
        start,
        end,
        np.ascontiguousarray(t_knots, dtype=np.float64),
        np.ascontiguousarray(phase),
        mode_inds,
        len(t_knots),
        num_modes,
        np.ascontiguousarray(f),
        len(f),
        float(sign),
        float(t_knots[0]),
        float(t_knots[-1]),
        -1,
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
    start, end = _call_bin_ranges(
        _polynomial_phase_array(t_knots, 2 * np.pi * F), t_knots, [[2, 1, 0, 0]], f
    )
    assert start.tolist() == [[40, 40]] and end.tolist() == [[40, 40]]


def test_bin_ranges_are_empty_for_a_zero_frequency_mode():
    t_knots = np.array([0.0, 128.0, 384.0])
    f = np.arange(-32, 33) / 1024
    start, end = _call_bin_ranges(
        _polynomial_phase_array(t_knots, 1.0), t_knots, [[2, 0, 0, 0]], f
    )
    assert np.all(end < start)


TAPER = 0.2  # Tukey window: 10% taper at each end
FLAT = (0.15, 0.85)  # stationary times, as a fraction of T, well inside the flat part


def _mismatch(a, b):
    return 1.0 - np.real(np.vdot(a, b)) / np.sqrt(
        np.vdot(a, a).real * np.vdot(b, b).real
    )


def _mode_index(module, mode):
    return int(
        np.where((np.asarray(module.mode_result.modes_arr) == mode).all(axis=1))[0][0]
    )


def _selection(module, indices):
    groups = -np.ones(module.mode_result.modes_arr.shape[0], dtype=np.int32)
    groups[list(indices)] = 0
    return groups


def _band(trajectory, mode, fraction, sign):
    T = trajectory.t[-1]
    F = _mode_frequency(
        trajectory, mode, np.linspace(fraction[0] * T, fraction[1] * T, 2001)
    )
    lo, hi = F.min(), F.max()
    return (lo, hi) if sign > 0 else (-hi, -lo)


def _windowed_fft(td):
    return DT * np.fft.fftshift(
        np.fft.fft(tukey(td.shape[-1], TAPER) * td, axis=-1), axes=-1
    )


def test_single_mode_matches_fft_of_td(generator):
    fd = _fd_module(generator)
    mode = (2, 2, 0, 0)
    groups = _selection(fd, [_mode_index(fd, mode)])
    td = np.asarray(generator.get_modes(dt=DT, group_modes_by=groups))
    out = fd(dt=DT, group_modes_by=groups, apply_harmonics=False)
    assert out.shape == td.shape
    fft = _windowed_fft(td)
    f = fd.frequencies
    for row, sign in (
        (0, -1.0),
        (1, 1.0),
    ):  # plus-m term sits at -F, conjugate term at +F
        lo, hi = _band(generator.trajectory_result, mode, FLAT, sign)
        band = (f >= lo) & (f <= hi)
        assert band.sum() > 50
        mismatch = _mismatch(out[row, band], fft[row, band])
        assert mismatch < 1e-3, (
            f"row {row}: mismatch {mismatch:.3e} over {band.sum()} bins"
        )


def test_low_frequency_mode_sum_matches_fft_of_td(generator):
    """End-to-end sanity check of the summed output over many modes against the FFT of the TD
    waveform. The window stops before plunge, where each mode is a clean chirp; bins whose
    stationary times fall in the tapered edges are excluded. The bound is loose: this checks the
    summation machinery, not the accuracy of the stationary-phase approximation."""
    fd = _fd_module(generator)
    trajectory = generator.trajectory_result
    modes = np.asarray(fd.mode_result.modes_arr)
    D = 0.7 * trajectory.t[-1]
    t = np.linspace(trajectory.t[0], D, 4001)
    nyquist = 0.5 / DT
    chosen = [
        j
        for j, mode in enumerate(modes)
        if np.abs(_mode_frequency(trajectory, mode, t)).max() < 0.4 * nyquist
    ]
    assert len(chosen) >= 10
    groups = _selection(fd, chosen)
    td_rows = np.asarray(
        generator.get_modes(
            dt=DT, duration=D, group_modes_by=groups, apply_harmonics=True
        )
    )
    out = fd(dt=DT, duration=D, group_modes_by=groups, apply_harmonics=True)
    fft = _windowed_fft(td_rows.sum(axis=0))
    total = out.sum(axis=0)
    f = fd.frequencies
    flat = np.zeros(f.size, bool)
    edge = np.zeros(f.size, bool)
    for j in chosen:
        for sign in (1.0, -1.0):
            flat |= _frequency_mask(
                f, trajectory, modes[j], FLAT[0] * D, FLAT[1] * D, sign
            )
            edge |= _frequency_mask(f, trajectory, modes[j], 0.0, FLAT[0] * D, sign)
            edge |= _frequency_mask(f, trajectory, modes[j], FLAT[1] * D, D, sign)
    mask = flat & ~edge
    assert mask.sum() > 1000
    mismatch = _mismatch(total[mask], fft[mask])
    assert mismatch < 1e-3, (
        f"sum of {len(chosen)} modes: mismatch {mismatch:.3e} over {mask.sum()} bins"
    )


def test_plus_and_conjugate_rows_are_mirror_images(generator):
    fd = _fd_module(generator)
    j = _mode_index(fd, (2, 2, 0, 0))
    out = fd(dt=DT, group_modes_by=_selection(fd, [j]), apply_harmonics=False)
    f = fd.frequencies
    assert np.all(out[0, f > 0] == 0) and np.all(out[1, f < 0] == 0)
    weights = np.asarray(fd.summation_weights)
    num_modes = fd.mode_result.modes_arr.shape[0]
    l, m, k, n = fd.mode_result.modes_arr[j]
    w_plus, w_conj = weights[j], (-1) ** (l + k) * weights[num_modes + j]
    zero = f.size // 2
    i = np.arange(1, f.size)
    mirror = 2 * zero - i
    ok = (mirror >= 0) & (mirror < f.size)
    expected = w_conj * np.conj(out[0, mirror[ok]] / w_plus)
    assert np.allclose(
        out[1, i[ok]], expected, rtol=1e-12, atol=1e-12 * np.abs(out[1]).max()
    )


def test_even_grid_nyquist_bin_gets_its_plus_term(generator):
    """-Nyquist has no on-grid +Nyquist partner to mirror from, so its plus-m term comes from
    the direct pass alone; check it against the independent stationary-phase reference."""
    fd = _fd_module(generator)
    trajectory = generator.trajectory_result
    n = 2 * 4001
    f = np.fft.fftshift(np.fft.fftfreq(n, DT))
    nyquist = -f[0]
    modes = np.asarray(fd.mode_result.modes_arr)
    t = np.linspace(trajectory.t[0], trajectory.t[-1], 4001)
    sweeps = [
        j
        for j, mode in enumerate(modes)
        if _mode_frequency(trajectory, mode, t).min()
        < nyquist
        < _mode_frequency(trajectory, mode, t).max()
    ]
    assert sweeps, "fixture has no mode sweeping through +Nyquist"
    j = sweeps[0]
    out = fd(f_out=f, group_modes_by="mode", apply_harmonics=False)
    assert np.all(np.isfinite(out))
    S = _spa_reference(fd, j, nyquist)  # the plus-m term at -f is W+ S(+f)
    w_plus = np.asarray(fd.summation_weights)[j]
    assert abs(S) > 0
    assert np.isclose(out[j, 0], w_plus * S, rtol=1e-5, atol=0), (
        modes[j],
        out[j, 0],
        w_plus * S,
    )


def test_backwards_trajectory_raises(generator, monkeypatch):
    fd = _fd_module(generator)
    monkeypatch.setattr(fd, "t_knots", fd.t_knots[::-1].copy())
    with pytest.raises(NotImplementedError, match="decreasing"):
        fd(dt=DT)


def _frequency_mask(f, trajectory, mode, t_a, t_b, sign):
    """Bins whose value comes from stationary times of `mode` in [t_a, t_b] (conjugate term at
    +F for sign +1, plus-m term at -F for sign -1)."""
    F = _mode_frequency(trajectory, mode, np.linspace(t_a, t_b, 2001))
    lo, hi = (F.min(), F.max()) if sign > 0 else (-F.max(), -F.min())
    return (f >= lo) & (f <= hi)


def test_duration_window_matches_fft_of_truncated_td(generator):
    """A duration shorter than the trajectory truncates the TD waveform; the FD output must be the
    transform of that truncated signal, so frequencies swept only after the cut are absent."""
    fd = _fd_module(generator)
    trajectory = generator.trajectory_result
    mode = (2, 2, 0, 0)
    groups = _selection(fd, [_mode_index(fd, mode)])
    D = 0.5 * trajectory.t[-1]
    td = np.asarray(generator.get_modes(dt=DT, duration=D, group_modes_by=groups))
    out = fd(dt=DT, duration=D, group_modes_by=groups, apply_harmonics=False)
    assert out.shape == td.shape
    fft = _windowed_fft(td)
    f = fd.frequencies
    for row, sign in ((0, -1.0), (1, 1.0)):
        band = _frequency_mask(f, trajectory, mode, FLAT[0] * D, FLAT[1] * D, sign)
        assert band.sum() > 50
        mismatch = _mismatch(out[row, band], fft[row, band])
        assert mismatch < 1e-3, (
            f"row {row}: mismatch {mismatch:.3e} over {band.sum()} bins"
        )
        after_cut = _frequency_mask(
            f, trajectory, mode, 1.05 * D, trajectory.t[-1], sign
        )
        assert after_cut.sum() > 50
        assert np.all(out[row, after_cut] == 0)


def test_window_keeps_only_stationary_points_inside_it(generator):
    fd = _fd_module(generator)
    trajectory = generator.trajectory_result
    T = trajectory.t[-1]
    mode = (2, 2, 0, 0)
    groups = _selection(fd, [_mode_index(fd, mode)])
    full = fd(dt=DT, group_modes_by=groups, apply_harmonics=False).copy()
    f = fd.frequencies.copy()
    t_lo, t_hi = 0.3 * T, 0.7 * T  # duration is the end time of the window, as in TD
    windowed = fd(
        f_out=f, t0=t_lo, duration=t_hi, group_modes_by=groups, apply_harmonics=False
    )
    margin = 0.05 * T
    for row, sign in ((0, -1.0), (1, 1.0)):
        inside = _frequency_mask(
            f, trajectory, mode, t_lo + margin, t_hi - margin, sign
        )
        outside = _frequency_mask(
            f, trajectory, mode, 0.0, t_lo - margin, sign
        ) | _frequency_mask(f, trajectory, mode, t_hi + margin, T, sign)
        assert inside.sum() > 50 and outside.sum() > 50
        assert np.allclose(windowed[row, inside], full[row, inside], rtol=1e-13, atol=0)
        assert np.all(windowed[row, outside] == 0)


def test_window_covering_the_trajectory_is_bit_identical_to_the_default(generator):
    fd = _fd_module(generator)
    trajectory = generator.trajectory_result
    default = fd(dt=DT, apply_harmonics=True).copy()
    explicit = fd(
        dt=DT, t0=trajectory.t[0], duration=trajectory.t_max, apply_harmonics=True
    )
    assert np.array_equal(default, explicit)


def test_empty_window_gives_zeros(generator):
    fd = _fd_module(generator)
    T = generator.trajectory_result.t[-1]
    f = np.linspace(-0.05, 0.05, 101)
    out = fd(f_out=f, t0=0.6 * T, duration=0.5 * T, apply_harmonics=True)
    assert np.all(out == 0)


def test_window_start_outside_the_trajectory_raises(generator):
    fd = _fd_module(generator)
    T = generator.trajectory_result.t[-1]
    with pytest.raises(ValueError, match="t0"):
        fd(f_out=np.linspace(-0.05, 0.05, 11), t0=2 * T)


def test_zero_modes_returns_zero_without_kernel_launch(generator, monkeypatch):
    """M3: sum() must return early (output left at zero) when there are no modes, without
    launching the bin-ranges / waveform kernels."""
    fd = _fd_module(generator)
    empty = np.zeros((0, 4), dtype=fd.mode_result.modes_arr.dtype)
    monkeypatch.setattr(fd.mode_result, "modes_arr", empty)
    out = fd(dt=DT)
    assert np.all(out == 0)
    assert fd.frequencies is not None  # grid is still set up


def test_degenerate_modes_are_flagged(caplog):
    from few.summation.lmkn import LMKNInterpolatedFDModeSum

    modes = np.array([[2, 2, 0, 0], [2, 0, 0, 0], [3, 0, 0, 1]])
    assert LMKNInterpolatedFDModeSum._degenerate_modes(modes).tolist() == [
        False,
        True,
        False,
    ]


def test_zero_frequency_mode_contributes_nothing():
    from few.core.globals import get_backend

    t_knots = np.array([0.0, 128.0, 384.0])
    phase = _polynomial_phase_array(t_knots, 1.0)
    rows = [[2, 0, 0, 0]]
    f = np.linspace(-0.02, 0.02, 41)
    start, end = _call_bin_ranges(phase, t_knots, rows, f)
    # force a non-empty range to prove the main kernel itself skips the mode
    start[:] = 0
    end[:] = f.size - 1
    out = np.zeros(f.size, dtype=np.complex128)
    amp = np.zeros(4 * len(t_knots) * 2)
    amp[0 : len(t_knots) * 2 : 2] = 1.0  # unit real amplitude at every knot
    get_backend("cpu").get_waveform_fd_wrap(
        out,
        t_knots,
        amp,
        phase,
        np.ones(2, dtype=np.complex128),
        np.ascontiguousarray(np.asarray(rows, np.int32).T.flatten()),
        start,
        end,
        len(t_knots),
        1,
        f.size,
        f,
        np.full(f.size, -1, np.int32),
        1.0,
        True,
        False,
        False,
        1,
        np.zeros(1, np.int32),
        0,
        float(t_knots[0]),
        float(t_knots[-1]),
        -1,
    )
    assert np.all(out == 0)


@pytest.mark.parametrize(
    "beta, rtol",
    [
        (0.0, 1e-9),  # linear frequency: linear solver branch, Fddot = 0 SPA branch
        (
            2 * np.pi * 2e-10,
            1e-5,
        ),  # quadratic frequency: near-degenerate cubic falls back to quadratic;
        # SPAFunc uses an asymptotic series for |x| > 7, hence the looser tolerance
    ],
)
def test_synthetic_chirp_matches_analytic_spa(beta, rtol):
    """Unit-amplitude chirp Phi_phi = omega t + alpha t^2 / 2 + beta t^3 / 6 in mode (2, 1, 0, 0),
    whose stationary times are known in closed form."""
    from few.core.globals import get_backend

    two_pi = 2 * np.pi
    t_knots = np.array([0.0, 1000.0, 2500.0, 4000.0])
    omega, alpha = two_pi * 0.01, two_pi * 1e-6
    phase = _polynomial_phase_array(t_knots, omega, alpha, beta)
    rows = [[2, 1, 0, 0]]
    f = 0.0095 + 1e-4 * np.arange(61)
    start, end = _call_bin_ranges(phase, t_knots, rows, f)
    n_knots = len(t_knots)
    amp = np.zeros(4 * n_knots * 2)
    amp[0 : n_knots * 2 : 2] = 1.0  # unit real amplitude
    out = np.zeros(f.size, dtype=np.complex128)
    get_backend("cpu").get_waveform_fd_wrap(
        out,
        t_knots,
        amp,
        phase,
        np.ones(2, dtype=np.complex128),
        np.ascontiguousarray(np.asarray(rows, np.int32).T.flatten()),
        start,
        end,
        n_knots,
        1,
        f.size,
        f,
        np.full(f.size, -1, np.int32),
        1.0,
        True,
        False,
        False,
        1,
        np.zeros(1, np.int32),
        0,
        float(t_knots[0]),
        float(t_knots[-1]),
        -1,
    )
    for i, F in enumerate(f):
        # stationary times: omega + alpha t + beta t^2 / 2 = 2 pi F
        if beta:
            candidates = np.roots([beta / 2, alpha, omega - two_pi * F])
        else:
            candidates = np.array([(two_pi * F - omega) / alpha])
        S = 0j
        for root in np.atleast_1d(candidates):
            t = root.real
            if root.imag != 0 or not (0 <= t <= t_knots[-1]):
                continue
            Fdot, Fddot = (alpha + beta * t) / two_pi, beta / two_pi
            if Fddot == 0:
                amp_term2 = np.exp(-1j * np.sign(Fdot) * np.pi / 4) / np.sqrt(abs(Fdot))
            else:
                x = two_pi * Fdot**3 / (3 * Fddot**2)
                spafunc = 1j * np.sqrt(x + 0j) * np.exp(-1j * x) * kv(1 / 3, -1j * x)
                amp_term2 = (
                    -Fdot / abs(Fddot) * 2 / np.sqrt(3) * spafunc / np.sqrt(x + 0j)
                )
            phi = omega * t + alpha * t**2 / 2 + beta * t**3 / 6
            S += amp_term2 * np.exp(1j * (two_pi * F * t - phi))
        # (l + k) even and unit weights: the conjugate bin holds conj(S)
        assert np.isclose(out[i], np.conj(S), rtol=rtol, atol=1e-12), (i, F)


def test_negative_polish_steps_raise(generator):
    with pytest.raises(ValueError, match="polish_steps"):
        _fd_module(generator)(dt=DT, polish_steps=-1)


@pytest.mark.parametrize("bad", [1.5, True])
def test_non_integer_polish_steps_raise(generator, bad):
    with pytest.raises(ValueError, match="polish_steps"):
        _fd_module(generator)(dt=DT, polish_steps=bad)


@pytest.fixture(scope="module")
def fd_default(generator):
    fd = _fd_module(generator)
    out = fd(dt=DT, apply_harmonics=True).copy()
    return fd, out, fd.frequencies.copy()


@pytest.mark.parametrize("option", ["mode", "l", "m", "multipole"])
def test_grouped_rows_sum_to_the_ungrouped_output(generator, fd_default, option):
    fd, total, _ = fd_default
    grouped = fd(dt=DT, group_modes_by=option, apply_harmonics=True)
    assert np.allclose(
        grouped.sum(axis=0), total, rtol=0, atol=1e-10 * np.abs(total).max()
    )
    fd_keys = list(fd.get_mode_group_dict(grouped).keys())
    td_keys = list(
        generator.get_modes(dt=DT, group_modes_by=option, return_dict=True).keys()
    )
    assert fd_keys == td_keys


def test_f_out_subsets_match_the_default_grid(generator, fd_default):
    fd, total, f = fd_default
    zero = f.size // 2
    every_seventh = np.arange(
        0, f.size, 7
    )  # its negations are mostly off-grid: second pass
    symmetric = np.where(np.abs(np.arange(f.size) - zero) % 7 == 0)[
        0
    ]  # mirror pass only
    scale = np.abs(total).max()
    for idx in (every_seventh, symmetric):
        out = fd(f_out=f[idx], apply_harmonics=True)
        assert np.allclose(out, total[idx], rtol=0, atol=1e-10 * scale)


def test_positive_only_f_out_matches_default_grid(generator, fd_default):
    fd, total, f = fd_default
    idx = np.where(f > 0)[0][::5]
    out = fd(f_out=f[idx], apply_harmonics=True)
    assert np.allclose(out, total[idx], rtol=0, atol=1e-10 * np.abs(total).max())


def test_mixed_f_out_matches_default_grid(generator, fd_default):
    """A grid with some bins paired (a symmetric core around zero) and others' negations
    lying outside the grid (a one-sided tail) must still get every bin's plus-m term."""
    fd, total, f = fd_default
    zero = f.size // 2
    core = np.arange(zero - 200, zero + 201)  # paired core: |i - zero| <= 200
    tail = np.arange(zero + 201, f.size, 3)  # one-sided positive tail beyond the core
    idx = np.concatenate([core, tail])
    out = fd(f_out=f[idx], apply_harmonics=True)
    assert np.allclose(out, total[idx], rtol=0, atol=1e-10 * np.abs(total).max())


def test_positive_f_out_with_zero_matches_default_grid(generator, fd_default):
    """The zero bin is its own mirror partner (mirror_inds[zero] == zero), so a one-sided grid
    that includes it must not treat it as unpaired."""
    fd, total, f = fd_default
    zero = f.size // 2
    idx = np.concatenate([[zero], np.where(f > 0)[0][::5]])
    out = fd(f_out=f[idx], apply_harmonics=True)
    assert np.allclose(out, total[idx], rtol=0, atol=1e-10 * np.abs(total).max())


def test_unsorted_f_out_is_returned_in_the_callers_order(generator, fd_default, caplog):
    fd, total, f = fd_default
    idx = np.arange(0, f.size, 11)
    perm = np.random.default_rng(1).permutation(idx.size)
    with caplog.at_level(logging.WARNING, logger="few"):
        out = fd(f_out=f[idx][perm], apply_harmonics=True)
    assert "unsorted" in caplog.text
    assert np.allclose(out, total[idx][perm], rtol=0, atol=1e-10 * np.abs(total).max())
    assert np.array_equal(fd.frequencies, f[idx][perm])


def test_weighting_flags_scale_fd_exactly_as_td(generator):
    """Per-mode rows differ between flag settings only by constant complex weights, so the
    FD ratio at a bin must equal the TD ratio at a sample."""
    from few.summation.lmkn import LMKNInterpolatedTDModeSum

    fd_src, fd_det = _fd_module(generator, "source"), _fd_module(generator, "detector")
    td_src = LMKNInterpolatedTDModeSum(
        generator.trajectory_result,
        generator.mode_result,
        "source",
        force_backend="cpu",
    )
    td_det = LMKNInterpolatedTDModeSum(
        generator.trajectory_result,
        generator.mode_result,
        "detector",
        force_backend="cpu",
    )
    groups = _selection(fd_src, [_mode_index(fd_src, (2, 2, 0, 0))])

    def ratio(a, b):
        peak = np.unravel_index(np.argmax(np.abs(b)), b.shape)
        return a[peak] / b[peak]

    fd_h = fd_src(dt=DT, group_modes_by=groups, apply_harmonics=True).copy()
    fd_b = fd_src(dt=DT, group_modes_by=groups, apply_harmonics=False).copy()
    td_h = td_src(dt=DT, group_modes_by=groups, apply_harmonics=True).copy()
    td_b = td_src(dt=DT, group_modes_by=groups, apply_harmonics=False).copy()
    for row in (0, 1):
        assert np.isclose(
            ratio(fd_h[row], fd_b[row]), ratio(td_h[row], td_b[row]), rtol=1e-10
        )

    fd_d = fd_det(dt=DT, group_modes_by=groups, apply_harmonics=True)
    td_d = td_det(dt=DT, group_modes_by=groups, apply_harmonics=True)
    for row in (0, 1):
        assert np.isclose(
            ratio(fd_d[row], fd_h[row]), ratio(td_d[row], td_h[row]), rtol=1e-10
        )


def test_oversized_out_is_written_only_in_grid_columns(generator, fd_default):
    fd, total, f = fd_default
    out = np.zeros(f.size + 17, dtype=np.complex128)
    result = fd(dt=DT, apply_harmonics=True, out=out)
    assert result is out
    assert np.allclose(out[: f.size], total, rtol=0, atol=1e-10 * np.abs(total).max())
    assert np.all(out[f.size :] == 0)


def _spa_reference(fd, j, F):
    """S(F) for mode j by brute force: every stationary point on the whole trajectory from dense
    sampling plus brentq on the exact phase-spline frequency, then the legacy SPA formula."""
    trajectory = fd.trajectory_result
    mode = np.asarray(fd.mode_result.modes_arr[j])
    num_modes = fd.mode_result.modes_arr.shape[0]
    t = np.linspace(trajectory.t[0], trajectory.t[-1], 40001)
    g = _mode_frequency(trajectory, mode, t) - F
    S = 0j
    for a in np.where(np.sign(g[:-1]) * np.sign(g[1:]) < 0)[0]:
        ts = brentq(
            lambda s: _mode_frequency(trajectory, mode, s)[0] - F,
            t[a],
            t[a + 1],
            xtol=1e-12,
        )
        Fdot = _mode_frequency(trajectory, mode, ts, order=2)[0]
        Fddot = _mode_frequency(trajectory, mode, ts, order=3)[0]
        phase = 2 * np.pi * _mode_frequency(trajectory, mode, ts, order=0)[0]
        # fd.spline(...).squeeze()s a length-1 t-axis, so a scalar ts gives shape (ninterps,)
        # rather than (ninterps, 1); index the mode directly instead of the brief's [:, 0].
        y = np.asarray(fd.spline(np.atleast_1d(ts)))
        A = y[j] + 1j * y[num_modes + j]
        x = 2 * np.pi * Fdot**3 / (3 * Fddot**2)
        spafunc = 1j * np.sqrt(x + 0j) * np.exp(-1j * x) * kv(1 / 3, -1j * x)
        amp = -Fdot / abs(Fddot) * 2 / np.sqrt(3) * spafunc / np.sqrt(x + 0j)
        S += A * amp * np.exp(1j * (2 * np.pi * F * ts - phase))
    return S


@pytest.mark.parametrize("polish_steps", [0, 1, 2])
@pytest.mark.parametrize("mode", [(2, 2, 0, 0), (2, 1, 0, -1), (2, 0, 0, 1)])
def test_kernel_matches_brute_force_spa(generator, mode, polish_steps):
    """(2, 0, 0, 1) has a frequency turnover in this fixture (checked below), so bins near the
    turnover frequency have two stationary points."""
    # polish_steps=0 uses the Hermite frequency model only, i.e. legacy-level accuracy (~1e-3).
    rtol = 1e-3 if polish_steps == 0 else 1e-5
    fd = _fd_module(generator)
    j = _mode_index(fd, mode)
    trajectory = generator.trajectory_result
    F_track = _mode_frequency(
        trajectory, mode, np.linspace(trajectory.t[0], trajectory.t[-1], 4001)
    )
    if mode == (2, 0, 0, 1):
        Fdot_track = _mode_frequency(
            trajectory,
            mode,
            np.linspace(trajectory.t[0], trajectory.t[-1], 4001),
            order=2,
        )
        assert Fdot_track.min() < 0 < Fdot_track.max()
    out = fd(
        dt=DT,
        group_modes_by=_selection(fd, [j]),
        apply_harmonics=False,
        polish_steps=polish_steps,
    )
    f = fd.frequencies
    weights = np.asarray(fd.summation_weights)
    num_modes = fd.mode_result.modes_arr.shape[0]
    l, m, k, n = mode
    w_plus, w_conj = weights[j], (-1) ** (l + k) * weights[num_modes + j]
    inside = np.where((f > F_track.min()) & (f < F_track.max()))[0]
    # include the bins nearest the frequency extrema, where turnovers put two stationary points
    picks = np.unique(
        np.concatenate([inside[:: max(1, inside.size // 8)], inside[:3], inside[-3:]])
    )
    for i in picks:
        S = _spa_reference(fd, j, f[i])
        if m != 0:
            assert np.isclose(
                out[1, i], w_conj * np.conj(S), rtol=rtol, atol=1e-9 * abs(S)
            ), (mode, f[i])
        mirror = 2 * (f.size // 2) - i
        if 0 <= mirror < f.size:
            assert np.isclose(
                out[0, mirror], w_plus * S, rtol=rtol, atol=1e-9 * abs(S)
            ), (mode, f[i])


def test_waveform_model_fd_output_uses_the_new_mode_sum():
    from few.summation.lmkn import LMKNInterpolatedFDModeSum

    gen = ShimWaveform(force_backend="cpu")(
        dict(PARAMS),
        output_domain="fd",
        output_frame="source",
        trajectory_kwargs=dict(duration=2e5),
    )
    assert type(gen.instantiated_summation_module) is LMKNInterpolatedFDModeSum
    h = gen.get_polarisations(dt=DT, output_frame="source")
    assert h.ndim == 1 and np.all(np.isfinite(h)) and np.abs(h).max() > 0


def test_legacy_fd_code_is_gone():
    import importlib.util

    from few.core.globals import get_backend

    assert importlib.util.find_spec("few.summation.fdinterp") is None
    assert not hasattr(get_backend("cpu"), "get_waveform_generic_fd_wrap")


@pytest.mark.skipif(
    not __import__("few.core.globals", fromlist=["has_backend"]).has_backend("gpu"),
    reason="no GPU backend available",
)
def test_gpu_matches_cpu(generator):
    import dataclasses

    from few.core.globals import get_backend
    from few.summation.lmkn import LMKNInterpolatedFDModeSum

    cpu = _fd_module(generator)(dt=DT, group_modes_by="multipole", apply_harmonics=True)
    # sum the same (host-built) mode result on the GPU: copy its arrays to the device; the
    # trajectory result stays on the host, as in the waveform model
    gpu_backend = get_backend("gpu")

    def to_device(v):
        if isinstance(v, np.ndarray):
            return gpu_backend.xp.asarray(v)
        if isinstance(v, dict):
            return {k: to_device(x) for k, x in v.items()}
        return v

    mode_result = generator.mode_result
    fields = {
        f.name: to_device(getattr(mode_result, f.name))
        for f in dataclasses.fields(mode_result)
    }
    fields["backend"] = gpu_backend
    gpu_mode_result = dataclasses.replace(mode_result, **fields)
    gpu_module = LMKNInterpolatedFDModeSum(
        generator.trajectory_result, gpu_mode_result, "source", force_backend="gpu"
    )
    gpu = gpu_module(dt=DT, group_modes_by="multipole", apply_harmonics=True)
    gpu = gpu.get() if hasattr(gpu, "get") else np.asarray(gpu)
    assert np.allclose(gpu, cpu, rtol=1e-10, atol=1e-10 * np.abs(cpu).max())


def test_degenerate_mode_warning_fires_once_and_only_for_summed_modes(
    generator, monkeypatch, caplog
):
    fd = _fd_module(generator)
    modes = np.array(fd.mode_result.modes_arr).copy()
    modes[0, 1:] = 0  # make the first stored mode degenerate (m = k = n = 0)
    monkeypatch.setattr(fd.mode_result, "modes_arr", modes)
    excluded = _selection(
        fd, range(1, modes.shape[0])
    )  # every mode except the degenerate one
    with caplog.at_level(logging.WARNING, logger="few"):
        fd(dt=DT, group_modes_by=excluded)
    assert "m = k = n = 0" not in caplog.text
    with caplog.at_level(logging.WARNING, logger="few"):
        fd(dt=DT)
        fd(dt=DT)
    assert caplog.text.count("m = k = n = 0") == 1


def test_default_grid_setup_is_reused_between_calls(generator, monkeypatch):
    from few.summation.lmkn import LMKNInterpolatedFDModeSum

    fd = _fd_module(generator)
    first = fd(dt=DT, apply_harmonics=True).copy()
    calls = []
    original = fd.backend.get_fd_bin_ranges_wrap

    def counting(*args):
        calls.append(args[9])  # sign
        return original(*args)

    monkeypatch.setattr(
        LMKNInterpolatedFDModeSum, "get_fd_bin_ranges", property(lambda self: counting)
    )
    second = fd(
        dt=DT, group_modes_by="mode", apply_harmonics=False
    )  # same grid and window
    assert calls == []
    third = fd(dt=DT, apply_harmonics=True)
    assert calls == [] and np.array_equal(first, third)
    fd(
        dt=DT, duration=0.5 * generator.trajectory_result.t[-1]
    )  # new window: recomputed
    assert calls
    assert second.shape[0] == 2 * fd.mode_result.modes_arr.shape[0]


def test_amplitude_splines_are_fitted_once_per_precision(generator):
    """The fit precision is set by `spline_precision` (double by default), independently of the
    summation precision. Each precision's fit is made on first use and reused; `spline` gives the
    single-precision fit when that is the only one, and the double fit otherwise."""
    from few.summation.lmkn import LMKNInterpolatedTDModeSum

    td = LMKNInterpolatedTDModeSum(
        generator.trajectory_result,
        generator.mode_result,
        "source",
        force_backend="cpu",
    )
    assert td._amplitude_splines == {}
    knot_values = np.array(td._amplitude_knot_values)

    with pytest.raises(ValueError, match="spline_precision"):
        td(dt=DT, spline_precision="half")
    assert td._amplitude_splines == {}

    single = td(dt=DT, precision="double", spline_precision="single").copy()
    assert set(td._amplitude_splines) == {"single"}
    single_fit = td.amplitude_spline("single")
    assert single_fit.precision == "single"
    assert td.spline is single_fit
    # the knot values are not kept beside the fits
    assert td._amplitude_knot_values is None
    td(dt=DT, spline_precision="single")
    assert td.amplitude_spline("single") is single_fit

    # the default fit is double, whatever the summation precision
    td(dt=DT, precision="single")
    assert set(td._amplitude_splines) == {"single", "double"}
    double_fit = td.amplitude_spline("double")
    assert double_fit.precision == "double"
    assert td.spline is double_fit
    double = td(dt=DT, precision="double").copy()
    assert td.amplitude_spline("double") is double_fit
    assert td.amplitude_spline("single") is single_fit
    # the second fit took its knot values from the first, unchanged
    np.testing.assert_array_equal(double_fit.y, knot_values)
    np.testing.assert_array_equal(single_fit.y, knot_values)

    assert np.abs(single - double).max() <= 1e-5 * np.abs(double).max()


def test_spline_property_fits_in_double_when_nothing_is_fitted(generator):
    from few.summation.lmkn import LMKNInterpolatedTDModeSum

    td = LMKNInterpolatedTDModeSum(
        generator.trajectory_result,
        generator.mode_result,
        "source",
        force_backend="cpu",
    )
    assert td.spline.precision == "double"
    assert set(td._amplitude_splines) == {"double"}
