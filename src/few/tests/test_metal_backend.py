"""Tests for the Apple Metal backend: explicit selection, and its time-domain mode sum against
the CPU kernel."""

import numpy as np
import pytest

from few import get_backend, has_backend
from few.cutils import CUDA_BACKENDS, BackendAccessException

requires_metal = pytest.mark.skipif(
    not has_backend("metal"),
    reason="Metal backend unavailable (not built, or no Metal device)",
)


def test_metal_is_never_selected_automatically():
    from few.summation.lmkn import LMKNInterpolatedTDModeSum

    assert "metal" not in CUDA_BACKENDS
    assert has_backend("gpu") == has_backend("cuda")
    assert "metal" not in LMKNInterpolatedTDModeSum.supported_backends()


@pytest.mark.skipif(has_backend("metal"), reason="Metal backend is available")
def test_unavailable_metal_raises():
    # not built (not Apple Silicon, or FEW_WITH_METAL=OFF), disabled, or no Metal device
    with pytest.raises(BackendAccessException):
        get_backend("metal")
    assert get_backend("cpu").name == "cpu"


@requires_metal
def test_features():
    backend = get_backend("metal")
    assert backend.xp is np
    assert backend.uses_metal and backend.uses_gpu and backend.uses_numpy
    assert not (backend.uses_cupy or backend.uses_cuda)
    assert not get_backend("cpu").uses_metal


# ---------------------------------------------------------------------------------------------
# The summation kernel on synthetic input
# ---------------------------------------------------------------------------------------------


def kernel_args(
    wave, knots, interp, phases, ylms, modes, dt, t0=0.0, single=False, t_out=None
):
    """Arguments of `get_waveform_wrap` for an ungrouped sum.

    `interp` has shape (4, n_knots, 2 * n_modes), `phases` (8, n_knots, 3) and `modes`
    (n_modes, 4) with columns (l, m, k, n).
    """
    knots = np.ascontiguousarray(knots, dtype=np.float64)
    n_out = len(wave)
    direction = 1.0 if knots[-1] >= knots[0] else -1.0
    if t_out is None:
        bounds = np.ceil(direction * (knots - t0) / dt)
        bounds[-1] = np.floor(direction * (knots[-1] - t0) / dt) + 1
        grid = np.zeros(1)
    else:
        grid = np.ascontiguousarray(t_out, dtype=np.float64)
        bounds = np.searchsorted(direction * grid, direction * knots, side="right")
        bounds[0] = np.searchsorted(direction * grid, direction * knots[:1], side="left")[0]
    bounds = np.clip(bounds, 0, n_out).astype(np.int32)
    return [
        wave,
        knots,
        np.ascontiguousarray(interp, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(phases, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(ylms, dtype=np.complex128),
        np.ascontiguousarray(np.asarray(modes).T.reshape(-1), dtype=np.int32),
        bounds,
        len(knots),
        len(modes),
        n_out,
        t_out is not None,
        grid,
        t0,
        direction * dt,
        False,
        0,
        np.zeros(1, dtype=np.int32),
        single,
        -1,
    ]


def random_problem(rng, n_modes, knots, phase_offset=1e4):
    """Random splines and harmonics for modes sorted by (m, k, n, l), as the summation sorts them.
    Includes m = 0 modes (no conjugate term), negative indices, and runs of n with steps of 0, 1,
    2 and more."""
    modes = np.stack(
        [
            rng.integers(2, 6, n_modes),
            rng.integers(-3, 4, n_modes),
            rng.integers(-1, 2, n_modes),
            rng.integers(-6, 7, n_modes),
        ],
        axis=1,
    )
    modes = modes[np.lexsort((modes[:, 0], modes[:, 3], modes[:, 2], modes[:, 1]))]
    n_knots = len(knots)
    interp = rng.normal(size=(4, n_knots, 2 * n_modes))
    # coefficients of a cubic in t - t_knot: keep each term comparable over an interval
    width = np.abs(np.diff(knots)).max()
    interp *= (1.0 / width ** np.arange(4))[:, None, None]
    phases = rng.normal(size=(8, n_knots, 3))
    phases[0] += phase_offset
    ylms = rng.normal(size=2 * n_modes) + 1j * rng.normal(size=2 * n_modes)
    return interp, phases, ylms, modes


def run_both(args, **kwargs):
    """Run the CPU and Metal kernels on copies of the output array."""
    out = {}
    for name in ("cpu", "metal"):
        wave = args[0].copy()
        get_backend(name).get_waveform_wrap(wave, *args[1:], **kwargs)
        out[name] = wave
    return out["cpu"], out["metal"]


@requires_metal
@pytest.mark.parametrize("time_derivative", [False, True])
@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("n_modes", [1, 7, 700])  # 700: several chunks of 256 modes
def test_kernel_matches_cpu(single, n_modes, time_derivative):
    rng = np.random.default_rng(42 + n_modes)
    knots = np.array([0.0, 3.5, 8.0, 11.5, 20.0])
    interp, phases, ylms, modes = random_problem(rng, n_modes, knots)
    # the output starts before the first knot and ends after the last: those samples are skipped
    seed = np.full(60, 2 - 3j)
    args = kernel_args(seed, knots, interp, phases, ylms, modes, dt=0.5, t0=-2.0, single=single)
    cpu, metal = run_both(args, time_derivative=time_derivative)
    assert not np.array_equal(cpu, seed)
    # the phases change by several radians per unit time, which scales the derivative
    scale = np.sqrt(n_modes) * (30 if time_derivative else 1)
    # both kernels work in single precision here, but round differently
    tolerance = 2e-4 if single else 1e-11
    np.testing.assert_allclose(metal, cpu, rtol=0, atol=tolerance * scale)
    # the sum is added to the output, and samples outside the knots are left alone
    outside = cpu == seed
    assert outside[:4].all() and outside[-15:].all()
    np.testing.assert_array_equal(metal[outside], seed[outside])


@requires_metal
@pytest.mark.parametrize("single", [False, True])
def test_kernel_custom_time_grid_and_backward_knots(single):
    rng = np.random.default_rng(7)
    for knots in (np.array([0.0, 2.0, 4.5, 9.0]), np.array([9.0, 4.5, 2.0, 0.0])):
        interp, phases, ylms, modes = random_problem(rng, 12, knots)
        direction = 1.0 if knots[-1] >= knots[0] else -1.0
        # irregular samples ordered along the trajectory, with some outside it and on the knots
        t_out = direction * np.sort(
            direction * np.r_[rng.uniform(-1.0, 10.0, 80), knots]
        )
        args = kernel_args(
            np.zeros(len(t_out), dtype=np.complex128), knots, interp, phases, ylms, modes,
            dt=0.0, single=single, t_out=t_out,
        )
        cpu, metal = run_both(args)
        assert np.count_nonzero(cpu) > 60
        np.testing.assert_allclose(metal, cpu, rtol=0, atol=1e-3 if single else 3e-11)
        np.testing.assert_array_equal(metal == 0, cpu == 0)

        # a uniform grid along a backward trajectory
        args = kernel_args(
            np.zeros(40, dtype=np.complex128), knots, interp, phases, ylms, modes,
            dt=0.25, t0=knots[0], single=single,
        )
        cpu, metal = run_both(args)
        np.testing.assert_allclose(metal, cpu, rtol=0, atol=1e-3 if single else 3e-11)


@requires_metal
def test_kernel_batches():
    # more samples than fit in one batch of GPU work
    n_out = (1 << 22) + 1000
    knots = np.array([0.0, 0.4 * n_out, 1.0 * n_out])
    rng = np.random.default_rng(3)
    interp, phases, ylms, modes = random_problem(rng, 2, knots, phase_offset=0.0)
    phases[1] += 300.0
    args = kernel_args(
        np.zeros(n_out, dtype=np.complex128), knots, interp, phases, ylms, modes, dt=1.0
    )
    cpu, metal = run_both(args)
    np.testing.assert_allclose(metal, cpu, rtol=0, atol=1e-11)


def constant_mode(wave, value=1.0):
    """One positive-m mode of constant amplitude and zero phase, sampled at t = 0, 1, 2, ..."""
    knots = np.arange(4, dtype=np.float64)
    interp = np.zeros((4, 4, 2))
    interp[0, :, 0] = value
    phases = np.zeros((8, 4, 3))
    return kernel_args(
        wave, knots, interp, phases, np.array([1, 0], dtype=np.complex128), [[2, 2, 0, 0]], dt=1.0
    )


@requires_metal
@pytest.mark.parametrize("single", [False, True])
def test_strided_and_unaligned_outputs(single):
    for step in (2, -2):
        base = np.arange(12, dtype=np.complex128) - 2j
        expected = base.copy()
        expected[::step][:4] += 1
        args = constant_mode(base[::step][:4])
        args[17] = single
        get_backend("metal").get_waveform_wrap(*args)
        np.testing.assert_array_equal(base, expected)

    storage = bytearray(1 + 6 * np.dtype(np.complex128).itemsize)
    wave = np.ndarray(6, dtype=np.complex128, buffer=storage, offset=1)
    wave[:] = 2 - 3j
    assert not wave.flags.aligned
    args = constant_mode(wave[:4])
    args[17] = single
    get_backend("metal").get_waveform_wrap(*args)
    np.testing.assert_array_equal(wave[:4], 3 - 3j)
    np.testing.assert_array_equal(wave[4:], 2 - 3j)


@requires_metal
def test_invalid_buffers_are_rejected_before_accumulating():
    wave = np.zeros(4, dtype=np.complex128)
    for position, value, exception in (
        (2, np.zeros(31), ValueError),  # amplitude spline too short
        (5, np.zeros(4, dtype=np.int64), TypeError),  # wrong mode index type
        (6, np.array([0, 3, 2, 4], dtype=np.int32), RuntimeError),  # decreasing bounds
        (6, np.array([0, 1, 2, 9], dtype=np.int32), RuntimeError),  # bounds beyond the output
        (1, np.array([0.0, 1.0, 1.0, 3.0]), RuntimeError),  # empty knot interval with samples
        (13, float("nan"), ValueError),
    ):
        args = constant_mode(wave)
        args[position] = value
        with pytest.raises(exception):
            get_backend("metal").get_waveform_wrap(*args)
        np.testing.assert_array_equal(wave, 0)

    wave.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        get_backend("metal").get_waveform_wrap(*constant_mode(wave))

    # the Metal kernel itself has no mode grouping: the backend sends that to the CPU kernel
    args = constant_mode(np.zeros(4, dtype=np.complex128))
    args[14] = True
    with pytest.raises(NotImplementedError):
        get_backend("metal")._metal_summation.get_waveform_wrap(*args)


@requires_metal
@pytest.mark.parametrize("single", [False, True])
def test_unrepresentable_inputs_are_rejected(single):
    # single and double-single values are float32s: reject what they cannot hold
    for position, index, value in (
        (2, 3 * 8, np.inf),
        (2, 1 * 8 + 2, 1e39),
        (4, 0, complex(np.nan, 0)),
        (4, 0, 1e39),
    ):
        wave = np.zeros(4, dtype=np.complex128)
        args = constant_mode(wave)
        args[17] = single
        args[position] = args[position].copy()
        args[position][index] = value
        with pytest.raises(RuntimeError, match="float32 range"):
            get_backend("metal").get_waveform_wrap(*args)
        np.testing.assert_array_equal(wave, 0)


@requires_metal
def test_long_segments_with_tiny_cubic_terms():
    # The cubic coefficient of a small mode on 1e8 s segments is ~1e-36: in seconds, its low
    # float32 word would flush to zero. The kernel evaluates the cubic in normalised time.
    width, amplitude = 1e8, 1e-12
    wave = np.zeros(31, dtype=np.complex128)
    interp = np.zeros((4, 4, 2))
    interp[0, :, 0] = amplitude
    interp[3, :, 0] = amplitude / width**3
    args = kernel_args(
        wave, width * np.arange(4.0), interp, np.zeros((8, 4, 3)),
        np.array([1, 0], dtype=np.complex128), [[2, 2, 0, 0]], dt=width / 10,
    )
    get_backend("metal").get_waveform_wrap(*args)
    s = np.r_[np.tile(np.arange(10) / 10, 3), 1.0]
    np.testing.assert_allclose(wave, amplitude * (1 + s**3), rtol=1e-13, atol=0)


@requires_metal
def test_small_evolution_on_large_phase():
    # the base phases are reduced modulo 2 pi in double precision before reaching the GPU
    knots = np.array([0.0, 4.0, 8.0, 12.0])
    for offset in (2.0**33, -(2.0**33)):
        wave = np.zeros(4, dtype=np.complex128)
        interp = np.zeros((4, 4, 2))
        interp[0, :, 0] = 1
        phases = np.zeros((8, 4, 3))
        phases[0, 0, 0] = offset
        phases[1, 0, 0] = 0.5
        args = kernel_args(
            wave, knots, interp, phases, np.array([1, 0], dtype=np.complex128),
            [[2, 1, 0, 0]], dt=1.0,
        )
        cpu, metal = run_both(args)
        expected = np.exp(-1j * (offset + np.arange(4) / 8))
        np.testing.assert_allclose(cpu, expected, atol=1e-6, rtol=0)
        np.testing.assert_allclose(metal, cpu, atol=1e-13, rtol=0)


# ---------------------------------------------------------------------------------------------
# Waveforms
# ---------------------------------------------------------------------------------------------

PARAMS = dict(m1=1e5, m2=10.0, chi1=0.5, p=7.0, e=0.4, x=1.0, distance=1.0, theta=0.7, phi=-np.pi / 2)
DT = 4.0


@pytest.fixture(scope="module")
def generators():
    """A short eccentric inspiral on the CPU and Metal backends."""
    from few.waveform.models import GSFEccentricWaveform

    return {
        name: GSFEccentricWaveform(force_backend=name)(
            dict(PARAMS), output_frame="source", trajectory_kwargs=dict(duration=2e5)
        )
        for name in ("cpu", "metal")
    }


def relative_difference(a, b):
    assert a.shape == b.shape
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


@requires_metal
def test_waveform_modules_use_metal(generators):
    summation = generators["metal"].instantiated_summation_module
    assert summation.backend_name == "metal"
    assert summation.xp is np


@requires_metal
@pytest.mark.parametrize(
    "kwargs",
    [dict(), dict(t0=3e4, duration=3e5), dict(t_out=np.linspace(-1e3, 1.5e5, 4001)[::-1])],
    ids=["default", "window", "t_out"],
)
def test_waveform_matches_cpu(generators, kwargs):
    kwargs = {"dt": DT, **kwargs}
    reference = generators["cpu"].get_polarisations(precision="double", **kwargs)
    assert np.count_nonzero(reference) > 1000
    double = generators["metal"].get_polarisations(precision="double", **kwargs)
    assert get_backend("metal").last_gpu_seconds > 0
    assert relative_difference(double, reference) < 1e-12
    single = generators["metal"].get_polarisations(precision="single", **kwargs)
    assert relative_difference(single, reference) < 1e-5
    assert not np.array_equal(single, double)
    np.testing.assert_array_equal(double == 0, reference == 0)


@requires_metal
def test_waveform_time_derivative_matches_cpu(generators):
    reference = generators["cpu"].get_polarisations(dt=DT, precision="double", time_derivative=True)
    waveform = generators["cpu"].get_polarisations(dt=DT, precision="double")
    assert relative_difference(reference, waveform) > 0.5  # not the waveform itself
    double = generators["metal"].get_polarisations(dt=DT, precision="double", time_derivative=True)
    assert relative_difference(double, reference) < 1e-12
    single = generators["metal"].get_polarisations(dt=DT, precision="single", time_derivative=True)
    assert relative_difference(single, reference) < 1e-5
    assert not np.array_equal(single, double)


@requires_metal
def test_grouped_sums_fall_back_to_the_cpu_kernel(generators):
    for kwargs in (dict(group_modes_by="m"), dict(group_modes_by="m", time_derivative=True)):
        for precision in ("single", "double"):
            cpu = generators["cpu"].get_polarisations(dt=DT, precision=precision, **kwargs)
            metal = generators["metal"].get_polarisations(dt=DT, precision=precision, **kwargs)
            assert np.count_nonzero(cpu) > 1000
            np.testing.assert_array_equal(metal, cpu)


@requires_metal
def test_half_precision_is_cuda_only(generators):
    with pytest.raises(ValueError, match="CUDA"):
        generators["metal"].get_polarisations(dt=DT, precision="half")
