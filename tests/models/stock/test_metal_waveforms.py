"""Waveforms of a stock model on the Apple Metal backend against the CPU backend. (The summation
kernel is tested on synthetic input in `tests/framework/test_metal_backend.py`.)"""

import numpy as np
import pytest

from few import has_backend

requires_metal = pytest.mark.skipif(
    not has_backend("metal"),
    reason="Metal backend unavailable (not built, or no Metal device)",
)

PARAMS = dict(
    m1=1e5,
    m2=10.0,
    chi1=0.5,
    p=7.0,
    e=0.4,
    x=1.0,
    distance=1.0,
    theta=0.7,
    phi=-np.pi / 2,
)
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
    [
        dict(),
        dict(t0=3e4, duration=3e5),
        dict(t_out=np.linspace(-1e3, 1.5e5, 4001)[::-1]),
    ],
    ids=["default", "window", "t_out"],
)
def test_waveform_matches_cpu(generators, kwargs):
    kwargs = {"dt": DT, **kwargs}
    reference = generators["cpu"].get_polarisations(precision="double", **kwargs)
    assert np.count_nonzero(reference) > 1000
    double = generators["metal"].get_polarisations(precision="double", **kwargs)
    assert relative_difference(double, reference) < 1e-12
    single = generators["metal"].get_polarisations(precision="single", **kwargs)
    assert relative_difference(single, reference) < 1e-5
    assert not np.array_equal(single, double)
    np.testing.assert_array_equal(double == 0, reference == 0)


@requires_metal
def test_waveform_time_derivative_matches_cpu(generators):
    reference = generators["cpu"].get_polarisations(
        dt=DT, precision="double", time_derivative=True
    )
    waveform = generators["cpu"].get_polarisations(dt=DT, precision="double")
    assert relative_difference(reference, waveform) > 0.5  # not the waveform itself
    double = generators["metal"].get_polarisations(
        dt=DT, precision="double", time_derivative=True
    )
    assert relative_difference(double, reference) < 1e-12
    single = generators["metal"].get_polarisations(
        dt=DT, precision="single", time_derivative=True
    )
    assert relative_difference(single, reference) < 1e-5
    assert not np.array_equal(single, double)


@requires_metal
def test_grouped_sums_fall_back_to_the_cpu_kernel(generators):
    for kwargs in (
        dict(group_modes_by="m"),
        dict(group_modes_by="m", time_derivative=True),
    ):
        for precision in ("single", "double"):
            cpu = generators["cpu"].get_polarisations(
                dt=DT, precision=precision, **kwargs
            )
            metal = generators["metal"].get_polarisations(
                dt=DT, precision=precision, **kwargs
            )
            assert np.count_nonzero(cpu) > 1000
            np.testing.assert_array_equal(metal, cpu)


@requires_metal
def test_half_precision_is_cuda_only(generators):
    with pytest.raises(ValueError, match="CUDA"):
        generators["metal"].get_polarisations(dt=DT, precision="half")
