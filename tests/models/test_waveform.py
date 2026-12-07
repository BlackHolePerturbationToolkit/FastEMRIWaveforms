"""Generic tests for waveform models, run for every case in `cases.WAVEFORM_CASES`."""

import inspect

import numpy as np
import pytest

from few.constants import YRSID_SI
from few.interpolate.piecewise import MIN_SPLINE_KNOTS

from ..helpers import to_host

DT = 10.0
DURATION = 0.01 * YRSID_SI


def _generator(model, case, params=None, duration=DURATION, domain="td"):
    return model(
        dict(case.params if params is None else params),
        output_domain=domain,
        output_frame=case.frame,
        trajectory_kwargs=dict(duration=duration),
    )


def _double(generator, **kwargs):
    """Add ``precision="double"`` to `kwargs` if the generator's mode summation offers a
    choice of precision. The tests below compare waveforms to ~1e-12, well below the rounding
    of the default single-precision sum (~1e-6); `test_single_precision_is_close_to_double`
    covers the default."""
    summation = generator.instantiated_summation_module
    if "precision" in inspect.signature(summation.sum).parameters:
        kwargs.setdefault("precision", "double")
    return kwargs


def _polarisations(generator, frame, **kwargs):
    return to_host(
        generator.get_polarisations(output_frame=frame, **_double(generator, **kwargs))
    )


def _h(model, case, params=None, dt=DT, duration=DURATION, frame=None):
    generator = _generator(model, case, params, duration)
    return _polarisations(generator, frame or case.frame, dt=dt)


def _assert_same_signal(h, reference, rtol):
    assert h.shape == reference.shape
    assert np.abs(h - reference).max() <= rtol * np.abs(reference).max()


@pytest.fixture(scope="module")
def generator(waveform, waveform_case):
    return _generator(waveform, waveform_case)


@pytest.fixture(scope="module")
def h(generator, waveform_case):
    return _polarisations(generator, waveform_case.frame, dt=DT)


def test_polarisations_are_finite_and_span_the_trajectory(generator, h):
    t_end = to_host(generator.trajectory_result.t)[-1]
    assert np.iscomplexobj(h)
    assert h.shape == (int(t_end / DT) + 1,)
    assert np.all(np.isfinite(h))
    assert np.any(h != 0)


def test_single_precision_is_close_to_double(generator, waveform_case, h):
    """The default (single-precision) mode sum agrees with the double-precision one."""
    if "precision" not in _double(generator):
        pytest.skip("mode summation has no choice of precision")
    single = to_host(
        generator.get_polarisations(
            dt=DT, output_frame=waveform_case.frame, precision="single"
        )
    )
    _assert_same_signal(single, h, rtol=1e-5)
    assert _mismatch(single, h) < 1e-11


def _mismatch(a, b):
    """1 - Re<a, b> / (|a| |b|), computed without cancellation for mismatches far below 1e-8."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return (np.linalg.norm(a - b) ** 2 - (na - nb) ** 2) / (2 * na * nb)


@pytest.mark.parametrize("spline_precision", ["double", "single"])
def test_single_precision_is_close_to_double_for_physical_amplitudes(
    waveform, waveform_case, spline_precision
):
    """As `test_single_precision_is_close_to_double`, for an inspiral that plunges after a year,
    summed in the detector frame, with the amplitude splines fitted in either precision. The mode
    amplitudes are then fitted with their mass and distance
    scaling (~1e-22) on knots ~1e6 s apart, which puts their spline coefficients below float32's
    range unless the single-precision fit is normalised. The cadence is coarse: the precision of
    the sum does not depend on it."""
    if "p" not in waveform_case.params:
        pytest.skip("case has no semi-latus rectum to adjust")
    params = dict(waveform_case.params)
    params["p"] = waveform.trajectory_generator.adjust_input_parameter_for_duration(
        dict(params), YRSID_SI, "p"
    )
    generator = waveform(
        params,
        output_domain="td",
        output_frame="detector",
        trajectory_kwargs=dict(duration=YRSID_SI),
    )
    if "precision" not in _double(generator):
        pytest.skip("mode summation has no choice of precision")
    assert len(generator.trajectory_result) >= 2 * MIN_SPLINE_KNOTS
    h = _polarisations(generator, "detector", dt=100.0)
    single = to_host(
        generator.get_polarisations(
            dt=100.0,
            output_frame="detector",
            precision="single",
            spline_precision=spline_precision,
        )
    )
    _assert_same_signal(single, h, rtol=1e-5)
    assert _mismatch(single, h) < 1e-11


def test_calling_the_model_does_not_modify_the_inputs(waveform, waveform_case):
    params = dict(waveform_case.params)
    _generator(waveform, waveform_case, params)
    assert params == waveform_case.params


def test_repeated_calls_give_identical_output(waveform, waveform_case, h):
    np.testing.assert_array_equal(_h(waveform, waveform_case), h)


@pytest.mark.parametrize("duration", [1.0, 10.0, 100.0])
def test_short_trajectories(waveform, waveform_case, duration):
    """Trajectories too short for the banded spline solve use a polynomial fallback."""
    generator = _generator(waveform, waveform_case, duration=duration)
    t = to_host(generator.trajectory_result.t)
    assert 2 <= len(t) < MIN_SPLINE_KNOTS
    h = _polarisations(generator, waveform_case.frame, dt=1.0)
    assert h.size == int(t[-1]) + 1
    assert np.all(np.isfinite(h)) and np.any(h != 0)


def test_frequency_domain_output(waveform, waveform_case):
    if "fd" not in waveform.summation_options:
        pytest.skip("model has no frequency-domain output")
    generator = _generator(waveform, waveform_case, domain="fd")
    hf = to_host(generator.get_polarisations(dt=DT, output_frame=waveform_case.frame))
    assert np.all(np.isfinite(hf)) and np.any(hf != 0)


def test_modes_sum_to_the_polarisations(waveform, waveform_case, generator):
    if waveform.mode_generator is None or waveform_case.frame != "source":
        pytest.skip("needs source-frame output built from modes")
    h_source = _polarisations(generator, "source", dt=DT)
    for grouping in ("mode", "l", "m", "multipole"):
        modes = generator.get_modes(
            **_double(generator, dt=DT, group_modes_by=grouping, apply_harmonics=True)
        )
        _assert_same_signal(to_host(modes).sum(axis=0), h_source, rtol=1e-12)


# --- symmetries and invariances -----------------------------------------------------------


def test_sampling_rate_does_not_change_the_signal(waveform, waveform_case, h):
    coarse = _h(waveform, waveform_case, dt=2 * DT)
    _assert_same_signal(coarse, h[::2][: len(coarse)], rtol=1e-12)


def test_detector_frame_amplitude_falls_with_distance(waveform, waveform_case):
    near = _h(waveform, waveform_case, frame="detector")
    far = _h(
        waveform,
        waveform_case,
        dict(waveform_case.params, distance=2.0),
        frame="detector",
    )
    _assert_same_signal(2 * far, near, rtol=1e-12)


def test_total_mass_only_sets_the_scales(waveform, waveform_case, h):
    """At fixed mass ratio, h(t; lambda M) = lambda^k h(t / lambda; M), with k = 1 in the
    detector frame (amplitude ~ mu / distance) and k = 0 in the source frame."""
    lam = 2.0
    params = waveform_case.params
    heavy = _h(
        waveform,
        waveform_case,
        dict(params, m1=lam * params["m1"], m2=lam * params["m2"]),
        dt=lam * DT,
        duration=lam * DURATION,
    )
    scale = lam if waveform_case.frame == "detector" else 1.0
    n = min(len(heavy), len(h))
    _assert_same_signal(heavy[:n], scale * h[:n], rtol=1e-10)


def test_equatorial_reflection(waveform, waveform_case, h):
    """An equatorial source is symmetric under reflection through its orbital plane, which
    maps theta -> pi - theta, leaving h_plus unchanged and negating h_cross."""
    if "equatorial" not in waveform_case.tags:
        pytest.skip("not an equatorial model")
    params = waveform_case.params
    reflected = _h(waveform, waveform_case, dict(params, theta=np.pi - params["theta"]))
    _assert_same_signal(reflected, np.conj(h), rtol=1e-12)


def test_mirror_symmetry(waveform, waveform_case, h):
    """Describing the system with the spin axis reversed leaves the waveform unchanged."""
    if waveform_case.mirror is None:
        pytest.skip("no mirror symmetry declared for this model")
    mirrored = _h(waveform, waveform_case, waveform_case.mirror(waveform_case.params))
    _assert_same_signal(mirrored, h, rtol=1e-8)


# --- construction -------------------------------------------------------------------------


def test_an_unknown_option_is_rejected(waveform_case):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        waveform_case.build(not_an_option=True)


@pytest.mark.heavy  # builds a second copy of the model, amplitude data included
def test_forced_backend_reaches_every_generator(waveform_case):
    model = waveform_case.build(force_backend="cpu")
    generators = [model, model.amplitude_generator, model.mode_generator]
    assert all(g.backend_name == "cpu" for g in generators if g is not None)
