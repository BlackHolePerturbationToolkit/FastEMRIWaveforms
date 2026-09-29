"""Regression tests for the waveform model interface (`few.waveform.base.WaveformModelBase`)."""

import numpy as np
import pytest

from few.amplitude.ylm import ModeHarmonicGenerator

PARAMS = dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.3, x=1.0, distance=1.0, theta=0.7, phi=-np.pi / 2)
CALL = dict(output_domain="td", output_frame="source", trajectory_kwargs=dict(duration=1e4))


def _to_host(arr):
    """Bring a backend array (NumPy or CuPy) to the host as a NumPy array."""
    return arr.get() if hasattr(arr, "get") else np.asarray(arr)


class _MarkedHarmonics(ModeHarmonicGenerator):
    """A harmonic generator distinguishable from the default, for checking which one is used."""


def _eccentric_model(**kwargs):
    from few.waveform.models import GSFEccentricWaveform

    return GSFEccentricWaveform(**kwargs)


def test_calling_a_model_does_not_modify_the_callers_parameters():
    params = dict(PARAMS)
    generator = _eccentric_model()(params, **CALL)
    assert params == PARAMS
    # the derived parameters are still available, on the generator
    assert {"M", "mu", "q", "nu"} <= set(generator.input_parameters)


def test_harmonic_generator_class_is_used_to_build_the_harmonics():
    from few.waveform.models import GSFEccentricWaveform

    class Custom(GSFEccentricWaveform):
        @property
        def harmonic_generator_class(self):
            return _MarkedHarmonics

    assert type(_eccentric_model().harmonic_generator) is ModeHarmonicGenerator
    custom = Custom()
    assert type(custom.harmonic_generator) is _MarkedHarmonics
    # the model's harmonic generator is the one its mode generator uses
    assert custom.harmonic_generator is custom.mode_generator.harmonic_generator


def test_harmonic_generator_kwargs_reach_the_harmonic_generator_class():
    model = _eccentric_model(
        mode_generator_kwargs=dict(harmonic_generator_kwargs=dict(apply_polarization_angle=True))
    )
    assert model.mode_generator.harmonic_generator.apply_polarization_angle is True


def test_an_explicit_harmonic_generator_takes_precedence():
    from few.amplitude.models.kerreccentric import KerrEccentricInterpAmplitude

    library = KerrEccentricInterpAmplitude().mode_library
    explicit = _MarkedHarmonics(mode_library=library)
    model = _eccentric_model(mode_generator_kwargs=dict(harmonic_generator=explicit))
    assert model.mode_generator.harmonic_generator is explicit


def test_default_harmonics_give_the_same_waveform_as_explicit_ones():
    """Building the harmonics from `harmonic_generator_class` must not change the default waveform."""
    default = _eccentric_model()
    harmonics = ModeHarmonicGenerator(mode_library=default.amplitude_generator.mode_library)
    explicit = _eccentric_model(mode_generator_kwargs=dict(harmonic_generator=harmonics))
    h_default = _to_host(default(dict(PARAMS), **CALL).get_polarisations(dt=10.0, output_frame="source"))
    h_explicit = _to_host(explicit(dict(PARAMS), **CALL).get_polarisations(dt=10.0, output_frame="source"))
    assert np.array_equal(h_default, h_explicit)


def test_trajectory_options_reach_only_the_trajectory():
    from few.trajectory.models import PN5Fallback

    model = _eccentric_model(
        trajectory_model_kwargs=dict(use_rhs_kernel=True, downsample=[(2, 2, 2), (1, 1, 1)])
    )
    assert model.trajectory_generator.integrator.use_rhs_kernel is True
    assert model.trajectory_generator.model.flux_interpolant.y1dot_spl["regionA"].nx == 64

    with_fallback = _eccentric_model(trajectory_model_kwargs=dict(fallback=PN5Fallback))
    assert isinstance(with_fallback.trajectory_generator.model.flux_interpolant.fallback, PN5Fallback)


def test_amplitude_options_reach_only_the_amplitude_model():
    model = _eccentric_model(amplitude_model_kwargs=dict(downsample_Z=2))
    assert model.amplitude_generator.downsample_Z == 2


def test_force_backend_reaches_every_generator():
    model = _eccentric_model(force_backend="cpu")
    assert model.backend_name == "cpu"
    assert model.amplitude_generator.backend_name == "cpu"
    assert model.mode_generator.backend_name == "cpu"


@pytest.mark.parametrize(
    "options",
    [
        dict(use_rhs_kernel=True),  # a trajectory option outside trajectory_model_kwargs
        dict(amplitude_kwargs={}),  # the __call__ name, passed to the constructor
    ],
)
def test_an_option_without_a_destination_is_rejected(options):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        _eccentric_model(**options)
