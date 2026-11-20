"""The waveform model interface (`few.waveform.base.WaveformModelBase`)."""

import numpy as np
import pytest

from few.amplitude.ylm import ModeHarmonicGenerator

from ..helpers import to_host
from .shims import WAVEFORM_PARAMS, ShimAmplitude, ShimWaveform

CALL = dict(
    output_domain="td", output_frame="source", trajectory_kwargs=dict(duration=1e4)
)


class _MarkedHarmonics(ModeHarmonicGenerator):
    """A harmonic generator distinguishable from the default, for checking which one is used."""


def test_harmonic_generator_class_is_used_to_build_the_harmonics():
    class Custom(ShimWaveform):
        @property
        def harmonic_generator_class(self):
            return _MarkedHarmonics

    assert type(ShimWaveform().harmonic_generator) is ModeHarmonicGenerator
    custom = Custom()
    assert type(custom.harmonic_generator) is _MarkedHarmonics
    # the model's harmonic generator is the one its mode generator uses
    assert custom.harmonic_generator is custom.mode_generator.harmonic_generator


def test_harmonic_generator_kwargs_reach_the_harmonic_generator_class():
    model = ShimWaveform(
        mode_generator_kwargs=dict(
            harmonic_generator_kwargs=dict(apply_polarization_angle=True)
        )
    )
    assert model.mode_generator.harmonic_generator.apply_polarization_angle is True


def test_an_explicit_harmonic_generator_takes_precedence():
    explicit = _MarkedHarmonics(mode_library=ShimAmplitude().mode_library)
    model = ShimWaveform(mode_generator_kwargs=dict(harmonic_generator=explicit))
    assert model.mode_generator.harmonic_generator is explicit


def test_default_harmonics_give_the_same_waveform_as_explicit_ones():
    """Building the harmonics from `harmonic_generator_class` must not change the default waveform."""
    default = ShimWaveform()
    harmonics = ModeHarmonicGenerator(
        mode_library=default.amplitude_generator.mode_library
    )
    explicit = ShimWaveform(mode_generator_kwargs=dict(harmonic_generator=harmonics))
    h_default = to_host(
        default(dict(WAVEFORM_PARAMS), **CALL).get_polarisations(
            dt=10.0, output_frame="source"
        )
    )
    h_explicit = to_host(
        explicit(dict(WAVEFORM_PARAMS), **CALL).get_polarisations(
            dt=10.0, output_frame="source"
        )
    )
    assert np.array_equal(h_default, h_explicit)


def test_trajectory_options_reach_only_the_trajectory():
    model = ShimWaveform(
        trajectory_model_kwargs=dict(use_rhs_kernel=False, flux_scale=2.0)
    )
    assert model.trajectory_generator.integrator.use_rhs_kernel is False
    assert model.trajectory_generator.model.flux_scale == 2.0
    assert model.amplitude_generator.scale == 1.0


def test_amplitude_options_reach_only_the_amplitude_model():
    model = ShimWaveform(amplitude_model_kwargs=dict(scale=2.0))
    assert model.amplitude_generator.scale == 2.0
    assert model.trajectory_generator.model.flux_scale == 1.0


@pytest.mark.parametrize(
    "options",
    [
        dict(flux_scale=2.0),  # a trajectory option outside trajectory_model_kwargs
        dict(amplitude_kwargs={}),  # the __call__ name, passed to the constructor
    ],
)
def test_an_option_without_a_destination_is_rejected(options):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        ShimWaveform(**options)
