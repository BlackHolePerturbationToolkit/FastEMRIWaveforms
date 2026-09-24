"""Regression tests for the waveform model interface (`few.waveform.base.WaveformModelBase`)."""

import numpy as np
import pytest

from few.amplitude.ylm import ModeHarmonicGenerator

PARAMS = dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.3, x=1.0, distance=1.0, theta=0.7, phi=-np.pi / 2)
CALL = dict(output_domain="td", output_frame="source", trajectory_kwargs=dict(duration=1e4))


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
    from few.amplitude.models.kerrecceq import AmpInterpKerrEccEq

    library = AmpInterpKerrEccEq().mode_library
    explicit = _MarkedHarmonics(mode_library=library)
    model = _eccentric_model(mode_generator_kwargs=dict(harmonic_generator=explicit))
    assert model.mode_generator.harmonic_generator is explicit


def test_default_harmonics_give_the_same_waveform_as_explicit_ones():
    """Building the harmonics from `harmonic_generator_class` must not change the default waveform."""
    default = _eccentric_model()
    harmonics = ModeHarmonicGenerator(mode_library=default.amplitude_generator.mode_library)
    explicit = _eccentric_model(mode_generator_kwargs=dict(harmonic_generator=harmonics))
    h_default = np.asarray(default(dict(PARAMS), **CALL).get_polarisations(dt=10.0, output_frame="source"))
    h_explicit = np.asarray(explicit(dict(PARAMS), **CALL).get_polarisations(dt=10.0, output_frame="source"))
    assert np.array_equal(h_default, h_explicit)
