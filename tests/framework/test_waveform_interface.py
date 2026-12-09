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


# --- names that no stage of the model understands ---


@pytest.mark.parametrize(
    "name, hint",
    [
        ("Phi_phi0", "now 'Phi_phi'"),  # FEW v2 names
        ("a", "now 'chi1'"),
        ("dist", "now 'distance'"),
        ("qS", "now 'delta'"),
        ("distanse", "did you mean 'distance'"),  # a misspelling
        ("bogus", "'bogus'"),
    ],
)
def test_an_input_parameter_no_stage_understands_is_rejected(name, hint):
    """Such a parameter would be ignored, leaving a default in its place without a word."""
    with pytest.raises(ValueError, match="does not understand") as error:
        ShimWaveform()({**WAVEFORM_PARAMS, name: 1.0}, **CALL)
    assert hint in str(error.value)


@pytest.mark.parametrize(
    "parameters",
    [
        dict(WAVEFORM_PARAMS),
        # any complete set of mass parameters, and the names derived from them
        {
            **{k: v for k, v in WAVEFORM_PARAMS.items() if k not in ("m1", "m2")},
            "M": 1e6 + 10.0,
            "q": 1e5,
        },
        # the observer-frame angles in place of the source-frame ones
        {
            **{k: v for k, v in WAVEFORM_PARAMS.items() if k not in ("theta", "phi")},
            "alpha": 0.1,
            "delta": 0.2,
            "thetazS": 0.3,
            "phizS": 0.4,
        },
        # the initial phases, and a parameter the model checks against its implicit value
        {**WAVEFORM_PARAMS, "Phi_phi": 1.0, "Phi_r": 2.0, "chi2": 0.0},
    ],
)
def test_the_input_parameters_of_every_stage_are_accepted(parameters):
    model = ShimWaveform()
    assert set(parameters) <= model.known_input_parameters
    model(parameters, **CALL)


def test_checking_the_input_parameters_leaves_the_dictionary_alone():
    parameters = dict(WAVEFORM_PARAMS)
    ShimWaveform()(parameters, **CALL)
    assert parameters == WAVEFORM_PARAMS


def test_extra_input_parameters_declares_names_read_by_a_custom_stage():
    class Custom(ShimWaveform):
        extra_input_parameters = ("my_parameter",)

    parameters = {**WAVEFORM_PARAMS, "my_parameter": 1.0}
    with pytest.raises(ValueError, match="my_parameter"):
        ShimWaveform()(parameters, **CALL)
    Custom()(parameters, **CALL)


@pytest.mark.parametrize("output_domain", ["td", "fd"])
def test_a_summation_option_which_does_not_exist_is_rejected(output_domain):
    """`sum` takes ``**kwargs`` to leave aside the output settings of the other domain, which
    must not let a misspelt option through."""
    generator = ShimWaveform()(
        dict(WAVEFORM_PARAMS), **{**CALL, "output_domain": output_domain}
    )
    for method in (generator.get_polarisations, generator.get_multipoles):
        with pytest.raises(TypeError, match="unexpected keyword argument.*bogus"):
            method(dt=10.0, output_frame="source", bogus=1)
    # the options of `sum`, and the output settings it has no use for, still go through
    generator.get_polarisations(
        dt=10.0, output_frame="source", time_derivative=False, t_out=None, f_out=None
    )
