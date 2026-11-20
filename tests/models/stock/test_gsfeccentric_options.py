"""The construction options of the KerrEccentric trajectory and amplitude models, set through
`GSFEccentricWaveform`."""


def test_trajectory_options_are_honoured():
    from few.trajectory.models import PN5Fallback
    from few.waveform.models import GSFEccentricWaveform

    model = GSFEccentricWaveform(
        trajectory_model_kwargs=dict(
            downsample=[(2, 2, 2), (1, 1, 1)], fallback=PN5Fallback
        )
    )
    interpolant = model.trajectory_generator.model.flux_interpolant
    assert interpolant.y1dot_spl["regionA"].nx == 64
    assert isinstance(interpolant.fallback, PN5Fallback)


def test_amplitude_options_are_honoured():
    from few.waveform.models import GSFEccentricWaveform

    assert (
        GSFEccentricWaveform(
            amplitude_model_kwargs=dict(downsample_Z=2)
        ).amplitude_generator.downsample_Z
        == 2
    )
