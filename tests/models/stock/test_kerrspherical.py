"""KerrSpherical's treatment of retrograde orbits."""

import numpy as np
import pytest


def test_kerrspherical_needs_no_spin_flip():
    """KerrSpherical restricts a >= 0 and covers retrograde orbits with x < 0 instead."""
    from few.amplitude.base import SignedInclinationModeTransform
    from few.amplitude.models.kerrspherical import KerrSphericalInterpAmplitude

    model = KerrSphericalInterpAmplitude()
    assert isinstance(model.mode_transform, SignedInclinationModeTransform)
    assert model.model_parameters["chi1"].bounds[0] == 0
    with pytest.raises(ValueError, match="chi1"):
        model.get_amplitudes_from_model_parameters(
            dict(chi1=-0.5, p=np.linspace(6.0, 9.0, 4), x=np.full(4, 0.7)),
            require_mass_distance_amplitude_scaling=False,
        )
