"""KerrSpherical's treatment of retrograde orbits."""

import pytest


def test_kerrspherical_needs_no_spin_flip():
    """KerrSpherical restricts a >= 0 and covers retrograde orbits with x < 0 instead."""
    from few.amplitude.base import SignedInclinationModeTransform
    from few.amplitude.models.kerrspherical import KerrSphericalInterpAmplitude
    from few.parameters.models import KerrSphericalModelParameters

    # Checked on the class and its parameters: the model itself is not available (no data).
    assert isinstance(
        KerrSphericalInterpAmplitude.mode_transform, SignedInclinationModeTransform
    )
    assert (
        KerrSphericalInterpAmplitude.model_parameters_class
        is KerrSphericalModelParameters
    )
    parameters = KerrSphericalModelParameters(kind="amplitude")
    assert parameters["chi1"].bounds[0] == 0
    with pytest.raises(ValueError, match="chi1"):
        parameters.check_bounds(dict(chi1=-0.5, p=8.0, x=0.7))
