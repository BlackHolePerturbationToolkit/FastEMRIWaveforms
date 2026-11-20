"""
Regression tests for the mode transforms used to recover modes a grid does not store. The
eccentric equatorial spin flip itself is checked for each model by the mirror-symmetry tests in
tests/models.
"""

import numpy as np
import pytest


def test_spin_flip_transform_refuses_a_family_with_polar_modes():
    """The eccentric equatorial spin-flip symmetry does not hold for families with k != 0
    modes (for spherical orbits it moves k -> -k - 2m, even for k = 0), so the transform must
    refuse retrograde input for such a mode library rather than apply the wrong relation."""
    from few.amplitude.base import PositiveInclinationModeTransform
    from few.amplitude.library import ModeBuilder, ModeLibrary
    from few.amplitude.models.kerrspherical import KerrSphericalInterpAmplitude

    # The spherical model itself is not available (no data), but its mode library is.
    library = ModeLibrary(
        mode_numbers=ModeBuilder()(**KerrSphericalInterpAmplitude.mode_builder_kwargs),
        mode_labels=["l", *KerrSphericalInterpAmplitude.mode_frequency_labels],
    )
    transform = PositiveInclinationModeTransform()
    p = np.linspace(6.0, 9.0, 4)
    e = np.zeros(4)
    k_zero_modes = np.array([[2, 2, 0, 0], [3, 1, 0, 0]])
    with pytest.raises(NotImplementedError, match="polar"):
        transform.apply(np, library, 0.5, p, e, -np.ones(4), k_zero_modes)
    # prograde input needs no spin flip, so it is unaffected
    transform.apply(np, library, 0.5, p, e, np.ones(4), k_zero_modes)


def test_kerrspherical_needs_no_spin_flip():
    """KerrSpherical restricts a >= 0 and covers retrograde orbits with x < 0 instead."""
    from few.amplitude.base import SignedInclinationModeTransform
    from few.amplitude.models.kerrspherical import KerrSphericalInterpAmplitude
    from few.parameters.models import KerrSphericalModelParameters

    # Checked on the class and its parameters: the model itself is not available (no data).
    assert isinstance(KerrSphericalInterpAmplitude.mode_transform, SignedInclinationModeTransform)
    assert KerrSphericalInterpAmplitude.model_parameters_class is KerrSphericalModelParameters
    parameters = KerrSphericalModelParameters(kind="amplitude")
    assert parameters["chi1"].bounds[0] == 0
    with pytest.raises(ValueError, match="chi1"):
        parameters.check_bounds(dict(chi1=-0.5, p=8.0, x=0.7))
