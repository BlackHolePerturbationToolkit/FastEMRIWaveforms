"""
Regression tests for the mode symmetries used to recover modes a grid does not store, in
particular the eccentric equatorial spin flip of
:class:`few.amplitude.base.PositiveInclinationModeTransform`,
``A_lmkn(-a, -x) = conj(A_{l,m,-k,-n}(a, x)) = (-1)^(l + k) A_{l,-m,k,n}(a, x)``.
"""

import numpy as np
import pytest

KWARGS = dict(require_mass_distance_amplitude_scaling=False)
POINTS = dict(p=np.linspace(9.0, 12.0, 6), e=np.full(6, 0.2))


def _to_host(arr):
    """Bring a backend array (NumPy or CuPy) to the host as a NumPy array."""
    return arr.get() if hasattr(arr, "get") else np.asarray(arr)


@pytest.fixture(scope="module")
def kerreccentric():
    from few.amplitude.models.kerreccentric import KerrEccentricInterpAmplitude

    return KerrEccentricInterpAmplitude()


def test_retrograde_amplitudes_are_conjugated_flipped_spin_modes(kerreccentric):
    """A_lmkn(a, x = -1) = conj(A_{l,m,-k,-n}(-a, x = +1)), for every stored mode."""
    modes = _to_host(kerreccentric.mode_library.mode_arr_no_mask)
    flipped = modes.copy()
    flipped[:, 2:] *= -1
    n = POINTS["p"].size
    retro = kerreccentric.get_amplitudes_from_model_parameters(
        dict(POINTS, chi1=0.5, x=-np.ones(n)), specific_modes=modes, **KWARGS
    ).amplitudes
    pro = kerreccentric.get_amplitudes_from_model_parameters(
        dict(POINTS, chi1=-0.5, x=np.ones(n)), specific_modes=flipped, **KWARGS
    ).amplitudes
    assert np.allclose(_to_host(retro), np.conj(_to_host(pro)), rtol=1e-12, atol=0)


def test_spin_flip_transform_refuses_a_family_with_polar_modes():
    """The eccentric equatorial spin-flip symmetry does not hold for families with k != 0
    modes (for spherical orbits it moves k -> -k - 2m, even for k = 0), so the transform must
    refuse retrograde input for such a mode library rather than apply the wrong relation."""
    from few.amplitude.base import PositiveInclinationModeTransform
    from few.amplitude.library import ModeBuilder, ModeLibrary
    from few.amplitude.models.kerrspherical import KerrSphericalInterpAmplitude

    library = ModeLibrary(
        mode_numbers=ModeBuilder()(**KerrSphericalInterpAmplitude.mode_builder_kwargs),
        mode_labels=["l", *KerrSphericalInterpAmplitude.mode_frequency_labels],
        force_backend="cpu",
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


def test_retrograde_waveform_equals_the_frame_rotated_prograde_waveform():
    """(a, x = -1) and (-a, x = +1) are one system described with the z axis along the spin
    and along the orbital angular momentum. Rotating by pi about the x axis maps the observer
    theta -> pi - theta and phi -> -phi; with phi locked at -pi/2 the latter is an initial
    Phi_phi of -pi. The prograde side uses no mode transform, so this checks the retrograde
    map against the physics, not against itself."""
    from few.constants import YRSID_SI
    from few.waveform.models import GSFEccentricWaveform

    base = dict(m1=1e6, m2=10.0, p=10.0, e=0.3, distance=1.0, phi=-np.pi / 2)

    def polarisations(params):
        generator = GSFEccentricWaveform()(
            dict(params),
            output_domain="td",
            output_frame="source",
            trajectory_kwargs=dict(duration=0.005 * YRSID_SI),
        )
        # double precision: the two descriptions of the system round differently in single (~1e-7)
        return _to_host(
            generator.get_polarisations(
                dt=10.0, output_frame="source", precision="double"
            )
        )

    theta = 0.7
    retro = polarisations(dict(base, chi1=0.5, x=-1.0, theta=theta))
    rotated = polarisations(
        dict(base, chi1=-0.5, x=1.0, theta=np.pi - theta, Phi_phi=-np.pi)
    )
    assert retro.shape == rotated.shape
    assert np.allclose(retro, rotated, rtol=1e-8, atol=1e-10 * np.abs(rotated).max())
