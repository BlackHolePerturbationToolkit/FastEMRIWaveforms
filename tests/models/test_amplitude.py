"""Generic tests for amplitude models, run for every case in `cases.AMPLITUDE_CASES`."""

import pickle

import numpy as np
import pytest

from few.constants import GPC_SI, MRSUN_SI

from ..helpers import to_host


def _amplitudes(model, params, **kwargs):
    kwargs.setdefault("require_mass_distance_amplitude_scaling", False)
    return model.get_amplitudes_from_model_parameters(dict(params), **kwargs)


def _npoints(params):
    return max(np.size(v) for v in params.values())


@pytest.fixture(scope="module")
def result(amplitude, amplitude_case):
    return _amplitudes(amplitude, amplitude_case.params)


@pytest.fixture(scope="module")
def mode_arr(amplitude):
    return to_host(amplitude.mode_library.mode_arr_no_mask)


def test_one_finite_complex_amplitude_per_mode_and_point(
    amplitude_case, result, mode_arr
):
    amps = to_host(result.amplitudes)
    assert amps.shape == (_npoints(amplitude_case.params), len(mode_arr))
    assert np.iscomplexobj(amps)
    assert np.all(np.isfinite(amps))
    assert np.any(amps != 0)


def test_mode_indices_are_unique(amplitude, mode_arr):
    assert mode_arr.shape[1] == len(amplitude.mode_library.mode_labels)
    assert len(np.unique(mode_arr, axis=0)) == len(mode_arr)


def test_specific_modes_match_the_full_evaluation(
    amplitude, amplitude_case, result, mode_arr
):
    rows = np.linspace(0, len(mode_arr) - 1, 7).astype(int)
    subset = _amplitudes(
        amplitude, amplitude_case.params, specific_modes=mode_arr[rows]
    )
    np.testing.assert_array_equal(
        to_host(subset.amplitudes), to_host(result.amplitudes)[:, rows]
    )


def test_pointwise_evaluation_matches_vectorised(amplitude, amplitude_case, result):
    full = to_host(result.amplitudes)
    for i in range(_npoints(amplitude_case.params)):
        point = {
            k: v[i : i + 1] if np.ndim(v) else v
            for k, v in amplitude_case.params.items()
        }
        np.testing.assert_allclose(
            to_host(_amplitudes(amplitude, point).amplitudes)[0],
            full[i],
            rtol=1e-10,
            atol=1e-12 * np.abs(full).max(),
        )  # (not exact: batched linear algebra may sum in a different order)


def test_mass_and_distance_only_set_the_scale_factor(amplitude, amplitude_case, result):
    """The amplitudes are dimensionless; the source's masses and distance only enter through
    the recorded scale factor."""
    masses = dict(m1=1e6, m2=10.0)
    near = _amplitudes(amplitude, dict(amplitude_case.params, **masses, distance=1.0))
    far = _amplitudes(amplitude, dict(amplitude_case.params, **masses, distance=2.0))
    np.testing.assert_array_equal(to_host(near.amplitudes), to_host(result.amplitudes))
    np.testing.assert_array_equal(to_host(far.amplitudes), to_host(result.amplitudes))
    expected = 1e6 * 10.0 / (1e6 + 10.0) * MRSUN_SI / GPC_SI
    assert near.mass_distance_amplitude_scale_factor == pytest.approx(
        expected, rel=1e-14
    )
    assert far.mass_distance_amplitude_scale_factor == pytest.approx(
        expected / 2, rel=1e-14
    )
    with pytest.raises(ValueError, match="distance"):
        _amplitudes(
            amplitude,
            amplitude_case.params,
            require_mass_distance_amplitude_scaling=True,
        )


def test_invalid_parameters_are_rejected(amplitude, amplitude_case):
    for params in amplitude_case.invalid_params:
        with pytest.raises(ValueError):
            _amplitudes(amplitude, params)


def test_pickled_model_reproduces_the_amplitudes(amplitude, amplitude_case, result):
    restored = pickle.loads(pickle.dumps(amplitude))
    np.testing.assert_array_equal(
        to_host(_amplitudes(restored, amplitude_case.params).amplitudes),
        to_host(result.amplitudes),
    )


def test_mirror_symmetry(amplitude, amplitude_case, result, mode_arr):
    """For equatorial (l, m, k, n) modes, reversing the spin axis gives
    A_lmkn(mirror) = conj(A_{l,m,-k,-n})."""
    if amplitude_case.mirror is None:
        pytest.skip("no mirror symmetry declared for this model")
    flipped = mode_arr.copy()
    flipped[:, 2:] *= -1
    mirrored = _amplitudes(
        amplitude, amplitude_case.mirror(amplitude_case.params), specific_modes=flipped
    )
    np.testing.assert_allclose(
        to_host(mirrored.amplitudes),
        np.conj(to_host(result.amplitudes)),
        rtol=1e-12,
        atol=0,
    )
