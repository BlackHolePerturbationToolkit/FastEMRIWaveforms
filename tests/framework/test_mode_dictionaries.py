"""Tests for the dictionary output of `get_modes` / `get_multipoles`.

Covers:
- key conventions of get_modes / get_multipoles dictionary output
- completeness of the dictionary against the ungrouped waveform
- consistency between mode groupings
- dictionary values being views of the summation output
"""

import functools

import numpy as np
import pytest

INPUTS = {
    "m1": 1e6,
    "m2": 1e1,
    "chi1": 0.7,
    "p": 12.0,
    "e": 0.2,
    "x": 1.0,
    "theta": 1.1,
    "phi": -np.pi / 2,
    "distance": 1.0,
}

DURATION = 1e4
DT = 100.0
GROUPINGS = ["mode", "l", "m", "multipole"]


@functools.cache
def build_generator():
    """Build a waveform generator for the test system (once: the model is large)."""
    from few.waveform.models import GSFEccentricWaveform

    model = GSFEccentricWaveform(force_backend="cpu")
    return model(
        dict(INPUTS),
        output_domain="td",
        output_frame="source",
        trajectory_kwargs=dict(duration=DURATION),
    )


def test_dict_completeness():
    """Every grouping's dictionary sums to the ungrouped waveform."""
    generator = build_generator()

    # double precision: in single precision the grouped and ungrouped sums round differently (~1e-6)
    total = generator.get_polarisations(
        output_frame="source", duration=DURATION, dt=DT, precision="double"
    )
    tolerance = 1e-12 * np.abs(total).max()

    for grouping in GROUPINGS:
        modes = generator.get_modes(
            group_modes_by=grouping,
            return_dict=True,
            duration=DURATION,
            dt=DT,
            apply_harmonics=True,
        )
        np.testing.assert_allclose(
            sum(modes.values()),
            total,
            atol=tolerance,
            err_msg=f"grouping '{grouping}' does not sum to the ungrouped waveform.",
        )


def test_cross_grouping_consistency():
    """Multipoles of a given l sum to that l's entry, across two independent groupings."""
    generator = build_generator()
    kwargs = dict(duration=DURATION, dt=DT, apply_harmonics=True)

    by_l = generator.get_modes(group_modes_by="l", return_dict=True, **kwargs)
    by_multipole = generator.get_modes(
        group_modes_by="multipole", return_dict=True, **kwargs
    )

    tolerance = 1e-12 * max(np.abs(value).max() for value in by_l.values())

    for l_value, expected in by_l.items():
        summed = sum(
            waveform
            for (l_index, _), waveform in by_multipole.items()
            if l_index == l_value
        )
        np.testing.assert_allclose(
            summed, expected, atol=tolerance, err_msg=f"l = {l_value} disagrees."
        )


def test_dictionary_keys():
    """Keys are the stored modes plus their conjugates, m = 0 modes appearing once."""
    generator = build_generator()
    kwargs = dict(duration=DURATION, dt=DT, apply_harmonics=True)

    modes_arr = np.asarray(generator.mode_result.modes_arr)
    assert np.any(modes_arr[:, 1] == 0), "test system has no m = 0 modes."
    assert np.all(modes_arr[:, 1] >= 0), "stored modes should all have m >= 0."

    modes = generator.get_modes(group_modes_by="mode", return_dict=True, **kwargs)
    expected_modes = {tuple(int(index) for index in mode) for mode in modes_arr}
    expected_modes |= {
        (int(l), -int(m), -int(k), -int(n)) for l, m, k, n in modes_arr if m != 0
    }
    assert set(modes) == expected_modes

    multipoles = generator.get_multipoles(return_dict=True, **kwargs)
    expected_multipoles = {(int(l), int(m)) for l, m in modes_arr[:, :2]}
    expected_multipoles |= {(int(l), -int(m)) for l, m in modes_arr[:, :2] if m != 0}
    assert set(multipoles) == expected_multipoles

    by_l = generator.get_modes(group_modes_by="l", return_dict=True, **kwargs)
    assert all(type(key) is int for key in by_l)
    assert set(by_l) == {int(l) for l in modes_arr[:, 0]}


def test_m_zero_modes_are_not_shadowed():
    """m = 0 modes with non-zero k or n keep their own content."""
    generator = build_generator()

    modes_arr = np.asarray(generator.mode_result.modes_arr)
    modes = generator.get_modes(
        group_modes_by="mode",
        return_dict=True,
        duration=DURATION,
        dt=DT,
        apply_harmonics=True,
    )

    shifted_m_zero_modes = [
        tuple(int(index) for index in mode)
        for mode in modes_arr
        if mode[1] == 0 and (mode[2] != 0 or mode[3] != 0)
    ]
    assert shifted_m_zero_modes, "test system has no m = 0 modes with non-zero k or n."

    for mode in shifted_m_zero_modes:
        assert np.any(modes[mode] != 0.0), f"m = 0 mode {mode} is empty."


def test_dictionary_values_are_views():
    """Dictionary values are rows of the summation output, not copies."""
    generator = build_generator()
    kwargs = dict(duration=DURATION, dt=DT, apply_harmonics=True)

    for grouping in ["l", "mode"]:
        shape = generator.get_modes(group_modes_by=grouping, **kwargs).shape
        out = np.zeros(shape, dtype=np.complex128)
        modes = generator.get_modes(
            group_modes_by=grouping, return_dict=True, out=out, **kwargs
        )

        for key, waveform in modes.items():
            assert np.shares_memory(waveform, out), (
                f"grouping '{grouping}' key {key} does not share memory with the output."
            )
            assert waveform.base is out, (
                f"grouping '{grouping}' key {key} is not a row of the output."
            )


def test_dictionary_requires_named_grouping():
    """Dictionary output rejects an absent or array-valued grouping."""
    generator = build_generator()
    kwargs = dict(duration=DURATION, dt=DT, apply_harmonics=True)

    with pytest.raises(ValueError):
        generator.get_modes(group_modes_by=None, return_dict=True, **kwargs)

    num_modes = generator.mode_result.modes_arr.shape[0]
    with pytest.raises(ValueError):
        generator.get_modes(
            group_modes_by=np.zeros(num_modes, dtype=np.int32),
            return_dict=True,
            **kwargs,
        )
