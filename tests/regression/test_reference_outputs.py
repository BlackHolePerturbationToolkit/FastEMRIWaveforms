"""The output of every stock model against stored reference output.

These tests say whether the results have changed, not whether they are right: see
:mod:`tests.regression.reference` for what to do when one fails. They run for every case in
`tests/models/cases.py`, on a small sample of each model's output: enough to notice a change,
and little enough to store as text (see :mod:`tests.regression.reference`).

The tolerances allow for the differences between platforms and backends. Against reference data
generated on macOS (arm64, CPU), the largest differences measured on Linux (x86-64) were 4e-12
for the trajectories, 5e-14 for the amplitudes and 2e-12 for the waveforms on the CPU backend,
and the same on the GPU backend except for the AAK waveform (1e-9, from its separate GPU
kernel). The tolerances sit a few orders of magnitude above these, and far below any change in a
model's physics or numerics.
"""

import numpy as np
import pytest

from few.constants import YRSID_SI

from ..helpers import to_host
from ..models.test_waveform import _double
from .reference import compare_with_reference, stored_reference

# marked here rather than in a collection hook, so that ``-m regression`` can select on it
pytestmark = pytest.mark.regression

TRAJECTORY_DURATION = 0.5 * YRSID_SI
TRAJECTORY_SAMPLES = 9
AMPLITUDE_MODES = 32
WAVEFORM_DURATION = 0.01 * YRSID_SI
WAVEFORM_DT = 50.0
WAVEFORM_SAMPLES = 64

# largest difference allowed, relative to the largest value of each array
TRAJECTORY_RTOL = 1e-9
AMPLITUDE_RTOL = 1e-11
WAVEFORM_RTOL = 1e-7


def test_trajectory_matches_reference(trajectory, trajectory_case, request):
    """The state along half a year of inspiral, at fixed times from the dense output."""
    result = trajectory(dict(trajectory_case.params), duration=TRAJECTORY_DURATION)
    t = np.linspace(0.0, TRAJECTORY_DURATION, TRAJECTORY_SAMPLES)
    compare_with_reference(
        request,
        f"trajectory_{trajectory_case.name}",
        {"t": t, "state": result(t).y},
        rtol=TRAJECTORY_RTOL,
    )


def test_amplitudes_match_reference(amplitude, amplitude_case, request):
    """The amplitudes of 32 modes spread over the mode list, at the first and last points of
    the case."""
    result = amplitude.get_amplitudes_from_model_parameters(
        dict(amplitude_case.params), require_mass_distance_amplitude_scaling=False
    )
    modes = to_host(result.modes_arr)
    amplitudes = to_host(result.amplitudes)
    columns = np.unique(np.linspace(0, modes.shape[0] - 1, AMPLITUDE_MODES).astype(int))
    compare_with_reference(
        request,
        f"amplitude_{amplitude_case.name}",
        {"modes": modes[columns], "amplitudes": amplitudes[[0, -1]][:, columns]},
        rtol=AMPLITUDE_RTOL,
    )


@pytest.mark.parametrize("domain", ["td", "fd"])
def test_waveform_matches_reference(waveform, waveform_case, domain, request):
    """64 samples of the polarisations of the first 0.01 yr of the waveform, and their norm
    over the whole stretch. The sum is in double precision where it offers the choice."""
    if domain not in waveform.summation_options:
        pytest.skip(f"model has no {domain} output")
    generator = waveform(
        dict(waveform_case.params),
        output_domain=domain,
        output_frame=waveform_case.frame,
        trajectory_kwargs=dict(duration=WAVEFORM_DURATION),
    )
    kwargs = (
        _double(generator, dt=WAVEFORM_DT) if domain == "td" else dict(dt=WAVEFORM_DT)
    )
    h = to_host(generator.get_polarisations(output_frame=waveform_case.frame, **kwargs))

    name = f"waveform_{domain}_{waveform_case.name}"
    if domain == "td":
        index = np.linspace(0, h.size - 1, WAVEFORM_SAMPLES).astype(int)
    else:
        # A short signal fills only narrow bands of the frequency grid, so evenly spaced bins
        # would nearly all be empty: sample the largest bins instead. They are chosen when the
        # reference is generated and stored with it, so that every comparison uses the same
        # bins; the norm covers the rest of the grid.
        stored = stored_reference(request, name)
        if stored is None:
            index = np.sort(np.argsort(np.abs(h))[-WAVEFORM_SAMPLES:])
        else:
            index = stored["index"]
    compare_with_reference(
        request,
        name,
        {
            "index": index,
            "h": h[index],
            "norm": np.linalg.norm(h),
            "size": np.array(h.size),
        },
        rtol=WAVEFORM_RTOL,
    )
