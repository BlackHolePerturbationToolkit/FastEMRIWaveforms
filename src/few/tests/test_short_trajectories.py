"""Waveform generation from trajectories with too few points for the banded spline solve,
to test the polynomial fallback in the spline solver.
"""

import numpy as np
import pytest

from few.interpolate.piecewise import MIN_SPLINE_KNOTS

PARAMS = dict(
    m1=1e6,
    m2=10.0,
    chi1=0.5,
    p=10.0,
    e=0.3,
    x=1.0,
    distance=1.0,
    theta=0.7,
    phi=-np.pi / 2,
)
DT = 1.0


def _to_host(arr):
    """Bring a backend array (NumPy or CuPy) to the host as a NumPy array."""
    return arr.get() if hasattr(arr, "get") else np.asarray(arr)


@pytest.fixture(scope="module")
def model():
    from few.waveform.models import GSFEccentricWaveform

    return GSFEccentricWaveform()


# durations short enough that the adaptive integrator saves only a handful of points
@pytest.mark.parametrize("duration", [1.0, 10.0, 100.0])
def test_short_trajectory_generates_a_waveform(model, duration):
    generator = model(
        dict(PARAMS),
        output_domain="td",
        output_frame="source",
        trajectory_kwargs=dict(duration=duration),
    )

    # make sure the polynomial fallback is actually exercised
    t = _to_host(generator.trajectory_result.t)
    assert 2 <= len(t) < MIN_SPLINE_KNOTS

    h = _to_host(generator.get_polarisations(dt=DT, output_frame="source"))
    # sized from the trajectory's end time, which can round to just below the requested duration
    assert h.size == int(t[-1] / DT) + 1
    assert np.all(np.isfinite(h))
    assert np.any(h != 0)


def test_start_on_the_inner_edge_raises_a_clear_waveform_error(model):
    """A trajectory started exactly on the domain's inner edge ends where it starts. That single
    point is a valid trajectory (and amplitude) result, but has no waveform to sum over, so the
    waveform raises a clear error rather than failing inside the spline."""
    domain_parameters = model.trajectory_generator.model.model_parameters
    params = dict(PARAMS)
    params["p"] = domain_parameters.min_p(
        params["e"], x=params["x"], chi1=params["chi1"]
    )

    generator = model(
        dict(params), output_domain=None, trajectory_kwargs=dict(duration=100.0)
    )
    assert generator.trajectory_result.npoints == 1

    with pytest.raises(ValueError, match="BoundaryStoppingCondition"):
        model(
            dict(params),
            output_domain="td",
            output_frame="source",
            trajectory_kwargs=dict(duration=100.0),
        )
