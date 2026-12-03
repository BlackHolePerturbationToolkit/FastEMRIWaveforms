"""Tests for events with fixed stepping, which are discrete: detected and applied at the end of
the step in which they occur, without root-finding."""

import numpy as np
import pytest

from few.constants import YRSID_SI
from few.odeint.base import EventGroupBase
from few.trajectory.interface import EvolveTrajectory

from .shims import PEY_PARAMS, ShimInspiralPEY

PARAMS = PEY_PARAMS
DT = 1e5


class PThresholds(EventGroupBase):
    """Triggers as p passes each threshold, shifting Phi_phi by a fixed amount."""

    def __init__(self, thresholds, phase_shift=0.0):
        self.thresholds = np.asarray(thresholds, dtype=float)
        self.phase_shift = phase_shift
        self.spline_infos = []
        super().__init__()

    @property
    def num_events(self):
        return len(self.thresholds)

    def event_distance_functions(self, t, y, spline_info, integrator):
        self.spline_infos.append(spline_info)
        return y[0] - self.thresholds

    def action(self, t, y, spline_info, integrator, idx=0):
        y = y.copy()
        y[integrator.model.state_element_index("Phi_phi")] += self.phase_shift
        return y


def test_fixed_step_to_plunge():
    traj = EvolveTrajectory(model=ShimInspiralPEY)
    fixed = traj(dict(PARAMS), duration=4 * YRSID_SI, fix_step_size=True, dt=DT)
    adaptive = traj(dict(PARAMS), duration=4 * YRSID_SI)

    # stops at the last regular point before the boundary is crossed
    np.testing.assert_allclose(np.diff(fixed.t), DT)
    assert adaptive.t[-1] - DT < fixed.t[-1] < adaptive.t[-1]


def test_discrete_event_acts_at_end_of_step():
    event = PThresholds([8.0], phase_shift=1.0)
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
    result = traj(dict(PARAMS), duration=4 * YRSID_SI, fix_step_size=True, dt=DT)

    # events receive no dense output
    assert all(spline_info is None for spline_info in event.spline_infos)

    ((t_event, y_event),) = event.trigger_locations[0]
    i = np.argmin(np.abs(result.t - t_event * traj.t_conversion_factor))
    assert result.t[i] == pytest.approx(t_event * traj.t_conversion_factor)

    # the event triggers at the first grid point past the threshold
    p = result.y[0]
    assert p[i - 1] > 8.0 > p[i]

    # and its action is applied there, and kept by the following steps
    np.testing.assert_array_equal(result.y[:, i], y_event)
    # (the RHS does not depend on the phases, so the shift is all that changes)
    baseline = EvolveTrajectory(model=ShimInspiralPEY)(
        dict(PARAMS), duration=4 * YRSID_SI, fix_step_size=True, dt=DT
    )
    shift = result.y - baseline.y
    phi_index = traj.model.state_element_index("Phi_phi")
    np.testing.assert_allclose(shift[phi_index, :i], 0.0, atol=1e-9)
    np.testing.assert_allclose(shift[phi_index, i:], 1.0, rtol=1e-9)
    np.testing.assert_allclose(np.delete(shift, phi_index, axis=0), 0.0, atol=1e-12)


def test_simultaneous_discrete_events_raise():
    # two thresholds passed within one step
    event = PThresholds([8.0, 8.0 - 1e-9])
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
    with pytest.raises(ValueError, match="same fixed step"):
        traj(dict(PARAMS), duration=4 * YRSID_SI, fix_step_size=True, dt=DT)
