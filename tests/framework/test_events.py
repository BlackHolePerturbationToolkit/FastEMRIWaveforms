"""Tests for events: discrete events with fixed stepping (detected and applied at the end of the
step in which they occur, without root-finding), passive events, and events triggered at the
same point."""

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


# ---------------------------------------------------------------------------------------
# passive events, and events triggered at the same point
# ---------------------------------------------------------------------------------------

DURATION = 4 * YRSID_SI


def _modifying(thresholds):
    """Shifts Phi_phi as p passes each threshold."""
    return PThresholds(thresholds, phase_shift=1.0)


class PassivePThresholds(PThresholds):
    """Records the state as p passes each threshold."""

    @property
    def is_passive(self):
        return True

    def action(self, t, y, spline_info, integrator, idx=0):
        return y


class TerminalPThresholds(PassivePThresholds):
    @property
    def is_passive(self):
        return False

    @property
    def is_terminal(self):
        return True


class MisbehavingPassive(PThresholds):
    """Claims to be passive, but changes the state."""

    @property
    def is_passive(self):
        return True


def _run(events, **kwargs):
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=events)
    return traj, traj(dict(PARAMS), duration=DURATION, **kwargs)


def test_passive_event_leaves_trajectory_unchanged():
    _, baseline = _run(None)
    event = PassivePThresholds([9.0, 8.0])
    traj, result = _run([event])

    # no nodes are placed at passive events
    np.testing.assert_array_equal(result.t, baseline.t)
    np.testing.assert_array_equal(result.y, baseline.y)

    # but they are located, and recorded there
    for idx, threshold in enumerate(event.thresholds):
        ((t_event, y_event),) = event.trigger_locations[idx]
        assert y_event[0] == pytest.approx(threshold, abs=1e-8)
        assert result.t[0] < t_event * traj.t_conversion_factor < result.t[-1]
        assert t_event not in baseline.t / traj.t_conversion_factor


def test_passive_event_alongside_modifying_event():
    modifying = _modifying([8.0])
    passive = PassivePThresholds([8.0])
    _, alone = _run([_modifying([8.0])])
    traj, result = _run([modifying, passive])

    # the passive event has no effect on the trajectory
    np.testing.assert_array_equal(result.t, alone.t)
    np.testing.assert_array_equal(result.y, alone.y)

    # both are triggered at the same point, the passive event seeing the state before the jump
    ((t_mod, y_mod),) = modifying.trigger_locations[0]
    ((t_pas, y_pas),) = passive.trigger_locations[0]
    assert t_pas == t_mod
    phi_index = traj.model.state_element_index("Phi_phi")
    assert y_mod[phi_index] - y_pas[phi_index] == pytest.approx(1.0)
    np.testing.assert_array_equal(
        np.delete(y_mod, phi_index), np.delete(y_pas, phi_index)
    )


@pytest.mark.parametrize("same_group", [True, False])
def test_simultaneous_modifying_events_raise(same_group):
    events = (
        [_modifying([8.0, 8.0])]
        if same_group
        else [_modifying([8.0]), _modifying([8.0])]
    )
    with pytest.raises(ValueError, match="same point"):
        _run(events)


def test_modifying_and_terminal_events_raise():
    with pytest.raises(ValueError, match="same point"):
        _run([_modifying([8.0]), TerminalPThresholds([8.0])])


def test_simultaneous_terminal_events():
    first, second = TerminalPThresholds([8.0]), TerminalPThresholds([8.0])
    passive = PassivePThresholds([8.0])
    traj, result = _run([first, second, passive])

    (t_end,) = {first.trigger_locations[0][0][0], second.trigger_locations[0][0][0]}
    assert passive.trigger_locations[0][0][0] == t_end
    assert result.t[-1] == pytest.approx(t_end * traj.t_conversion_factor)
    assert result.y[0, -1] == pytest.approx(8.0, abs=1e-8)


def test_passive_event_after_terminal_event_not_triggered():
    passive = PassivePThresholds([7.9])
    _run([TerminalPThresholds([8.0]), passive])
    assert passive.trigger_locations[0] == []


def test_passive_event_beyond_duration_not_triggered():
    passive = PassivePThresholds([8.0])
    _, baseline = _run(None)
    p_end = baseline.y[0, -1]
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[passive])
    short = traj(dict(PARAMS), duration=baseline.t[-1] / 2)
    assert short.y[0, -1] > 8.0 > p_end
    assert passive.trigger_locations[0] == []


def test_passive_event_changing_state_raises():
    with pytest.raises(ValueError, match="Passive event"):
        _run([MisbehavingPassive([8.0], phase_shift=1.0)])


def test_passive_terminal_event_raises():
    class PassiveTerminal(PassivePThresholds):
        @property
        def is_terminal(self):
            return True

    with pytest.raises(ValueError, match="both passive and terminal"):
        EvolveTrajectory(model=ShimInspiralPEY, events=[PassiveTerminal([8.0])])


def test_fixed_step_passive_alongside_modifying_event():
    modifying = _modifying([8.0])
    passive = PassivePThresholds([8.0 - 1e-9])
    _, alone = _run([_modifying([8.0])], fix_step_size=True, dt=DT)
    _, result = _run([modifying, passive], fix_step_size=True, dt=DT)

    np.testing.assert_array_equal(result.y, alone.y)
    ((t_mod, _),) = modifying.trigger_locations[0]
    ((t_pas, _),) = passive.trigger_locations[0]
    assert t_pas == t_mod


def test_fixed_step_simultaneous_modifying_events_raise():
    with pytest.raises(ValueError, match="same fixed step"):
        _run([_modifying([8.0]), _modifying([8.0 - 1e-9])], fix_step_size=True, dt=DT)
