"""The trajectory interface (`few.trajectory.interface.EvolveTrajectory`)."""

import pytest

from few.trajectory.interface import EvolveTrajectory

from .shims import ShimInspiralPEX

PARAMS = dict(m1=1e5, m2=10.0, chi1=0.5, p=7.0, e=0.4, x=1.0)


@pytest.mark.parametrize("fraction", [0.99, 0.999])
def test_trajectory_never_extends_past_the_requested_duration(fraction):
    """A duration just short of the plunge must end the trajectory at that duration, even when
    the plunge falls within the final step."""
    trajectory = EvolveTrajectory(model=ShimInspiralPEX)
    plunge = trajectory(dict(PARAMS), duration=1e7).t[-1]
    duration = fraction * plunge
    assert trajectory(dict(PARAMS), duration=duration).t[-1] == pytest.approx(
        duration, rel=1e-12
    )
