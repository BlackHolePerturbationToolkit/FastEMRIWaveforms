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


def test_batched_integrator_with_a_single_system_matches_the_default_integrator():
    """`batched=True` steps a batch of one system; it lacks the predictive step-size
    controller, so its knots differ, but the solution must agree to the tolerance."""
    default = EvolveTrajectory(model=ShimInspiralPEX)(dict(PARAMS), duration=1e7)
    batched = EvolveTrajectory(model=ShimInspiralPEX, batched=True)(
        dict(PARAMS), duration=1e7
    )
    assert batched.t[-1] == pytest.approx(default.t[-1], rel=1e-10)
    for label in ("p", "e", "Phi_phi", "Phi_r"):
        assert batched.get(label)[-1] == pytest.approx(
            default.get(label)[-1], rel=1e-8, abs=1e-4
        )
