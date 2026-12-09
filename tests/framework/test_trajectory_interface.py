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


# --- names the trajectory does not understand ---


@pytest.mark.parametrize(
    "name, hint", [("p0", "now 'p'"), ("ecc", "'ecc'"), ("Phi_phi0", "now 'Phi_phi'")]
)
def test_an_input_parameter_the_trajectory_does_not_understand_is_rejected(name, hint):
    """Such a parameter would be ignored, leaving a default in its place without a word."""
    trajectory = EvolveTrajectory(model=ShimInspiralPEX)
    with pytest.raises(ValueError, match="does not understand") as error:
        trajectory({**PARAMS, name: 1.0}, duration=1e5)
    assert hint in str(error.value)


def test_parameters_of_the_other_stages_of_a_waveform_are_accepted():
    """A dictionary of waveform parameters can be handed to the trajectory as it is."""
    trajectory = EvolveTrajectory(model=ShimInspiralPEX)
    waveform_parameters = dict(PARAMS, distance=1.0, theta=0.7, Phi_phi=1.0, mu=10.0)
    assert set(waveform_parameters) <= trajectory.known_input_parameters
    trajectory(
        {k: v for k, v in waveform_parameters.items() if k != "mu"}, duration=1e5
    )


def test_extra_input_parameters_extends_the_accepted_names():
    trajectory = EvolveTrajectory(model=ShimInspiralPEX)
    trajectory.extra_input_parameters.add("my_parameter")
    trajectory({**PARAMS, "my_parameter": 1.0}, duration=1e5)


@pytest.mark.parametrize(
    "name, hint", [("T", "now 'duration'"), ("abs_tolerance", "abs_tol"), ("bogus", "")]
)
def test_a_trajectory_option_which_does_not_exist_is_rejected(name, hint):
    trajectory = EvolveTrajectory(model=ShimInspiralPEX)
    with pytest.raises(TypeError, match="unexpected keyword argument") as error:
        trajectory(dict(PARAMS), duration=1e5, **{name: 1.0})
    assert name in str(error.value) and hint in str(error.value)


def test_an_event_declares_the_input_parameters_it_reads():
    from few.odeint.base import EventGroupBase

    class Passive(EventGroupBase):
        input_parameters = ("my_parameter",)
        num_events = 1

        def event_distance_functions(self, t, y, spline_info, integrator):
            return [1.0 + integrator.model.parameters["my_parameter"]]

    trajectory = EvolveTrajectory(model=ShimInspiralPEX, events=[Passive()])
    assert "my_parameter" in trajectory.known_input_parameters
    trajectory({**PARAMS, "my_parameter": 1.0}, duration=1e5)
    with pytest.raises(ValueError, match="does not understand"):
        EvolveTrajectory(model=ShimInspiralPEX)(
            {**PARAMS, "my_parameter": 1.0}, duration=1e5
        )
