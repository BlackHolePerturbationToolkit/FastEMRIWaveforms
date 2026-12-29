"""The trajectory interface (`few.trajectory.interface.EvolveTrajectory`)."""

import gc
import tracemalloc

import pytest

from few.trajectory.interface import EvolveTrajectory
from few.trajectory.models import PN5

from .shims import ShimInspiralPEX

PARAMS = dict(m1=1e5, m2=10.0, chi1=0.5, p=7.0, e=0.4, x=1.0)
PN5_PARAMS = dict(
    m1=1e6,
    m2=10.0,
    chi1=0.9,
    p=12.0,
    e=0.5,
    Y=0.7,
    Phi_phi=0.0,
    Phi_theta=0.0,
    Phi_r=0.0,
)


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


# --- buffer cleanup and memory retention on failed trajectories ---


def test_max_iter_failure_releases_buffers_and_restores_buffer_length():
    """Failing with max_iter must release grown scratch caches, restore the initial
    buffer_length, and leave subsequent short trajectories compact."""
    trajectory = EvolveTrajectory(model=PN5, buffer_length=16, max_iter=150)

    with pytest.raises(
        ValueError, match="Integration did not converge within max_iter"
    ):
        trajectory(dict(PN5_PARAMS), duration=1e7, max_step_size=1e2)

    integrator = trajectory.integrator
    assert integrator.buffer_length == 16
    assert integrator.t_cache.size == 0
    assert integrator.spline_cache.size == 0
    assert integrator.npoints == 0
    assert integrator.last_error is None

    # A normal short trajectory after the failure must start at the initial buffer size
    # and return compact spline coefficients rather than a view of an oversized buffer.
    result = trajectory(dict(PN5_PARAMS), duration=1e5)
    assert integrator.buffer_length == 16
    assert result.spline_coeffs is not None
    assert result.spline_coeffs.base is None
    assert result.spline_coeffs.shape[0] == len(result)


def test_trajectory_result_spline_coeffs_does_not_pin_oversized_buffer():
    """Returned TrajectoryResult.spline_coeffs must own only its actual trajectory knots,
    not hold a view onto the full allocated integrator scratch buffer."""
    trajectory = EvolveTrajectory(model=ShimInspiralPEX, buffer_length=200)
    result = trajectory(dict(PARAMS), duration=1e4)
    assert len(result) < 50
    assert result.spline_coeffs is not None
    assert result.spline_coeffs.base is None
    assert result.spline_coeffs.shape[0] == len(result)


def test_repeated_pn5_max_iter_failures_do_not_accumulate_memory():
    """Repeated PN5 non-convergence failures must not accumulate unbounded Python memory."""
    trajectory = EvolveTrajectory(model=PN5, buffer_length=32, max_iter=300)

    # Warm up JIT compilation before taking the memory baseline.
    with pytest.raises(
        ValueError, match="Integration did not converge within max_iter"
    ):
        trajectory(dict(PN5_PARAMS), duration=1e7, max_step_size=1e2)

    gc.collect()
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        for _ in range(15):
            with pytest.raises(
                ValueError, match="Integration did not converge within max_iter"
            ):
                trajectory(dict(PN5_PARAMS), duration=1e7, max_step_size=1e2)
        gc.collect()
        after, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert after - baseline < 256 * 1024
    assert trajectory.integrator.buffer_length == 32
    assert trajectory.integrator.spline_cache.size == 0
