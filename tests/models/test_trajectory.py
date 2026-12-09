"""Generic tests for trajectory models, run for every case in `cases.TRAJECTORY_CASES`."""

import pickle

import numpy as np
import pytest

from few.constants import YRSID_SI
from few.parameters.masses import populate_dict_with_mass_parameters

DURATION = 0.5 * YRSID_SI


@pytest.fixture(scope="module")
def result(trajectory, trajectory_case):
    return trajectory(dict(trajectory_case.params), duration=DURATION)


def _fresh_model(trajectory, params=None):
    """A newly built instance of the model. Building some stock models takes seconds, so the
    tests use the module's `trajectory.model` wherever the model need not be fresh."""
    model = type(trajectory.model)()
    if params is not None:
        model.set_parameters(populate_dict_with_mass_parameters(dict(params)))
    return model


def _used_model(trajectory, params):
    """The module's model, which has already run trajectories, with `params` set."""
    model = trajectory.model
    model.set_parameters(populate_dict_with_mass_parameters(dict(params)))
    return model


def _assert_states_close(a, b, rtol):
    """Compare state vectors (n_elements, n_points) element by element, relative to each
    element's scale along the trajectory."""
    assert a.shape == b.shape
    scale = np.abs(b).max(axis=1, keepdims=True)
    assert np.all(np.abs(a - b) <= rtol * scale)


# --- the result -------------------------------------------------------------------------


def test_result_matches_the_model_and_inputs(trajectory, trajectory_case, result):
    model = trajectory.model
    assert result.state_vector_labels == model.state_vector_labels
    assert result.y.shape == (model.num_state_elements, len(result.t))
    assert np.all(np.isfinite(result.y))
    assert result.t[0] == 0.0 and np.all(np.diff(result.t) > 0)
    assert result.t[-1] == pytest.approx(DURATION, rel=1e-12)
    y0 = model.state_vector_dict_to_array(dict(trajectory_case.params))
    assert np.array_equal(result.y[:, 0], y0)


def test_trajectory_ends_on_the_forward_boundary(trajectory, trajectory_case):
    long = trajectory(dict(trajectory_case.params), duration=100 * YRSID_SI)
    assert long.t[-1] < 100 * YRSID_SI
    model = trajectory.model
    distances = np.array([model.distance_to_forward_boundary(y) for y in long.y.T])
    assert np.all(distances[:-1] > 0)
    assert distances[-1] == pytest.approx(0.0, abs=1e-8)


def test_initial_p_can_be_recovered_from_the_time_to_plunge(
    trajectory, trajectory_case
):
    if "p" not in trajectory.model.state_vector_labels:
        pytest.skip("model does not evolve p")
    long = trajectory(dict(trajectory_case.params), duration=100 * YRSID_SI)
    params = dict(trajectory_case.params)
    p0 = trajectory.adjust_input_parameter_for_duration(params, long.t[-1], "p")
    assert p0 == pytest.approx(trajectory_case.params["p"], abs=1e-8)
    assert params == trajectory_case.params  # the caller's inputs are left alone


@pytest.mark.parametrize("duration", [1.0, 10.0])
def test_very_short_trajectories(trajectory, trajectory_case, duration):
    short = trajectory(dict(trajectory_case.params), duration=duration)
    assert len(short) >= 2
    assert short.t[-1] == pytest.approx(duration, rel=1e-12)
    assert np.all(np.isfinite(short.y))


def test_invalid_parameters_are_rejected(trajectory, trajectory_case):
    for params in trajectory_case.invalid_params:
        with pytest.raises(ValueError):
            trajectory(dict(params), duration=DURATION)


# --- numerical consistency ----------------------------------------------------------------


def test_backwards_integration_returns_to_the_start(
    trajectory, trajectory_case, result
):
    end = dict(trajectory_case.params)
    end.update(zip(result.state_vector_labels, result.y[:, -1]))
    back = trajectory(end, duration=DURATION, integration_direction="backwards")
    assert back.t[-1] == pytest.approx(-DURATION, rel=1e-12)
    # the phases are compared relative to the phase accumulated along the trajectory
    scale = np.maximum(np.abs(result.y[:, 0]), np.abs(result.y[:, -1]))
    assert np.all(np.abs(back.y[:, -1] - result.y[:, 0]) <= 1e-8 * scale)


def test_fixed_steps_agree_with_the_dense_output(trajectory, trajectory_case, result):
    dt = DURATION / 50
    fixed = trajectory(
        dict(trajectory_case.params), duration=DURATION, fix_step_size=True, dt=dt
    )
    np.testing.assert_allclose(np.diff(fixed.t), dt)
    _assert_states_close(fixed.y, result(fixed.t).y, rtol=1e-8)


def test_rhs_kernel_matches_python_rhs(trajectory, trajectory_case, result):
    if not trajectory.model.has_rhs_kernel:
        pytest.skip("model has no RHS kernel")
    assert (
        trajectory.integrator.use_rhs_kernel
    )  # `result` comes from the kernel (the default)
    python = trajectory_case.build(use_rhs_kernel=False)
    a = python(dict(trajectory_case.params), duration=DURATION)
    _assert_states_close(a.y, result(a.t).y, rtol=1e-8)


def test_pickled_trajectory_reproduces_the_original(
    trajectory, trajectory_case, result
):
    restored = pickle.loads(pickle.dumps(trajectory))
    again = restored(dict(trajectory_case.params), duration=DURATION)
    assert np.array_equal(again.t, result.t)
    assert np.array_equal(again.y, result.y)


# --- the RHS ------------------------------------------------------------------------------
# Models cache quantities between RHS evaluations; a stale cache must never leak into them.


def test_rhs_depends_only_on_the_state(trajectory, trajectory_case, result):
    state_a, state_b = result.y[:, 0].copy(), result.y[:, -1].copy()
    model = _used_model(trajectory, trajectory_case.params)
    first = np.array(model(state_a.copy()))
    model(state_b.copy())
    assert np.array_equal(model(state_a.copy()), first)

    direct = np.zeros_like(state_a)
    model.evaluate_rhs(
        direct, state_a.copy()
    )  # called directly, after state_b was cached
    assert np.array_equal(direct, first)


def test_new_parameters_replace_the_old(trajectory, trajectory_case, result):
    other = dict(trajectory_case.params, m2=2 * trajectory_case.params["m2"])
    state = result.y[:, 0].copy()
    model = _used_model(trajectory, trajectory_case.params)
    model(state.copy())
    model.set_parameters(populate_dict_with_mass_parameters(dict(other)))
    assert np.array_equal(
        model(state.copy()), _fresh_model(trajectory, other)(state.copy())
    )


def test_using_a_model_before_setting_its_parameters_says_what_to_do(
    trajectory, result
):
    with pytest.raises(AttributeError, match="set_parameters"):
        _fresh_model(trajectory)(result.y[:, 0].copy())


# --- symmetries and invariances -----------------------------------------------------------


def test_initial_phases_only_offset_the_phases(trajectory, trajectory_case, result):
    """The orbit-averaged evolution does not depend on the phases."""
    phase_labels = trajectory.model.phase_labels
    shifted = trajectory(
        dict(trajectory_case.params, **{label: 1.0 for label in phase_labels}),
        duration=DURATION,
    )
    assert np.array_equal(shifted.t, result.t)
    for i, label in enumerate(result.state_vector_labels):
        offset = 1.0 if label in phase_labels else 0.0
        np.testing.assert_allclose(
            shifted.y[i], result.y[i] + offset, rtol=1e-14, atol=1e-9
        )


def test_total_mass_only_sets_the_time_scale(trajectory, trajectory_case):
    """In units of the total mass, the trajectory depends only on the mass ratio."""
    params = trajectory_case.params
    a = trajectory(dict(params), duration=1e6, in_coordinate_time=False)
    b = trajectory(
        dict(params, m1=3 * params["m1"], m2=3 * params["m2"]),
        duration=1e6,
        in_coordinate_time=False,
    )
    assert np.array_equal(a.t, b.t)
    assert np.array_equal(a.y, b.y)


def test_adiabatic_evolution_scales_with_the_mass_ratio(trajectory, trajectory_case):
    """At adiabatic order the slow variables evolve on the time scale M / nu, and the phases
    are of order 1 / nu."""
    if "adiabatic" not in trajectory_case.tags:
        pytest.skip("not an adiabatic model")
    params = trajectory_case.params
    m_total = params["m1"] + params["m2"]
    other = dict(params, m1=m_total - 2 * params["m2"], m2=2 * params["m2"])
    nu = populate_dict_with_mass_parameters(dict(params))["nu"]
    nu_other = populate_dict_with_mass_parameters(dict(other))["nu"]

    a = trajectory(dict(params), duration=1e6, in_coordinate_time=False)
    b = trajectory(dict(other), duration=1e6, in_coordinate_time=False)(
        a.t * nu / nu_other
    )
    phases = np.isin(a.state_vector_labels, trajectory.model.phase_labels)
    b_rescaled = np.where(phases[:, None], b.y * nu_other / nu, b.y)
    _assert_states_close(b_rescaled, a.y, rtol=1e-8)


def test_mirror_symmetry(trajectory, trajectory_case, result):
    """Reversing the spin axis gives the same evolution, with the odd elements negated."""
    if trajectory_case.mirror is None:
        pytest.skip("no mirror symmetry declared for this model")
    mirrored = trajectory(
        trajectory_case.mirror(dict(trajectory_case.params)), duration=DURATION
    )
    np.testing.assert_allclose(mirrored.t, result.t, rtol=1e-12)
    sign = np.where(
        np.isin(result.state_vector_labels, trajectory_case.odd_labels), -1.0, 1.0
    )
    _assert_states_close(mirrored.y, sign[:, None] * result.y, rtol=1e-11)
