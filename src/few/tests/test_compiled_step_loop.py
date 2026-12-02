"""Tests for the JIT-compiled integration path: the model boundary kernel, the compiled step loop
(`DOPR853Jitted.run_steps`) and the default choice of the jitted RHS.

The compiled loop is an optimisation only: it must reproduce the Python integration loop
bit-for-bit, handing every step that needs event handling back to it.
"""

import numpy as np
import pytest

from few.odeint.integrate import Integrate
from few.trajectory.events import BoundaryStoppingCondition
from few.trajectory.interface import EvolveTrajectory
from few.trajectory.models import (
    InspiralPEXBase,
    KerrEccentric0PAFluxELQ,
    KerrEccentric0PAFluxPEX,
    PN5Fallback,
)
from few.parameters.masses import populate_dict_with_mass_parameters

YRSID = 31558149.763545603


def _set_up_model(chi1, x):
    model = KerrEccentric0PAFluxPEX()
    model.set_parameters(
        populate_dict_with_mass_parameters(dict(m1=1e6, m2=10.0, chi1=chi1, x=x))
    )
    return model


@pytest.mark.parametrize("chi1, x", [(0.9, 1.0), (0.9, -1.0), (-0.6, 1.0), (0.0, 1.0)])
def test_boundary_kernel_matches_python_distances(chi1, x):
    """The kernel evaluates the domain edges with the kernels the domain itself uses, so it must
    agree with the generic Python distances exactly, and give NaN where they raise."""
    model = _set_up_model(chi1, x)
    kernel = model.get_boundary_kernel()
    assert kernel is not None
    args = model.get_boundary_kernel_args()

    rng = np.random.default_rng(1234)
    for e in rng.uniform(0.0, 0.85, size=40):
        p_min = model.get_min_p(e, x)
        for p in (p_min - 1e-3, p_min + 1e-6, p_min + rng.uniform(0, 50), 199.0, 201.0):
            y = np.array([p, e, 0.0, 0.0])
            assert kernel(y, False, args) == InspiralPEXBase.distance_to_forward_boundary(
                model, y
            )
            try:
                expected = InspiralPEXBase.distance_to_backward_boundary(model, y)
            except ValueError:
                assert np.isnan(kernel(y, True, args))
            else:
                assert kernel(y, True, args) == expected


def test_model_distances_fall_back_where_the_kernel_gives_nan():
    """The model's distances go through the kernel, but must still raise where the generic
    implementation does (the kernel signals those points with NaN)."""
    model = _set_up_model(0.5, 1.0)
    y = np.array([1.5, 0.3, 0.0, 0.0])  # inside the separatrix
    with pytest.raises(ValueError):
        InspiralPEXBase.distance_to_backward_boundary(model, y)
    with pytest.raises(ValueError):
        model.distance_to_backward_boundary(y)


def test_boundary_kernel_disabled_when_distances_are_overridden():
    class CustomBoundary(KerrEccentric0PAFluxPEX):
        def distance_to_forward_boundary(self, state_vector):
            return state_vector[0] - 12.0

    model = CustomBoundary()
    model.set_parameters(
        populate_dict_with_mass_parameters(dict(m1=1e6, m2=10.0, chi1=0.5, x=1.0))
    )
    assert model.get_boundary_kernel() is None
    # no kernel for the ELQ variant, which evolves (E, L)
    assert KerrEccentric0PAFluxELQ().get_boundary_kernel() is None


def test_boundary_event_subclass_is_not_the_model_boundary():
    class ShiftedBoundary(BoundaryStoppingCondition):
        def event_distance_functions(self, t, y, spline_info, integrator):
            return super().event_distance_functions(t, y, spline_info, integrator) - 0.1

    assert BoundaryStoppingCondition().is_model_boundary
    assert not ShiftedBoundary().is_model_boundary


def test_rhs_kernel_used_by_default_when_available():
    assert EvolveTrajectory(model=KerrEccentric0PAFluxPEX).integrator.use_rhs_kernel
    assert not EvolveTrajectory(
        model=KerrEccentric0PAFluxPEX, use_rhs_kernel=False
    ).integrator.use_rhs_kernel
    # a fallback is not implemented by the kernels, so it keeps the Python RHS
    assert not EvolveTrajectory(
        model=KerrEccentric0PAFluxPEX, fallback=PN5Fallback
    ).integrator.use_rhs_kernel


@pytest.fixture
def python_loop_only(monkeypatch):
    """Run the integration without the compiled step loop, for comparison."""

    def disable():
        monkeypatch.setattr(Integrate, "_step_loop_supported", lambda self: False)

    return disable


def _run(trajectory, parameters, **kwargs):
    """The outcome of a trajectory call: its knots and spline coefficients, or its error."""
    try:
        result = trajectory(parameters, **kwargs)
    except ValueError as error:
        return repr(error)
    return result.t.copy(), trajectory.integrator.spline_coeffs.copy()


def _assert_same_outcome(a, b):
    if isinstance(a, str) or isinstance(b, str):
        assert a == b
        return
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


CASES = [
    # (parameters, trajectory constructor kwargs, call kwargs)
    (dict(chi1=0.9, p=8.4, e=0.5, x=1.0), {}, dict(duration=4 * YRSID)),  # to plunge
    (dict(chi1=0.9, p=12.8, e=0.5, x=-1.0), {}, dict(duration=4 * YRSID)),  # retrograde
    (dict(chi1=0.9, p=8.4, e=0.5, x=1.0), {}, dict(duration=1e6)),  # ends at tmax
    (dict(chi1=0.9, p=8.0, e=0.3, x=1.0), {}, dict(duration=4 * YRSID, integration_direction="backwards")),
    (dict(chi1=0.5, p=10.0, e=0.4, x=-1.0), {}, dict(duration=4 * YRSID, integration_direction="both")),
    (dict(chi1=0.9, p=8.4, e=0.5, x=1.0), {}, dict(duration=4 * YRSID, max_step_size=1e5)),
    (dict(chi1=0.9, p=8.4, e=0.5, x=1.0), {}, dict(duration=4 * YRSID, abs_tol=1e-12, rel_tol=1e-12)),
    (dict(chi1=0.9, p=8.4, e=0.5, x=1.0), dict(buffer_length=5), dict(duration=4 * YRSID)),
    (dict(chi1=0.9, p=8.4, e=0.5, x=1.0), dict(include_default_stopping_condition=False), dict(duration=YRSID)),
    # leaves the grid while integrating backwards, which raises
    (dict(chi1=0.3, p=9.0, e=0.6, x=1.0, m1=1e5), {}, dict(duration=4 * YRSID, integration_direction="backwards")),
]


@pytest.mark.parametrize("parameters, trajectory_kwargs, call_kwargs", CASES)
def test_compiled_step_loop_matches_python_loop(
    python_loop_only, parameters, trajectory_kwargs, call_kwargs
):
    trajectory = EvolveTrajectory(model=KerrEccentric0PAFluxPEX, **trajectory_kwargs)
    assert trajectory.integrator._step_loop_supported() or not trajectory.integrator.events

    parameters = dict(dict(m1=1e6, m2=10.0, Phi_phi=0.0, Phi_r=0.0), **parameters)
    compiled = _run(trajectory, parameters, **call_kwargs)
    python_loop_only()
    python = _run(trajectory, parameters, **call_kwargs)
    _assert_same_outcome(compiled, python)


def test_rescale_scalar_path_matches_array_path():
    from few.odeint.dopr853 import rescale_spline_coefficients_to_new_interval

    rng = np.random.default_rng(5)
    for length in (7, 8):
        for s in (0.0, 1e-7, 0.3, 0.999, 1.0):
            coefficients = rng.normal(size=(4, length))
            fast = rescale_spline_coefficients_to_new_interval(coefficients, s)
            array = rescale_spline_coefficients_to_new_interval(coefficients[None], s)[0]
            np.testing.assert_array_equal(fast, array)
