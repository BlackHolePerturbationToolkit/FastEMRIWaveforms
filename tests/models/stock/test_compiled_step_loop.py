"""Tests for the JIT-compiled integration path: the model boundary kernel, the compiled step loop
(`DOPR853Jitted.run_steps`) and the default choice of the jitted RHS.

The compiled loop is an optimisation only: it must reproduce the Python integration loop
bit-for-bit, handing every step that needs event handling back to it.
"""

import numpy as np
import pytest

from few.odeint.integrate import Integrate
from few.parameters.masses import populate_dict_with_mass_parameters
from few.trajectory.events import BoundaryStoppingCondition
from few.trajectory.geodesic import get_kerr_geo_constants_of_motion
from few.trajectory.interface import EvolveTrajectory
from few.trajectory.models import (
    PN5,
    KerrEccentric0PAFluxELQ,
    KerrEccentric0PAFluxPEX,
    SchwarzEccentric0PAFluxELQ,
    SchwarzEccentric0PAFluxPEX,
)

YRSID = 31558149.763545603

KERNEL_MODELS = [
    KerrEccentric0PAFluxPEX,
    KerrEccentric0PAFluxELQ,
    SchwarzEccentric0PAFluxPEX,
    SchwarzEccentric0PAFluxELQ,
    PN5,
]
"""The stock models with a jitted RHS, all of which provide a boundary kernel."""


def _constants(chi1, p, e, x):
    E, L, _ = get_kerr_geo_constants_of_motion(chi1, p, e, x)
    return dict(E=E, L=L)


def _random_states(model_class, rng, n=60):
    """``(parameters, state vector)`` pairs spanning each model's domain and its edges."""
    for _ in range(n):
        e = rng.uniform(0.0, 0.8)
        p = rng.uniform(5.0, 60.0)
        if model_class in (KerrEccentric0PAFluxPEX, KerrEccentric0PAFluxELQ):
            chi1, x = rng.uniform(-0.99, 0.99), rng.choice([-1.0, 1.0])
        elif model_class is PN5:
            chi1, x, p = rng.uniform(0.01, 0.99), 1.0, rng.uniform(3.0, 60.0)
        else:
            chi1, x = 0.0, 1.0
        parameters = dict(m1=1e6, m2=10.0)
        if model_class in (KerrEccentric0PAFluxPEX, KerrEccentric0PAFluxELQ, PN5):
            parameters["chi1"] = chi1
        if model_class is KerrEccentric0PAFluxPEX:
            parameters["x"] = x
        if model_class in (KerrEccentric0PAFluxELQ, SchwarzEccentric0PAFluxELQ):
            try:
                constants = _constants(chi1, p, e, x)
            except ValueError:
                continue
            state = np.array([constants["E"], constants["L"], 0.0, 0.0])
        elif model_class is PN5:
            state = np.array([p, e, rng.uniform(-0.9, 1.0), 0.0, 0.0, 0.0])
        else:
            state = np.array([p, e, 0.0, 0.0])
        yield populate_dict_with_mass_parameters(parameters), state


def _outcome(function, state):
    try:
        return function(state)
    except ValueError:
        return "raises"


@pytest.mark.parametrize("model_class", KERNEL_MODELS)
def test_boundary_kernel_matches_generic_distances(model_class):
    """The kernels evaluate the domain edges with the same functions as the domains, so the
    model's distances (which go through the kernel) must agree exactly with the generic Python
    implementation, and raise where it does."""
    model = model_class()
    rng = np.random.default_rng(1234)
    for parameters, state in _random_states(model_class, rng):
        model.set_parameters(parameters)
        assert model.get_boundary_kernel() is not None
        assert _outcome(model.distance_to_forward_boundary, state) == _outcome(
            model.generic_distance_to_forward_boundary, state
        )
        expected = (
            # PN5 overrides the backward distance: it has no outer edge
            model.distance_to_backward_boundary(state)
            if model_class is PN5
            else _outcome(model.generic_distance_to_backward_boundary, state)
        )
        kernel = model.get_boundary_kernel()
        backward = kernel(state, True, model.get_boundary_kernel_args())
        if expected == "raises":
            assert np.isnan(backward)
        else:
            assert backward == expected


def test_kerr_boundary_kernel_near_the_edges():
    model = KerrEccentric0PAFluxPEX()
    model.set_parameters(
        populate_dict_with_mass_parameters(dict(m1=1e6, m2=10.0, chi1=0.9, x=-1.0))
    )
    for e in np.linspace(0.0, 0.85, 30):
        p_min = model.get_min_p(e, -1.0)
        for p in (p_min - 1e-3, p_min + 1e-6, 199.0, 201.0):
            state = np.array([p, e, 0.0, 0.0])
            assert model.distance_to_forward_boundary(
                state
            ) == model.generic_distance_to_forward_boundary(state)
            assert _outcome(model.distance_to_backward_boundary, state) == _outcome(
                model.generic_distance_to_backward_boundary, state
            )


def test_model_distances_fall_back_where_the_kernel_gives_nan():
    """The model's distances go through the kernel, but fall back to the generic implementation
    where the kernel returns NaN (its signal for points the generic implementation handles)."""

    class NaNKernel(KerrEccentric0PAFluxPEX):
        _boundary_kernel = staticmethod(lambda y, integrate_backwards, args: np.nan)

    model = NaNKernel()
    model.set_parameters(
        populate_dict_with_mass_parameters(dict(m1=1e6, m2=10.0, chi1=0.5, x=1.0))
    )
    assert model.get_boundary_kernel() is NaNKernel._boundary_kernel
    state = np.array([10.0, 0.3, 0.0, 0.0])
    assert model.distance_to_forward_boundary(
        state
    ) == model.generic_distance_to_forward_boundary(state)
    assert model.distance_to_backward_boundary(
        state
    ) == model.generic_distance_to_backward_boundary(state)


@pytest.mark.parametrize(
    "method",
    [
        "get_min_p",
        "generic_distance_to_forward_boundary",
        "generic_distance_to_backward_boundary",
    ],
)
@pytest.mark.parametrize("model_class", KERNEL_MODELS)
def test_boundary_kernel_disabled_when_the_boundary_is_customised(model_class, method):
    stock = getattr(model_class, method)
    if isinstance(stock, property):
        override = property(lambda self: stock.fget(self))
    else:

        def override(self, *args, **kwargs):
            return stock(self, *args, **kwargs)

    CustomBoundary = type("CustomBoundary", (model_class,), {method: override})
    assert model_class().get_boundary_kernel() is not None
    assert CustomBoundary().get_boundary_kernel() is None

    model = model_class()
    model.model_parameters.domain = type(
        "CustomDomain", (type(model.model_parameters.domain),), {}
    )()
    assert model.get_boundary_kernel() is None


@pytest.mark.parametrize(
    "hook",
    [
        "event_distance_functions",
        "get_distances_to_events",
        "get_sign_changes",
        "is_terminal",
    ],
)
def test_boundary_event_subclass_is_not_the_model_boundary(hook):
    """The compiled loop skips every hook of the group on the steps it keeps, so a subclass
    overriding any of them must keep the integration in Python."""
    stock = getattr(BoundaryStoppingCondition, hook)
    if isinstance(stock, property):
        override = property(lambda self: stock.fget(self))
    else:

        def override(self, *args, **kwargs):
            return stock(self, *args, **kwargs)

    Custom = type("Custom", (BoundaryStoppingCondition,), {hook: override})
    assert BoundaryStoppingCondition().is_model_boundary
    assert not Custom().is_model_boundary


def test_rhs_kernel_used_by_default_when_available():
    assert EvolveTrajectory(model=KerrEccentric0PAFluxPEX).integrator.use_rhs_kernel
    assert not EvolveTrajectory(
        model=KerrEccentric0PAFluxPEX, use_rhs_kernel=False
    ).integrator.use_rhs_kernel


@pytest.mark.parametrize("model_class", KERNEL_MODELS)
def test_stock_models_provide_an_rhs_kernel(model_class):
    model = model_class()
    assert model.rhs_kernel_matches_python_rhs
    assert model.get_rhs_kernel() is not None


@pytest.mark.parametrize("method", ["evaluate_rhs", "__call__", "cache"])
@pytest.mark.parametrize("model_class", KERNEL_MODELS)
def test_rhs_kernel_disabled_when_the_python_rhs_is_overridden(model_class, method):
    """The kernel of the parent knows nothing of an override, so must not be used for it."""

    def passthrough(self, *args, **kwargs):
        return getattr(super(type(self), self), method)(*args, **kwargs)

    Modified = type("Modified", (model_class,), {method: passthrough})
    model = Modified()
    assert not model.rhs_kernel_matches_python_rhs
    assert model.get_rhs_kernel() is None
    assert not Integrate(Modified).use_rhs_kernel
    with pytest.raises(
        ValueError, match="overrides a method of the Python right-hand side"
    ):
        Integrate(Modified, use_rhs_kernel=True)


def test_rhs_kernel_kept_by_a_subclass_leaving_the_rhs_alone():
    class Renamed(SchwarzEccentric0PAFluxPEX):
        label = "renamed"

    assert Renamed().get_rhs_kernel() is not None


def test_overridden_rhs_changes_the_trajectory():
    """The pattern of the custom trajectory models tutorial: a subclass perturbing the stock
    right-hand side. The perturbation must reach the trajectory."""

    class Modified(SchwarzEccentric0PAFluxPEX):
        def evaluate_rhs(self, ydot, y):
            super().evaluate_rhs(ydot, y)
            ydot[0] -= 1e-8

    params = dict(m1=1e5, m2=10.0, p=10.0, e=0.3)
    stock = EvolveTrajectory(model=SchwarzEccentric0PAFluxPEX)(
        dict(params), duration=1e6
    )
    modified = EvolveTrajectory(model=Modified)(dict(params), duration=1e6)
    python = EvolveTrajectory(model=Modified, use_rhs_kernel=False)(
        dict(params), duration=1e6
    )
    np.testing.assert_array_equal(modified.y, python.y)
    # the extra -1e-8 in pdot lowers p by at least -1e-8 * t (more, as the inspiral speeds up)
    t = np.array([0.5 * min(stock.t[-1], modified.t[-1])])
    shift = modified(t).y[0, 0] - stock(t).y[0, 0]
    assert shift < -1e-8 * t[0]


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
    (
        dict(chi1=0.9, p=8.0, e=0.3, x=1.0),
        {},
        dict(duration=4 * YRSID, integration_direction="backwards"),
    ),
    (
        dict(chi1=0.5, p=10.0, e=0.4, x=-1.0),
        {},
        dict(duration=4 * YRSID, integration_direction="both"),
    ),
    (
        dict(chi1=0.9, p=8.4, e=0.5, x=1.0),
        {},
        dict(duration=4 * YRSID, max_step_size=1e5),
    ),
    (
        dict(chi1=0.9, p=8.4, e=0.5, x=1.0),
        {},
        dict(duration=4 * YRSID, abs_tol=1e-12, rel_tol=1e-12),
    ),
    (
        dict(chi1=0.9, p=8.4, e=0.5, x=1.0),
        dict(buffer_length=5),
        dict(duration=4 * YRSID),
    ),
    (
        dict(chi1=0.9, p=8.4, e=0.5, x=1.0),
        dict(include_default_stopping_condition=False),
        dict(duration=YRSID),
    ),
    # leaves the grid while integrating backwards, which raises
    (
        dict(chi1=0.3, p=9.0, e=0.6, x=1.0, m1=1e5),
        {},
        dict(duration=4 * YRSID, integration_direction="backwards"),
    ),
]


@pytest.mark.parametrize("parameters, trajectory_kwargs, call_kwargs", CASES)
def test_compiled_step_loop_matches_python_loop(
    python_loop_only, parameters, trajectory_kwargs, call_kwargs
):
    trajectory = EvolveTrajectory(model=KerrEccentric0PAFluxPEX, **trajectory_kwargs)
    assert (
        trajectory.integrator._step_loop_supported() or not trajectory.integrator.events
    )

    parameters = dict(dict(m1=1e6, m2=10.0, Phi_phi=0.0, Phi_r=0.0), **parameters)
    compiled = _run(trajectory, parameters, **call_kwargs)
    python_loop_only()
    python = _run(trajectory, parameters, **call_kwargs)
    _assert_same_outcome(compiled, python)


def _failing_run_steps(monkeypatch, error):
    """Make the compiled loop take a few steps and then raise `error`, as a kernel would.
    Returns the list of times the loop was entered at."""
    from few.odeint.dopr853 import DOPR853Jitted

    original = DOPR853Jitted.run_steps
    entered = []

    def run_steps(
        self,
        boundary_kernel,
        boundary_args,
        integrate_backwards,
        y,
        float_state,
        int_state,
        *args,
    ):
        entered.append(float(float_state[0]))
        # stop after a few committed steps, as a kernel failing mid-loop would
        max_iter = int_state[3] + 3
        original(
            self,
            boundary_kernel,
            boundary_args,
            integrate_backwards,
            y,
            float_state,
            int_state,
            *args[:-2],
            max_iter,
            args[-1],
        )
        raise error

    monkeypatch.setattr(DOPR853Jitted, "run_steps", run_steps)
    return entered


def test_compiled_loop_left_after_a_kernel_value_error(
    monkeypatch, python_loop_only, caplog
):
    """A ValueError from a kernel is a failed step to the Python loop: the integration continues
    there, without re-entering the compiled loop, and gives the same trajectory."""
    trajectory = EvolveTrajectory(model=KerrEccentric0PAFluxPEX)
    parameters = dict(
        m1=1e6, m2=10.0, chi1=0.9, p=8.4, e=0.5, x=1.0, Phi_phi=0.0, Phi_r=0.0
    )
    entered = _failing_run_steps(monkeypatch, ValueError("root-finder failed"))
    with caplog.at_level("INFO", logger="few"):
        compiled = _run(trajectory, dict(parameters), duration=4 * YRSID)
    assert len(entered) == 1
    assert "continuing in Python" in caplog.text
    monkeypatch.undo()
    python_loop_only()
    python = _run(trajectory, dict(parameters), duration=4 * YRSID)
    _assert_same_outcome(compiled, python)


def test_compiled_loop_propagates_other_kernel_errors(monkeypatch):
    """Anything but a ValueError is a defect (e.g. a numba typing error in a kernel), not a
    failed step, so it is not hidden by falling back to Python."""
    trajectory = EvolveTrajectory(model=KerrEccentric0PAFluxPEX)
    parameters = dict(
        m1=1e6, m2=10.0, chi1=0.9, p=8.4, e=0.5, x=1.0, Phi_phi=0.0, Phi_r=0.0
    )
    _failing_run_steps(monkeypatch, TypeError("mismatched args"))
    with pytest.raises(TypeError, match="mismatched args"):
        trajectory(parameters, duration=4 * YRSID)


OTHER_MODEL_CASES = [
    (KerrEccentric0PAFluxELQ, dict(chi1=0.9, **_constants(0.9, 8.4, 0.5, 1.0))),
    (KerrEccentric0PAFluxELQ, dict(chi1=0.5, **_constants(0.5, 12.0, 0.3, -1.0))),
    (SchwarzEccentric0PAFluxPEX, dict(p=10.0, e=0.5)),
    (SchwarzEccentric0PAFluxELQ, dict(**_constants(0.0, 10.0, 0.5, 1.0))),
    (PN5, dict(chi1=0.9, p=10.0, e=0.4, Y=0.6)),
    (PN5, dict(chi1=0.5, p=12.0, e=0.2, Y=-0.8)),
]


@pytest.mark.parametrize("direction", ["forwards", "backwards", "both"])
@pytest.mark.parametrize("model_class, parameters", OTHER_MODEL_CASES)
def test_compiled_step_loop_matches_python_loop_for_each_model(
    python_loop_only, model_class, parameters, direction
):
    trajectory = EvolveTrajectory(model=model_class)
    parameters = dict(dict(m1=1e6, m2=10.0), **parameters)
    compiled = _run(
        trajectory, parameters, duration=4 * YRSID, integration_direction=direction
    )
    assert trajectory.integrator._step_loop_supported()
    python_loop_only()
    python = _run(
        trajectory, parameters, duration=4 * YRSID, integration_direction=direction
    )
    _assert_same_outcome(compiled, python)


def test_rescale_scalar_path_matches_array_path():
    from few.odeint.dopr853 import rescale_spline_coefficients_to_new_interval

    rng = np.random.default_rng(5)
    for length in (7, 8):
        for s in (0.0, 1e-7, 0.3, 0.999, 1.0):
            coefficients = rng.normal(size=(4, length))
            fast = rescale_spline_coefficients_to_new_interval(coefficients, s)
            array = rescale_spline_coefficients_to_new_interval(coefficients[None], s)[
                0
            ]
            # The scalar path is compiled by numba and the array path runs in numpy: they
            # evaluate the same polynomials but may round differently (e.g. when LLVM fuses
            # multiply-adds on some CPUs), so compare to a few ulps rather than bitwise.
            np.testing.assert_allclose(fast, array, rtol=1e-14, atol=1e-15)
