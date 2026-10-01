"""Regression tests for the quantities a trajectory model caches between RHS evaluations."""

import numpy as np
import pytest

from few.trajectory.geodesic import get_separatrix

PARAMS = dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.3)


def _model(**params):
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    model = KerrEccentric0PAFluxPEX()
    model.set_parameters(dict(PARAMS, **params))
    return model


def test_separatrix_cache_never_returns_another_states_value():
    """`cache` (the RHS path) and `get_separatrix_cache` (the events) must keep the cached
    value and the state it belongs to together, whichever of them ran last."""
    model = _model()
    state_a = np.array([10.0, 0.3, 0.0, 0.0])
    state_b = np.array([10.0, 0.6, 0.0, 0.0])
    model.get_separatrix_cache(state_a)
    model.cache(state_b)
    assert model.get_separatrix_cache(state_a) == pytest.approx(get_separatrix(0.5, 0.3, 1.0))
    assert model.get_separatrix_cache(state_b) == pytest.approx(get_separatrix(0.5, 0.6, 1.0))


@pytest.mark.parametrize("chi1, x", [(0.5, 1.0), (0.5, -1.0), (-0.5, 1.0), (0.9, 1.0)])
def test_r_isco_is_the_zero_eccentricity_separatrix_of_the_parameters(chi1, x):
    model = _model(chi1=chi1, x=x)
    assert model.r_isco == pytest.approx(get_separatrix(chi1, 0.0, x), abs=1e-12)


def test_r_isco_follows_the_parameters():
    model = _model(chi1=0.5)
    prograde = model.r_isco
    model.set_parameters(dict(PARAMS, chi1=0.5, x=-1.0))
    assert model.r_isco == pytest.approx(get_separatrix(0.5, 0.0, -1.0), abs=1e-12)
    assert model.r_isco > prograde  # the retrograde ISCO lies further out


def test_r_isco_is_shared_by_the_kernel_and_python_paths():
    model = _model(x=-1.0)
    risco_in_kernel_args = model.get_rhs_kernel_args()[3]
    assert risco_in_kernel_args == model.r_isco

    # the Python path, handed the cached value, matches the interpolant computing it itself
    a, p, e, x = 0.5, 10.0, 0.3, -1.0
    p_sep = get_separatrix(a, e, x)
    given = model.get_forcing_functions(a, p, e, x, p_sep=p_sep, r_isco=model.r_isco)
    computed = model.get_forcing_functions(a, p, e, x, p_sep=p_sep)
    assert np.allclose(given, computed, rtol=1e-12, atol=0)


def test_using_a_model_before_setting_its_parameters_says_what_to_do():
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    state = np.array([10.0, 0.3, 0.0, 0.0])
    for call in (
        lambda model: model.evaluate_rhs(np.zeros(4), state),
        lambda model: model(state),
        lambda model: model.get_rhs_kernel_args(),
    ):
        with pytest.raises(AttributeError, match="call set_parameters"):
            call(KerrEccentric0PAFluxPEX())
    # getattr with a default still works, as bounds checking relies on it
    assert getattr(KerrEccentric0PAFluxPEX(), "parameters", {}) == {}


def test_setting_parameters_resets_the_separatrix_cache():
    """The separatrix depends on the spin: new parameters must not reuse the old value."""
    model = _model(chi1=0.5)
    state = np.array([10.0, 0.3, 0.0, 0.0])
    model.get_separatrix_cache(state)
    model.set_parameters(dict(PARAMS, chi1=0.9))
    assert model.get_separatrix_cache(state) == pytest.approx(get_separatrix(0.9, 0.3, 1.0))


def test_evaluate_rhs_called_directly_uses_its_own_states_separatrix():
    """Called directly (not through the model's __call__, which caches first), evaluate_rhs
    must not use a separatrix cached for another state."""
    model = _model()
    state_a = np.array([10.0, 0.3, 0.0, 0.0])
    state_b = np.array([10.0, 0.6, 0.0, 0.0])
    through_call = model(state_a.copy())
    model.get_separatrix_cache(state_b)
    direct = np.zeros(4)
    model.evaluate_rhs(direct, state_a)
    assert np.array_equal(direct, through_call)


def test_parameter_interval_ignores_a_separatrix_cached_at_another_point():
    model = _model()
    model.get_separatrix_cache(np.array([10.0, 0.6, 0.0, 0.0]))
    fresh = model.model_parameters.domain.interval("p", dict(chi1=0.5, e=0.3, x=1.0))
    assert model.get_min_p(0.3, 1.0) == pytest.approx(fresh[0], abs=1e-12)
