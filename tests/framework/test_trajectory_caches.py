"""The quantities an inspiral model (`InspiralPEXBase`) caches between RHS evaluations."""

import numpy as np
import pytest

from few.trajectory.geodesic import get_separatrix

from .shims import PEX_PARAMS, ShimInspiralPEX


def _model(**params):
    model = ShimInspiralPEX()
    model.set_parameters(dict(PEX_PARAMS, **params))
    return model


def test_separatrix_cache_never_returns_another_states_value():
    """`cache` (the RHS path) and `get_separatrix_cache` (the events) must keep the cached
    value and the state it belongs to together, whichever of them ran last."""
    model = _model()
    state_a = np.array([10.0, 0.3, 0.0, 0.0])
    state_b = np.array([10.0, 0.6, 0.0, 0.0])
    model.get_separatrix_cache(state_a)
    model.cache(state_b)
    assert model.get_separatrix_cache(state_a) == pytest.approx(
        get_separatrix(0.5, 0.3, 1.0)
    )
    assert model.get_separatrix_cache(state_b) == pytest.approx(
        get_separatrix(0.5, 0.6, 1.0)
    )


def test_using_a_model_before_setting_its_parameters_says_what_to_do():
    state = np.array([10.0, 0.3, 0.0, 0.0])
    for call in (
        lambda model: model.evaluate_rhs(np.zeros(4), state),
        lambda model: model(state),
    ):
        with pytest.raises(AttributeError, match="call set_parameters"):
            call(ShimInspiralPEX())
    # getattr with a default still works, as bounds checking relies on it
    assert getattr(ShimInspiralPEX(), "parameters", {}) == {}


def test_setting_parameters_resets_the_separatrix_cache():
    """The separatrix depends on the spin: new parameters must not reuse the old value."""
    model = _model(chi1=0.5)
    state = np.array([10.0, 0.3, 0.0, 0.0])
    model.get_separatrix_cache(state)
    model.set_parameters(dict(PEX_PARAMS, chi1=0.9))
    assert model.get_separatrix_cache(state) == pytest.approx(
        get_separatrix(0.9, 0.3, 1.0)
    )


def test_parameter_interval_ignores_a_separatrix_cached_at_another_point():
    model = _model()
    model.get_separatrix_cache(np.array([10.0, 0.6, 0.0, 0.0]))
    fresh = model.model_parameters.domain.interval("p", dict(chi1=0.5, e=0.3, x=1.0))
    assert model.get_min_p(0.3, 1.0) == pytest.approx(fresh[0], abs=1e-12)
