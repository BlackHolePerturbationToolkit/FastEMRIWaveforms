"""Reporting of unused keyword arguments (`few.core.kwargs.check_unused_kwargs`).

The test suite runs with ``unused_kwargs = "raise"`` (see ``tests/conftest.py``), so the
integration tests below expect a `TypeError`; the other actions are tested on the helper.
"""

import logging

import pytest

import few.core.kwargs as kwargs_module
from few.core.kwargs import check_unused_kwargs
from few.trajectory.interface import EvolveTrajectory
from few.waveform.models import Pn5AAKWaveform

from .shims import ShimInspiralPEX

PARAMS = dict(m1=1e5, m2=10.0, chi1=0.5, p=7.0, e=0.4, x=1.0)


@pytest.fixture
def action(monkeypatch):
    """Set the configured action, with a fresh record of the warnings already given."""
    monkeypatch.setattr(kwargs_module, "_reported", set())

    def set_action(value):
        monkeypatch.setattr(kwargs_module, "_action", lambda: value)

    return set_action


def test_nothing_is_reported_without_unused_kwargs(action):
    action("raise")
    check_unused_kwargs({}, "f")
    check_unused_kwargs({"t0": 0.0}, "f", ignore=["t0"])


def test_raise_names_the_function_and_the_keys(action):
    action("raise")
    with pytest.raises(
        TypeError, match=r"^f got unexpected keyword argument\(s\) 'a', 'b'\."
    ):
        check_unused_kwargs({"b": 1, "a": 2, "t0": 3}, "f", ignore=["t0"])


def test_warn_logs_once_per_location_and_keys(action, caplog):
    action("warn")
    with caplog.at_level(logging.WARNING, logger="few"):
        for _ in range(3):
            check_unused_kwargs({"a": 1}, "f")
        check_unused_kwargs({"a": 1}, "g")
        check_unused_kwargs({"a": 1, "b": 2}, "f")
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 3
    assert messages[0].startswith(
        "f got unused keyword argument(s) 'a', which are ignored."
    )


def test_ignore_is_silent(action, caplog):
    action("ignore")
    with caplog.at_level(logging.WARNING, logger="few"):
        check_unused_kwargs({"a": 1}, "f")
    assert not caplog.records


def test_misspelt_trajectory_model_option():
    with pytest.raises(TypeError, match="'chek_initial_bounds'"):
        EvolveTrajectory(model=ShimInspiralPEX, chek_initial_bounds=False)


def test_misspelt_trajectory_call_option():
    trajectory = EvolveTrajectory(model=ShimInspiralPEX)
    with pytest.raises(
        TypeError, match=r"get_trajectory .*'rel_tool' \(did you mean 'rel_tol'\?\)"
    ):
        trajectory(dict(PARAMS), duration=1e5, rel_tool=1e-12)


def test_trajectory_call_options_are_all_used():
    """The options of the trajectory call that are consumed before the integrator are not
    reported (`new_t` is applied to the result, `in_coordinate_time` is taken by
    `get_trajectory`)."""
    trajectory = EvolveTrajectory(model=ShimInspiralPEX)
    full = trajectory(dict(PARAMS), duration=1e5)
    trajectory(
        dict(PARAMS),
        duration=1e5,
        new_t=full.t[:3],
        in_coordinate_time=True,
    )


def test_misspelt_summation_option():
    params = dict(
        m1=1e6, m2=10.0, chi1=0.5, p=12.0, e=0.3, Y=0.9, distance=1.0,
        alpha=0.2, delta=0.3, thetazS=0.4, phizS=0.5,
    )  # fmt: skip
    waveform = Pn5AAKWaveform(force_backend="cpu")
    generator = waveform(params, trajectory_kwargs=dict(duration=1e5))
    generator.get_polarisations(dt=10.0, duration=1e5)
    with pytest.raises(TypeError, match=r"AAKSummation\.sum .*'pad_outptu'"):
        generator.get_polarisations(dt=10.0, duration=1e5, pad_outptu=False)


def test_summation_option_is_checked_without_the_class_asking():
    """A `sum` which does not call `_check_unused_sum_kwargs` is checked from its signature."""
    from few.summation.base import SummationBase

    class Sum(SummationBase):
        def __init__(self):
            pass

        def sum(self, *args, dt=None, option=None, **kwargs):
            pass

    with pytest.raises(
        TypeError, match=r"Sum\.sum .*'optoin' \(did you mean 'option'\?\)"
    ):
        Sum()._check_sum_keywords(dict(dt=1.0, optoin=1))
    Sum()._check_sum_keywords(dict(dt=1.0, option=1))


def warnings_in(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]


def test_unknown_input_parameters_follow_the_configured_action(action, caplog):
    trajectory = EvolveTrajectory(model=ShimInspiralPEX)
    params = dict(PARAMS, Phi_phi0=1.0)

    action("raise")
    with pytest.raises(ValueError, match=r"'Phi_phi0' \(now 'Phi_phi'\)"):
        trajectory(dict(params), duration=1e5)

    action("warn")
    with caplog.at_level(logging.WARNING, logger="few"):
        for _ in range(2):
            trajectory(dict(params), duration=1e5)
    assert len(warnings_in(caplog)) == 1
    assert "'Phi_phi0' (now 'Phi_phi'), which are ignored" in warnings_in(caplog)[0]

    caplog.clear()
    action("ignore")
    with caplog.at_level(logging.WARNING, logger="few"):
        trajectory(dict(params), duration=1e5)
    assert not warnings_in(caplog)
