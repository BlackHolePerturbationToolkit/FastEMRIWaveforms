"""Tests for the resonance event baseclass in few.trajectory.events.resonance."""

import numpy as np
import pytest

from few.constants import YRSID_SI
from few.odeint.dopr853 import evaluate_single_dense_output_given_coefficients
from few.parameters.coordinates import ELQ, PEX
from few.trajectory.events.resonance import (
    ResonanceBase,
    ResonanceCrossing,
    TidalResonanceBase,
)
from few.trajectory.interface import EvolveTrajectory

from .shims import ShimInspiralELQ, ShimInspiralPEX, ShimInspiralPEY

PEY_PARAMS = dict(m1=1e6, m2=10.0, chi1=0.9, p=10.0, e=0.4, Y=0.6)

# Omega_r / Omega_theta passes through 2/3 and then 1/2 on this inspiral
PEY_RESONANCES = np.array([[0, -2, 3], [0, -1, 2]])

# an equatorial (E, L) inspiral on which Omega_r / Omega_phi passes through 3/4
EQUATORIAL_RESONANCE = np.array([[-3, 0, 4]])
ELQ_PARAMS = dict(
    m1=1e6, m2=10.0, chi1=0.5, **PEX.convert_to(ELQ, dict(chi1=0.5, p=12.0, e=0.4))
)
del ELQ_PARAMS["Q"]
PEX_PARAMS = dict(m1=1e6, m2=10.0, chi1=0.5, p=12.0, e=0.4)

PHASES = ("Phi_phi", "Phi_theta", "Phi_r")


class FixedJumpResonance(ResonanceBase):
    """Applies fixed jumps in ELQ, recording the state each resonance was triggered at."""

    jump_coordinates = "elq"

    def __init__(self, resonance_indices, jumps, **kwargs):
        self.jumps = jumps
        self.calls = []
        super().__init__(resonance_indices, **kwargs)

    def resonance_jump_amplitudes(self, crossing, values, integrator, harmonics):
        raise AssertionError("not used, as resonance_jumps is overridden")

    def resonance_jumps(self, crossing, values, integrator, harmonics=None):
        self.calls.append((crossing, dict(values)))
        return self.jumps


class FixedPEXJumpResonance(FixedJumpResonance):
    jump_coordinates = "pex"


class AmplitudeResonance(ResonanceBase):
    """Applies jumps from fixed ELQ amplitudes, given per harmonic as ``{name: {s: G}}``,
    recording the dense-output frequency derivative and the state either side of the jump."""

    jump_coordinates = "elq"

    def __init__(self, resonance_indices, amplitudes, **kwargs):
        self.amplitudes = amplitudes
        self.records = []
        self.requested_harmonics = []
        super().__init__(resonance_indices, **kwargs)

    @property
    def harmonics(self):
        return tuple(
            sorted({s for by_harmonic in self.amplitudes.values() for s in by_harmonic})
        )

    def resonance_jump_amplitudes(self, crossing, values, integrator, harmonics):
        self.requested_harmonics.append(list(harmonics))
        return {
            name: values["nu"] * np.array([by_harmonic.get(s, 0.0) for s in harmonics])
            for name, by_harmonic in self.amplitudes.items()
        }

    def action(self, t, y, spline_info, integrator, idx=0):
        s, dT, y_prev, coeffs = spline_info
        d2 = evaluate_single_dense_output_given_coefficients(
            s, y_prev, coeffs, order=2, dt=dT
        )
        labels = integrator.model.state_vector_labels
        gamma = self.resonance_indices[idx] @ d2[[labels.index(n) for n in PHASES]]
        y_new = super().action(t, y, spline_info, integrator, idx)
        self.records.append(
            dict(dense_gamma=gamma, y_before=y.copy(), y_after=y_new.copy())
        )
        return y_new


def _elq(model, y):
    values = {**model.parameters, **dict(zip(model.state_vector_labels, y))}
    return np.array(list(model.model_parameters.state.convert_to(ELQ, values).values()))


def test_resonance_indices_shape_checked():
    with pytest.raises(ValueError):
        FixedJumpResonance(np.array([[0, -1, 2, 1]]), {})
    with pytest.raises(TypeError):
        FixedJumpResonance(np.array([[0.0, -1.0, 2.0]]), {})


def test_abstract_members_required():
    class NoCoordinates(ResonanceBase):
        def resonance_jump_amplitudes(self, crossing, values, integrator, harmonics):
            return {}

    class NoAmplitudes(ResonanceBase):
        jump_coordinates = "elq"

    for cls in (NoCoordinates, NoAmplitudes):
        with pytest.raises(TypeError, match="abstract"):
            cls(PEY_RESONANCES)


def test_elq_jumps_applied_to_pey_model_once_each():
    jumps = {"E": -1e-5, "L": 2e-5, "Q": -3e-4}
    event = FixedJumpResonance(PEY_RESONANCES, jumps)
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])

    for _ in range(2):  # the second call checks the resonances are re-enabled
        event.calls.clear()
        traj(dict(PEY_PARAMS), duration=4 * YRSID_SI)

        # each resonance triggers exactly once, in order of crossing
        assert [list(c.kappa) for c, _ in event.calls] == PEY_RESONANCES.tolist()
        assert [c.index for c in event.crossings] == [0, 1]
        assert event.last_crossing_direction.all()
        assert all(len(locs) == 1 for locs in event.trigger_locations.values())

        for idx, (_, values) in enumerate(event.calls):
            _, y_after = event.trigger_locations[idx][0]
            before = np.array([values[name] for name in ELQ.orbital_names])

            # the post-jump state, mapped to ELQ, has jumped by exactly the requested amounts
            np.testing.assert_allclose(
                _elq(traj.model, y_after) - before,
                [jumps["E"], jumps["L"], jumps["Q"]],
                rtol=1e-6,
                atol=1e-12,
            )

            # the phases are untouched
            after_values = dict(zip(traj.model.state_vector_labels, y_after))
            for phase in PHASES:
                assert after_values[phase] == values[phase]


def test_triggered_at_resonance():
    event = FixedJumpResonance(PEY_RESONANCES[:1], {})
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
    traj(dict(PEY_PARAMS), duration=4 * YRSID_SI)

    ((_, values),) = event.calls
    model = traj.model
    y = np.array([values[name] for name in model.state_vector_labels])
    rhs = model(y)
    f = np.array([rhs[model.state_element_index(n)] for n in PHASES])
    assert abs(PEY_RESONANCES[0] @ f) < 1e-8 * np.abs(f).max()


def _prefactor(crossing, s):
    gamma, chi = s * crossing.frequency_derivative, s * crossing.phase
    return np.sqrt(2 * np.pi / abs(gamma)) * np.exp(
        1j * (np.sign(gamma) * np.pi / 4 + chi)
    )


def test_jumps_from_amplitudes():
    # the leading harmonic in all elements, and the second in some
    amplitudes = {
        "E": {1: 1e-3, 2: 3e-4j},
        "L": {1: -2e-3 + 1e-3j},
        "Q": {1: 5e-3, 2: -1e-3},
    }
    event = AmplitudeResonance(PEY_RESONANCES[:1], amplitudes)
    assert event.harmonics == (1, 2)
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
    traj(dict(PEY_PARAMS), duration=4 * YRSID_SI)

    (crossing,) = event.crossings
    (record,) = event.records
    model = traj.model

    # the resonant phase and frequency derivative are those of the trajectory at the crossing
    labels = model.state_vector_labels
    phases = record["y_before"][[labels.index(n) for n in PHASES]]
    assert crossing.phase == pytest.approx(PEY_RESONANCES[0] @ phases)
    assert crossing.frequency_derivative == pytest.approx(
        record["dense_gamma"], rel=1e-6
    )
    assert crossing.duration == pytest.approx(
        np.sqrt(2 * np.pi / abs(record["dense_gamma"])), rel=1e-6
    )

    # the jumps are 2 Re[sum_s G_s P_s], with the stationary-phase prefactors P_s, summed over
    # the harmonics of the event
    assert event.requested_harmonics == [[1, 2]]
    nu = model.parameters["nu"]
    expected = [
        2
        * np.real(
            sum(g * nu * _prefactor(crossing, s) for s, g in amplitudes[n].items())
        )
        for n in ("E", "L", "Q")
    ]
    np.testing.assert_allclose(
        _elq(model, record["y_after"]) - _elq(model, record["y_before"]),
        expected,
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "model, params, kappa",
    [
        (ShimInspiralPEY, PEY_PARAMS, PEY_RESONANCES[:1]),
        (ShimInspiralELQ, ELQ_PARAMS, EQUATORIAL_RESONANCE),
        (ShimInspiralPEX, PEX_PARAMS, EQUATORIAL_RESONANCE),
    ],
)
def test_frequency_derivative_precision(model, params, kappa):
    event = FixedJumpResonance(kappa, {})
    traj = EvolveTrajectory(model=model, events=[event])
    traj(dict(params), duration=4 * YRSID_SI)
    ((crossing, values),) = event.calls

    # reference: a sixth-order stencil along the flow, with a larger step
    m = traj.model
    y = np.array([values[name] for name in m.state_vector_labels])
    ydot = m(y)
    slow = [i for i, label in enumerate(m.state_vector_labels) if label not in PHASES]
    h = 1e-3 / np.max(np.abs(ydot[slow]) / np.maximum(np.abs(y[slow]), 1.0))

    def omega(k):
        f = event.get_frequencies(
            crossing.t + k * h, y + k * h * ydot, None, traj.integrator
        )
        return 2 * np.pi * kappa[0] @ f

    reference = (
        45 * (omega(1) - omega(-1))
        - 9 * (omega(2) - omega(-2))
        + (omega(3) - omega(-3))
    ) / (60 * h)
    assert crossing.frequency_derivative == pytest.approx(reference, rel=1e-9)


def test_frequency_derivative_method_checked():
    with pytest.raises(ValueError, match="frequency_derivative_method"):
        FixedJumpResonance(PEY_RESONANCES, {}, frequency_derivative_method="spline")


def test_dense_output_frequency_derivative():
    events = {
        method: AmplitudeResonance(
            PEY_RESONANCES[:1], {"E": {1: 1e-3}}, frequency_derivative_method=method
        )
        for method in ("finite_difference", "dense_output")
    }
    for event in events.values():
        traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
        traj(dict(PEY_PARAMS), duration=4 * YRSID_SI)

    # the dense output method uses exactly the second derivative of the dense output
    dense = events["dense_output"]
    (crossing,) = dense.crossings
    (record,) = dense.records
    assert crossing.frequency_derivative == pytest.approx(
        record["dense_gamma"], rel=1e-12
    )

    # which agrees with the finite differences to within the precision of the dense output
    (fd_crossing,) = events["finite_difference"].crossings
    assert crossing.frequency_derivative == pytest.approx(
        fd_crossing.frequency_derivative, rel=1e-5
    )

    # without a dense output (fixed stepping), finite differences are used
    kappa, y = PEY_RESONANCES[0], record["y_before"]
    fallback = dense.resonant_frequency_derivative(
        kappa, crossing.t, y, None, traj.integrator
    )
    reference = events["finite_difference"].resonant_frequency_derivative(
        kappa, crossing.t, y, None, traj.integrator
    )
    assert fallback == reference


@pytest.mark.parametrize("method", ["finite_difference", "dense_output"])
def test_fixed_stepping(method):
    jumps = {"E": -1e-5, "L": 2e-5, "Q": -3e-4}
    event = FixedJumpResonance(
        PEY_RESONANCES, jumps, frequency_derivative_method=method
    )
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
    dt = 1e5
    result = traj(dict(PEY_PARAMS), duration=4 * YRSID_SI, fix_step_size=True, dt=dt)
    np.testing.assert_allclose(np.diff(result.t), dt)

    # each resonance triggers once, at a grid point, with the jumps applied there
    assert [c.index for c in event.crossings] == [0, 1]
    for idx, (crossing, values) in enumerate(event.calls):
        t_grid = crossing.t * traj.t_conversion_factor
        assert t_grid / dt == pytest.approx(round(t_grid / dt), abs=1e-6)
        _, y_after = event.trigger_locations[idx][0]
        before = np.array([values[name] for name in ELQ.orbital_names])
        np.testing.assert_allclose(
            _elq(traj.model, y_after) - before,
            [jumps["E"], jumps["L"], jumps["Q"]],
            rtol=1e-6,
            atol=1e-12,
        )

        # without a dense output, the frequency derivative is from finite differences
        y = np.array([values[name] for name in traj.model.state_vector_labels])
        assert crossing.frequency_derivative == event.resonant_frequency_derivative(
            crossing.kappa, crossing.t, y, None, traj.integrator
        )


CROSSING = ResonanceCrossing(
    index=0, kappa=np.array([0, -1, 2]), t=0.0, phase=0.3, frequency_derivative=-2.0
)


def test_prefactor_harmonics():
    crossing = CROSSING
    assert crossing.prefactor(-2) == pytest.approx(
        np.sqrt(np.pi / 2) * np.exp(1j * (np.pi / 4 - 0.6))
    )
    assert crossing.prefactor() == pytest.approx(_prefactor(crossing, 1))
    # the -kappa term is the conjugate of the kappa term, so jumps are real
    assert crossing.prefactor(-1) == pytest.approx(np.conj(crossing.prefactor(1)))
    with pytest.raises(ValueError):
        crossing.prefactor(0)

    # all harmonics at once
    harmonics = np.array([1, 2, 3, -2])
    prefactors = crossing.prefactor(harmonics)
    assert prefactors.shape == (4,)
    np.testing.assert_allclose(prefactors, [_prefactor(crossing, s) for s in harmonics])
    with pytest.raises(ValueError):
        crossing.prefactor(np.array([1, 0]))


def test_jumps_summed_over_given_harmonics():
    # only the leading harmonic unless a subclass says otherwise
    assert FixedJumpResonance(PEY_RESONANCES, {}).harmonics == (1,)

    amplitudes = {"E": {1: 1e-3, 2: 3e-4j, 3: -2e-4}, "L": {2: 5e-4}}
    event = AmplitudeResonance(PEY_RESONANCES[:1], amplitudes)
    values = {"nu": 0.1}

    def expected(name, harmonics):
        return 2 * np.real(
            sum(
                0.1 * amplitudes[name].get(s, 0.0) * _prefactor(CROSSING, s)
                for s in harmonics
            )
        )

    # by default, over the harmonics of the event
    jumps = event.resonance_jumps(CROSSING, values, None)
    assert event.requested_harmonics[-1] == [1, 2, 3]
    for name in amplitudes:
        assert jumps[name] == pytest.approx(expected(name, (1, 2, 3)))

    # or over those given
    jumps = event.resonance_jumps(CROSSING, values, None, harmonics=[2])
    assert event.requested_harmonics[-1] == [2]
    for name in amplitudes:
        assert jumps[name] == pytest.approx(expected(name, (2,)))

    for bad in ([0], [-1], [1.5], [[1, 2]]):
        with pytest.raises(ValueError, match="positive integers"):
            event.resonance_jumps(CROSSING, values, None, harmonics=bad)


def test_amplitude_shape_checked():
    class WrongShape(AmplitudeResonance):
        def resonance_jump_amplitudes(self, crossing, values, integrator, harmonics):
            return {"E": 1e-3}  # a scalar, rather than one amplitude per harmonic

    event = WrongShape(PEY_RESONANCES[:1], {"E": {1: 1e-3, 2: 1e-4}})
    with pytest.raises(ValueError, match="shape"):
        event.resonance_jumps(CROSSING, {"nu": 0.1}, None)


def test_backwards_integration_subtracts_jumps(caplog):
    jumps = {"E": -1e-5, "L": 2e-5, "Q": -3e-4}

    # integrate forwards past both resonances (crossed at about 2.4 and 3.1 yr) but stopping
    # short of the plunge (at ~3.2 yr), then backwards from the end point
    forwards = FixedJumpResonance(PEY_RESONANCES, jumps)
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[forwards])
    result = traj(dict(PEY_PARAMS), duration=3.15 * YRSID_SI)
    assert len(forwards.calls) == 2

    final = dict(zip(result.state_vector_labels, result.state_vector[:, -1]))
    end = dict(PEY_PARAMS, **{k: v for k, v in final.items() if k not in PHASES})
    event = FixedJumpResonance(PEY_RESONANCES, jumps)
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
    with caplog.at_level("WARNING"):
        traj(end, duration=result.t[-1], integration_direction="backwards")
    assert "forwards-backwards symmetry" in caplog.text

    # the resonances are crossed in reverse order, each once, with the jumps subtracted
    assert [list(c.kappa) for c, _ in event.calls] == PEY_RESONANCES[::-1].tolist()
    assert event.last_crossing_direction.all()
    for idx, (crossing, values) in zip((1, 0), event.calls):
        assert crossing.index == idx
        _, y_after = event.trigger_locations[idx][0]
        before = np.array([values[name] for name in ELQ.orbital_names])
        np.testing.assert_allclose(
            _elq(traj.model, y_after) - before,
            [-jumps["E"], -jumps["L"], -jumps["Q"]],
            rtol=1e-6,
            atol=1e-12,
        )


def test_pex_jumps_applied_to_elq_model():
    jumps = {"p": -1e-3, "e": 2e-4}
    event = FixedPEXJumpResonance(EQUATORIAL_RESONANCE, jumps)
    traj = EvolveTrajectory(model=ShimInspiralELQ, events=[event])
    traj(dict(ELQ_PARAMS), duration=4 * YRSID_SI)

    ((_, values),) = event.calls
    _, y_after = event.trigger_locations[0][0]
    after = dict(zip(traj.model.state_vector_labels, y_after))
    p, e, x = traj.model.get_pex(y_after)
    np.testing.assert_allclose(
        [p - values["p"], e - values["e"]], [-1e-3, 2e-4], rtol=1e-6
    )
    assert x == values["x"]
    # the implicit Q = 0 of the equatorial model is available to the jumps
    assert values["Q"] == 0.0
    assert after["Phi_r"] == values["Phi_r"]


def test_jump_in_unevolved_element_raises():
    # an equatorial ELQ model does not evolve Q
    event = FixedJumpResonance(EQUATORIAL_RESONANCE, {"Q": 1e-3})
    traj = EvolveTrajectory(model=ShimInspiralELQ, events=[event])
    with pytest.raises(ValueError, match="not evolved by"):
        traj(dict(ELQ_PARAMS), duration=4 * YRSID_SI)


def test_jump_in_static_parameter_raises():
    # a jump in Q changes x, a static parameter of the equatorial PEX model
    event = FixedJumpResonance(EQUATORIAL_RESONANCE, {"Q": 1e-3})
    traj = EvolveTrajectory(model=ShimInspiralPEX, events=[event])
    with pytest.raises(ValueError, match="x .* static parameter"):
        traj(dict(PEX_PARAMS), duration=4 * YRSID_SI)


def test_unknown_jump_name_raises():
    event = FixedJumpResonance(
        PEY_RESONANCES[:1], {"p": 1e-3}
    )  # jump coordinates are ELQ
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
    with pytest.raises(ValueError, match="not orbital elements"):
        traj(dict(PEY_PARAMS), duration=4 * YRSID_SI)


class RecordingTidalResonance(TidalResonanceBase):
    jump_coordinates = "elq"

    def __init__(self, *args, **kwargs):
        self.values = []
        super().__init__(*args, **kwargs)

    def resonance_jump_amplitudes(self, crossing, values, integrator, harmonics):
        self.values.append(dict(values))
        return {}


def test_tidal_resonance():
    with pytest.raises(ValueError):
        RecordingTidalResonance(PEY_RESONANCES, 1.0)
    with pytest.raises(TypeError, match="callable"):
        RecordingTidalResonance(np.array([[0, 0, 1, -1]]), lambda y, integrator: 1.0)

    # resonance between the radial and a constant tidal frequency, picked from the inspiral.
    # The tolerance is pinned, as the accuracy of the crossings tested below depends on it
    traj = EvolveTrajectory(model=ShimInspiralPEY)
    result = traj(dict(PEY_PARAMS), duration=4 * YRSID_SI, abs_tol=1e-10)
    # taken between two nodes: a resonance lying exactly on a trajectory node is found or
    # missed depending on rounding
    i_mid = len(result.t) // 2
    y_mid = 0.5 * (result.y[:, i_mid] + result.y[:, i_mid + 1])
    f_tidal = traj.model(y_mid)[traj.model.state_element_index("Phi_r")] / (2 * np.pi)

    event = RecordingTidalResonance(
        np.array([[0, 0, 1, -1]]), f_tidal, tidal_perturber_phase=0.5
    )
    np.testing.assert_array_equal(event.kappa_tidal, [-1])
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
    traj(dict(PEY_PARAMS), duration=4 * YRSID_SI, abs_tol=1e-10)

    # f_r rises to a maximum and then falls towards the separatrix, so it passes through the
    # constant tidal frequency twice: upwards, then downwards
    assert len(event.crossings) == 2
    assert event.crossings[0].frequency_derivative > 0
    assert event.crossings[1].frequency_derivative < 0

    model = traj.model
    for crossing, values in zip(event.crossings, event.values):
        y = np.array([values[name] for name in model.state_vector_labels])
        f_r = model(y)[model.state_element_index("Phi_r")] / (2 * np.pi)
        np.testing.assert_allclose(f_r, f_tidal, rtol=1e-8)

        # the tidal phase advances linearly from its initial value, and enters the resonant
        # phase
        tidal_phase = 0.5 + 2 * np.pi * f_tidal * crossing.t
        assert crossing.phase == pytest.approx(values["Phi_r"] - tidal_phase)


def test_tidal_resonance_dense_output():
    # a non-constant tidal frequency needs its derivative for the dense output method
    with pytest.raises(TypeError, match="derivative"):
        RecordingTidalResonance(
            np.array([[0, 0, 1, -1]]),
            lambda y, integrator: 1.0,
            tidal_perturber_phase=lambda t, y, integrator: 0.0,
            frequency_derivative_method="dense_output",
        )

    traj = EvolveTrajectory(model=ShimInspiralPEY)
    result = traj(dict(PEY_PARAMS), duration=4 * YRSID_SI)
    # taken between two nodes: a resonance lying exactly on a trajectory node is found or
    # missed depending on rounding
    i_mid = len(result.t) // 2
    y_mid = 0.5 * (result.y[:, i_mid] + result.y[:, i_mid + 1])
    f_tidal = traj.model(y_mid)[traj.model.state_element_index("Phi_r")] / (2 * np.pi)

    # with a constant tidal frequency, its derivative is zero
    gammas = {}
    for method in ("finite_difference", "dense_output"):
        event = RecordingTidalResonance(
            np.array([[0, 0, 1, -1]]), f_tidal, frequency_derivative_method=method
        )
        traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
        traj(dict(PEY_PARAMS), duration=4 * YRSID_SI)
        assert len(event.crossings) == 2
        gammas[method] = [c.frequency_derivative for c in event.crossings]
    np.testing.assert_allclose(
        gammas["dense_output"], gammas["finite_difference"], rtol=1e-5
    )


class FixedJumpTidalResonance(TidalResonanceBase):
    jump_coordinates = "pex"

    def __init__(self, resonance_indices, jumps, *args, **kwargs):
        self.jumps = jumps
        self.calls = []
        super().__init__(resonance_indices, *args, **kwargs)

    def resonance_jump_amplitudes(self, crossing, values, integrator, harmonics):
        raise AssertionError("not used, as resonance_jumps is overridden")

    def resonance_jumps(self, crossing, values, integrator, harmonics=None):
        self.calls.append((crossing, dict(values)))
        return self.jumps


@pytest.mark.parametrize("jump", [0.0, 1e-3])
def test_resonance_crossed_twice(jump):
    # A tidal frequency chosen so that f_r - f_tidal = c (p - p1) (p - p2). As p decreases,
    # the resonance is crossed downwards at p1 and back upwards at p2.
    traj = EvolveTrajectory(model=ShimInspiralPEY)
    result = traj(dict(PEY_PARAMS), duration=4 * YRSID_SI)
    p_index = traj.model.state_element_index("p")
    p_traj = result.y[p_index]
    # between knots, so that neither crossing falls exactly on a step boundary
    i1, i2 = len(p_traj) // 3, 2 * len(p_traj) // 3
    p1, p2 = 0.5 * (p_traj[i1] + p_traj[i1 + 1]), 0.5 * (p_traj[i2] + p_traj[i2 + 1])
    r_index = traj.model.state_element_index("Phi_r")
    c = 1e-2 * traj.model(result.y[:, 0])[r_index] / (2 * np.pi)

    def f_tidal(y, integrator):
        f_r = integrator.model(y)[r_index] / (2 * np.pi)
        return f_r - c * (y[p_index] - p1) * (y[p_index] - p2)

    # a jump in p moves the state back across the resonance it has just crossed, which must
    # not trigger it again
    event = FixedJumpTidalResonance(
        np.array([[0, 0, 1, -1]]),
        {"p": jump},
        f_tidal,
        tidal_perturber_phase=lambda t, y, integrator: 0.0,
    )
    traj = EvolveTrajectory(model=ShimInspiralPEY, events=[event])
    traj(dict(PEY_PARAMS), duration=4 * YRSID_SI)

    assert len(event.crossings) == 2
    p_at_crossings = [values["p"] for _, values in event.calls]
    # The event takes f_r from the derivative of the dense output, while f_tidal takes it from
    # the model, so the located crossing is offset from p1 and p2 by the error of that
    # derivative divided by c |p1 - p2|: a few 1e-8 relative, depending on the step the
    # crossing falls in.
    np.testing.assert_allclose(p_at_crossings, [p1, p2], rtol=2e-7)
    # crossed downwards, then upwards
    assert event.crossings[0].frequency_derivative < 0
    assert event.crossings[1].frequency_derivative > 0
    assert event.last_crossing_direction[0] == 1
