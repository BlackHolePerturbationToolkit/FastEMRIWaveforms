"""
Regression tests for pickling trajectory models, as used when distributing work with
``multiprocessing`` (whose ``spawn`` start method pickles everything handed to a worker).

An unpickled object must not merely load: it must reproduce the original's results exactly.
"""

import pickle

import numpy as np
import pytest

from few.constants import YRSID_SI

BASE = dict(m1=1e6, m2=10.0)


def _round_trip(obj):
    return pickle.loads(pickle.dumps(obj))


@pytest.mark.parametrize(
    "model_name", ["SchwarzEccentric0PAFluxPEX", "KerrEccentric0PAFluxPEX", "KerrSpherical0PAFluxPEX"]
)
def test_flux_interpolant_round_trips(model_name):
    import few.trajectory.models as models

    interpolant = getattr(models, model_name)().flux_interpolant
    restored = _round_trip(interpolant)
    assert type(restored) is type(interpolant)
    assert restored.fallback is None


def test_flux_interpolant_keeps_its_constructor_options():
    """Unpickling rebuilds the interpolant, so the options it was built with must survive."""
    from few.trajectory.models import KerrEccentric0PAFluxPEX, PN5Fallback

    model = KerrEccentric0PAFluxPEX(fallback=PN5Fallback, downsample=[(2, 2, 2), (1, 1, 1)])
    restored = _round_trip(model)
    interpolant = restored.flux_interpolant
    assert isinstance(interpolant.fallback, PN5Fallback)
    assert (
        interpolant.y1dot_spl["regionA"].nx
        == model.flux_interpolant.y1dot_spl["regionA"].nx
    )
    # the model and its interpolant still share one set of model parameters
    assert interpolant.model_parameters is restored.model_parameters


def test_integrator_stage_buffer_stays_a_view_after_unpickling():
    """`K` must remain a view of `K_extended`: the steps write stages through `K`, and the
    dense output reads them back from `K_extended`."""
    from few.odeint.dopr853 import DOPR853

    restored = _round_trip(DOPR853(np.sum, state_vector_length=4))
    assert np.shares_memory(restored.K, restored.K_extended)


@pytest.mark.parametrize("use_rhs_kernel", [True, False])
def test_unpickled_trajectory_matches_a_fresh_one(use_rhs_kernel):
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    def make():
        return EvolveTrajectory(model=KerrEccentric0PAFluxPEX, use_rhs_kernel=use_rhs_kernel)

    params = dict(BASE, chi1=0.5, p=10.0, e=0.3)
    fresh = make()(dict(params), duration=0.5 * YRSID_SI)
    restored = _round_trip(make())(dict(params), duration=0.5 * YRSID_SI)
    assert np.array_equal(fresh.t, restored.t)
    assert np.array_equal(fresh.p, restored.p)
    assert np.array_equal(fresh.e, restored.e)


# ---------------------------------------------------------------------------------------
# amplitude models
# ---------------------------------------------------------------------------------------

AMPLITUDE_POINTS = {
    "KerrEccentricInterpAmplitude": dict(chi1=0.5, p=np.linspace(9, 12, 6), e=np.full(6, 0.2), x=np.ones(6)),
    "KerrSphericalInterpAmplitude": dict(chi1=0.6, p=np.linspace(6, 9, 6), x=np.full(6, 0.7)),
    "SchwarzEccentricInterpAmplitude": dict(p=np.linspace(9, 12, 6), e=np.full(6, 0.2)),
    "SchwarzEccentricRomanAmplitude": dict(p=np.linspace(9, 12, 6), e=np.full(6, 0.2)),
}


def _amplitude_class(name):
    import importlib

    module = {
        "KerrEccentricInterpAmplitude": "kerreccentric",
        "KerrSphericalInterpAmplitude": "kerrspherical",
        "SchwarzEccentricInterpAmplitude": "schwarzeccentric",
        "SchwarzEccentricRomanAmplitude": "romannet",
    }[name]
    return getattr(importlib.import_module(f"few.amplitude.models.{module}"), name)


@pytest.mark.parametrize("name", list(AMPLITUDE_POINTS))
def test_amplitude_model_round_trips_with_identical_amplitudes(name):
    model = _amplitude_class(name)(force_backend="cpu")
    restored = _round_trip(model)
    kwargs = dict(require_mass_distance_amplitude_scaling=False)
    params = AMPLITUDE_POINTS[name]
    original = model.get_amplitudes_from_model_parameters(dict(params), **kwargs).amplitudes
    again = restored.get_amplitudes_from_model_parameters(dict(params), **kwargs).amplitudes
    assert np.array_equal(np.asarray(original), np.asarray(again))


def test_amplitude_model_keeps_its_forced_backend_and_options():
    """A forced backend is recorded by name (Backend objects cannot be pickled), so the model
    comes back on it; an unforced model records none, and resolves afresh when unpickled."""
    from few.amplitude.models.kerreccentric import KerrEccentricInterpAmplitude
    from few.core.globals import get_backend

    forced = KerrEccentricInterpAmplitude(force_backend=get_backend("cpu"), downsample_Z=2)
    _, (_, args, kwargs) = forced.__reduce__()
    assert kwargs == {"force_backend": "cpu", "downsample_Z": 2}

    restored = _round_trip(forced)
    assert restored.backend_name == "cpu"
    assert restored.downsample_Z == 2

    _, (_, _, unforced_kwargs) = KerrEccentricInterpAmplitude().__reduce__()
    assert "force_backend" not in unforced_kwargs
