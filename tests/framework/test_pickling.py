"""
Pickling, as used when distributing work with ``multiprocessing`` (whose ``spawn`` start method
pickles everything handed to a worker). An unpickled object must not merely load: it must
reproduce the original's results exactly.
"""

import pickle

import numpy as np

from few.constants import YRSID_SI
from few.core.globals import get_backend
from few.odeint.dopr853 import DOPR853
from few.trajectory.interface import EvolveTrajectory

from .shims import PEX_PARAMS, ShimAmplitude, ShimInspiralPEX


def _round_trip(obj):
    return pickle.loads(pickle.dumps(obj))


def test_integrator_stage_buffer_stays_a_view_after_unpickling():
    """`K` must remain a view of `K_extended`: the steps write stages through `K`, and the
    dense output reads them back from `K_extended`."""
    restored = _round_trip(DOPR853(np.sum, state_vector_length=4))
    assert np.shares_memory(restored.K, restored.K_extended)


def test_unpickled_trajectory_keeps_its_model_options():
    trajectory = EvolveTrajectory(model=ShimInspiralPEX, flux_scale=2.0)
    restored = _round_trip(trajectory)
    assert restored.model.flux_scale == 2.0
    fresh = trajectory(dict(PEX_PARAMS), duration=0.1 * YRSID_SI)
    again = restored(dict(PEX_PARAMS), duration=0.1 * YRSID_SI)
    assert np.array_equal(fresh.t, again.t)
    assert np.array_equal(fresh.y, again.y)


def test_amplitude_model_keeps_its_forced_backend_and_options():
    """Amplitude models pickle by reconstruction. A forced backend is recorded by name (Backend
    objects cannot be pickled), so the model comes back on it; an unforced model records none,
    and resolves afresh when unpickled."""
    forced = ShimAmplitude(force_backend=get_backend("cpu"), scale=2.0)
    _, (_, _, kwargs) = forced.__reduce__()
    assert kwargs == {"force_backend": "cpu", "scale": 2.0}

    restored = _round_trip(forced)
    assert restored.backend_name == "cpu"
    assert restored.scale == 2.0
    params = dict(chi1=0.5, p=np.linspace(9.0, 12.0, 4), e=np.full(4, 0.2))
    np.testing.assert_array_equal(
        restored.get_amplitudes_from_model_parameters(
            dict(params), require_mass_distance_amplitude_scaling=False
        ).amplitudes,
        forced.get_amplitudes_from_model_parameters(
            dict(params), require_mass_distance_amplitude_scaling=False
        ).amplitudes,
    )

    _, (_, _, unforced_kwargs) = ShimAmplitude().__reduce__()
    assert "force_backend" not in unforced_kwargs
