"""
Regression tests for pickling trajectory models, as used when distributing work with
``multiprocessing`` (whose ``spawn`` start method pickles everything handed to a worker).

An unpickled object must not merely load: it must reproduce the original's results exactly.
"""

import pickle

import numpy as np
import pytest

from few.utils.constants import YRSID_SI

BASE = dict(m1=1e6, m2=10.0)


def _round_trip(obj):
    return pickle.loads(pickle.dumps(obj))


@pytest.mark.parametrize(
    "model_name", ["SchwarzEccFluxPEX", "KerrEccEqFluxPEX", "KerrSphericalFluxPEX"]
)
def test_flux_interpolant_round_trips(model_name):
    import few.trajectory.models as models

    interpolant = getattr(models, model_name)().flux_interpolant
    restored = _round_trip(interpolant)
    assert type(restored) is type(interpolant)
    assert restored.fallback is None


def test_flux_interpolant_keeps_its_constructor_options():
    """Unpickling rebuilds the interpolant, so the options it was built with must survive."""
    from few.trajectory.models import KerrEccEqFluxPEX, PN5Fallback

    model = KerrEccEqFluxPEX(fallback=PN5Fallback, downsample=[(2, 2, 2), (1, 1, 1)])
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
    from few.trajectory.models import KerrEccEqFluxPEX

    def make():
        return EvolveTrajectory(model=KerrEccEqFluxPEX, use_rhs_kernel=use_rhs_kernel)

    params = dict(BASE, chi1=0.5, p=10.0, e=0.3)
    fresh = make()(dict(params), duration=0.5 * YRSID_SI)
    restored = _round_trip(make())(dict(params), duration=0.5 * YRSID_SI)
    assert np.array_equal(fresh.t, restored.t)
    assert np.array_equal(fresh.p, restored.p)
    assert np.array_equal(fresh.e, restored.e)
