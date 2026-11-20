"""Pickling of the stock models' flux interpolants, which are rebuilt from their data on
unpickling. (Every model's pickled results are checked by the generic model tests.)"""

import pickle

import numpy as np
import pytest

from few.constants import YRSID_SI

BASE = dict(m1=1e6, m2=10.0)


def _round_trip(obj):
    return pickle.loads(pickle.dumps(obj))


@pytest.mark.parametrize(
    "model_name",
    [
        "SchwarzEccentric0PAFluxPEX",
        "KerrEccentric0PAFluxPEX",
        "KerrSpherical0PAFluxPEX",
    ],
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

    model = KerrEccentric0PAFluxPEX(
        fallback=PN5Fallback, downsample=[(2, 2, 2), (1, 1, 1)]
    )
    restored = _round_trip(model)
    interpolant = restored.flux_interpolant
    assert isinstance(interpolant.fallback, PN5Fallback)
    assert (
        interpolant.y1dot_spl["regionA"].nx
        == model.flux_interpolant.y1dot_spl["regionA"].nx
    )
    # the model and its interpolant still share one set of model parameters
    assert interpolant.model_parameters is restored.model_parameters


def test_unpickled_kernel_trajectory_matches_a_fresh_one():
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    def make():
        return EvolveTrajectory(model=KerrEccentric0PAFluxPEX, use_rhs_kernel=True)

    params = dict(BASE, chi1=0.5, p=10.0, e=0.3)
    fresh = make()(dict(params), duration=0.5 * YRSID_SI)
    restored = _round_trip(make())(dict(params), duration=0.5 * YRSID_SI)
    assert np.array_equal(fresh.t, restored.t)
    assert np.array_equal(fresh.y, restored.y)
