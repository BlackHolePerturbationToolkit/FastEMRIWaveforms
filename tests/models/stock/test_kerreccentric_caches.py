"""The ISCO radius `KerrEccentric0PAFluxPEX` caches for its flux interpolant."""

import numpy as np
import pytest

from few.trajectory.geodesic import get_separatrix

PARAMS = dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.3)


def _model(**params):
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    model = KerrEccentric0PAFluxPEX()
    model.set_parameters(dict(PARAMS, **params))
    return model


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


def test_kernel_arguments_need_parameters():
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    with pytest.raises(AttributeError, match="call set_parameters"):
        KerrEccentric0PAFluxPEX().get_rhs_kernel_args()
