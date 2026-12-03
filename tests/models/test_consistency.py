"""Consistency between stock trajectory models describing the same physics."""

import numpy as np
import pytest

from few.constants import YRSID_SI
from few.trajectory.geodesic import ELQ_to_pex

from .cases import EL_KERR, EL_SCHWARZ, MASSES

DURATION = 0.5 * YRSID_SI


@pytest.fixture
def run(built_trajectories):
    def run(model, params):
        return built_trajectories(model)(dict(MASSES, **params), duration=DURATION)

    return run


@pytest.mark.parametrize(
    "family, chi1, el",
    [("SchwarzEccentric", 0.0, EL_SCHWARZ), ("KerrEccentric", 0.5, EL_KERR)],
)
def test_elq_and_pex_coordinates_give_the_same_inspiral(run, family, chi1, el):
    spin = {} if family.startswith("Schwarz") else dict(chi1=chi1)
    pex = run(
        f"{family}0PAFluxPEX", dict(spin, p=10.0, e=0.3, **({"x": 1.0} if spin else {}))
    )
    elq = run(f"{family}0PAFluxELQ", dict(spin, **el))(pex.t)
    p, e, _ = ELQ_to_pex(chi1, elq.E, elq.L, np.zeros_like(elq.E))
    np.testing.assert_allclose(p, pex.p, atol=1e-8)
    np.testing.assert_allclose(e, pex.e, atol=1e-8)
    for phase in ("Phi_phi", "Phi_r"):
        np.testing.assert_allclose(elq[phase], pex[phase], atol=1e-8 * pex[phase][-1])


def test_kerr_at_zero_spin_agrees_with_schwarzschild(run):
    """Different flux data, so agreement is to interpolation accuracy only."""
    kerr = run("KerrEccentric0PAFluxPEX", dict(chi1=0.0, p=10.0, e=0.3, x=1.0))
    schwarz = run("SchwarzEccentric0PAFluxPEX", dict(p=10.0, e=0.3))(kerr.t)
    np.testing.assert_allclose(schwarz.p, kerr.p, atol=1e-5)
    np.testing.assert_allclose(schwarz.e, kerr.e, atol=1e-6)
    np.testing.assert_allclose(schwarz.Phi_phi, kerr.Phi_phi, atol=2e-2)
    np.testing.assert_allclose(schwarz.Phi_r, kerr.Phi_r, atol=2e-2)
