"""
Regression tests locking the current parameter/bounds behaviour of the stock model families.

These pin the two-level ``min_p`` (grid edge vs domain-of-validity edge), the relationship
between them (``domain`` = ``grid`` + ``domain_buffer``), and where trajectories terminate.
They are the safety net for simplifying the parameter/bounds machinery: any refactor must keep
these numbers identical.

Run with ``pytest`` after ``pip install -e . --no-build-isolation`` (a fresh editable build is
needed so ``import few`` resolves the current package layout).
"""

import numpy as np
import pytest

from few.trajectory.geodesic import get_separatrix
from few.parameters.models import (
    KerrEccEqModelParameters,
    KerrSphericalModelParameters,
    SchwarzEccModelParameters,
    PN5ModelParameters,
)
from few.parameters.mappings.kerrecceq import DELTAPMIN as DELTAPMIN_ECC
from few.parameters.mappings.kerrspherical import DELTAPMIN as DELTAPMIN_SPH


# ---------------------------------------------------------------------------------------
# min_p: the two levels and their relationship
# ---------------------------------------------------------------------------------------

def test_kerrecceq_min_p_levels():
    mp = KerrEccEqModelParameters(kind="trajectory", state_vector_coordinates="pex")
    chi1, e, x = 0.9, 0.3, 1.0
    p_sep = get_separatrix(chi1, e, x)
    grid = mp.min_p(e, x, chi1, error_bounds=True)
    domain = mp.min_p(e, x, chi1, error_bounds=False)
    # the map's p_of_u sits one DELTAPMIN above the separatrix (the grid edge)
    assert grid == pytest.approx(p_sep + DELTAPMIN_ECC, abs=1e-9)
    # the domain-of-validity edge is the grid edge floored by domain_buffer
    assert domain == pytest.approx(grid + mp.domain_buffer, abs=1e-12)
    assert domain == pytest.approx(p_sep + 2 * DELTAPMIN_ECC, abs=1e-9)


def test_kerrspherical_min_p_levels():
    mp = KerrSphericalModelParameters(kind="trajectory", state_vector_coordinates="pex")
    chi1, e, x = 0.9, 0.0, 0.7
    p_sep = get_separatrix(chi1, e, x)
    grid = mp.min_p(e, x, chi1, error_bounds=True)
    domain = mp.min_p(e, x, chi1, error_bounds=False)
    assert grid == pytest.approx(p_sep + DELTAPMIN_SPH, abs=1e-9)
    assert domain == pytest.approx(grid + mp.domain_buffer, abs=1e-12)


def test_schwarzecc_min_p_levels():
    mp = SchwarzEccModelParameters(kind="trajectory", state_vector_coordinates="pex")
    e = 0.3
    grid = mp.min_p(e, error_bounds=True)
    domain = mp.min_p(e, error_bounds=False)
    # grid edge is defined relative to the Schwarzschild separatrix 6 + 2e via the map
    assert grid == pytest.approx(mp.mapping._pmin_of_p_sep(6.0 + 2.0 * e), abs=1e-9)
    assert domain == pytest.approx(grid + mp.domain_buffer, abs=1e-12)
    assert grid >= 6.0 + 2.0 * e


def test_pn5_min_p_levels():
    mp = PN5ModelParameters()
    chi1, e, x = 0.5, 0.3, 1.0
    p_sep = get_separatrix(chi1, e, x)
    grid = mp.min_p(e, x, chi1, error_bounds=True)
    domain = mp.min_p(e, x, chi1, error_bounds=False)
    # PN5 is grid-less: the error edge is the separatrix itself
    assert grid == pytest.approx(p_sep, abs=1e-9)
    assert domain == pytest.approx(p_sep + mp.domain_buffer, abs=1e-12)


@pytest.mark.parametrize(
    "factory, args",
    [
        (KerrEccEqModelParameters, dict(kind="trajectory", state_vector_coordinates="pex")),
        (KerrSphericalModelParameters, dict(kind="trajectory", state_vector_coordinates="pex")),
        (SchwarzEccModelParameters, dict(kind="trajectory", state_vector_coordinates="pex")),
    ],
)
def test_domain_edge_is_grid_edge_plus_buffer(factory, args):
    """The invariant that must survive any refactor: domain edge - grid edge == domain_buffer."""
    mp = factory(**args)
    e, x, chi1 = 0.2, 1.0, 0.5
    grid = mp.min_p(e, x, chi1, error_bounds=True)
    domain = mp.min_p(e, x, chi1, error_bounds=False)
    # domain_buffer lives on the Domain for ported families, on the spec for the rest
    buffer = mp.domain.validity_buffer if mp.domain is not None else mp.domain_buffer
    assert domain - grid == pytest.approx(buffer, abs=1e-12)


# ---------------------------------------------------------------------------------------
# trajectory termination: a plunging inspiral stops at the domain-of-validity edge
# ---------------------------------------------------------------------------------------

def test_kerrecceq_terminates_at_domain_edge():
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import KerrEccEqFluxPEX
    from few.utils.constants import YRSID_SI

    chi1 = 0.9
    out = EvolveTrajectory(model=KerrEccEqFluxPEX)(
        dict(m1=1e6, m2=10.0, chi1=chi1, p=8.0, e=0.3), duration=100 * YRSID_SI
    )
    p_sep_final = get_separatrix(chi1, out.e[-1], 1.0)
    # terminates at p = p_sep + 2*DELTAPMIN (grid edge + domain_buffer)
    assert out.p[-1] - p_sep_final == pytest.approx(2 * DELTAPMIN_ECC, abs=1e-4)


# ---------------------------------------------------------------------------------------
# check_bounds: gates in/out of the domain
# ---------------------------------------------------------------------------------------

def test_kerrecceq_check_bounds_gates_domain():
    mp = KerrEccEqModelParameters(kind="amplitude")
    # well inside the domain -> passes
    mp.check_bounds(dict(chi1=0.5, p=12.0, e=0.1, x=1.0))
    # below the inner edge -> raises
    with pytest.raises(ValueError):
        mp.check_bounds(dict(chi1=0.5, p=2.0, e=0.1, x=1.0))
