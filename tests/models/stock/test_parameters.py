"""
Regression tests locking the current parameter/bounds behaviour of the stock model families.

These pin the two-level ``min_p`` (grid edge vs domain-of-validity edge), the relationship
between them (``domain`` = ``grid`` + the domain's ``edge_buffer``), and where trajectories terminate.
They are the safety net for simplifying the parameter/bounds machinery: any refactor must keep
these numbers identical.

Run with ``pytest`` after ``pip install -e . --no-build-isolation`` (a fresh editable build is
needed so ``import few`` resolves the current package layout).
"""

import numpy as np
import pytest

from few.parameters.mappings.kerreccentric import DELTAPMIN as DELTAPMIN_ECC
from few.parameters.mappings.kerrspherical import DELTAPMIN as DELTAPMIN_SPH
from few.parameters.models import (
    KerrEccentricModelParameters,
    KerrSphericalModelParameters,
    PN5ModelParameters,
    SchwarzEccentricModelParameters,
)
from few.trajectory.geodesic import get_separatrix

# ---------------------------------------------------------------------------------------
# min_p: the two levels and their relationship
# ---------------------------------------------------------------------------------------


def test_kerreccentric_min_p_levels():
    mp = KerrEccentricModelParameters(kind="trajectory", state_vector_coordinates="pex")
    chi1, e, x = 0.9, 0.3, 1.0
    p_sep = get_separatrix(chi1, e, x)
    grid = mp.min_p(e, x, chi1, apply_edge_buffer=False)
    domain = mp.min_p(e, x, chi1, apply_edge_buffer=True)
    # the map's p_of_u sits one DELTAPMIN above the separatrix (the grid edge)
    assert grid == pytest.approx(p_sep + DELTAPMIN_ECC, abs=1e-9)
    # the domain-of-validity edge is the grid edge floored by the domain's edge_buffer
    assert domain == pytest.approx(grid + mp.domain.edge_buffer, abs=1e-12)
    assert domain == pytest.approx(p_sep + 2 * DELTAPMIN_ECC, abs=1e-9)


def test_kerrspherical_min_p_levels():
    mp = KerrSphericalModelParameters(kind="trajectory", state_vector_coordinates="pex")
    chi1, e, x = 0.9, 0.0, 0.7
    p_sep = get_separatrix(chi1, e, x)
    grid = mp.min_p(e, x, chi1, apply_edge_buffer=False)
    domain = mp.min_p(e, x, chi1, apply_edge_buffer=True)
    assert grid == pytest.approx(p_sep + DELTAPMIN_SPH, abs=1e-9)
    assert domain == pytest.approx(grid + mp.domain.edge_buffer, abs=1e-12)


def test_schwarzeccentric_min_p_levels():
    mp = SchwarzEccentricModelParameters(
        kind="trajectory", state_vector_coordinates="pex"
    )
    e = 0.3
    grid = mp.min_p(e, apply_edge_buffer=False)
    domain = mp.min_p(e, apply_edge_buffer=True)
    # grid edge is defined relative to the Schwarzschild separatrix 6 + 2e via the map
    assert grid == pytest.approx(
        mp.domain.mapping._pmin_of_p_sep(6.0 + 2.0 * e), abs=1e-9
    )
    assert domain == pytest.approx(grid + mp.domain.edge_buffer, abs=1e-12)
    assert grid >= 6.0 + 2.0 * e


@pytest.mark.parametrize("apply_edge_buffer", [True, False])
def test_schwarzeccentric_max_e_inverts_min_p(apply_edge_buffer):
    """max_e(p) is the inverse of min_p(e) below the grid's maximum eccentricity, so the
    point (p, max_e(p)) lies on the edge of the domain rather than outside it."""
    domain = SchwarzEccentricModelParameters(kind="trajectory").domain
    emax = domain.mapping.EMAX_SCHW
    for e in (0.0, 0.1, 0.4, 0.7):
        p = domain.min_p(e, apply_edge_buffer=apply_edge_buffer)
        assert domain.max_e(p, apply_edge_buffer=apply_edge_buffer) == pytest.approx(
            e, abs=1e-12
        )
    for p in (6.5, 7.0, 7.5, 8.0, 20.0):
        e = domain.max_e(p, apply_edge_buffer=apply_edge_buffer)
        assert 0.0 <= e <= emax
        point = dict(chi1=0.0, p=p, e=e, x=1.0)
        assert domain.contains(point, apply_edge_buffer=apply_edge_buffer)
    # below the innermost circular orbit no eccentricity is allowed: raise, as Kerr does,
    # rather than return a negative eccentricity
    p_circ = domain.min_p(0.0, apply_edge_buffer=apply_edge_buffer)
    assert domain.max_e(p_circ, apply_edge_buffer=apply_edge_buffer) == 0.0
    for p in (6.0, np.array([6.0, 8.0])):
        with pytest.raises(ValueError, match="p out of bounds"):
            domain.max_e(p, apply_edge_buffer=apply_edge_buffer)
    # vectorised, as PEXDomain.contains calls it
    p = np.array([6.5, 8.0, 20.0])
    assert np.array_equal(
        domain.max_e(p, apply_edge_buffer=apply_edge_buffer),
        [domain.max_e(v, apply_edge_buffer=apply_edge_buffer) for v in p],
    )


def test_pn5_min_p_levels():
    mp = PN5ModelParameters()
    chi1, e, x = 0.5, 0.3, 1.0
    p_sep = get_separatrix(chi1, e, x)
    grid = mp.min_p(e, x, chi1, apply_edge_buffer=False)
    domain = mp.min_p(e, x, chi1, apply_edge_buffer=True)
    # PN5 is grid-less: the error edge is the separatrix itself
    assert grid == pytest.approx(p_sep, abs=1e-9)
    assert domain == pytest.approx(p_sep + mp.domain.edge_buffer, abs=1e-12)


@pytest.mark.parametrize(
    "factory, args",
    [
        (
            KerrEccentricModelParameters,
            dict(kind="trajectory", state_vector_coordinates="pex"),
        ),
        (
            KerrSphericalModelParameters,
            dict(kind="trajectory", state_vector_coordinates="pex"),
        ),
        (
            SchwarzEccentricModelParameters,
            dict(kind="trajectory", state_vector_coordinates="pex"),
        ),
    ],
)
def test_domain_edge_is_grid_edge_plus_buffer(factory, args):
    """The invariant that must survive any refactor: domain edge - grid edge == edge_buffer."""
    mp = factory(**args)
    e, x, chi1 = 0.2, 1.0, 0.5
    grid = mp.min_p(e, x, chi1, apply_edge_buffer=False)
    domain = mp.min_p(e, x, chi1, apply_edge_buffer=True)
    assert domain - grid == pytest.approx(mp.domain.edge_buffer, abs=1e-12)


@pytest.mark.parametrize("kind", ["trajectory", "amplitude"])
@pytest.mark.parametrize("apply_edge_buffer", [True, False])
def test_kerreccentric_max_e_inverts_min_p(kind, apply_edge_buffer):
    """max_e(p) is the inverse of min_p(e) on the same edge, with or without the edge buffer.

    A buffer larger than the default makes an inconsistent application of it visible."""
    domain = KerrEccentricModelParameters(kind=kind, edge_buffer=0.05).domain
    for chi1 in (-0.9, 0.0, 0.5, 0.99):
        for e in (0.05, 0.3, 0.6, 0.85):
            p = domain.min_p(e, 1.0, chi1, apply_edge_buffer=apply_edge_buffer)
            e_back = domain.max_e(p, 1.0, chi1, apply_edge_buffer=apply_edge_buffer)
            assert e_back == pytest.approx(e, abs=1e-10)


# ---------------------------------------------------------------------------------------
# trajectory termination: a plunging inspiral stops at the domain-of-validity edge
# ---------------------------------------------------------------------------------------


def test_kerreccentric_terminates_at_domain_edge():
    from few.constants import YRSID_SI
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    chi1 = 0.9
    out = EvolveTrajectory(model=KerrEccentric0PAFluxPEX)(
        dict(m1=1e6, m2=10.0, chi1=chi1, p=8.0, e=0.3), duration=100 * YRSID_SI
    )
    p_sep_final = get_separatrix(chi1, out.e[-1], 1.0)
    # terminates at p = p_sep + 2*DELTAPMIN (grid edge + edge_buffer)
    assert out.p[-1] - p_sep_final == pytest.approx(2 * DELTAPMIN_ECC, abs=1e-4)


# ---------------------------------------------------------------------------------------
# check_bounds: gates in/out of the domain
# ---------------------------------------------------------------------------------------


def test_kerreccentric_check_bounds_gates_domain():
    mp = KerrEccentricModelParameters(kind="amplitude")
    # well inside the domain -> passes
    mp.check_bounds(dict(chi1=0.5, p=12.0, e=0.1, x=1.0))
    # below the inner edge -> raises
    with pytest.raises(ValueError):
        mp.check_bounds(dict(chi1=0.5, p=2.0, e=0.1, x=1.0))


# ---------------------------------------------------------------------------------------
# retrograde orbits: the domain, the trajectory and the restrictions
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["trajectory", "amplitude"])
def test_kerreccentric_retrograde_domain_is_flipped_spin(kind):
    """(chi1, x=-1) is the prograde orbit of spin -chi1, so the domain must agree."""
    mp = KerrEccentricModelParameters(kind=kind)
    p = np.linspace(9.0, 12.0, 10)
    e = np.linspace(0.1, 0.4, 10)
    retro = mp.domain.contains(dict(chi1=0.5, p=p, e=e, x=-np.ones(10)))
    pro = mp.domain.contains(dict(chi1=-0.5, p=p, e=e, x=np.ones(10)))
    assert np.array_equal(retro, pro)
    assert mp.min_p(0.3, -1.0, 0.5) == pytest.approx(
        mp.min_p(0.3, 1.0, -0.5), abs=1e-12
    )
    assert mp.max_e(10.0, -1.0, 0.5) == pytest.approx(
        mp.max_e(10.0, 1.0, -0.5), abs=1e-12
    )


@pytest.mark.parametrize("use_rhs_kernel", [True, False])
def test_kerreccentric_retrograde_trajectory_is_flipped_spin(use_rhs_kernel):
    """Retrograde evolves as the flipped-spin prograde orbit, with Phi_phi (odd) negated."""
    from few.constants import YRSID_SI
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    traj = EvolveTrajectory(
        model=KerrEccentric0PAFluxPEX, use_rhs_kernel=use_rhs_kernel
    )
    base = dict(m1=1e6, m2=10.0, p=10.0, e=0.3)
    retro = traj(dict(base, chi1=0.5, x=-1.0), duration=0.5 * YRSID_SI)
    pro = traj(dict(base, chi1=-0.5, x=1.0), duration=0.5 * YRSID_SI)
    assert np.allclose(retro.t, pro.t, rtol=1e-12)
    for even in ("p", "e", "Phi_r"):
        assert np.allclose(getattr(retro, even), getattr(pro, even), rtol=1e-11, atol=0)
    assert np.allclose(retro.Phi_phi, -pro.Phi_phi, rtol=1e-11, atol=0)


@pytest.mark.parametrize("use_rhs_kernel", [True, False])
def test_kerreccentric_elq_retrograde_restores_ldot(use_rhs_kernel):
    """In the EL convention Ldot is odd, so L itself must come out negated."""
    from few.constants import YRSID_SI
    from few.trajectory.geodesic import get_kerr_geo_constants_of_motion
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import KerrEccentric0PAFluxELQ

    traj = EvolveTrajectory(
        model=KerrEccentric0PAFluxELQ, use_rhs_kernel=use_rhs_kernel
    )
    E_r, L_r, _ = get_kerr_geo_constants_of_motion(0.5, 10.0, 0.3, -1.0)
    E_p, L_p, _ = get_kerr_geo_constants_of_motion(-0.5, 10.0, 0.3, 1.0)
    retro = traj(dict(m1=1e6, m2=10.0, chi1=0.5, E=E_r, L=L_r), duration=0.5 * YRSID_SI)
    pro = traj(dict(m1=1e6, m2=10.0, chi1=-0.5, E=E_p, L=L_p), duration=0.5 * YRSID_SI)
    assert np.allclose(retro.E, pro.E, rtol=1e-11, atol=0)
    assert np.allclose(retro.L, -pro.L, rtol=1e-11, atol=0)


def test_restricted_and_implicit_parameters_raise():
    """Discrete restrictions and implicit assumptions are enforced, not silently ignored."""
    with pytest.raises(ValueError):  # equatorial: x is restricted to +/-1
        KerrEccentricModelParameters(kind="amplitude").check_bounds(
            dict(chi1=0.5, p=12.0, e=0.1, x=0.5)
        )
    with pytest.raises(ValueError):  # circular: e is restricted to 0
        KerrSphericalModelParameters(kind="amplitude").check_bounds(
            dict(chi1=0.5, p=8.0, e=0.3, x=0.7)
        )
    with pytest.raises(ValueError):  # a circular trajectory implicitly assumes e = 0
        KerrSphericalModelParameters(kind="trajectory").check_implicit_parameters(
            dict(e=0.3)
        )


# ---------------------------------------------------------------------------------------
# the outer edge: a fallback extends the model beyond it, otherwise it is a boundary
# ---------------------------------------------------------------------------------------


def _evolve(model, fallback, params, duration, direction="forwards", **kwargs):
    from few.constants import YRSID_SI
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import PN5Fallback

    if fallback:
        kwargs["fallback"] = PN5Fallback
    traj = EvolveTrajectory(model=model, use_rhs_kernel=False, **kwargs)
    return traj(
        dict(m1=1e6, m2=10.0, **params),
        duration=duration * YRSID_SI,
        integration_direction=direction,
    )


def test_start_beyond_outer_edge_needs_a_fallback():
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    outside = dict(chi1=0.5, p=205.0, e=0.1)  # beyond the grid's p_max = 200
    out = _evolve(KerrEccentric0PAFluxPEX, True, outside, 0.01)
    assert out.p[0] == pytest.approx(205.0)
    with pytest.raises(ValueError, match="outside the domain"):
        _evolve(KerrEccentric0PAFluxPEX, False, outside, 0.01)


@pytest.mark.parametrize("fallback", [True, False])
def test_start_below_inner_edge_always_raises(fallback):
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    # the fallback never covers the inner (separatrix-side) edge
    with pytest.raises(ValueError, match="outside the domain"):
        _evolve(KerrEccentric0PAFluxPEX, fallback, dict(chi1=0.5, p=4.0, e=0.1), 0.01)


def test_backward_integration_stops_at_the_outer_edge_without_a_fallback():
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    start = dict(chi1=0.5, p=190.0, e=0.1)
    # by default reaching the edge is an error ...
    with pytest.raises(ValueError, match="boundary of the model domain"):
        _evolve(KerrEccentric0PAFluxPEX, False, start, 1e5, "backwards")
    # ... or a clean stop, at the edge
    out = _evolve(
        KerrEccentric0PAFluxPEX,
        False,
        start,
        1e5,
        "backwards",
        error_on_backward_boundary=False,
    )
    assert np.max(out.p) == pytest.approx(200.0, abs=1e-6)


@pytest.mark.parametrize(
    "model_name, params",
    [
        ("KerrEccentric0PAFluxPEX", dict(chi1=0.5, e=0.3)),
        ("KerrEccentric0PAFluxPEX", dict(chi1=-0.7, e=0.6)),
        ("SchwarzEccentric0PAFluxPEX", dict(chi1=0.0, e=0.3)),
    ],
)
def test_backward_integration_from_the_end_of_a_forward_one(model_name, params):
    """A forward inspiral ends on the inner edge, where max_e(p) = e. That edge is not a
    backward boundary: integrating backwards from the end point must run, not stop at once."""
    from few.constants import YRSID_SI
    from few.trajectory import models

    model = getattr(models, model_name)
    fwd = _evolve(model, False, dict(params, p=10.0), 10.0)
    end = dict(params, p=float(fwd.p[-1]), e=float(fwd.e[-1]))
    bwd = _evolve(model, False, end, 0.5, "backwards")
    assert len(bwd) > 2
    assert abs(bwd.t[-1] - bwd.t[0]) == pytest.approx(0.5 * YRSID_SI, rel=1e-6)


@pytest.mark.parametrize(
    "factory", [KerrEccentricModelParameters, SchwarzEccentricModelParameters]
)
def test_outer_max_e_drops_only_the_inner_edge_coupling(factory):
    """outer_max_e (the backward boundary in e) is never below max_e, and they agree where the
    inner edge does not limit e."""
    domain = factory(kind="trajectory").domain
    chi1 = 0.0 if factory is SchwarzEccentricModelParameters else 0.5
    for p in (7.5, 8.0, 10.0, 15.0, 40.0):
        if p < domain.min_p(0.0, 1.0, chi1):
            continue
        outer = domain.outer_max_e(p, 1.0, chi1)
        assert outer >= domain.max_e(p, 1.0, chi1, apply_edge_buffer=False) - 1e-12
        assert (
            domain.interval("e", dict(chi1=chi1, p=p, x=1.0), inner_edges=False)[1]
            == outer
        )
    p_far = 40.0
    assert domain.outer_max_e(p_far, 1.0, chi1) == pytest.approx(
        domain.max_e(p_far, 1.0, chi1, apply_edge_buffer=False)
    )


@pytest.mark.parametrize("use_rhs_kernel", [True, False])
@pytest.mark.parametrize(
    "model_name, params",
    [
        ("KerrEccentric0PAFluxPEX", dict(chi1=0.5, p=20.0, e=0.6)),
        ("KerrEccentric0PAFluxPEX", dict(chi1=0.5, p=190.0, e=0.1)),
        ("SchwarzEccentric0PAFluxPEX", dict(chi1=0.0, p=14.0, e=0.6)),
    ],
)
def test_backward_integration_crosses_the_outer_edge_cleanly(
    model_name, params, use_rhs_kernel
):
    """A backward integration reaching an outer edge (in e or p) stops on it, without creeping up
    to it: the step crossing the edge may evaluate the flux slightly beyond it (clamped onto the
    edge, see OUTER_EDGE_MARGIN), so the boundary event locates the crossing in one step. The
    margin applies for the integration only."""
    from few.constants import YRSID_SI
    from few.trajectory import models
    from few.trajectory.interface import EvolveTrajectory

    traj = EvolveTrajectory(
        model=getattr(models, model_name),
        use_rhs_kernel=use_rhs_kernel,
        error_on_backward_boundary=False,
    )
    out = traj(
        dict(m1=1e6, m2=10.0, **params),
        duration=1e5 * YRSID_SI,
        integration_direction="backwards",
    )
    far = int(np.argmax(np.abs(out.t)))
    p, e, chi1 = out.p[far], out.e[far], params["chi1"]
    domain = traj.model.model_parameters.domain
    on_e_edge = e == pytest.approx(domain.outer_max_e(p, 1.0, chi1), abs=1e-8)
    on_p_edge = p == pytest.approx(domain.max_p(e, 1.0, chi1), abs=1e-6)
    assert on_e_edge or on_p_edge
    # creeping up to the edge by halving failed steps took ~30-80 failures here
    assert traj.integrator.bad_num_total < 25
    assert traj.model.outer_edge_margin == 0.0


@pytest.mark.parametrize("kind", ["trajectory", "amplitude"])
@pytest.mark.parametrize("chi1", [-0.999, -0.7, 0.0, 0.5, 0.9, 0.99, 0.999])
@pytest.mark.parametrize("apply_edge_buffer", [True, False])
def test_kerreccentric_max_e_respects_the_separatrix(kind, chi1, apply_edge_buffer):
    """max_e inverts min_p: min_p(max_e(p)) equals p wherever max_e lies below EMAX.

    Deep below the separatrix of EMAX, where the grid's w = 1 edge alone would allow EMAX, the
    separatrix must still limit e. Below the separatrix (u < 0) an even beta (the flux tuning)
    makes w non-monotonic in e, so a w = 1 root found there would overshoot the domain: at
    chi1 = 0.999 this happens only over a narrow range of p, hence the dense sampling."""
    domain = KerrEccentricModelParameters(kind=kind).domain
    emax = domain.mapping.EMAX
    buffer = domain.edge_buffer if apply_edge_buffer else 0.0
    p_lo = get_separatrix(chi1, 0.0, 1.0) + DELTAPMIN_ECC + buffer + 1e-6
    p_hi = get_separatrix(chi1, 0.9, 1.0) + 0.5
    for p in np.linspace(p_lo, p_hi, 2000):
        e = domain.max_e(p, 1.0, chi1, apply_edge_buffer=apply_edge_buffer)
        p_edge = domain.min_p(e, 1.0, chi1, apply_edge_buffer=apply_edge_buffer)
        assert p_edge <= p + 1e-9
        if e < emax:
            # on the edge, not inside it
            assert p_edge == pytest.approx(p, abs=1e-9)
        assert get_separatrix(chi1, e, 1.0) + DELTAPMIN_ECC + buffer <= p + 1e-9


def test_backward_integration_continues_past_the_outer_edge_with_a_fallback():
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    out = _evolve(
        KerrEccentric0PAFluxPEX, True, dict(chi1=0.5, p=190.0, e=0.1), 1e5, "backwards"
    )
    assert np.max(out.p) > 200.0


def test_unsupported_fallback_convention_does_not_extend_the_model():
    """A model whose fallback convention PN5 does not provide (here 'pex', as used by the
    unreleased KerrSpherical model) must not be treated as covering the outer edges."""
    from few.trajectory.models import KerrEccentric0PAFluxPEX, PN5Fallback

    class PexConventionModel(KerrEccentric0PAFluxPEX):
        _fallback_convention = "pex"

    assert not PexConventionModel(fallback=PN5Fallback).fallback_covers_outer_edges
    out = _evolve(
        PexConventionModel,
        True,
        dict(chi1=0.5, p=190.0, e=0.1),
        1e5,
        "backwards",
        error_on_backward_boundary=False,
    )
    assert np.max(out.p) == pytest.approx(200.0, abs=1e-6)


# ---------------------------------------------------------------------------------------
# the PN5 fallback on equatorial orbits: retrograde and negative spin
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("p, e", [(30.0, 0.2), (60.0, 0.4), (150.0, 0.1)])
@pytest.mark.parametrize("a, Y", [(0.5, 1.0), (0.5, -1.0), (-0.5, 1.0), (0.9, -1.0)])
def test_pn5_fallback_equatorial_matches_general_formulas(a, Y, p, e):
    """The equatorial branch (via Edot, Ldot and the Jacobian) must agree with the general
    inclined formulas just off the equator, for either orientation and sign of the spin."""
    from few.trajectory.models import PN5Fallback

    fallback = PN5Fallback()
    pdot, edot = fallback(a, p, e, Y, convention="peY")
    pdot_gen, edot_gen, _ = fallback(a, p, e, Y * (1 - 1e-7), convention="peY")
    # the two PN series truncate differently, most visibly at small p
    assert pdot == pytest.approx(pdot_gen, rel=1e-3)
    assert edot == pytest.approx(edot_gen, rel=1e-3)
    assert pdot < 0  # an inspiral, whatever the orientation


def test_pn5_fallback_equatorial_is_spin_flip_symmetric():
    """(a, Y) and (-a, -Y) are the same orbit, so pdot and edot (both even) must agree."""
    from few.trajectory.models import PN5Fallback

    fallback = PN5Fallback()
    for p, e in [(30.0, 0.2), (250.0, 0.6)]:
        retro = fallback(0.5, p, e, -1.0, convention="peY")
        flipped = fallback(-0.5, p, e, 1.0, convention="peY")
        assert np.allclose(retro, flipped, rtol=1e-12, atol=0)


def test_retrograde_trajectory_beyond_the_grid_is_flipped_spin():
    """Beyond the grid the fallback drives the inspiral; retrograde must still be the
    flipped-spin prograde orbit, and still inspiral."""
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    start = dict(p=205.0, e=0.1)
    retro = _evolve(KerrEccentric0PAFluxPEX, True, dict(start, chi1=0.5, x=-1.0), 1.0)
    pro = _evolve(KerrEccentric0PAFluxPEX, True, dict(start, chi1=-0.5, x=1.0), 1.0)
    assert np.allclose(retro.p, pro.p, rtol=1e-11, atol=0)
    assert np.allclose(retro.e, pro.e, rtol=1e-11, atol=0)
    assert retro.p[-1] < retro.p[0]


# ---------------------------------------------------------------------------------------
# tolerated edges: values accepted within tolerance are normalised onto the edge
# ---------------------------------------------------------------------------------------


def test_tolerated_overshoots_are_normalised():
    from few.parameters.base import Parameter

    bounded = Parameter("x", bounds=(-1.0, 1.0))
    assert bounded.normalise(1 + 1e-13) == 1.0
    assert bounded.normalise(-1 - 1e-13) == -1.0
    assert bounded.normalise(0.3) == 0.3
    # beyond tolerance values are untouched, so they still fail the bounds check
    assert bounded.normalise(1 + 1e-6) == 1 + 1e-6
    np.testing.assert_array_equal(
        bounded.normalise(np.array([1 + 1e-13, -1 - 1e-13, 0.3, 1 + 1e-6])),
        [1.0, -1.0, 0.3, 1 + 1e-6],
    )

    restricted = Parameter("x", restricted_to=(-1.0, 1.0))
    assert restricted.normalise(-1 + 1e-13) == -1.0
    np.testing.assert_array_equal(
        restricted.normalise(np.array([1 - 1e-13, -1 - 1e-13])), [1.0, -1.0]
    )


def test_kerrspherical_y_of_x_maps_tolerated_edges_onto_the_grid():
    from few.parameters.mappings.kerrspherical import y_of_x

    # x just past either edge (within tolerance) maps exactly onto the grid edge, not nan
    assert y_of_x(-1 - 1e-12) == 0.0
    assert y_of_x(1 + 1e-12) == 1.0
    np.testing.assert_array_equal(y_of_x(np.array([-1 - 1e-12, 1 + 1e-12])), [0.0, 1.0])


def test_kerrspherical_state_is_normalised_onto_the_polar_edges():
    mp = KerrSphericalModelParameters()
    assert mp.normalise({"x": 1 + 1e-13})["x"] == 1.0
    assert mp.normalise({"x": -1 - 1e-13})["x"] == -1.0


@pytest.mark.parametrize("x", [1 - 1e-13, -1 + 1e-13])
def test_kerreccentric_tolerated_orientation_is_snapped(x):
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    traj = EvolveTrajectory(model=KerrEccentric0PAFluxPEX)
    out = traj(dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.2, x=x), duration=1e5)
    # the restricted orientation is stored, and evaluated, exactly on its allowed value
    assert traj.model.parameters["x"] == np.sign(x)
    assert np.all(np.isfinite(out.y))


# ---------------------------------------------------------------------------------------
# starting on a terminal event surface
# ---------------------------------------------------------------------------------------


def test_start_on_the_inner_edge_records_the_boundary_hit():
    from few.trajectory.events import BoundaryStoppingCondition
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import KerrEccentric0PAFluxPEX

    traj = EvolveTrajectory(model=KerrEccentric0PAFluxPEX)
    (boundary,) = [
        ev for ev in traj.integrator.events if isinstance(ev, BoundaryStoppingCondition)
    ]
    chi1, e = 0.5, 0.2
    p = traj.model.model_parameters.min_p(e, x=1.0, chi1=chi1)
    out = traj(dict(m1=1e6, m2=10.0, chi1=chi1, p=p, e=e), duration=1e5)

    # a single point, at which the boundary event has acted
    assert out.t.shape == (1,)
    ((t_hit, y_hit),) = boundary.trigger_locations[0]
    assert t_hit == 0.0
    np.testing.assert_array_equal(y_hit, out.y[:, 0])


def _terminal_at_time_event(target):
    from few.odeint.base import EventGroupBase

    class TerminalAtTime(EventGroupBase):
        """A terminal event at ``t = target``: its distance is negative before the surface."""

        stops_when_started_on_surface = True

        def __init__(self):
            super().__init__()
            self.actions = []

        @property
        def is_terminal(self):
            return True

        def event_distance_functions(self, t, y, spline_info, integrator):
            return t - target

        def action(self, t, y, spline_info, integrator, idx=0):
            self.actions.append((t, spline_info))

    return TerminalAtTime()


def test_start_before_a_terminal_time_event_does_not_stop():
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import PN5

    target = 1e3
    event = _terminal_at_time_event(target)
    traj = EvolveTrajectory(model=PN5, events=[event])
    out = traj(
        dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.2, Y=0.8),
        duration=1e6,
        in_coordinate_time=False,
    )

    # integrates up to the surface (its distance is negative, not zero, at the start)
    assert len(out.t) > 1
    assert out.t[-1] == pytest.approx(target)
    assert len(event.trigger_locations[0]) == 1


def test_start_on_a_terminal_time_event_runs_its_action():
    from few.trajectory.interface import EvolveTrajectory
    from few.trajectory.models import PN5

    event = _terminal_at_time_event(0.0)
    traj = EvolveTrajectory(model=PN5, events=[event])
    out = traj(
        dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.2, Y=0.8),
        duration=1e6,
        in_coordinate_time=False,
    )

    assert out.t.shape == (1,)
    ((t_action, spline_info),) = event.actions
    # an array scalar time, and no dense output at the initial state
    assert isinstance(t_action, np.ndarray) and t_action.shape == ()
    assert spline_info is None
    assert len(event.trigger_locations[0]) == 1


def test_start_on_the_inner_edge_raises_a_clear_waveform_error():
    """A trajectory started exactly on the domain's inner edge ends where it starts. That single
    point is a valid trajectory (and amplitude) result, but has no waveform to sum over, so the
    waveform raises a clear error rather than failing inside the spline."""
    from few.waveform.models import GSFEccentricWaveform

    model = GSFEccentricWaveform()
    params = dict(
        m1=1e6,
        m2=10.0,
        chi1=0.5,
        e=0.3,
        x=1.0,
        distance=1.0,
        theta=0.7,
        phi=-np.pi / 2,
    )
    domain_parameters = model.trajectory_generator.model.model_parameters
    params["p"] = domain_parameters.min_p(
        params["e"], x=params["x"], chi1=params["chi1"]
    )

    generator = model(
        dict(params), output_domain=None, trajectory_kwargs=dict(duration=100.0)
    )
    assert generator.trajectory_result.npoints == 1

    with pytest.raises(ValueError, match="BoundaryStoppingCondition"):
        model(
            dict(params),
            output_domain="td",
            output_frame="source",
            trajectory_kwargs=dict(duration=100.0),
        )


@pytest.mark.parametrize(
    "p, x, chi1", [(np.nan, 1.0, 0.5), (8.0, np.nan, 0.5), (8.0, 1.0, np.nan)]
)
def test_kerreccentric_max_e_rejects_nan_with_its_own_error(p, x, chi1):
    """A NaN is not reported as a point inside the ISCO, and does not give a spurious edge."""
    domain = KerrEccentricModelParameters().domain
    with pytest.raises(ValueError, match="Could not determine the maximum eccentricity"):
        domain.max_e(p, x, chi1)
    assert np.isnan(domain.outer_max_e(p, x, chi1))
    with pytest.raises(ValueError, match="innermost stable circular orbit"):
        domain.max_e(1.5, 1.0, 0.5)
