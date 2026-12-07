"""Tests for the Boyer-Lindquist action angles of trajectory models and the orbit conversion."""

import numpy as np
import pytest

from few.trajectory import EvolveTrajectory
from few.trajectory.conversions import (
    BoyerLindquistOrbit,
    boyer_lindquist_phases_to_darwin_phases,
    darwin_phases_to_boyer_lindquist_phases,
)
from few.trajectory.geodesic import ELQ_to_pex, get_kerr_geo_constants_of_motion
from few.trajectory.models import KerrSpherical0PAFluxPEX


@pytest.mark.parametrize(
    "a, p, e, x",
    [
        (0.8, 10.0, 0.3, 1.0),
        (0.8, 10.0, 0.3, -1.0),
        (0.8, 10.0, 0.3, -0.5),
        (0.8, 10.0, 0.0, 0.5),
    ],
)
def test_darwin_phase_round_trip(a, p, e, x):
    psi = 0.0 if e == 0 else 0.7
    chi, phi = 1.1, 2.3
    Phi = darwin_phases_to_boyer_lindquist_phases(a, p, e, x, psi, chi, phi)
    out = boyer_lindquist_phases_to_darwin_phases(
        *(np.array([v]) for v in (a, p, e, x, *Phi))
    )
    np.testing.assert_allclose([v[0] for v in out], [psi, chi, phi], atol=1e-8)


def test_bl_to_darwin_at_turning_point_is_finite():
    n = np.ones(2)
    psi, chi, phi = boyer_lindquist_phases_to_darwin_phases(
        0.8 * n, 10 * n, 0.3 * n, n, 0 * n, 0 * n, 0 * n
    )
    assert np.all(np.isfinite([psi, chi, phi]))


def test_ELQ_to_pex_broadcasts_scalar_inputs():
    E, L, _ = get_kerr_geo_constants_of_motion(0.8, 12.0, 0.4, 1.0)
    p, e, x = ELQ_to_pex(0.8, np.full(5, E), np.full(5, L), 0.0)
    np.testing.assert_allclose(p, 12.0)
    np.testing.assert_allclose(e, 0.4, atol=1e-10)
    np.testing.assert_allclose(x, 1.0)


def test_default_boyer_lindquist_angles_are_model_phases():
    traj = EvolveTrajectory(model="KerrEccentric0PAFluxPEX")
    result = traj(dict(m1=1e5, m2=1e3, chi1=0.8, p=12.0, e=0.4), duration=1e4)
    Phi_phi, Phi_theta, Phi_r = traj.model.boyer_lindquist_angles(result.state_vector)
    np.testing.assert_array_equal(Phi_phi, result.Phi_phi)
    np.testing.assert_array_equal(Phi_r, result.Phi_r)
    np.testing.assert_array_equal(Phi_theta, 0.0)


def test_kerr_spherical_retrograde_azimuthal_relabelling():
    # the flux data is not needed for the angle relabelling
    model = KerrSpherical0PAFluxPEX.__new__(KerrSpherical0PAFluxPEX)
    model.model_parameters = KerrSpherical0PAFluxPEX.model_parameters_class(
        kind="trajectory", state_vector_coordinates="pex", bounded=True
    )
    # state vector: (p, x, Phi_phi, Phi_theta)
    y = np.array([[10.0, 10.0], [-0.5, 0.5], [5.0, 5.0], [1.0, 1.0]])
    Phi_phi, Phi_theta, Phi_r = model.boyer_lindquist_angles(y)
    np.testing.assert_array_equal(Phi_phi, [3.0, 5.0])
    np.testing.assert_array_equal(Phi_theta, [1.0, 1.0])
    np.testing.assert_array_equal(Phi_r, [0.0, 0.0])


def test_orbit_is_independent_of_state_vector_parameterisation():
    E, L, _ = get_kerr_geo_constants_of_motion(0.8, 12.0, 0.4, 1.0)
    t = np.linspace(0, 2e4, 200)
    orbits = []
    for model, inputs in [
        ("KerrEccentric0PAFluxPEX", dict(p=12.0, e=0.4)),
        ("KerrEccentric0PAFluxELQ", dict(E=E, L=L)),
    ]:
        traj = EvolveTrajectory(model=model)
        result = traj(dict(m1=1e5, m2=1e3, chi1=0.8, **inputs), duration=3e4)
        orbits.append(BoyerLindquistOrbit.from_trajectory_result(result, traj.model, t))

    for orbit in orbits:
        assert isinstance(orbit, BoyerLindquistOrbit)
        assert orbit.a == 0.8
        assert np.all(np.isfinite(orbit.cartesian_coordinates))
        assert np.all(orbit.r >= orbit.p / (1 + orbit.e) - 1e-8)
        assert np.all(orbit.r <= orbit.p / (1 - orbit.e) + 1e-8)
        np.testing.assert_allclose(orbit.theta, np.pi / 2)

    np.testing.assert_allclose(
        orbits[0].cartesian_coordinates, orbits[1].cartesian_coordinates, atol=1e-4
    )


def test_orbit_rejects_times_outside_trajectory():
    traj = EvolveTrajectory(model="KerrEccentric0PAFluxPEX")
    result = traj(dict(m1=1e5, m2=1e3, chi1=0.8, p=12.0, e=0.4), duration=1e4)
    with pytest.raises(ValueError):
        BoyerLindquistOrbit.from_trajectory_result(
            result, traj.model, [2 * result.t[-1]]
        )
