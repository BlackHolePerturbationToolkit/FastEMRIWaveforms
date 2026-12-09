"""Tests for the Boyer-Lindquist action angles of the stock trajectory models, and the orbit
conversion from their trajectories (`few.trajectory.conversions.BoyerLindquistOrbit`)."""

import numpy as np
import pytest

from few.trajectory import EvolveTrajectory
from few.trajectory.conversions import BoyerLindquistOrbit
from few.trajectory.geodesic import get_kerr_geo_constants_of_motion
from few.trajectory.models import KerrSpherical0PAFluxPEX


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
