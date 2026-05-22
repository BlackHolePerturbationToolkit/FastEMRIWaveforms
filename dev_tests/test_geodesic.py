import numpy as np

from test_traj import INPUTS

# test some of the geodesic functions used in the trajectroy module
def test_separatrix():
    from few.trajectory.geodesic import get_separatrix
    # compute separatrix for the given parameters
    sep = get_separatrix(INPUTS['a'], INPUTS['e'], 1.0)

    # check the separatrix is respected
    np.testing.assert_allclose(
        sep, 
        2.5007620045187697
    )

def test_fundamental_frequencies():
    from few.trajectory.geodesic import get_fundamental_frequencies
    Omega_phi, _, Omega_r = get_fundamental_frequencies(INPUTS['a'], INPUTS['p'], INPUTS['e'], 1.0)
    np.testing.assert_allclose(
        Omega_phi, 
        0.08473564430346685
    )
    np.testing.assert_allclose(
        Omega_r, 
        0.048375606714873676
    )