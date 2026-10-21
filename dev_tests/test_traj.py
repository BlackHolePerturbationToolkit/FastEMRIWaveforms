'''
file to create a pytest file for the trajectory classes
Covers: 
- interface of trajectory class and results object
- geodesic functions used in trajectory module 
- 
'''
import numpy as np


INPUTS = {
    'm1': 3e6,
    'm2': 1e1,
    'a': 0.9,
    'p': 4.79030502,
    'e': 0.2,
}


def test_traj():
    from few.trajectory import EvolveTrajectory
    from few.utils.constants import YRSID_SI
    from few.trajectory.base import TrajectoryResult

    # set up the trajectory generator
    traj_gen = EvolveTrajectory(
        model="KerrEccEqFluxPEX",  
        check_initial_bounds=True, 
        check_bounds_every_step=False, 
    )

    # generate a trajectoury results object
    results = traj_gen(
        INPUTS,
        duration=2*YRSID_SI,
        integration_direction="forwards"
    )

    # check results object type 
    assert isinstance(results, TrajectoryResult)
    
    # check types and shapes
    assert isinstance(results.p, np.ndarray), \
        "p in results object is not a numpy array."

    assert isinstance(results.e, np.ndarray), \
        "e in results object is not a numpy array."

    # check shapes
    assert results.p.shape == results.e.shape
    assert results.p.shape[0]  == results.npoints

    # check content of results object 
    assert results.initial_conditions == INPUTS, \
    "Initial conditions in results object do not agree with input initial conditions."

    # check the results object contains correct values
    np.testing.assert_allclose(
        results.p[0], INPUTS['p'], rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        results.e[0], INPUTS['e'], rtol=1e-9, atol=1e-9
    )

    duration = results.t[-1] - results.t[0]

    # get the p resulting in a certain duration trajectory and compare to supplied p0
    p0 = traj_gen.adjust_input_parameter_for_duration(
        INPUTS, duration, 
        parameter_to_adjust="p", add_to_input_parameters=False
    )
    np.testing.assert_allclose(
        p0, results.p[0], rtol=1e-9, atol=1e-9
    )
    

