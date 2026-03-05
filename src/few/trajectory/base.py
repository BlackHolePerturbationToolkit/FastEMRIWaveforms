import abc
from typing import Optional

import numpy as np

from ..utils.citations import Citable
from .result import TrajectoryResult


class TrajectoryBase(Citable, abc.ABC):
    """Base class used for trajectory modules.

    This class provides a flexible interface to various trajectory
    implementations. Specific arguments to each trajectory can be found with
    each associated trajectory module discussed below.

    """

    def __init__(self, *args, **kwargs):
        pass

    @classmethod
    @abc.abstractmethod
    def get_trajectory(self, *args, **kwargs) -> TrajectoryResult:
        """Trajectory Generator

        @classmethod that requires a child class to have a get_trajectory method.

        raises:
            NotImplementedError: The child class does not have this method.

        """
        raise NotImplementedError

    def __call__(
        self,
        *args,
        T: float,
        integrate_backwards: bool = False,
        fix_step_size: bool = False,
        abstol: float = 1e-10,
        reltol: float = 0.0,
        in_coordinate_time: bool = True,
        new_t: Optional[np.ndarray] = None,
        dt: Optional[float] = None,
        t0: float = 0.0,
        max_step_size: float = np.inf,
        buffer_length: int = 1000,
        **kwargs,
    ) -> TrajectoryResult:
        """Call function for trajectory interface.

        This is the function for calling the creation of the
        trajectory. Inputs define the output time spacing.

        Parameters:
            *args: Arguments passed to the trajectory module.
            T: Total observation time in seconds. Sets the maximum time
                for the integrator to run. Must be specified.
            integrate_backwards: If True, the integrator will
                run backwards in time. Default is False.
            fix_step_size: If True, the trajectory used in the
                integrator will be densely stepped at steps of :obj:`dt`. If False,
                the integrator will determine its stepping. Default is False.
            abstol: Absolute tolerance for integrator.
                Decreasing this parameter will give more steps over the
                trajectory, but at a higher computational cost.
                This is only used when `fix_step_size` is False.
                Default is 1e-10.
            reltol: Relative tolerance for integrator.
                Decreasing this parameter will give more steps over the
                trajectory, but at a higher computational cost.
                This is only used when `fix_step_size` is False.
                Default is 0.0 (no relative tolerance).
            in_coordinate_time: If True, the trajectory will be
                outputted in coordinate time. If False, the trajectory will be
                outputted in units of M (total mass). Default is True.
            dt: Time step for the output trajectory in seconds, when using dense stepping.
                This is only used when `fix_step_size` is True. Default is None (not set).
            new_t: If given, this represents the final time array at which the trajectory is
                analyzed. This is only used by models that do not perform ODE integration.
                Assumed to follow the convention according to `in_coordinate_time`.
                Default is None.
            max_step_size: If given, this will set the maximum step size for
                the integrator (matching the convention according to `in_coordinate_time`).
                Default is `np.inf` (no maximum step size).
            buffer_length: Sets the allocation of memory for
                trajectory parameters. This should be the maximum length
                expected for a trajectory. If it is reached, output arrays will be
                extended, but this is more expensive than allocating a larger array
                initially. Trajectories with default settings
                will be ~100 points. Default is 1000.
            **kwargs: kwargs passed to trajectory module.
                Default is {}.

        Returns:
            TrajectoryResult object containing the trajectory and associated information.

        """

        return self.get_trajectory(
            *args,
            buffer_length=buffer_length,
            abstol=abstol,
            reltol=reltol,
            fix_step_size=fix_step_size,
            integrate_backwards=integrate_backwards,
            in_coordinate_time=in_coordinate_time,
            T=T,
            dt=dt,
            t0=t0,
            max_step_size=max_step_size,
            new_t=new_t,
            **kwargs,
        )
