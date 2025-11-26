import abc
from typing import Optional

import numpy as np

from ..utils.citations import Citable
from ..utils.constants import YRSID_SI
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
        in_coordinate_time: bool = True,
        t0: float = 0.0,
        dt: float = 10.0,
        T: float = 1.0,
        new_t: Optional[np.ndarray] = None,
        spline_kwargs: Optional[dict] = None,
        DENSE_STEPPING: bool = False,
        buffer_length: int = 1000,
        upsample: bool = False,
        abstol: float = 1e-11,
        reltol: float = 0.0,
        fix_t: bool = False,
        integrate_backwards: bool = False,
        max_step_size: Optional[float] = None,
        **kwargs,
    ) -> tuple[np.ndarray]:
        """Call function for trajectory interface.

        This is the function for calling the creation of the
        trajectory. Inputs define the output time spacing.

        args:
            *args: Arguments passed to the trajectory module.
            in_coordinate_time: If True, the trajectory will be
                outputted in coordinate time. If False, the trajectory will be
                outputted in units of M. Default is True.
            dt: Initial time-step for integrator. Default is 10.0.
            T: Total observation time in years. Sets the maximum time
                for the integrator to run. Default is 1.0.
            new_t: If given, this represents the final
                time array at which the trajectory is analyzed. This is
                performed by using a cubic spline on the integrator output.
                Default is None.
            spline_kwargs: If using upsampling, spline_kwargs
                provides the kwargs desired for scipy.interpolate.CubicSpline.
                Default is {}.
            DENSE_STEPPING: If True, the trajectory used in the
                integrator will be densely stepped at steps of :obj:`dt`. If False,
                the integrator will determine its stepping. Default is False.
            buffer_length: Sets the allocation of memory for
                trajectory parameters. This should be the maximum length
                expected for a trajectory. If it is reached, output arrays will be
                extended, but this is more expensive than allocating a larger array
                initially. Trajectories with default settings
                will be ~100 points. Default is 1000.
            upsample: If True, upsample, with a cubic spline,
                the trajectories from 0 to T in steps of dt. Default is False.
            err: Tolerance for integrator. Default is 1e-10.
                Decreasing this parameter will give more steps over the
                trajectory, but if it is too small, memory issues will occur as
                the trajectory length will blow up. We recommend not adjusting
                this parameter.
            fix_T: If upsampling, this will affect excess
                points in the t array. If True, it will shave any excess on the
                trajectories arrays where the time is greater than the overall
                time of the trajectory requested.
            integrate_backwards: If True, the integrator will
                run backwards in time. Default is False.
            max_step_size: If given, this will set the maximum step size for
                the integrator (matching the convention according to `in_coordinate_time`).
                Default is None (no maximum step size).
            **kwargs: kwargs passed to trajectory module.
                Default is {}.

        Returns:
            Tuple of (t, p, e, Phi_phi, Phi_r, flux_norm).

        Raises:
            ValueError: If input parameters are not allowed in this model.

        """
        if DENSE_STEPPING and upsample:
            raise NotImplementedError(
                "DENSE_STEPPING and upsample cannot both be True."
            )

        if spline_kwargs is None:
            spline_kwargs = {}

        T = T * YRSID_SI  # convert from years to seconds

        # add call kwargs to kwargs dictionary
        kwargs["buffer_length"] = buffer_length
        kwargs["abstol"] = abstol
        kwargs["reltol"] = reltol
        kwargs["DENSE_STEPPING"] = DENSE_STEPPING
        kwargs["integrate_backwards"] = integrate_backwards
        kwargs["in_coordinate_time"] = in_coordinate_time
        kwargs["T"] = T
        kwargs["dt"] = dt
        kwargs["t0"] = t0
        kwargs["max_step_size"] = np.inf if max_step_size is None else max_step_size

        # integrator that must be added to each trajectory class
        result = self.get_trajectory(*args, **kwargs)

        if not upsample:
            return result

        if new_t is not None:
            if isinstance(new_t, np.ndarray) is False:
                raise ValueError("new_t parameter, if provided, must be numpy array.")

        else:
            # new time array for upsampling
            new_t = np.arange(int(T / dt)) * dt

        # upsample everything
        upsamp_traj = result.interpolate_solution(new_t)
        if fix_t:
            if np.any(np.isnan(upsamp_traj[0])):
                trunc_ind = np.where(np.isnan(upsamp_traj[0]))[0][0]
                upsamp_traj = upsamp_traj[:, :trunc_ind]
                new_t = new_t[:trunc_ind]

        result.t_dense = new_t
        result.state_vector_dense = upsamp_traj
        return result
