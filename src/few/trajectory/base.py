import abc
from typing import Optional

import numpy as np

from ..core.citations import Citable
from ..odeint.dopr853 import (
    DEFAULT_ABS_TOL,
    DEFAULT_PREDICTIVE_STEP_SIZE,
    DEFAULT_REL_TOL,
)
from .result import TrajectoryResult


class TrajectoryBase(Citable, abc.ABC):
    """Base class used for trajectory modules.

    This class provides a flexible interface to various trajectory
    implementations. Specific arguments to each trajectory can be found with
    each associated trajectory module discussed below.

    """

    def __init__(self, *args, **kwargs):
        pass

    @abc.abstractmethod
    def get_trajectory(
        self,
        input_parameters: dict[str, float]
        | dict[str, np.ndarray[tuple[int], np.dtype[np.float64]]],
        *args,
        **kwargs,
    ) -> TrajectoryResult:
        """
        Get the trajectory for the given input parameters. This is the main function that should be implemented by each trajectory module.
        The specific arguments required will depend on the trajectory module being used.

        Parameters:
            input_parameters: Dictionary of input parameters for the trajectory.
            *args: Further arguments passed to the trajectory module.
            **kwargs: kwargs passed to trajectory module.

        Returns:
            TrajectoryResult object containing the trajectory and associated information.
        """
        raise NotImplementedError

    def __call__(
        self,
        input_parameters: dict[str, float]
        | dict[str, np.ndarray[tuple[int], np.dtype[np.float64]]],
        *args,
        duration: float,
        integration_direction: str = "forwards",
        fix_step_size: bool = False,
        abs_tol: float | np.ndarray[tuple[int], np.dtype[np.float64]] = DEFAULT_ABS_TOL,
        rel_tol: float | np.ndarray[tuple[int], np.dtype[np.float64]] = DEFAULT_REL_TOL,
        in_coordinate_time: bool = True,
        new_t: Optional[np.ndarray] = None,
        dt: Optional[float] = None,
        t0: float = 0.0,
        max_step_size: float = np.inf,
        predictive_step_size: bool = DEFAULT_PREDICTIVE_STEP_SIZE,
        buffer_length: int = 200,
        output_forwards_result: bool = False,
        **kwargs,
    ) -> TrajectoryResult:
        """Call function for trajectory interface. Returns a TrajectoryResult object containing the trajectory and associated information.

        Parameters:
            input_parameters: Dictionary of input parameters for the trajectory. This should
                include all necessary parameters to specify the initial state of the system, such as
                mass ratio, eccentricity, etc. The specific parameters required will
                depend on the trajectory module being used.
            *args: Further arguments passed to the trajectory module.
            duration: Total observation time in seconds. Sets the maximum time
                for the integrator to run, and must be specified. If `integration_direction` is "both",
                the trajectory will be integrated forwards until either the end of the trajectory is reached or time duration is reached,
                and then (if any duration remains) is integrated backwards until the total duration has elapsed.
            integration_direction: If "forwards", the trajectory will be integrated forwards in time.
                If "backwards", the trajectory will be integrated backwards in time; time then decreases
                along the returned trajectory, running from `t0` down to `-duration`, unless
                `output_forwards_result` is set. If "both", the
                trajectory will be integrated both forwards and backwards in time,
                and the resulting `TrajectoryResult` will contain the full trajectory, spanning
                negative to positive times about `t0`. Default is "forwards".
            fix_step_size: If True, the trajectory used in the
                integrator will be densely stepped at steps of :obj:`dt`. If False,
                the integrator will determine its stepping. Default is False.
            abs_tol: Absolute tolerance for integrator.
                Decreasing this parameter will give more steps over the
                trajectory, but at a higher computational cost.
                This is only used when `fix_step_size` is False.
                If a single float is given, this will be applied to all state variables, with
                the tolerance for orbital phase variables being scaled by the symmetric mass ratio.
                If an array is given, it should have shape (num_state_variables,) and specify
                the absolute tolerance for each state variable separately.
                Default is :data:`few.odeint.dopr853.DEFAULT_ABS_TOL` (1e-9).
            rel_tol: Relative tolerance for integrator.
                Decreasing this parameter will give more steps over the
                trajectory, but at a higher computational cost.
                If a single float is given, this will be applied to all state variables.
                If an array is given, it should have shape (num_state_variables,) and specify the
                relative tolerance for each state variable separately.
                This is only used when `fix_step_size` is False.
                Default is 0.0 (no relative tolerance).
            in_coordinate_time: If True, the trajectory will be
                outputted in coordinate time. If False, the trajectory will be
                outputted in units of M (total mass). Default is True.
            dt: Time step for the output trajectory in seconds, when using dense stepping.
                This is only used when `fix_step_size` is True. Default is None (not set).
            new_t: If given, this represents the final time array at which the trajectory is
                analyzed. For trajectory modules that perform adaptive ODE integration,
                the output `TrajectoryResult` will be interpolated to this time array.
                Assumed to follow the convention according to `in_coordinate_time`.
                Default is None.
            max_step_size: If given, this will set the maximum step size for
                the integrator (matching the convention according to `in_coordinate_time`).
                Default is `np.inf` (no maximum step size).
            predictive_step_size: If True, the integrator's step-size controller also uses
                a predictive (Gustafsson) estimate based on the previous accepted step, which
                reduces the number of rejected steps. If False, only the standard error-based
                controller is used. This is only used when `fix_step_size` is False.
                Default is True.
            buffer_length: Sets the allocation of memory for
                trajectory parameters. This should be the maximum length
                expected for a trajectory. If it is reached, output arrays will be
                extended, but this is more expensive than allocating a larger array
                initially. Trajectories with default settings
                will be ~100 points. Default is 1000.
            output_forwards_result: If True, when `integration_direction` is "backwards",
                the returned `TrajectoryResult` will be converted to a forward-integration result
                (i.e., the initial conditions specified will be at the end of the trajectory, and
                phase variables will be converted as if they were integrated forwards). Default is False.
            **kwargs: kwargs passed to trajectory module.
                Default is {}.

        Returns:
            TrajectoryResult object containing the trajectory and associated information.

        """

        if integration_direction not in ["forwards", "backwards", "both"]:
            raise ValueError(
                "Invalid integration direction. Must be 'forwards', 'backwards', or 'both'."
            )

        common_kwargs = dict(
            buffer_length=buffer_length,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            fix_step_size=fix_step_size,
            in_coordinate_time=in_coordinate_time,
            dt=dt,
            t0=t0,
            max_step_size=max_step_size,
            predictive_step_size=predictive_step_size,
            new_t=new_t,
        )

        forwards_result = backwards_result = None

        if integration_direction != "backwards":
            forwards_result = self.get_trajectory(
                input_parameters,
                *args,
                duration=duration,
                integrate_backwards=False,
                output_forwards_result=output_forwards_result,
                **common_kwargs,
                **kwargs,
            )

        if integration_direction != "forwards":
            if integration_direction == "both":
                output_forwards_result = True
                duration = duration - forwards_result.t[-1]

            if duration > 0:
                backwards_result = self.get_trajectory(
                    input_parameters,
                    *args,
                    duration=duration,
                    integrate_backwards=True,
                    output_forwards_result=output_forwards_result,
                    **common_kwargs,
                    **kwargs,
                )

        if integration_direction == "forwards":
            result = forwards_result
        elif integration_direction == "backwards":
            result = backwards_result
        elif integration_direction == "both":
            if backwards_result is not None:
                # the backwards leg was converted to a forwards result above, so it runs from
                # zero up to its duration; shift it onto negative times to meet the forwards leg
                backwards_result.t -= backwards_result.t[-1] - backwards_result.t[0]
                result = backwards_result + forwards_result
            else:
                result = forwards_result

        if not fix_step_size and new_t is not None:
            result = result(new_t)

        return result
