# Pn5-based Generic Kerr trajectory module for Fast EMRI Waveforms

from typing import Optional, Type, Union

import numpy as np
from scipy.optimize import brentq

from ..utils.citations import REFERENCE
from ..utils.constants import MTSUN_SI
from ..utils.inputs import populate_dict_with_mass_parameters

# Python imports
from .base import TrajectoryBase
from .events import EventGroupBase, SeparatrixGridDefaultStoppingCondition
from .geodesic import get_fundamental_frequencies
from .integrate import Integrate
from .ode.base import MultiscaleBinaryODEBase
from .result import TrajectoryResult, build_trajectory_result


class EvolveTrajectory(TrajectoryBase):
    """Trajectory module.

    This module implements generic trajectories by integrating with a
    DOP853 Runge-Kutta integrator (see :mod:`few.trajectory.integrate`).
    Both adaptive (default) and fixed timesteps are supported. For an adaptive
    integration, a continuous solution is generated that can be evaluated
    at any point in time.

    The trajectory operates on generic ODE functions that are defined in
    :mod:`few.trajectory.ode`. Flux-based trajectories (which interpolate data grids)
    can be found in :mod:`few.trajectory.ode.flux`. A generic Post-Newtonian trajectory
    is also provided in :mod:`few.trajectory.ode.pn5`. Users can subclass
    :class:`few.trajectory.ode.base.ODEBase` to define their own ODE functions.
    See the documentation for examples on how to do this.

    args:
        rhs: Function name for the ode to use in the integration.
            This must be given as a keyword argument, even though it is required. To get inbuilt
            stock options for this argument, check :const:`few.trajectory.ode.STOCK_TRAJECTORY_OPTIONS`.
        events: A list of event group classes (subclassed from
            :class:`few.trajectory.event.EventGroupBase`) to use as stopping
            conditions during the integration. Default is ``None``.
        include_default_stopping_condition: If ``True``, include the default
            stopping condition for inspirals, which stops the integration when
            the separatrix (plus some buffer distance) is reached on forwards integration,
            or the grid boundary is reached on backwards integration. Default is ``True``.
        error_on_grid_boundary: If ``True``, raise an error if the trajectory
            reaches the data grid boundary during backwards integration (if applicable).
            The grid boundary is defined by the `distance_to_outer_grid_boundary` method of the
            ODE class. Default is ``False``.
        *args: Any arguments for parent
            class :class:`few.trajectory.base.TrajectoryBase`
        **kwargs: Any keyword arguments for the integrator and ODE classes in
            :class:`few.trajectory.integrate` and
            :class:`few.trajectory.ode`.

    Raises:
        ValueError: :code:`rhs` kwarg not given or not available.
        ValueError: File necessary for ODE not found.
    """

    def __init__(
        self,
        *args,
        rhs: Union[str, Type[MultiscaleBinaryODEBase]],
        events: Optional[list[EventGroupBase]] = None,
        include_default_stopping_condition: bool = True,
        error_on_grid_boundary: bool = False,
        **kwargs,
    ):
        TrajectoryBase.__init__(self, *args, **kwargs)

        if events is None:
            events = []

        if include_default_stopping_condition:
            events.append(
                SeparatrixGridDefaultStoppingCondition(
                    error_on_grid_boundary=error_on_grid_boundary
                )
            )

        self.integrator = Integrate(
            rhs,
            events=events,
            **kwargs,
        )
        """class: Integrator class for the trajectory."""

        self.rhs = self.integrator.rhs

        self.specific_kwarg_keys = [
            "t0",
            "T",
            "dt",
            "abstol",
            "reltol",
            "fix_step_size",
            "buffer_length",
            "integrate_backwards",
            "in_coordinate_time",
            "max_step_size",
        ]
        """dict: Specific keywords that need to transferred to the trajectory function that can be adjusted with each call."""

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.KERR_SEPARATRIX] + super().module_references()

    @property
    def fix_step_size(self) -> bool:
        """If ``True``, trajectory is using fixed stepping."""
        return self.integrator.fix_step_size

    @property
    def integrate_backwards(self) -> bool:
        """If ``True``, integrate backwards."""
        return self.integrator.integrate_backwards

    @property
    def t(self):
        return self.integrator.t * self.t_conversion_factor

    @property
    def trajectory(self):
        temp = self.integrator.y.copy()
        temp[3:6] *= self.phase_conversion_factor
        if self.integrate_backwards:
            temp[3:6, :] -= (temp[3:6, -1] + temp[3:6, 0])[:, None]
        return temp

    @property
    def spline_coeffs(self):
        temp = self.integrator.spline_coeffs.copy()
        temp[:, 3:6] *= self.phase_conversion_factor
        if self.integrate_backwards:
            y = self.trajectory
            temp[:, 3:6, 0] += (y[3:6, -1] + y[3:6, 0])[None, :]
        return temp

    @property
    def spline_phase_coeffs(self):
        temp = (
            self.integrator.spline_coeffs[:, 3:6].copy() * self.phase_conversion_factor
        )
        if self.integrate_backwards:
            y = self.trajectory
            temp[:, :, 0] += (y[3:6, -1] + y[3:6, -1])[None, :]
        return temp

    @property
    def event_trigger_locations(self) -> dict[str, list]:
        """Dictionary of event trigger locations for each event group."""
        return self.integrator.event_trigger_locations

    def adjust_input_parameter_for_T(
        self,
        input_parameters: dict[str, Union[float, np.ndarray]],
        T: float,
        parameter_to_adjust: str,
        bounds: Optional[tuple[float, float]] = None,
        add_to_input_parameters: bool = False,
        solver_kwargs: Optional[dict] = None,
        **kwargs,
    ) -> float:
        """
        Adjust an input parameter to achieve a desired trajectory duration T. This is performed numerically by
        root-finding for the value of the input parameter that gives the desired T using `scipy.optimize.brentq`.

        Parameters:
            input_parameters: Dictionary of input parameters for the trajectory.
            T: Desired total observation time in seconds.
            parameter_to_adjust: The input parameter label corresponding to the parameter to adjust during root-finding.
            bounds: Optional tuple of (lower_bound, upper_bound) for the root finding. If not provided,
                bounds will attempt to be inferred from the bounds-checking methods of the RHS provided on instantiation
                of the trajectory solver. If bounds cannot be obtained this way, an error will be raised.
            add_to_input_parameters: If True, the adjusted parameter value will be added to the input_parameters dictionary. Default is False.
            solver_kwargs: Optional dictionary of keyword arguments to pass to the root-finding solver. Default is None.
            **kwargs: Any additional keyword arguments to pass to the trajectory solver during root-finding.

        Returns:
            The value of the adjusted parameter that gives the desired T.
        """

        if solver_kwargs is None:
            solver_kwargs = {}

        T_max_root = T * 2.0  # twice the desired time, to bracket the root

        def get_time_root(value):
            inputs = input_parameters.copy()
            inputs[parameter_to_adjust] = value
            result = self(inputs, T=T_max_root, **kwargs)
            if len(result) == 0:
                return -T
            return result.t[-1] - T

        if parameter_to_adjust not in input_parameters:
            raise ValueError(
                f"Parameter to adjust '{parameter_to_adjust}' not found in input parameter dictionary."
            )

        if bounds is None:
            if parameter_to_adjust in self.rhs.parameter_labels:
                rhs_bounds = self.rhs.get_parameter_bounds(input_parameters)
                if rhs_bounds is not None:
                    bounds = rhs_bounds[parameter_to_adjust]
            elif parameter_to_adjust in self.rhs.initial_state_vector_labels:
                state_vector = self.rhs.state_vector_dict_to_array(
                    input_parameters, initial=True
                )
                rhs_bounds = self.rhs.get_state_element_domain_of_validity_bounds(
                    state_vector, parameter_to_adjust.rstrip("0")
                )
                if rhs_bounds is not None:
                    bounds = rhs_bounds
            else:
                raise ValueError(
                    f"Parameter to adjust '{parameter_to_adjust}' not found in RHS parameter labels or state vector labels. Cannot perform root finding."
                )

            if rhs_bounds is None:
                raise ValueError(
                    f"ODE class does not provide bounds for parameter '{parameter_to_adjust}'. Please provide bounds for root finding."
                )

        solver_kwargs["full_output"] = True

        root, result = brentq(
            get_time_root,
            bounds[0],  # type: ignore
            bounds[1],  # type: ignore
            **solver_kwargs,
        )

        if result.converged:
            if add_to_input_parameters:
                input_parameters[parameter_to_adjust] = root
            return root
        else:
            raise RuntimeError(f"Root finding did not converge. Message: {result.flag}")

    def get_trajectory(
        self,
        input_parameters: dict[str, float],
        **kwargs,
    ) -> TrajectoryResult:
        r"""
        Construct the trajectory by integrating the ODE system with the specified input parameters and integration settings.

        args:
            input_parameters: Dictionary of input parameters for the trajectory.
                See the documentation of the specific ODE model being used for details.
            **kwargs: Any keyword arguments for the integrator class in
                :class:`few.trajectory.integrate.Integrate`.
        Returns:
            Tuple of (t, y) output by integrator.

        """
        # transfer kwargs from parent class
        temp_kwargs = {key: kwargs[key] for key in self.specific_kwarg_keys}

        # unpack parameters
        const_args = dict(
            zip(
                self.rhs.parameter_labels,
                map(input_parameters.get, self.rhs.parameter_labels),
            )
        )

        const_args = populate_dict_with_mass_parameters(const_args)

        if temp_kwargs["in_coordinate_time"]:
            self.t_conversion_factor = const_args["M"] * MTSUN_SI / const_args["nu"]
        else:
            self.t_conversion_factor = 1 / const_args["nu"]

        self.phase_conversion_factor = 1 / const_args["nu"]

        # convert inputs according to whether they are in coordinate time
        temp_kwargs["T"] = temp_kwargs["T"] / self.t_conversion_factor
        if temp_kwargs["dt"] is not None:
            temp_kwargs["dt"] = temp_kwargs["dt"] / self.t_conversion_factor
        temp_kwargs["max_step_size"] = (
            temp_kwargs["max_step_size"] / self.t_conversion_factor
        )

        t0 = temp_kwargs.pop("t0")
        t0 /= self.t_conversion_factor

        # unpack initial conditions into evolution variables
        y0 = self.rhs.state_vector_dict_to_array(input_parameters, initial=True)

        # flip initial phases if integrating backwards
        for key in self.rhs.phase_labels:
            ind = self.rhs.state_element_index(key)
            y0[ind] /= self.phase_conversion_factor
            if temp_kwargs["integrate_backwards"]:
                y0[ind] *= -1

        t_out, y_out = self.integrator(t0, y0, const_args, **temp_kwargs)

        t_out = t_out * self.t_conversion_factor

        for key in self.rhs.phase_labels:
            ind = self.rhs.state_element_index(key)
            y_out[ind] *= self.phase_conversion_factor
            if temp_kwargs[
                "integrate_backwards"
            ]:  # TODO once waveform build updated: sort out back / forward match
                y_out[ind] -= y_out[ind, -1] + y_out[ind, 0]

        result = build_trajectory_result(
            self.rhs, t_out, y_out, spline_coeffs=self.spline_coeffs
        )

        return result


def get_0PA_frequencies(
    m1: float,
    m2: float,
    a: Union[float, np.ndarray],
    p: Union[float, np.ndarray],
    e: Union[float, np.ndarray],
    x: Union[float, np.ndarray],
    use_gpu: bool = False,
) -> tuple[Union[float, np.ndarray]]:
    r"""Get frequencies for 0PA phase evolution in Hertz

    arguments:
        m1: Mass of the massive black hole in solar masses.
        m2: Mass of the secondary body in solar masses.
        a: Dimensionless spin of massive
            black hole. If other parameters are arrays and the spin is scalar,
            it will be cast to a 1D array.
        p: Values of separation,
            :math:`p`.
        e: Values of eccentricity,
            :math:`e`.
        x: Values of cosine of the
            inclination, :math:`x=\cos{I}`. Please note this is different from
            :math:`Y=\cos{\iota}`.

    returns:
        Tuple of (OmegaPhi, OmegaTheta, OmegaR). These are 1D arrays or scalar values depending on inputs.

    """
    # we have m1 \Omega_geo = M \Omega_0PA
    OmegaPhi, OmegaTheta, OmegaR = get_fundamental_frequencies(
        a, p, e, x, use_gpu=use_gpu
    )
    M = m1 + m2
    OmegaPhi = OmegaPhi / (M * MTSUN_SI)
    OmegaTheta = OmegaTheta / (M * MTSUN_SI)
    OmegaR = OmegaR / (M * MTSUN_SI)

    return (OmegaPhi, OmegaTheta, OmegaR)


def get_inspiral_parameters_at_minimum_eccentricity(rhs, result):
    """Get inspiral parameters at minimum eccentricity.

    This is useful for setting the initial conditions for the trajectory when
    starting at the minimum eccentricity.

    args:
        rhs: ODE function for the trajectory.
        result: TrajectoryResult object containing the trajectory data.

    returns:
        Dictionary of parameters at minimum eccentricity.
    """

    # TODO: handle e = 0.0

    def minfunc(t):
        traj_here = result(t)[:, 0]
        edot_here = rhs(traj_here)[rhs.state_element_index("e")]
        return edot_here

    t_min = brentq(minfunc, result.t[0], result.t[-1])
    traj_min = result(t_min)[:, 0]
    return t_min, traj_min
