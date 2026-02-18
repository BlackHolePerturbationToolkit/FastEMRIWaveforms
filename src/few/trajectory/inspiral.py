# Pn5-based Generic Kerr trajectory module for Fast EMRI Waveforms

from typing import Type, Union

import numpy as np

from ..utils.citations import REFERENCE
from ..utils.constants import MTSUN_SI
from ..trajectory.geodesic import get_fundamental_frequencies, get_separatrix

# Python imports
from .base import TrajectoryBase
from .event import EventGroupBase
from .integrate import Integrate
from .ode.base import ODEBase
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
            stock options for this argument, check :const:`few.trajectory.ode._STOCK_TRAJECTORY_OPTIONS`.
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
        rhs: Union[str, Type[ODEBase]],
        events: list[Type[EventGroupBase]] = None,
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
            "DENSE_STEPPING",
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
    def dense_stepping(self) -> bool:
        """If ``True``, trajectory is using fixed stepping."""
        return self.integrator.dense_stepping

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

    def get_trajectory(
        self,
        parameters: dict[float],
        **kwargs,
    ) -> TrajectoryResult:
        r"""Generate the inspiral.

        This is the function for calling the creation of the trajectory.

        args:
            parameters: Dictionary of parameters for the trajectory.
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
                map(parameters.get, self.rhs.parameter_labels),
            )
        )

        # TODO: ensure all mass parameters are present with a utility function. The below does this for now

        m1 = const_args["m1"]
        m2 = const_args["m2"]

        mu = m1 * m2 / (m1 + m2)
        M = m1 + m2

        const_args["nu"] = mu / M
        const_args["mu"] = mu
        const_args["M"] = M

        if temp_kwargs["in_coordinate_time"]:
            self.t_conversion_factor = const_args["M"] * MTSUN_SI / const_args["nu"]
        else:
            self.t_conversion_factor = 1 / const_args["nu"]

        self.phase_conversion_factor = 1 / const_args["nu"]

        # convert inputs according to whether they are in coordinate time
        temp_kwargs["T"] = temp_kwargs["T"] / self.t_conversion_factor
        temp_kwargs["dt"] = temp_kwargs["dt"] / self.t_conversion_factor
        temp_kwargs["max_step_size"] = (
            temp_kwargs["max_step_size"] / self.t_conversion_factor
        )

        t0 = temp_kwargs.pop("t0")
        t0 /= self.t_conversion_factor

        # unpack initial conditions into evolution variables
        y0 = self.rhs.state_vector_dict_to_array(parameters, initial=True)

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
            if temp_kwargs["integrate_backwards"]:
                y_out[ind] -= y_out[ind, -1] + y_out[ind, 0]

        result = build_trajectory_result(
            self.rhs, t_out, y_out, spline_coeffs=self.spline_coeffs
        )

        return result


class SeparatrixGridDefaultStoppingCondition(EventGroupBase):
    """
    The default stopping condition event group that stops integration when triggered.
    For forward integration, this occurs when the separatrix, plus some buffer distance, is reached.
    For backward integration, this occurs when the grid boundary is reached, unless this is
    explicitly disabled by passing `error_on_grid_boundary=True` to this function (via integrator kwarg).
    """

    def __init__(self, error_on_grid_boundary: bool = False):
        self.error_on_grid_boundary = error_on_grid_boundary

    @property
    def is_terminal(self) -> bool:
        return True

    def event_distance_functions(self, t, y, spline_info, integrator):
        if integrator.integrate_backwards:
            dist = integrator.rhs.distance_to_outer_grid_boundary(y)
            if dist < 0 and integrator.error_on_grid_boundary:
                raise ValueError(
                    "Trajectory reached the grid boundary during backwards integration."
                )
            return dist
        else:
            p, e, xI = integrator.rhs.get_pex(y)

            # get the separatrix value at this new step
            if not integrator.rhs.enforce_schwarz_sep:
                p_sep = get_separatrix(integrator.rhs.parameters.get("a", 0.0), e, xI)
            else:
                p_sep = 6 + 2 * e

            return p - (
                p_sep + integrator.rhs.separatrix_buffer_dist
            )  # we want this to go to zero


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
