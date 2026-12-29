# Pn5-based Generic Kerr trajectory module for Fast EMRI Waveforms

from typing import Optional, Type, Union

import numpy as np
from scipy.optimize import brentq

from ..constants import MTSUN_SI
from ..core.citations import REFERENCE
from ..core.kwargs import check_unused_kwargs

# Python imports
from ..odeint.base import EventGroupBase, ODEBase
from ..odeint.integrate import Integrate
from ..parameters.inputs import (
    COMMON_INPUT_NAMES,
    check_input_names,
)
from ..parameters.masses import populate_dict_with_mass_parameters
from .base import TrajectoryBase
from .events import BoundaryStoppingCondition
from .geodesic import get_fundamental_frequencies
from .models import STOCK_TRAJECTORY_OPTIONS
from .models.base import MultiscaleBinaryODEBase
from .result import (
    TrajectoryResult,
    build_trajectory_result,
    convert_to_forwards_result,
)


def digest_model(model: Type[ODEBase] | str) -> Type[ODEBase]:
    if isinstance(model, str):
        try:
            model = STOCK_TRAJECTORY_OPTIONS[model]
        except KeyError:
            raise ValueError(f"The trajectory function {model} could not be found.")
    return model


class EvolveTrajectory(TrajectoryBase):
    """Trajectory module.

    This module implements generic trajectories by integrating with a
    DOP853 Runge-Kutta integrator (see :mod:`few.odeint.integrate`).
    Both adaptive (default) and fixed timesteps are supported. For an adaptive
    integration, a continuous solution is generated that can be evaluated
    at any point in time.

    The trajectory operates on generic ODE functions provided in :mod:`few.trajectory.models`, built
    on methods defined in :mod:`few.trajectory.models`.
    Users can subclass the base class structures defined in :mod:`few.trajectory.models.base` to define their own ODE functions.
    See the documentation for examples on how to do this.

    args:
        model: Model class for the ode solver to use in the integration.
            This must be given as a keyword argument, even though it is required. To get inbuilt
            stock options for this argument, check :const:`few.trajectory.models.STOCK_TRAJECTORY_OPTIONS`.
        events: A list of event group classes (subclassed from
            :class:`few.odeint.base.EventGroupBase`) to use as stopping
            conditions during the integration. Default is ``None``.
        include_default_stopping_condition: If ``True``, include the default
            stopping condition for inspirals, which stops the integration when the
            boundary of the model domain is reached. This is defined by the
            `distance_to_forward_boundary` method of the ODE class on forwards integration
            (by default, the separatrix plus some buffer distance), and by its
            `distance_to_backward_boundary` method on backwards integration (by default, the
            outer edge of the domain). Default is
            ``True``.
        error_on_forward_boundary: If ``True``, raise an error if the trajectory reaches the
            forward boundary of the model domain, rather than terminating there. As this boundary
            marks the expected end of a forwards trajectory (e.g. the separatrix for inspirals),
            this defaults to ``False``.
        error_on_backward_boundary: If ``True``, raise an error if the trajectory reaches the
            backward boundary of the model domain (e.g. the edge of a model's data grid, if
            applicable), rather than terminating there. Default is ``True``.
        *args: Any arguments for parent
            class :class:`few.trajectory.base.TrajectoryBase`
        **kwargs: Any keyword arguments for the integrator and ODE classes in
            :class:`few.odeint.integrate.Integrate` and
            :mod:`few.trajectory.models`.
    """

    def __init__(
        self,
        *args,
        model: Union[str, Type[MultiscaleBinaryODEBase]],
        events: Optional[list[EventGroupBase]] = None,
        include_default_stopping_condition: bool = True,
        error_on_forward_boundary: bool = False,
        error_on_backward_boundary: bool = True,
        **kwargs,
    ):
        # the keyword arguments are for the integrator and model, not the base class
        TrajectoryBase.__init__(self, *args)

        if events is None:
            events = []

        if include_default_stopping_condition:
            events.append(
                BoundaryStoppingCondition(
                    error_on_forward_boundary=error_on_forward_boundary,
                    error_on_backward_boundary=error_on_backward_boundary,
                )
            )

        model = digest_model(model)

        self.integrator = Integrate(
            model,
            events=events,
            **kwargs,
        )
        """class: Integrator class for the trajectory."""

        self.model = self.integrator.model

        self.specific_kwarg_keys = [
            "t0",
            "dt",
            "abs_tol",
            "rel_tol",
            "fix_step_size",
            "integrate_backwards",
            "in_coordinate_time",
            "max_step_size",
            "predictive_step_size",
        ]
        """dict: Specific keywords that need to transferred to the trajectory function that can be adjusted with each call."""

        self.extra_input_parameters: set[str] = set()
        """Names accepted in the input parameters besides those of the model, of its events
        (their ``input_parameters``) and :data:`~few.parameters.inputs.COMMON_INPUT_NAMES`. A
        waveform model adds the names its other stages read; add to it for a model reading
        parameters it does not declare."""

    @property
    def known_input_parameters(self) -> Optional[set[str]]:
        """Names understood in the input parameters, or ``None`` if the model does not declare
        its parameters (the names are then not checked)."""
        model_parameters = getattr(self.model, "model_parameters", None)
        if model_parameters is None:
            return None
        known = (
            set(model_parameters.known_input_names)
            | COMMON_INPUT_NAMES
            | set(self.extra_input_parameters)
        )
        for event in self.integrator.events or ():
            known |= set(getattr(event, "input_parameters", ()))
        return known

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.KERR_SEPARATRIX] + super().module_references()

    def adjust_input_parameter_for_duration(
        self,
        input_parameters: dict[str, float],
        duration: float,
        parameter_to_adjust: str,
        bounds: Optional[tuple[float, float]] = None,
        add_to_input_parameters: bool = False,
        solver_kwargs: Optional[dict] = None,
        **kwargs,
    ) -> float:
        """
        Adjust an input parameter to achieve a desired trajectory duration duration. This is performed numerically by
        root-finding for the value of the input parameter that gives the desired duration using `scipy.optimize.brentq`.

        Parameters:
            input_parameters: Dictionary of input parameters for the trajectory.
            duration: Desired total observation time in seconds.
            parameter_to_adjust: The input parameter label corresponding to the parameter to adjust during root-finding.
            bounds: Optional tuple of (lower_bound, upper_bound) for the root finding. If not provided,
                bounds will attempt to be inferred from the bounds-checking methods of the model provided on instantiation
                of the trajectory solver. If bounds cannot be obtained this way, an error will be raised.
            add_to_input_parameters: If True, the adjusted parameter value will be added to the input_parameters dictionary. Default is False.
            solver_kwargs: Optional dictionary of keyword arguments to pass to the root-finding solver. Default is None.
            **kwargs: Any additional keyword arguments to pass to the trajectory solver during root-finding.

        Returns:
            The value of the adjusted parameter that gives the desired duration.
        """

        # populate parameters to ensure bounds-checking methods of the model can work properly
        # (on a copy: only the adjusted parameter is written back, if requested)
        caller_parameters = input_parameters
        input_parameters = dict(input_parameters)
        const_args = populate_dict_with_mass_parameters(input_parameters)
        self.model.set_parameters(const_args)

        if solver_kwargs is None:
            solver_kwargs = {}

        duration_max_root = (
            duration * 2.0
        )  # twice the desired time, to bracket the root

        def get_time_root(value):
            inputs = input_parameters.copy()
            inputs[parameter_to_adjust] = value
            result = self(inputs, duration=duration_max_root, **kwargs)
            if len(result) == 0:
                return -duration
            # time runs backwards along a backwards-integrated result, so take the span
            return abs(result.t[-1] - result.t[0]) - duration

        if bounds is None:
            model_parameters = self.model.model_parameters
            if parameter_to_adjust in self.model.static_parameter_labels:
                model_bounds = model_parameters.bounds(
                    parameter_to_adjust, input_parameters
                )
                if model_bounds is not None:
                    bounds = model_bounds
            elif parameter_to_adjust in self.model.state_vector_labels:
                model_bounds = self._state_element_bounds_for_root_finding(
                    input_parameters, parameter_to_adjust
                )
                if model_bounds is not None:
                    bounds = model_bounds
            else:
                raise ValueError(
                    f"Parameter to adjust '{parameter_to_adjust}' not found in model parameter labels or state vector labels. Cannot perform root finding."
                )

            if model_bounds is None:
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
                caller_parameters[parameter_to_adjust] = root
            return root
        else:
            raise RuntimeError(f"Root finding did not converge. Message: {result.flag}")

    def _state_element_bounds_for_root_finding(
        self, input_parameters: dict[str, float], label: str, max_iter: int = 50
    ) -> Optional[tuple[float, float]]:
        """
        The bounds on the state element `label`, for root-finding over it.

        These are evaluated at the state given by `input_parameters`. For most models the
        bounds on an element do not depend on its own value, but they can through a change of
        coordinates (e.g. PN5's bounds on p are set by the separatrix in x, and x depends on p
        through Y). The lower bound is therefore iterated until it is consistent with the
        value it is evaluated at.
        """
        state = dict(input_parameters)
        if label not in state:
            # any value will do when the bounds do not depend on it
            state[label] = 0.0
        for _ in range(max_iter):
            try:
                bounds = self.model.get_state_element_bounds(
                    self.model.state_vector_dict_to_array(state), label
                )
            except ValueError as exc:
                if label in input_parameters:
                    raise
                raise ValueError(
                    f"The bounds on '{label}' depend on its value: supply a value for it in "
                    "the input parameters, or pass bounds for root finding."
                ) from exc
            if bounds is None or not np.isfinite(bounds[0]):
                return bounds
            if abs(bounds[0] - state[label]) <= 1e-12 * max(1.0, abs(bounds[0])):
                return bounds
            state[label] = bounds[0]
        raise RuntimeError(
            f"The lower bound on '{label}' did not converge in {max_iter} iterations."
        )

    def get_trajectory(
        self,
        input_parameters: dict[str, float],
        /,
        duration: float = np.inf,
        output_forwards_result: bool = False,
        **kwargs,
    ) -> TrajectoryResult:
        r"""
        Construct the trajectory by integrating the ODE system with the specified input parameters and integration settings.

        args:
            input_parameters: Dictionary of input parameters for the trajectory.
                See the documentation of the specific ODE model being used for details.
            duration: Total integration time in seconds. If not supplied, the integrator will run until a stopping condition is triggered.
            integrate_backwards: Whether to integrate backwards in time. If True, the returned
                trajectory has decreasing (negative) times, unless `output_forwards_result` is set.
            output_forwards_result: If True, when `integrate_backwards` is True,
            the returned `TrajectoryResult` will be converted to a forward-integration result.
            **kwargs: Any keyword arguments for the integrator class in
                :class:`few.odeint.integrate.Integrate`.
        Returns:
            Tuple of (t, y) output by integrator.

        """

        known = self.known_input_parameters
        if known is not None:
            check_input_names(
                input_parameters,
                known,
                f"The trajectory model {type(self.model).__name__}",
            )

        # transfer kwargs from parent class
        temp_kwargs = {key: kwargs.pop(key) for key in self.specific_kwarg_keys}
        check_unused_kwargs(
            kwargs,
            f"{type(self).__name__}.get_trajectory",
            known=self.specific_kwarg_keys,
        )

        # pass all input parameters to the ODE model for flexibility
        const_args = populate_dict_with_mass_parameters(input_parameters.copy())

        # set abs_tol to an array and rescale for the orbital phase variables
        if isinstance(temp_kwargs["abs_tol"], (int, float)):
            temp_kwargs["abs_tol"] = np.full(
                self.model.num_state_elements, temp_kwargs["abs_tol"]
            )
            for key in self.model.phase_labels:
                ind = self.model.state_element_index(key)
                temp_kwargs["abs_tol"][ind] /= const_args["nu"]

        if temp_kwargs["in_coordinate_time"]:
            self.t_conversion_factor = const_args["M"] * MTSUN_SI
        else:
            self.t_conversion_factor = 1

        # convert inputs according to whether they are in coordinate time
        duration = duration / self.t_conversion_factor
        if temp_kwargs["dt"] is not None:
            temp_kwargs["dt"] = temp_kwargs["dt"] / self.t_conversion_factor
        temp_kwargs["max_step_size"] = (
            temp_kwargs["max_step_size"] / self.t_conversion_factor
        )

        t0 = temp_kwargs.pop("t0")
        t0 /= self.t_conversion_factor
        # used above; not a setting of the integration
        del temp_kwargs["in_coordinate_time"]

        # unpack initial conditions into evolution variables
        y0 = self.model.state_vector_dict_to_array(input_parameters)

        t_out, y_out = self.integrator(
            t0, y0, const_args, duration=duration, **temp_kwargs
        )
        t_out = t_out * self.t_conversion_factor

        result = build_trajectory_result(
            self.model,
            input_parameters,
            t_out,
            y_out,
            duration * self.t_conversion_factor,
            spline_coeffs=self.integrator.spline_coeffs.copy(),
            event_trigger_locations=self.integrator.event_trigger_locations,
        )

        if output_forwards_result:
            result = convert_to_forwards_result(result)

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


def get_inspiral_parameters_at_minimum_eccentricity(model, result):
    """Get inspiral parameters at minimum eccentricity.

    This is useful for setting the initial conditions for the trajectory when
    starting at the minimum eccentricity.

    args:
        model: ODE model for the trajectory.
        result: TrajectoryResult object containing the trajectory data.

    returns:
        Dictionary of parameters at minimum eccentricity.
    """

    # TODO: handle e = 0.0

    def minfunc(t):
        traj_here = result(t)[:, 0]
        edot_here = model(traj_here)[model.state_element_index("e")]
        return edot_here

    t_min = brentq(minfunc, result.t[0], result.t[-1])
    traj_min = result(t_min)[:, 0]
    return t_min, traj_min
