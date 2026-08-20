"""
Contains the ODEBase baseclass that handles evaluating the ODE
"""

from abc import ABC, abstractmethod
from typing import Callable, Optional, Tuple, overload

import numpy as np

from ..utils.citations import Citable
from ..utils.definitions import COMMON_DEFINITIONS

RHS_KERNEL_SUCCESS = 1
"""Status code returned by a jitted RHS kernel for a successful step."""

RHS_KERNEL_FAILURE = 0
"""Status code returned by a jitted RHS kernel for a failed step."""


class ODEBase(ABC):
    """
    A baseclass for handling the evaluation of ODE derivatives by the integrator.
    """

    parameters: dict
    """A dictionary of static parameters for this model. These parameters do not enter the RHS of the ODE as dynamic variables,
    for example the component masses (at adiabatic order). They can however be adjusted during integrator event handling.
    These parameters are set using the `set_parameters` method.
    """

    def __init__(
        self,
        *args,
        integrate_backwards=False,
        check_domain_bounds=True,
        check_error_bounds=False,
        **kwargs,
    ):
        """
        Initializes the ODEBase class.
        Arguments:
            integrate_backwards: If True, the ODE corresponds to integrating backwards in time.
                Defaults to False.
            check_domain_bounds: If True, the ODE will check if the initial conditions are within the
                domain of validity of the model. This is done by passing `first_eval=True` to the call method
                of the ODE class. Defaults to True.
            check_error_bounds: If True, the ODE will check if the state vector is within error bounds, if any are defined.
                    These wider bounds are used to determine whether the system is in a regime where the model should be evaluated.
                    This is done at each evaluation of the ODE class. Defaults to False.
        """
        self.integrate_backwards = integrate_backwards
        self.check_domain_bounds = check_domain_bounds
        self.check_error_bounds = check_error_bounds

    @property
    @abstractmethod
    def state_vector_labels(self) -> list[str]:
        """
        A list of strings labelling the state vector components for the model.
        Used to map dictionaries to arrays for use by the ODE solver.

        The user must implement this property when subclassing either ODEBase or its subclasses.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def parameter_labels(self) -> list[str]:
        """
        A list of strings describing the parameters of the model, which remain constant during ODE integration.

        The user must implement this property when subclassing either ODEBase or its subclasses.
        """
        raise NotImplementedError

    @property
    def num_state_elements(self) -> int:
        """
        An integer describing the number of state vector components for this model.
        """
        return len(self.state_vector_labels)

    @property
    def num_parameters(self) -> int:
        """
        An integer describing the number of parameters for this model.
        """
        return len(self.parameter_labels)

    @abstractmethod
    def evaluate_rhs(self, ydot: np.ndarray, y: np.ndarray):
        """
        This function evaluates the right-hand side of the ODE at the point y, placing the results
        in-place into the ydot array.

        An ODE model can be defined by subclassing the ODEBase class and implementing this method.
        """
        raise NotImplementedError

    @property
    def default_values(self) -> dict[str, float]:
        """
        A dictionary of default values for both the parameters and initial conditions of this model.
        This is used to populate missing values when the ODE is called.

        The user can implement this property to define default values for the parameters and initial conditions of the model.
        By default, no default values are defined and an empty dictionary is returned.
        """
        return {}

    def get_parameter_bounds(self, parameters: dict) -> dict | None:
        """
        The user can implement this function to define parameter bounds.
        Parameter bounds can be made to be conditional on the parameters themselves.

        Arguments:
            parameters: A dictionary of parameters.

        Returns:
            A dictionary of parameter bounds, where each key is a parameter label and
            each value is a tuple of (min, max) bounds.
        """
        return None

    def check_parameter_bounds(self, parameters: dict):
        """
        This function checks that parameters are within bounds, if any are defined.
        This is called whenever parameters are set, if the `check_domain_bounds` attribute is set to True.

        Arguments:
            parameters: A dictionary of parameters.
        """

        bounds = self.get_parameter_bounds(parameters)
        if bounds is not None:
            for key, (min_bound, max_bound) in bounds.items():
                if key in parameters:
                    value = parameters[key]
                    if not (min_bound <= value <= max_bound):
                        raise ValueError(
                            f"Parameter '{key}' with value {value} is out of bounds ({min_bound}, {max_bound})"
                        )

    def get_state_element_domain_of_validity_bounds(
        self, state_vector: np.ndarray, label: str
    ) -> tuple[float, float] | None:
        """
        This function returns the domain of validity bounds for a state vector component, if any are defined.
        The user can implement this function to define state vector bounds.
        These bounds are used to determine whether the *initial conditions* of an ODE integration
        are in a regime where the model is expected to be valid.

        If any parameter is out of bounds,
        a ValueError will be raised on the initial evaluation of the ODE rhs if the `check_domain_bounds` attribute is set to True.

        Arguments:
            state_vector: State vector array.
            label: The label of the state vector component to get bounds for.

        Returns:
            A tuple of (min, max) bounds, or None if no bounds are defined.
        """
        return None

    def check_state_element_domain_of_validity_bounds(
        self, state_vector: np.ndarray | dict[str, float]
    ):
        """
        This function checks the domain of validity bounds for each state vector component, if any are defined.
        These bounds are used to determine whether the *initial conditions* of an ODE integration
        are in a regime where the model is expected to be valid.

        If any parameter is out of bounds, a ValueError will be raised on the initial evaluation of the ODE rhs
        if the `check_domain_bounds` attribute is set to True.

        This check is called at each evaluation of the ODE class if the `check_domain_bounds` attribute
        is set to True.

        Arguments:
            state_vector: State vector as an array or dictionary.
        """
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)

        for i, key in enumerate(self.state_vector_labels):
            bounds = self.get_state_element_domain_of_validity_bounds(state_vector, key)
            if bounds is not None:
                min_bound, max_bound = bounds
                value = state_vector[i]
                if not (min_bound <= value <= max_bound):
                    raise ValueError(
                        f"State vector component '{key}' with value {value} is out of bounds ({min_bound}, {max_bound})"
                    )

    def get_state_element_error_bounds(
        self, state_vector: np.ndarray, label: str
    ) -> tuple[float, float] | None:
        """
        This function returns the error bounds for a state vector component, if any are defined.
        The user can implement this function to define state vector bounds.

        If any parameter is out of bounds, the system is considered to be in an unphysical regime
        and a ValueError will be raised upon evaluation of the RHS
        if the `check_error_bounds` attribute is set to True.

        Arguments:
            state_vector: State vector array.
            label: The label of the state vector component to get bounds for.

        Returns:
            A tuple of (min, max) bounds, or None if no bounds are defined.
        """
        return None

    def check_state_element_error_bounds(
        self, state_vector: np.ndarray | dict[str, float]
    ):
        """
        This function checks that the state_vector is within error bounds, if any are defined.
        If any state vector component is out of bounds, a ValueError is raised.

        This check is called at each evaluation of the ODE class if the `check_error_bounds` attribute
        is set to True. Note that this can be computationally expensive, so it is not recommended to set
        `check_error_bounds` to True as part of intensive analyses.

        Arguments:
            state_vector: State vector as an array or dictionary.
        """
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)

        for i, key in enumerate(self.state_vector_labels):
            bounds = self.get_state_element_error_bounds(state_vector, key)
            if bounds is not None:
                min_bound, max_bound = bounds
                value = state_vector[i]
                if not (min_bound <= value <= max_bound):
                    raise ValueError(
                        f"State vector component '{key}' with value {value} is out of bounds ({min_bound}, {max_bound})"
                    )

    def set_parameters(self, parameters: dict):
        """
        This function sets the parameters of the model.

        Arguments:
            parameters: A dictionary of parameters.
        """
        parameters = self.default_values | parameters
        if self.check_domain_bounds:
            self.check_parameter_bounds(parameters)
        self.parameters = parameters

    def state_vector_dict_to_array(self, parameters: dict) -> np.ndarray:
        """
        This function converts a dictionary of state vector components to an array,
        populating default values for any missing components according to the `default_values` property.
        The array is ordered according to the `state_vector_labels` attribute.

        Arguments:
            parameters: A dictionary of state vector components.

        Returns:
            A state vector array.
        """
        temp = [
            parameters.get(key, self.default_values.get(key))
            for key in self.state_vector_labels
        ]

        temp_arr = np.asarray(temp, dtype=float)
        if np.any(np.isnan(temp_arr)):
            raise ValueError(
                "State vector contains NaN values; ensure all inputs with no default value are provided."
            )
        return temp_arr

    def state_element_index(self, label: str) -> int:
        """
        This function returns the index of a state vector component.

        Arguments:
            label: The label of the state vector component.

        Returns:
            The index of the state vector component.
        """
        return self.state_vector_labels.index(label)

    def get_rhs_kernel(self) -> Optional[Callable]:
        """
        Return a numba-jitted kernel evaluating the right-hand side of this ODE, if one is
        available. This allows the integrator to evaluate the ODE without returning to the
        Python interpreter at each stage of each step.

        The returned callable must be a numba-jitted function with the signature::

            kernel(t, y, ydot, args) -> int

        where

        - `t` is the integration time,
        - `y` is the state vector, ordered according to `state_vector_labels`,
        - `ydot` is the output array, written to in-place,
        - `args` is the tuple returned by `get_rhs_kernel_args`,

        and the return value is `RHS_KERNEL_SUCCESS` (one) for a successful step or
        `RHS_KERNEL_FAILURE` (zero) for a failed step.
        On a failed step, the kernel must fill `ydot` with NaN, so that a caller which does
        not inspect the status still rejects the step.

        The kernel must evaluate the *forwards* right-hand side; as in `evaluate_rhs`, the sign
        flip for backwards integration is applied by the caller.

        By default this returns None, indicating that no jitted implementation exists and that
        the pure-Python `evaluate_rhs` path must be used instead. Subclass users can implement
        this method (together with `get_rhs_kernel_args`) to enable jitted integration.

        Returns:
            The jitted kernel, or None if this model has no jitted implementation.
        """
        return None

    def get_rhs_kernel_args(self) -> tuple:
        """
        Return the static data consumed by the kernel returned by `get_rhs_kernel`.

        This must be a tuple containing only values that numba can type (floats, integers,
        booleans, arrays, and nested tuples of these). Model parameters are baked into this
        tuple, so it must be rebuilt whenever `set_parameters` is called.

        Returns:
            The argument tuple to pass as the final argument of the kernel.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide a jitted RHS kernel."
        )

    @property
    def has_rhs_kernel(self) -> bool:
        """Whether this model provides a numba-jitted RHS kernel."""
        return self.get_rhs_kernel() is not None

    def cache(self, state_vector: np.ndarray[tuple[int], np.dtype[np.float64]]):
        """
        Subclass users can override this function to implement caching of
        quantities that are expensive to compute and are used multiple times
        during the evaluation of the ODE rhs.
        This function is called before `evaluate_rhs` when this class is called.
        """

    def _repr_html_(self):
        return (
            f"""
            <h3><i>{self.__class__.__name__}</i>: RHS of ODE defined by a {self.num_state_elements}-component state vector and {self.num_parameters} parameters.</h3>
            State vector components:<ol>
            """
            + "".join(
                [
                    f"<li><code>{label}</code> : {COMMON_DEFINITIONS.get(label, 'Not defined')}"
                    for label in self.state_vector_labels
                ]
            )
            + """
            </ol>Parameters:<ol>
            """
            + "".join(
                [
                    f"<li><code>{label}</code> : {COMMON_DEFINITIONS.get(label, 'Not defined')}"
                    for label in self.parameter_labels
                ]
            )
            + """
            </ol>
            """
        )

    @overload
    def __call__(
        self,
        state_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        rhs: Optional[np.ndarray[tuple[int], np.dtype[np.float64]]] = None,
        parameters: Optional[dict] = None,
        first_eval: bool = False,
        output_as_dict: bool | None = None,
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]: ...

    @overload
    def __call__(
        self,
        state_vector: dict[str, float],
        rhs: Optional[np.ndarray[tuple[int], np.dtype[np.float64]]] = None,
        parameters: Optional[dict] = None,
        first_eval: bool = False,
        output_as_dict: bool | None = None,
    ) -> dict[str, float]: ...

    def __call__(
        self,
        state_vector: np.ndarray[tuple[int], np.dtype[np.float64]] | dict[str, float],
        rhs: Optional[np.ndarray[tuple[int], np.dtype[np.float64]]] = None,
        parameters: Optional[dict] = None,
        first_eval: bool = False,
        output_as_dict: bool | None = None,
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]] | dict[str, float]:
        """
        This function evaluates the right-hand side of the ODE at the given state vector.

        Arguments:
            state_vector: A dict or array of state vector components, ordered according to `state_vector_labels`.
                Passing an array is more efficient, but ensure the component order is correct and note that no
                default values will be populated if they are missing. Passing a dict allows for default values
                to be populated and is more flexible, but is less efficient.
            rhs: An optional array to store the output of the ODE evaluation. If None, a new array will be created.
            parameters: An optional dictionary of parameters. If not provided, will use those most previously set.
                It is more efficient to set parameters in advance using the `set_parameters` method rather than passing
                them at each evaluation of the ODE if using the same parameters for multiple evaluations.
            first_eval: A boolean indicating whether this is the first evaluation of the ODE. This is used to determine whether to check domain bounds.
            output_as_dict: If True, the output will be returned as a dictionary mapping state vector labels to values.
                If False, the output will be returned as an array ordered according to `state_vector_labels`.
                If None (default), the output format will match the input format (i.e. dict input gives dict output, array input gives array output).
        Returns:
            An array of the same shape as `state_vector` containing the evaluated ODE right-hand side.
        """
        input_is_dict = False
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)
            input_is_dict = True

        if output_as_dict is None:
            output_as_dict = input_is_dict

        assert len(state_vector) == self.num_state_elements, (
            f"State vector must have length {self.num_state_elements}, got {len(state_vector)}."
        )

        if parameters is not None:
            self.set_parameters(parameters)

        self.cache(state_vector)

        if first_eval and self.check_domain_bounds:
            self.check_state_element_domain_of_validity_bounds(state_vector)

        if self.check_error_bounds:
            self.check_state_element_error_bounds(state_vector)

        if rhs is None:
            rhs = np.zeros(self.num_state_elements, dtype=np.float64)

        self.evaluate_rhs(rhs, state_vector)

        if self.integrate_backwards:
            rhs *= -1.0

        if output_as_dict:
            return {label: rhs[i] for i, label in enumerate(self.state_vector_labels)}
        else:
            return rhs


class EventGroupBase(Citable):
    """
    A group of events that can be triggered during integration.

    This class is used to define events that can be triggered during the integration of an ODE.
    Events should be grouped according to their functionality, e.g., events with trigger conditions
    that can be evaluated together efficiently.
    To define a new event group, subclass `EventGroupBase` and implement the necessary methods:

    - `distance_to_events(t, y, spline_info, integrator)`: Returns an array describing the distance to the
        location of each event in the group. Used to monitor event status and root-find to the point at which the condition
        is satisfied. If two events are satisfied under identical conditions, only the first will be triggered.
    - `action(t, y, spline_info, integrator, idx)`: Given the input time and system state, returns a new system state.
        This allows for the state to be modified at the location of event `idx`, as well as any other desired operations.
    """

    def __init__(self):
        self.trigger_locations: dict[int, list] = {
            k: [] for k in range(self.num_events)
        }

    def initialise(self, t0, y0, spline_info, integrator):
        """
        Initialise the event state. Called at the start of each integration.
        """
        self.trigger_locations = {k: [] for k in range(self.num_events)}
        self.distances_to_events = self.get_distances_to_events(
            t0, y0, spline_info, integrator, update_previous=False
        )

    @property
    def num_events(self) -> int:
        """
        The number of events in this event group. Override this property if there are multiple events.

        Returns:
            Number of events.
        """
        return 1

    @property
    def is_terminal(self) -> bool:
        """
        Whether this event group is terminal (i.e., stops the integration when triggered).

        Returns:
            True if the event group is terminal, False otherwise.
        """
        return False

    @property
    def name(self) -> str:
        """
        The name of this event group, used for identification.
        By default, returns the class name.
        """
        return self.__class__.__name__

    @abstractmethod
    def event_distance_functions(
        self, t: float, y: np.ndarray, spline_info: tuple | None, integrator: object
    ) -> float:
        """
        Returns the distance to all events at time t and position y, given integrator state.

        Args:
            t: Current time of integrator.
            y: Current position of integrator.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object, providing access to additional state variables.

        spline_info (s, dT, y_prev, spline_coeffs):
            s: Normalised time (0 to 1) in current segment, for evaluating dense output.
            dT: Length of current segment in time, for evaluating dense output derivatives.
            y_prev: Previous position of integrator, for evaluating dense output.
            spline_coeffs: Spline coefficients corresponding to the current step, for evaluating dense output.

        Returns:
            Array of distance to all events.
        """
        raise NotImplementedError

    def get_distances_to_events(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: object,
        update_previous: bool = True,
        indices: Optional[np.ndarray | int] = None,
    ) -> np.ndarray:
        """
        Compute distance to all events and cache them for sign comparisons.

        Args:
            t: Current time of integrator.
            y: Current position of integrator.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object, providing access to additional state variables.
            update_previous: If True, update the cached previous distances. Disabled when root-finding.
            indices: Optional array of event indices to compute distances for. If None, computes for all events.
        Returns:
            Array of distances to all events.
        """
        distances_to_events = np.atleast_1d(
            self.event_distance_functions(t, y, spline_info, integrator)
        )
        if indices is not None:
            distances_to_events = distances_to_events[indices]
        if update_previous:
            if indices is None:
                self.previous_distances_to_events = getattr(
                    self, "distances_to_events", distances_to_events.copy()
                )
                self.distances_to_events = distances_to_events
            else:
                self.previous_distances_to_events[indices] = getattr(
                    self, "distances_to_events", distances_to_events.copy()
                )
                self.distances_to_events[indices] = distances_to_events

        return distances_to_events

    def get_sign_changes(self) -> np.ndarray:
        """
        Determine which events have changed sign since the last distance computation.

        Returns:
            Array of indices indicating which events in this group have changed sign.
        """
        return np.where(
            (self.distances_to_events * self.previous_distances_to_events) < 0
        )[0]

    def action(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: object,
        idx: int = 0,
    ) -> Tuple[float, np.ndarray]:
        """
        The action associated with the event `idx` of the group, modifying the state
        vector. The user should implement this method when defining a new event group.
        Terminal events cannot modify the state vector.

        Args:
            t: Time.
            y: Integrator state at event trigger.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object, providing access to additional state variables.
            idx: Index of the event in the group to apply. If None, uses the first event.

        spline_info (s, dT, y_prev, spline_coeffs):
            s: Normalised time (0 to 1) in current segment, for evaluating dense output.
            dT: Length of current segment in time, for evaluating dense output derivatives.
            y_prev: Previous position of integrator, for evaluating dense output.
            spline_coeffs: Spline coefficients corresponding to the current step, for evaluating dense output.

        Returns:
            new state vector
        """
        return y

    def apply_action(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: object,
        idx: int = 0,
    ) -> Tuple[float, np.ndarray]:
        """
        Apply the action of the event, storing the state at the event in
        `self.trigger_locations`.

        Args:
            t: Time.
            y: Integrator state at event trigger.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object, providing access to additional state variables.
            **kwargs: Additional keyword arguments for the action method, for flexibility.

        Returns:
            (new time, new position)
        """
        y = self.action(t, y, spline_info, integrator, idx=idx)
        self.trigger_locations[idx].append([t.copy(), y.copy()])
        return y
