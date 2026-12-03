"""
Contains the ODEBase baseclass that handles evaluating the ODE
"""

from abc import ABC, abstractmethod
from typing import Callable, Optional, overload

import numpy as np

from ..core.citations import Citable
from ..numerics.tolerance import EDGE_ATOL
from ..parameters.base import ModelParameters, ParameterRole
from ..parameters.definitions import COMMON_DEFINITIONS

RHS_KERNEL_SUCCESS = 1
"""Status code returned by a jitted RHS kernel for a successful step."""

RHS_KERNEL_FAILURE = 0
"""Status code returned by a jitted RHS kernel for a failed step."""


class ODEBase(ABC):
    """
    A baseclass for handling the evaluation of ODE derivatives by the integrator.
    """

    model_parameters: ModelParameters
    """Model parameters for this model: defines the parameters of the model,
    their ordering, default values and domain bounds.
    Subclasses must set this attribute during construction.
    """

    static_parameters: dict
    """A dictionary of static parameters for this model. These parameters do not enter the RHS of the ODE as dynamic variables,
    for example the component masses (at adiabatic order). They can however be adjusted during integrator event handling.
    These parameters are set using the `set_parameters` method.
    """

    def __init__(
        self,
        *args,
        check_initial_bounds=True,
        check_bounds_every_step=False,
        **kwargs,
    ):
        """
        Initializes the ODEBase class.
        Arguments:
            check_initial_bounds: If True (default), check the static parameters when they are
                set, and the initial state on the first evaluation of an integration, against the
                model's domain of validity (``apply_edge_buffer=True``).
            check_bounds_every_step: If True, additionally check the state at every evaluation of
                the right-hand side against the hard edges of the model's domain
                (``apply_edge_buffer=False``), i.e. the region where the model can be evaluated
                at all. The hard edges are used because an inspiral ends at the domain of
                validity, and the integrator evaluates slightly beyond it on the step that
                crosses it. This is expensive and disables the jitted right-hand side, so it is
                intended for debugging. Defaults to False.
        """
        self.check_initial_bounds = check_initial_bounds
        self.check_bounds_every_step = check_bounds_every_step

    @property
    def state_vector_labels(self) -> list[str]:
        """
        A list of strings labelling the state vector components for the model.
        Used to map dictionaries to arrays for use by the ODE solver.

        Taken from the state parameters declared by `model_parameters`, in declaration order.
        """
        return self.model_parameters.state_names

    @property
    def static_parameter_labels(self) -> list[str]:
        """
        A list of strings describing the parameters of the model, which remain constant during ODE integration.

        Taken from the static parameters declared by `model_parameters`, in declaration order.
        """
        return self.model_parameters.static_names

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
        return len(self.static_parameter_labels)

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

        Taken from the defaults declared by `model_parameters`.
        """
        return self.model_parameters.defaults

    def check_static_parameter_bounds(self, parameters: dict):
        """
        This function checks that the static parameters are within the bounds declared by
        `model_parameters`. This is called whenever parameters are set, if the
        `check_initial_bounds` attribute is set to True.

        The initial state is not checked here (``parameters`` may carry it too): that is the
        job of `check_state_element_bounds`, on the first evaluation.

        Arguments:
            parameters: A dictionary of parameters.
        """
        self.model_parameters.check_bounds(
            parameters, names=self.model_parameters.static_names, domain=False
        )

    outer_edge_margin: float = 0.0
    """How far beyond an outer edge of its domain the model may be evaluated, by clamping onto
    the edge (see :data:`~few.numerics.tolerance.OUTER_EDGE_MARGIN`). Set by the integrator for
    the duration of an integration: nonzero when integrating backwards, so the step crossing the
    backward boundary can complete and the boundary event locate the crossing, zero otherwise."""

    @property
    def fallback_covers_outer_edges(self) -> bool:
        """
        Whether this model can be evaluated beyond the outer edges of its domain (e.g. by
        falling back to a post-Newtonian model outside a data grid). If so, only the inner
        edges bound the state, and there is no backward boundary at the outer edge. False
        unless a model says otherwise.
        """
        return False

    def bounds_context(
        self, state_vector: np.ndarray | dict[str, float]
    ) -> dict[str, float]:
        """
        Assemble the mapping of currently-known values against which dynamic bounds are
        evaluated: the model's static parameters overlaid with the current state vector.

        Arguments:
            state_vector: State vector as an array or dictionary.

        Returns:
            A dictionary mapping parameter and state vector labels to their current values.
        """
        if isinstance(state_vector, dict):
            state = state_vector
        else:
            state = dict(zip(self.state_vector_labels, state_vector))
        return {**getattr(self, "parameters", {}), **state}

    def get_state_element_bounds(
        self,
        state_vector: np.ndarray | dict[str, float],
        label: str,
        apply_edge_buffer: bool = True,
    ) -> tuple[float, float] | None:
        """
        The bounds on a single state vector component, as declared by `model_parameters` and
        evaluated at the current state.

        Domain-of-validity bounds determine whether the *initial conditions* of an
        integration lie in a regime where the model is expected to be valid. Error bounds are
        the (typically wider) bounds outside of which the model cannot be evaluated at all.

        Arguments:
            state_vector: State vector as an array or dictionary.
            label: The label of the state vector component to get bounds for.
            apply_edge_buffer: If True (default), return the domain-of-validity bounds, which
                sit the domain's edge buffer inside the hard edges. If False, return the hard
                edges, where the model can still be evaluated.

        Returns:
            A tuple of (min, max) bounds, or None if no bounds are defined.
        """
        return self.model_parameters.bounds(
            label,
            self.bounds_context(state_vector),
            apply_edge_buffer=apply_edge_buffer,
            outer_edges=not self.fallback_covers_outer_edges,
        )

    def check_state_element_bounds(
        self,
        state_vector: np.ndarray | dict[str, float],
        apply_edge_buffer: bool = True,
    ):
        """
        Check every state vector component against the bounds declared by `model_parameters`,
        raising a :class:`ValueError` if any lies outside them.

        With the default ``apply_edge_buffer=True`` this checks the domain of validity, as done for
        the initial state when `check_initial_bounds` is True. With ``apply_edge_buffer=False`` it
        checks the hard edges, as done at every evaluation when `check_bounds_every_step` is True.

        Arguments:
            state_vector: State vector as an array or dictionary.
            apply_edge_buffer: If True (default), check against the domain of validity; if
                False, against the hard edges.
        """
        if isinstance(state_vector, dict):
            state_vector = self.state_vector_dict_to_array(state_vector)

        context = self.bounds_context(state_vector)
        # the static per-element bounds, then the domain's scalar edges on the canonical point
        # (the vectorised domain map is left to array-valued callers); a model with a fallback
        # beyond its outer edges is bounded by the inner edges alone
        self.model_parameters.check_bounds(
            context,
            names=self.state_vector_labels,
            parameter_values=context,
            apply_edge_buffer=apply_edge_buffer,
            domain=False,
        )
        self.model_parameters.check_domain_intervals(
            context,
            apply_edge_buffer=apply_edge_buffer,
            outer_edges=not self.fallback_covers_outer_edges,
        )

    @property
    def parameters(self) -> dict:
        """The model's parameters, as resolved by `set_parameters`."""
        try:
            return self._parameters
        except AttributeError:
            # an AttributeError, so that getattr(model, "parameters", default) still works
            raise AttributeError(
                f"{type(self).__name__} has no parameters yet: call set_parameters(...) first, "
                "or pass parameters=... when calling the model."
            ) from None

    @parameters.setter
    def parameters(self, value: dict):
        self._parameters = value

    def set_parameters(self, parameters: dict):
        """
        This function sets the parameters of the model.

        Arguments:
            parameters: A dictionary of parameters.
        """
        spec = self.model_parameters
        spec.check_implicit_parameters(parameters)
        parameters = spec.defaults | parameters
        # resolve aliases (e.g. chi1 -> a) and fill defaults for the static parameters
        parameters.update(
            spec.resolve(parameters, check_implicit=False, role=ParameterRole.STATIC)
        )
        if self.check_initial_bounds:
            self.check_static_parameter_bounds(parameters)
        # values tolerated just outside their bounds are moved onto them before they are used
        parameters = spec.normalise(parameters, names=spec.static_names)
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

    def normalise_state_vector(self, state_vector: np.ndarray) -> np.ndarray:
        """
        Return a copy of ``state_vector`` with each component that the bounds checks tolerate
        just outside its static bounds (or just off one of its allowed values) moved exactly
        onto that edge (or value), so that functions of it are evaluated on their domain. See
        :meth:`~few.parameters.base.ModelParameters.normalise`.

        Arguments:
            state_vector: State vector as an array.

        Returns:
            The normalised state vector.
        """
        labels = self.state_vector_labels
        normalised = self.model_parameters.normalise(
            dict(zip(labels, state_vector)), names=labels
        )
        return np.asarray([normalised[label] for label in labels], dtype=float)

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

        By default this returns None, indicating that no jitted implementation exists and that
        the pure-Python `evaluate_rhs` path must be used instead. Subclass users can implement
        this method (together with `get_rhs_kernel_args`) to enable jitted integration.

        A kernel reproduces the Python right-hand side of the class implementing this method,
        so an implementation should return None when `rhs_kernel_matches_python_rhs` is False:
        a subclass has then replaced one of the methods the Python right-hand side is
        evaluated through (`_RHS_KERNEL_METHODS`), which the kernel would silently ignore.

        Returns:
            The jitted kernel, or None if this model has no jitted implementation.
        """
        return None

    _RHS_KERNEL_METHODS: tuple[str, ...] = ("__call__", "cache", "evaluate_rhs")
    """Methods through which the Python right-hand side is evaluated. A kernel reproduces them as
    defined for the class implementing `get_rhs_kernel`, so it is not used if a subclass
    replaces any of them (see `rhs_kernel_matches_python_rhs`)."""

    @property
    def rhs_kernel_matches_python_rhs(self) -> bool:
        """
        Whether no subclass has replaced a method the Python right-hand side is evaluated
        through (`_RHS_KERNEL_METHODS`) since the class implementing `get_rhs_kernel`.

        A subclass that modifies the ODE by overriding e.g. `evaluate_rhs` is then integrated
        with its Python right-hand side, rather than with the kernel of its parent, which knows
        nothing of the modification. To keep the jitted path, such a subclass must also
        implement `get_rhs_kernel` (and `get_rhs_kernel_args`) for the modified ODE.
        """
        owner = next(cls for cls in type(self).__mro__ if "get_rhs_kernel" in cls.__dict__)
        return all(
            getattr(type(self), name, None) is getattr(owner, name, None)
            for name in self._RHS_KERNEL_METHODS
        )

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

    def get_boundary_kernel(self) -> Optional[Callable]:
        """
        Return a numba-jitted kernel evaluating the distance to the boundary of this model's
        domain, if one is available, so that the integrator can check for the default stopping
        condition without returning to the Python interpreter after every step.

        The returned callable must be a numba-jitted function with the signature::

            kernel(y, integrate_backwards, args) -> float

        where `y` is the state vector, `integrate_backwards` selects the boundary (as for
        :class:`few.trajectory.events.BoundaryStoppingCondition`) and `args` is the tuple
        returned by `get_boundary_kernel_args`. It must return what the model's
        `distance_to_forward_boundary` (or, if `integrate_backwards`, its
        `distance_to_backward_boundary`) returns at `y`, up to rounding, or NaN where that
        method would raise.

        The kernel is only used to decide when control must return to the Python integration
        loop, which then locates and applies the event with the Python methods. Steps ending
        within :data:`few.odeint.dopr853.BOUNDARY_HANDBACK_MARGIN` of the boundary are always
        handed back.
        
        By default this returns None, in which case every step returns to Python.

        Returns:
            The jitted kernel, or None if this model has no jitted implementation.
        """
        return None

    def get_boundary_kernel_args(self) -> tuple:
        """
        Return the static data consumed by the kernel returned by `get_boundary_kernel`. As for
        `get_rhs_kernel_args`, model parameters are baked in, so it must be rebuilt whenever
        `set_parameters` is called.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide a jitted boundary kernel."
        )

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
                    for label in self.static_parameter_labels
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

        if first_eval and self.check_initial_bounds:
            self.check_state_element_bounds(state_vector)

        if self.check_bounds_every_step:
            self.check_state_element_bounds(state_vector, apply_edge_buffer=False)

        if rhs is None:
            rhs = np.zeros(self.num_state_elements, dtype=np.float64)

        self.evaluate_rhs(rhs, state_vector)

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
        is satisfied.
    - `action(t, y, spline_info, integrator, idx)`: Given the input time and system state, returns a new system state.
        This allows for the state to be modified at the location of event `idx`, as well as any other desired operations.

    Events come in three kinds, which determine how the integrator treats them:

    - Modifying events (the default) change the system state or anything else the
      integration depends on (e.g. model parameters). The integrator places a trajectory node on trigger.
    - Terminal events (`is_terminal`) stop the integration with a node placement.
    - Passive events (`is_passive`) only observe the trajectory (e.g. logging). Their action
      must return the state unchanged, and must not alter anything else the integration depends
      on. No node is placed by the integrator.

    Events that occur at the same point (to within the root-finding tolerance with adaptive
    stepping, or within the same step with fixed stepping) are all applied, provided that their order
    is independent: any number of passive events, together with either a single modifying event or any
    number of terminal events. Passive events are applied first. Any other combination raises an error.
    """

    stops_when_started_on_surface: bool = False
    """If True (and the group is terminal), an integration that starts on one of this group's
    event surfaces ends immediately at the initial time, with that event's action applied
    there (see :meth:`initial_surface_index`)."""

    def __init__(self):
        self.trigger_locations: dict[int, list] = {
            k: [] for k in range(self.num_events)
        }

    def initial_surface_index(self) -> Optional[int]:
        """
        The index of the first event in this group whose surface the initial state (as set by
        :meth:`initialise`) lies on, within tolerance, or None if it lies on none of them.

        Event distances carry no general sign convention (a distance ``t - t_target`` is
        negative long before its surface is reached), so only the magnitude of the distance is
        tested here. Groups that do define a convention, such as a distance that is positive
        inside a domain, can override this to also treat a start beyond the surface as on it.
        """
        on_surface = np.abs(np.atleast_1d(self.distances_to_events)) <= EDGE_ATOL
        if not np.any(on_surface):
            return None
        return int(np.argmax(on_surface))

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
    def is_passive(self) -> bool:
        """
        Whether this event group is passive (i.e., only observes the trajectory, as for logging).

        The action of a passive event must return the state unchanged, and must not alter
        anything else that the integration depends on (such as model parameters).
        Passive events cannot be terminal.

        Returns:
            True if the event group is passive, False otherwise.
        """
        return False

    @property
    def is_model_boundary(self) -> bool:
        """
        Whether this event group is the model-boundary stopping condition, whose distances are
        those of the model's `distance_to_forward_boundary` / `distance_to_backward_boundary`.
        The integrator may then check for it with the model's jitted boundary kernel (see
        `ODEBase.get_boundary_kernel`) rather than calling into Python after every step.
        Default is False.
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
            spline_info: Tuple of information for dense output evaluation, or None where no dense
                output is available (with fixed stepping, and at initialisation).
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
            spline_info: Tuple of information for dense output evaluation, or None where no dense
                output is available (with fixed stepping, and at initialisation).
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
    ) -> Optional[np.ndarray]:
        """
        The action associated with the event `idx` of the group, modifying the state
        vector. The user should implement this method when defining a new event group.
        Terminal events cannot modify the state vector.

        Args:
            t: Time.
            y: Integrator state at event trigger.
            spline_info: Tuple of information for dense output evaluation, or None where no dense
                output is available (with fixed stepping, and at initialisation).
            integrator: The integrator object, providing access to additional state variables.
            idx: Index of the event in the group to apply. If None, uses the first event.

        spline_info (s, dT, y_prev, spline_coeffs):
            s: Normalised time (0 to 1) in current segment, for evaluating dense output.
            dT: Length of current segment in time, for evaluating dense output derivatives.
            y_prev: Previous position of integrator, for evaluating dense output.
            spline_coeffs: Spline coefficients corresponding to the current step, for evaluating dense output.

        Returns:
            New state vector. An action that does not change the state (e.g. one that only logs)
            may return None, which leaves the state as it is.
        """
        return y

    def apply_action(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: object,
        idx: int = 0,
    ) -> np.ndarray:
        """
        Apply the action of the event, storing the state at the event in
        `self.trigger_locations`.

        Args:
            t: Time.
            y: Integrator state at event trigger.
            spline_info: Tuple of information for dense output evaluation, or None where no dense
                output is available (with fixed stepping, and at initialisation).
            integrator: The integrator object, providing access to additional state variables.
            idx: Index of the event in the group to apply.

        Returns:
            New state vector (the input state if the action returned None).
        """
        y_new = self.action(t, y, spline_info, integrator, idx=idx)
        if y_new is None:
            # an action that returns nothing (e.g. one that only logs) leaves the state as it is
            y_new = y
        self.trigger_locations[idx].append([t.copy(), y_new.copy()])
        return y_new
