"""
Contains the ODEBase baseclass that handles evaluating the ODE
"""

from abc import ABC, abstractmethod
from typing import Optional, overload

import numpy as np

from ...trajectory.geodesic import get_separatrix
from ...utils.definitions import COMMON_DEFINITIONS
from ...utils.inputs import populate_dict_with_mass_parameters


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
    def initial_state_vector_labels(self) -> list:
        return [lb + "0" for lb in self.state_vector_labels]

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

    def state_vector_dict_to_array(
        self, parameters: dict, initial: bool = False
    ) -> np.ndarray:
        """
        This function converts a dictionary of state vector components to an array,
        populating default values for any missing components according to the `default_values` property.
        The array is ordered according to the `state_vector_labels` attribute.

        Arguments:
            parameters: A dictionary of state vector components.
            initial: If True, the labels of the state vector components are assumed to be the
            initial parameter labels, which have a trailing '0' (e.g. 'p0' instead of 'p').
            Defaults to False.

        Returns:
            A state vector array.
        """
        if initial:
            temp = [
                parameters.get(key, self.default_values.get(key))
                for key in self.initial_state_vector_labels
            ]

        else:
            temp = [
                parameters.get(key, self.default_values.get(key + "0"))
                for key in self.state_vector_labels
            ]

        temp_arr = np.asarray(temp, dtype=float)
        if np.any(np.isnan(temp_arr)):
            raise ValueError(
                "State vector contains NaN values; ensure all inputs with no default value are provided."
            )
        return temp_arr

    def state_element_index(self, label: str, initial: bool = False) -> int:
        """
        This function returns the index of a state vector component.

        Arguments:
            label: The label of the state vector component.
            initial: If True, the label is assumed to be the initial state vector
                component label, which has a trailing '0' (e.g. 'p0' instead of 'p').
                Defaults to False.

        Returns:
            The index of the state vector component.
        """
        if initial:
            return self.state_vector_labels.index(label[:-1])
        else:
            return self.state_vector_labels.index(label)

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


class MultiscaleBinaryODEBase(ODEBase):
    """
    A baseclass for handling the evaluation of ODE derivatives in the trajectory module.

    To define a new trajectory function, subclass this function and define `evaluate_rhs`.
    Typically an inspiral class is desired; in this case, subclass `InspiralBase` instead.
    Make sure to update the relevant class attributes as well.
    See the documentation for examples on how to do this.
    """

    def set_parameters(self, parameters: dict):
        """
        This function sets the parameters of the model, and populates the parameters with
        common variations on mass parameter inputs (e.g. total mass, symmetric mass ratio).

        Arguments:
            parameters: A dictionary of parameters.
        """
        super().set_parameters(parameters)
        self.parameters = populate_dict_with_mass_parameters(self.parameters)

    @property
    def parameter_labels(self) -> list[str]:
        return ["m1", "m2"]


class InspiralBase(MultiscaleBinaryODEBase):
    """
    A further-specialized baseclass for inspiral trajectories, which includes some additional attributes and methods
    relevant for inspirals under the quasi-Keplerian parameterisation (or one connected to it by a transformation).
    """

    p_sep_cache: Optional[float] = None
    """
    Cached value of the separatrix, updated before the RHS is called.
    """

    def __init__(
        self, *args, enforce_schwarz_sep=False, separatrix_buffer_dist=0.05, **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.enforce_schwarz_sep = enforce_schwarz_sep
        """
        bool: Enforce the separatrix of Schwarzschild
            spacetime. This can mitigate issues at higher spin and/or higher
            eccentricity where (e.g.) PN approximations become increasingly inaccurate.
            Default is False.
        """

        self.separatrix_buffer_dist = separatrix_buffer_dist
        """
        A float describing the value of a parameter (usually "p") at which the trajectory should
        terminate, relative to the separatrix.
        A value of 0 would mean that the trajectory terminates at the separatrix.
        Defaults to 0.05.
        """

        if separatrix_buffer_dist < self.separatrix_buffer_dist_grid:
            raise ValueError(
                f"""
                separatrix_buffer_dist={separatrix_buffer_dist:.3e} cannot be smaller than
                separatrix_buffer_dist_grid={self.separatrix_buffer_dist_grid:.3e}
                """
            )

    @property
    def separatrix_buffer_dist_grid(self) -> float:
        """
        The minimum distance from the separatrix at which the RHS can be evaluated without error.
        Note that this differs from `separatrix_buffer_dist` (which defines the domain of validity).

        Defaults to zero (no minimum distance).
        """
        return 0.0

    @property
    def default_values(self) -> dict[str, float]:
        return {
            "Phi_phi0": 0.0,
            "Phi_theta0": 0.0,
            "Phi_r0": 0.0,
        }

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_theta", "Phi_r"]

    @property
    def state_vector_labels(self) -> list[str]:
        return ["p", "e", "xI", "Phi_phi", "Phi_theta", "Phi_r"]

    @abstractmethod
    def get_pex(self, state_vector: np.ndarray) -> tuple[float, float, float]:
        """
        This function returns the p, e, and x values from the state vector or parameters.
        As this is model-specific, it must be implemented when subclassing InspiralBase.

        Arguments:
            state_vector: A state vector array.

        Returns:
            p, e, x: The p, e, and x values from the state vector or parameters.
        """

    def get_parameter_bounds(self, parameters: dict) -> dict:
        return dict(m1=(0.0, np.inf), m2=(0.0, np.inf), a=(-1, 1))

    def cache(self, state_vector: np.ndarray):
        """
        Caches the value of the separatrix given input state vector.

        Subclass users can override this function to implement caching of
        quantities that are expensive to compute and are used multiple times
        during the evaluation of the ODE rhs.
        This function is called before `evaluate_rhs` when this class is called.
        """
        _, e, x = self.get_pex(state_vector)
        self.p_sep_cache = get_separatrix(self.parameters.get("a", 0.0), e, x)

    def distance_to_outer_grid_boundary(self, state_vector: np.ndarray) -> float:
        """
        This function returns the distance to the outer grid boundary for numerical models. This can be
        used to terminate trajectories integrating backwards in time when they reach the outer boundary of the grid.

        By default, this is set to return a large number, meaning that no outer grid boundary is enforced.
        The user can overwrite this function to implement a finite outer grid boundary according to a specific model.
        """
        return 1e100
