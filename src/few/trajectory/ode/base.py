"""
Contains the ODEBase baseclass that handles evaluating the ODE
"""

from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np

from ...trajectory.geodesic import get_separatrix
from ...utils.definitions import COMMON_DEFINITIONS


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
    def evaluate_rhs(self, y: np.ndarray, **kwargs) -> np.ndarray:
        """
        This function evaluates the right-hand side of the ODE at the point y.

        An ODE model can be defined by subclassing the ODEBase class and implementing this method.
        """
        raise NotImplementedError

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

    def check_state_element_domain_of_validity_bounds(self, state_vector: np.ndarray):
        """
        This function checks the domain of validity bounds for each state vector component, if any are defined.
        These bounds are used to determine whether the *initial conditions* of an ODE integration
        are in a regime where the model is expected to be valid.

        If any parameter is out of bounds, a ValueError will be raised on the initial evaluation of the ODE rhs
        if the `check_domain_bounds` attribute is set to True.

        This check is called at each evaluation of the ODE class if the `check_domain_bounds` attribute
        is set to True.

        Arguments:
            state_vector: State vector as an array.
        """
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

    def check_state_element_error_bounds(self, state_vector: np.ndarray):
        """
        This function checks that the state_vector is within error bounds, if any are defined.
        If any state vector component is out of bounds, a ValueError is raised.

        This check is called at each evaluation of the ODE class if the `check_error_bounds` attribute
        is set to True. Note that this can be computationally expensive, so it is not recommended to set
        `check_error_bounds` to True as part of intensive analyses.

        Arguments:
            state_vector: State vector as an array.
        """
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
        if self.check_domain_bounds:
            self.check_parameter_bounds(parameters)
        self.parameters = parameters

    def state_vector_dict_to_array(
        self, parameters: dict, initial: bool = False
    ) -> np.ndarray:
        """
        This function converts a dictionary of state vector components to an array.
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
            return np.asarray(
                [parameters[key] for key in self.initial_state_vector_labels],
                dtype=float,
            )
        else:
            return np.asarray(
                [parameters[key] for key in self.state_vector_labels], dtype=float
            )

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

    def modify_rhs(self, ydot: np.ndarray, y: np.ndarray, **kwargs):
        """
        Subclass users can override this function to implement custom modifications
        to the ODE right-hand side after it has been evaluated by `evaluate_rhs`.
        Modifications must be performed *in-place* on the input `ydot` array.
        """

    def cache(self, state_vector: np.ndarray):
        """
        Subclass users can override this function to implement caching of
        quantities that are expensive to compute and are used multiple times
        during the evaluation of the ODE rhs.
        This function is called before `evaluate_rhs` when this class is called.
        """

    def _evaluate_rhs_wrap(
        self, state_vector: np.ndarray, rhs: np.ndarray, **kwargs
    ) -> np.ndarray:
        rhs[:] = self.evaluate_rhs(state_vector, **kwargs)[:]
        return rhs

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

    def __call__(
        self,
        state_vector: Union[list, np.ndarray],
        rhs: Optional[np.ndarray] = None,
        parameters: Optional[dict] = None,
        first_eval: bool = False,
    ) -> np.ndarray:
        """
        This function evaluates the right-hand side of the ODE at the given state vector.

        Arguments:
            state_vector: A list or array of state vector components, ordered according to `state_vector_labels`.
            rhs: An optional array to store the output of the ODE evaluation. If None, a new array will be created.
            parameters: An optional dictionary of parameters. If not provided, will use those most previously set.
            first_eval: A boolean indicating whether this is the first evaluation of the ODE. This is used to determine whether to check domain bounds.

        Returns:
            An array of the same shape as `state_vector` containing the evaluated ODE right-hand side.
        """
        state_vector = np.asarray(state_vector, dtype=float)
        assert state_vector.size == self.num_state_elements, (
            f"Input array must have length {self.num_state_elements}, got {state_vector.size}."
        )

        if parameters is not None:
            self.set_parameters(parameters)

        self.cache(state_vector)

        if first_eval and self.check_domain_bounds:
            self.check_state_element_domain_of_validity_bounds(state_vector)

        if self.check_error_bounds:
            self.check_state_element_error_bounds(state_vector)

        if rhs is None:
            rhs = np.zeros(self.num_state_elements, dtype=state_vector.dtype)

        rhs = self._evaluate_rhs_wrap(state_vector, rhs)

        if self.integrate_backwards:
            rhs *= -1.0

        self.modify_rhs(rhs, state_vector)

        return rhs


class MultiscaleBinaryODEBase(ODEBase):
    """
    A baseclass for handling the evaluation of ODE derivatives in the trajectory module.

    To define a new trajectory function, subclass this function and define `evaluate_rhs`.
    Typically an inspiral class is desired; in this case, subclass `InspiralBase` instead.
    Make sure to update the relevant class attributes as well.
    See the documentation for examples on how to do this.
    """

    @property
    def parameter_labels(self) -> list[str]:
        return ["m1", "m2"]

    @property
    def state_vector_labels(self) -> list[str]:
        return ["p", "e", "x", "Phi_phi", "Phi_theta", "Phi_r"]

    @property
    def phase_labels(self) -> list[str]:
        """
        A string defining the phase parameter labels for this model. Used internally
        to handle retrograde conventions.

        The user can overwrite this property to redefine the phase parameter labels.
        """
        return ["Phi_phi", "Phi_theta", "Phi_r"]


class InspiralBase(MultiscaleBinaryODEBase):
    """
    A further-specialized baseclass for inspiral trajectories, which includes some additional attributes and methods relevant for inspirals
    under the quasi-Keplerian parameterisation.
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

    def get_pex(self, state_vector: np.ndarray) -> tuple[float, float, float]:
        """
        This function returns the p, e, and x values from the state vector.

        By default, this function assumes p, e and x are explicitly defined by the model. If they
        are instead a function of the state vector for a given model, the user can define this
        mapping here.

        Arguments:
            state_vector: A state vector array.

        Returns:
            p, e, x: The p, e, and x values from the state vector.
        """
        p = state_vector[self.state_element_index("p")]
        e = state_vector[self.state_element_index("e")]
        x = state_vector[self.state_element_index("x")]
        return p, e, x

    def get_parameter_bounds(self, parameters: dict) -> dict:
        return dict(m1=(0.0, np.inf), m2=(0.0, np.inf), a=(-1, 1))

    def cache(self, state_vector: np.ndarray):
        _, e, x = self.get_pex(state_vector)
        self.p_sep_cache = get_separatrix(self.parameters.get("a", 0.0), e, x)

    def distance_to_outer_grid_boundary(self, state_vector: np.ndarray) -> float:
        return 1e100
