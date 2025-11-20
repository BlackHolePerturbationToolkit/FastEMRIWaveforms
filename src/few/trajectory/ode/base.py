"""
Contains the ODEBase baseclass that handles evaluating the ODE
"""

from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np
from multispline.spline import BicubicSpline, CubicSpline, TricubicSpline

from ...utils.geodesic import get_separatrix


class ODEBase(ABC):
    """
    A baseclass for handling the evaluation of ODE derivatives by the integrator.
    """

    def __init__(self, *args, integrate_backwards=False, check_bounds=True, **kwargs):
        """
        Initializes the ODEBase class.
        Arguments:
            integrate_backwards: If True, the ODE corresponds to integrating backwards in time.
                Defaults to False.
            check_bounds: If True, the ODE will check parameter bounds at each evaluation.
                Defaults to True.
        """
        self.integrate_backwards = integrate_backwards
        self.check_bounds = check_bounds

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

    @abstractmethod
    def evaluate_rhs(self, y: np.ndarray, **kwargs) -> np.ndarray:
        """
        This function evaluates the right-hand side of the ODE at the point y.

        An ODE model can be defined by subclassing the ODEBase class and implementing this method.
        """
        raise NotImplementedError

    def get_parameter_bounds(self, parameters: dict) -> dict:
        """
        The user can implement this function to define parameter bounds.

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
        This is called whenever parameters are set.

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

    def get_state_element_bound(
        self, state_vector: np.ndarray, label: str
    ) -> np.ndarray:
        """
        This function returns the bounds for a state vector component, if any are defined.
        The user can implement this function to define state vector bounds.

        Arguments:
            state_vector: State vector array.
            label: The label of the state vector component to get bounds for.

        Returns:
            A tuple of (min, max) bounds, or None if no bounds are defined.
        """
        return None

    def check_state_element_bounds(self, state_vector: np.ndarray):
        """
        This function checks that the state_vector is within bounds, if any are defined.
        This is called at each evaluation of the ODE class.

        Arguments:
            state_vector: State vector as an array.
        """
        for i, key in enumerate(self.state_vector_labels):
            bounds = self.get_state_element_bound(state_vector, key)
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
        if self.check_bounds:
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
                [parameters[key + "0"] for key in self.state_vector_labels], dtype=float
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
            self.state_vector_labels.index(label.rstrip("0"))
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
        during ODE evaluation.
        This function is called before `evaluate_rhs` when this class is called.
        """

    def _evaluate_rhs_wrap(
        self, state_vector: np.ndarray, rhs: np.ndarray, **kwargs
    ) -> np.ndarray:
        rhs[:] = self.evaluate_rhs(state_vector, **kwargs)[:]
        return rhs

    def __call__(
        self,
        state_vector: Union[list, np.ndarray],
        rhs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        state_vector = np.asarray(state_vector, dtype=float)
        assert state_vector.size == self.num_state_elements, (
            f"Input array must have length {self.num_state_elements}, got {state_vector.size}."
        )

        self.cache(state_vector)

        if self.check_bounds:
            self.check_state_element_bounds(state_vector)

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
        return ["p", "e", "xI", "Phi_phi", "Phi_theta", "Phi_r"]

    @property
    def phase_labels(self) -> list[str]:
        """
        A string defining the phase parameter labels for this model. Used internally
        to handle retrograde conventions.

        The user can overwrite this property to redefine the phase parameter labels.
        """
        return ["Phi_phi", "Phi_theta", "Phi_r"]

    def __getstate__(self):
        # TODO this is quite hacky but more elegant than what we had before. Will break
        # if the user adds their own unpickleable things to the class.
        state = self.__dict__.copy()
        for key in list(state.keys()):
            if isinstance(state[key], (CubicSpline, BicubicSpline, TricubicSpline)):
                state.pop(key)
        return state

    def __setstate__(self, state):
        self.__init__()
        self.__dict__.update(state)


class InspiralBase(MultiscaleBinaryODEBase):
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

    def cache(self, state_vector: np.ndarray):
        p, e, xI = self.get_pex(state_vector)
        self.p_sep_cache = get_separatrix(self.parameters.get("a", 0.0), e, xI)

    def distance_to_forward_boundary(self, state_vector: np.ndarray) -> float:
        p, e, xI = self.get_pex(state_vector)

        # get the separatrix value at this new step
        if not self.enforce_schwarz_sep:
            p_sep = get_separatrix(self.parameters.get("a", 0.0), e, xI)
        else:
            p_sep = 6 + 2 * e

        return p - (p_sep + self.separatrix_buffer_dist)  # we want this to go to zero

    def distance_to_reverse_boundary(self, state_vector: np.ndarray) -> float:
        return 1e100
