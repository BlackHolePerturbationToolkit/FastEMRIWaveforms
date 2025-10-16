"""
Contains the ODEBase baseclass that handles evaluating the ODE
"""

from abc import ABC, abstractmethod

from typing import Optional, Type, Union

import numpy as np

from multispline.spline import CubicSpline, BicubicSpline, TricubicSpline

class ODEBase:
    """
    A baseclass for handling the evaluation of ODE derivatives by the integrator.
    """

    def __init__(self, *args, integrate_backwards=False, **kwargs):
        self.integrate_backwards = integrate_backwards
        """bool: If True, the ODE corresponds to integrating backwards in time. Defaults to False."""

    def set_args(self, args):
        self.args = args

    @property
    @abstractmethod
    def evolving_parameter_names(self) -> list[str]:
        """
        A list of strings describing the evolving parameters of the model. Maps parameter
        dictionaries to arrays for use by the ODE solver.

        The user must implement this property when subclassing either ODEBase or its subclasses.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def static_parameter_names(self) -> list[str]:
        """
        A list of strings describing the static parameters of the model. Maps parameter
        dictionaries to arrays for use by the ODE solver.

        The user must implement this property when subclassing either ODEBase or its subclasses.
        """
        raise NotImplementedError

    @property
    def num_parameters(self) -> int:
        """
        An integer describing the number of evolving parameters in this model.
        """
        return len(self.evolving_parameter_names)

    @abstractmethod
    def evaluate_rhs(self, y: np.ndarray, **kwargs) -> np.ndarray:
        """
        This function evaluates the right-hand side of the ODE at the point y.

        An ODE model can be defined by subclassing the ODEBase class and implementing this method.
        """
        raise NotImplementedError
    
    def set_static_parameters(self, parameters: dict):
        """
        This function sets the static parameters of the model.

        Arguments:
            parameters: A dictionary of parameters.
        """
        self.static_parameters = parameters
    
    def evolving_parameters_to_array(self, parameters: dict, initial: bool = False) -> np.ndarray:
        """
        This function converts a dictionary of evolving parameters to an array.

        Arguments:
            parameters: A dictionary of parameters.
            initial: If True, the names of the parameters are assumed to be the initial parameter names,
                which have a trailing '0' (e.g. 'p0' instead of 'p').
                Defaults to False.

        Returns:
            An array of parameters.
        """
        if initial:
            return np.asarray([parameters[key+'0'] for key in self.evolving_parameter_names], dtype=float)
        else:
            return np.asarray([parameters[key] for key in self.evolving_parameter_names], dtype=float)
    
    def evolving_parameter_index(self, name: str, initial: bool = False) -> int:
        """
        This function returns the index of an evolving parameter.

        Arguments:
            name: The name of the parameter.
            initial: If True, the name is assumed to be the initial parameter name,
                which has a trailing '0' (e.g. 'p0' instead of 'p').
                Defaults to False.

        Returns:
            The index of the parameter.
        """
        if initial:
            self.evolving_parameter_names.index(name.rstrip('0'))
        else:
            return self.evolving_parameter_names.index(name)

    def _evaluate_rhs_wrap(self, y: np.ndarray, out: np.ndarray, **kwargs) -> np.ndarray:
        out[:] = self.evaluate_rhs(y, **kwargs)[:]
        return out
    
    def __call__(
        self,
        y: Union[list, np.ndarray],
        out: Optional[np.ndarray] = None,
        **kwargs: Optional[dict],
    ) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        assert y.size == len(self.evolving_parameter_names), f"Input array must have length {len(self.evolving_parameter_names)}" 

        if out is None:
            out = np.zeros(len(y))

        out = self._evaluate_rhs_wrap(y, out, **kwargs)

        if self.integrate_backwards:
            out *= -1.0

        return out

class MultiscaleBinaryODEBase(ODEBase):
    """
    A baseclass for handling the evaluation of ODE derivatives in the trajectory module.

    To define a new trajectory function, subclass this function and define `evaluate_rhs`.
    Typically an inspiral class is desired; in this case, subclass `InspiralBase` instead.
    Make sure to update the relevant class attributes as well.
    See the documentation for examples on how to do this.
    """

    @property
    def static_parameter_names(self) -> list[str]:
        """
        A list of strings describing the static parameters of the model. Maps parameter
        dictionaries to arrays for use by the ODE solver.

        The user must implement this property when subclassing MultiscaleBinaryODEBase.
        """
        return ['m1', 'm2', 'a']
    
    @property
    def evolving_parameter_names(self) -> list[str]:
        """
        A list of strings describing the evolving parameters of the model. Maps parameter
        dictionaries to arrays for use by the ODE solver.

        The user must implement this property when subclassing MultiscaleBinaryODEBase.
        """
        return ['p', 'e', 'xI', 'Phi_phi', 'Phi_r', 'Phi_theta']
    
    @property
    def equatorial(self):
        """
        If True, the inclination coordinate is assumed to be +/- 1.
        Defaults to False.
        """
        return False

    @property
    def circular(self):
        """
        If True, the eccentricity coordinate is assumed to be 0.
        Defaults to False.
        """
        return False

    @property
    def supports_ELQ(self):
        """
        If True, this ODE can take as input (and output derivatives of)
        the integrals of motion (E, L, Q) if initialised with `integrate_constants_of_motion=True`.
        Defaults to False.
        """
        return False

    @property
    def background(self):
        """
        A string describing the background spacetime. Either "Kerr" or "Schwarzschild".
        Defaults to "Kerr".
        """
        return "Kerr"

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


def _properties(cls: type) -> list[str]:
    return [key for key, value in cls.__dict__.items() if isinstance(value, property)]


def get_ode_properties(inst_cls: Type[ODEBase]):
    cls = inst_cls.__class__

    # first get all the properties of ODEBase
    parent = cls.__bases__[0]
    parentprops = _properties(parent)
    props = {pkey: getattr(parent, pkey).fget(parent) for pkey in parentprops}

    # now update with what is changed by this subclass
    childprops = _properties(cls)
    props.update({ckey: getattr(cls, ckey).fget(cls) for ckey in childprops})
    return props