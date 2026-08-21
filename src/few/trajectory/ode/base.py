"""
Contains the ODEBase baseclass that handles evaluating the ODE
"""

from abc import abstractmethod
from typing import Optional

import numpy as np

from ...odeint.base import ODEBase
from ...trajectory.geodesic import get_separatrix
from ...utils.inputs import populate_dict_with_mass_parameters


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

    def distance_to_forward_boundary(self, state_vector: np.ndarray) -> float:
        """
        This function returns the distance to the boundary of the model domain in the direction of
        forwards-in-time integration. This is used to terminate trajectories integrating forwards in
        time when they reach the leading edge of the model's domain of validity.

        By default, this is set to return a large number, meaning that no forwards boundary is
        enforced. The user can overwrite this function to implement a finite forwards boundary
        according to a specific model. Note that the returned value must be positive within the
        domain of validity and cross zero at the boundary.
        """
        return 1e100

    def distance_to_backward_boundary(self, state_vector: np.ndarray) -> float:
        """
        This function returns the distance to the boundary of the model domain in the direction of
        backwards-in-time integration (i.e. the outer grid boundary for numerical models). This can be
        used to terminate trajectories integrating backwards in time when they reach the outer boundary
        of the grid.

        By default, this is set to return a large number, meaning that no outer boundary is enforced.
        The user can overwrite this function to implement a finite outer boundary according to a
        specific model. Note that the returned value must be positive within the domain of validity and
        cross zero at the boundary.
        """
        return 1e100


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
        Defaults to 0.05. Note that this only applies to the default implementation of
        `distance_to_forward_boundary`; it has no effect if that method is overridden.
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
            "Phi_phi": 0.0,
            "Phi_theta": 0.0,
            "Phi_r": 0.0,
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

    def distance_to_forward_boundary(self, state_vector: np.ndarray) -> float:
        """
        The distance to the forwards-in-time boundary of the model domain, which for inspirals is
        the separatrix by default.

        This is the distance of "p" from the separatrix plus `separatrix_buffer_dist`, such that the
        trajectory terminates at `p = p_sep + separatrix_buffer_dist`.
        If `enforce_schwarz_sep` is True, the Schwarzschild separatrix (6 + 2e) is used instead of the
        Kerr separatrix.

        The user can overwrite this function to implement a different forwards termination condition
        according to a specific model. Note that the returned value must be positive within the domain
        of validity and cross zero at the boundary.
        """
        p, e, xI = self.get_pex(state_vector)

        if self.enforce_schwarz_sep:
            p_sep = 6 + 2 * e
        else:
            p_sep = get_separatrix(self.parameters.get("a", 0.0), e, xI)

        return p - (p_sep + self.separatrix_buffer_dist)
