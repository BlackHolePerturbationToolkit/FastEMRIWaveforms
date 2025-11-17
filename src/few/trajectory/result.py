from typing import Optional

import numpy as np

from .dopr853 import dense_output_at_indices, evaluate_dense_output_given_coefficients
from .ode.inspiral.base import InspiralBase


class TrajectoryResult:
    """
    Stores the result of an ODE integration in a consistent format for downstream use.
    Also provides access to continuous interpolation of the solution, if it is available.
    """

    def __init__(
        self,
        func: InspiralBase,
        t_adaptive: np.ndarray,
        y_adaptive: np.ndarray,
        spline_coeffs: Optional[np.ndarray] = None,
        t_dense: Optional[np.ndarray] = None,
        y_dense: Optional[np.ndarray] = None,
    ):
        self.t_adaptive = t_adaptive
        self.y_adaptive = y_adaptive
        self.spline_coeffs = spline_coeffs

        # fetch necessary info from the ODE function
        self.evolving_parameter_names = func.evolving_parameter_names
        self.static_parameters = func.static_parameters.copy()
        self.phase_parameter_names = func.phase_parameter_names
        self.integrate_backwards = func.integrate_backwards

        if t_dense is not None or y_dense is not None:
            assert t_dense is not None and y_dense is not None, (
                "Both t_dense and y_dense must be provided, or neither."
            )
            assert t_dense.ndim == 1, "t_dense must be a 1D array."
            assert y_dense.ndim == 2, "y_dense must be a 2D array."
            assert t_dense.size == y_dense.shape[0], (
                "t_dense and y_dense must have compatible shapes."
            )
            assert y_dense.shape[1] == self.nparams, (
                f"y_dense must have shape (N, {self.nparams})."
            )

        self.t_dense = t_dense
        self.y_dense = y_dense

    @property
    def has_continuous_solution(self) -> bool:
        """
        Whether a continuous solution is available.
        """
        return self.spline_coeffs is not None

    @property
    def nparams(self) -> int:
        """
        The number of evolving parameters.
        """
        return len(self.evolving_parameter_names)

    @property
    def npoints(self) -> int:
        """
        The number of points in the trajectory.
        """
        return self.t_adaptive.size

    @property
    def spline_phase_coeffs(self) -> np.ndarray:
        """
        The spline coefficients corresponding to the phase parameters only.
        """
        if self.has_continuous_solution:
            inds = [
                self.evolving_parameter_index(name)
                for name in self.phase_parameter_names
            ]
            return self.spline_coeffs[:, inds, :].copy()
        else:
            return None

    def evolving_parameter_index(self, name: str) -> int:
        """
        This function returns the index of an evolving parameter.

        Arguments:
            name: The name of the parameter.

        Returns:
            The index of the parameter.
        """
        return self.evolving_parameter_names.index(name)

    def get(
        self, name: str, indices: np.ndarray = None, order: int = 0
    ) -> np.ndarray | float:
        """
        Get a specific parameter (static or evolving).

        Static parameters are returned as floats, while evolving parameters
        are returned as arrays (corresponding to the adaptive time-steps of the solution).
        """

        if name in self.static_parameters:
            return self.static_parameters[name]
        elif name in self.evolving_parameter_names:
            idx = self.evolving_parameter_index(name)
            if order == 0:
                if indices is None:
                    indices = np.arange(self.npoints)
                return self.y_adaptive[idx, indices]
            else:
                return dense_output_at_indices(
                    self.spline_coeffs,
                    t=self.t_adaptive,
                    indices=indices,
                    parameter_indices=[
                        idx,
                    ],
                    order=order,
                )
        else:
            raise ValueError(
                f"Parameter {name} not found in static or evolving parameters."
            )

    def interpolate_solution(self, t_new: np.ndarray, order: int = 0) -> np.ndarray:
        """Evaluate the continuous solution at new time points.

        args:
            t_new: New time points at which to evaluate the solution.
            order: Derivative order of the spline to evaluate. Defaults to 0.

        returns:
            Evaluated spline at new time points.
        """

        if self.has_continuous_solution:
            t_new = np.atleast_1d(t_new)
            t_in_mask = (t_new >= 0.0) & (t_new <= self.t_adaptive.max())

            result = np.zeros((t_new.size, self.nparams)) + np.nan
            if np.any(t_in_mask):
                result[t_in_mask, :] = evaluate_dense_output_given_coefficients(
                    t_new[t_in_mask], self.t_adaptive, self.spline_coeffs, order=order
                )

            if self.integrate_backwards and order == 0:
                for key in self.func.phase_parameter_names:
                    ind = self.evolving_parameter_index(key)
                    result[:, ind] -= self.y_adaptive[ind, -1] + self.y_adaptive[ind, 0]

            return result.T
        else:
            # TODO: implement cubic spline interpolation as a fallback
            raise NotImplementedError(
                "No continuous solution available for interpolation yet."
            )
