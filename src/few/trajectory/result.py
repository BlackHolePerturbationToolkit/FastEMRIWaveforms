from dataclasses import dataclass
from typing import Optional

import numpy as np

from .dopr853 import dense_output_at_indices, evaluate_dense_output_given_coefficients
from .ode.inspiral.base import InspiralBase


@dataclass
class TrajectoryResult:
    """
    Stores the result of an ODE integration in a consistent format for downstream use.
    Also provides access to continuous interpolation of the solution, if it is available.
    """

    static_parameters: dict[str, float]
    evolving_parameter_names: list[str]
    phase_parameter_names: list[str]
    integrate_backwards: bool
    t_adaptive: np.ndarray
    y_adaptive: np.ndarray
    spline_coeffs: Optional[np.ndarray] = None
    t_dense: Optional[np.ndarray] = None
    y_dense: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.t_dense is not None or self.y_dense is not None:
            assert self.t_dense is not None and self.y_dense is not None, (
                "Both t_dense and y_dense must be provided, or neither."
            )
            assert self.t_dense.ndim == 1, "t_dense must be a 1D array."
            assert self.y_dense.ndim == 2, "y_dense must be a 2D array."
            assert self.t_dense.size == self.y_dense.shape[0], (
                "t_dense and y_dense must have compatible shapes."
            )
            assert self.y_dense.shape[1] == self.nparams, (
                f"y_dense must have shape (N, {self.nparams})."
            )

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


def build_trajectory_result(
    func: InspiralBase,
    t_adaptive: np.ndarray,
    y_adaptive: np.ndarray,
    spline_coeffs: Optional[np.ndarray] = None,
    t_dense: Optional[np.ndarray] = None,
    y_dense: Optional[np.ndarray] = None,
) -> TrajectoryResult:
    evolving_parameter_names = func.evolving_parameter_names
    static_parameters = func.static_parameters.copy()
    phase_parameter_names = func.phase_parameter_names
    integrate_backwards = func.integrate_backwards

    result = TrajectoryResult(
        static_parameters=static_parameters,
        evolving_parameter_names=evolving_parameter_names,
        phase_parameter_names=phase_parameter_names,
        integrate_backwards=integrate_backwards,
        t_adaptive=t_adaptive,
        y_adaptive=y_adaptive,
        spline_coeffs=spline_coeffs,
        t_dense=t_dense,
        y_dense=y_dense,
    )

    return result
