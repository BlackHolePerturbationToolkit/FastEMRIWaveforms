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

    parameters: dict[str, float]
    state_vector_labels: list[str]
    phase_labels: list[str]
    integrate_backwards: bool
    t_adaptive: np.ndarray
    state_vector_adaptive: np.ndarray
    spline_coeffs: Optional[np.ndarray] = None
    t_dense: Optional[np.ndarray] = None
    state_vector_dense: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.t_dense is not None or self.state_vector_dense is not None:
            assert self.t_dense is not None and self.state_vector_dense is not None, (
                "Both t_dense and state_vector_dense must be provided, or neither."
            )
            assert self.t_dense.ndim == 1, "t_dense must be a 1D array."
            assert self.state_vector_dense.ndim == 2, (
                "state_vector_dense must be a 2D array."
            )
            assert self.t_dense.size == self.state_vector_dense.shape[0], (
                "t_dense and state_vector_dense must have compatible shapes."
            )
            assert self.state_vector_dense.shape[1] == self.num_state_elements, (
                f"state_vector_dense must have shape (N, {self.num_state_elements})."
            )

    @property
    def has_continuous_solution(self) -> bool:
        """
        Whether a continuous solution is available.
        """
        return self.spline_coeffs is not None

    @property
    def num_state_elements(self) -> int:
        """
        The number of state vector components.
        """
        return len(self.state_vector_labels)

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

    def state_element_index(self, label: str) -> int:
        """
        This function returns the index of a state vector component.

        Arguments:
            label: The label of the state vector component.

        Returns:
            The index of the state vector component.
        """
        return self.state_vector_labels.index(label)

    def get(
        self, label: str, indices: np.ndarray = None, order: int = 0
    ) -> np.ndarray | float:
        """
        Get a parameter value or state vector component trajectory from the ODE result.

        Parameters are returned as floats, while state vector components
        are returned as arrays (corresponding to the adaptive time-steps of the solution).
        """

        if label in self.parameters:
            return self.parameters[label]
        elif label in self.state_vector_labels:
            idx = self.state_element_index(label)
            if order == 0:
                if indices is None:
                    indices = np.arange(self.npoints)
                return self.state_vector_adaptive[idx, indices]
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
                f"{label} not found in either the parameters or the state vector."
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

            result = np.zeros((t_new.size, self.num_state_elements)) + np.nan
            if np.any(t_in_mask):
                result[t_in_mask, :] = evaluate_dense_output_given_coefficients(
                    t_new[t_in_mask], self.t_adaptive, self.spline_coeffs, order=order
                )

            if self.integrate_backwards and order == 0:
                for key in self.func.phase_parameter_names:
                    ind = self.evolving_parameter_index(key)
                    result[:, ind] -= (
                        self.state_vector_adaptive[ind, -1]
                        + self.state_vector_adaptive[ind, 0]
                    )

            return result.T
        else:
            # TODO: implement cubic spline interpolation as a fallback
            raise NotImplementedError(
                "No continuous solution available for interpolation yet."
            )


def build_trajectory_result(
    func: InspiralBase,
    t_adaptive: np.ndarray,
    state_vector_adaptive: np.ndarray,
    spline_coeffs: Optional[np.ndarray] = None,
    t_dense: Optional[np.ndarray] = None,
    state_vector_dense: Optional[np.ndarray] = None,
) -> TrajectoryResult:
    return TrajectoryResult(
        parameters=func.parameters.copy(),
        state_vector_labels=func.state_vector_labels,
        phase_labels=func.phase_labels,
        integrate_backwards=func.integrate_backwards,
        t_adaptive=t_adaptive,
        state_vector_adaptive=state_vector_adaptive,
        spline_coeffs=spline_coeffs,
        t_dense=t_dense,
        state_vector_dense=state_vector_dense,
    )
