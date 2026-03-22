from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..summation.interpolatedmodesum import CubicSplineInterpolant
from ..utils.citations import REFERENCE
from .conversions import (
    PolarQuasiKeplerianSol,
    RadialQuasiKeplerianSol,
    boyer_lindquist_phases_to_darwin_phases,
)
from .dopr853 import dense_output_at_indices, evaluate_dense_output_given_coefficients
from .ode.base import InspiralBase


@dataclass
class TrajectoryResult[Citable]:
    """
    Stores the result of an ODE integration in a consistent format for downstream use.
    Also provides access to continuous interpolation of the solution, if it is available.
    """

    parameters: dict[str, float]
    state_vector_labels: list[str]
    phase_labels: list[str]
    integrate_backwards: bool
    t: np.ndarray
    state_vector: np.ndarray
    spline_coeffs: Optional[np.ndarray] = None

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.ANGLE_CONVERSION]

    @property
    def has_ODE_solver_solution(self) -> bool:
        """
        Whether the continuous solution output by the ODE solver is available.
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
        return self.t.size

    def __len__(self) -> int:
        return self.npoints

    @property
    def y(self) -> np.ndarray:
        """
        The state vector trajectory.
        """
        return self.state_vector

    @property
    def initial_state_vector_labels(self) -> list:
        return [lb + "0" for lb in self.state_vector_labels]

    @property
    def initial_conditions(self) -> dict:
        return {
            self.initial_state_vector_labels[k]: val
            for k, val in enumerate(self.state_vector[:, 0])
        }

    @property
    def spline_phase_coeffs(self) -> np.ndarray:
        """
        The spline coefficients corresponding to the phase parameters only.
        """
        if self.has_ODE_solver_solution:
            inds = [self.state_element_index(name) for name in self.phase_labels]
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

    def __getitem__(self, label: str) -> np.ndarray | float:
        return self.get(label)

    def __getattr__(self, label: str) -> np.ndarray | float:
        try:
            return self.get(label)
        except ValueError:
            raise AttributeError(
                f"{label} not found in parameters or state vector, and is not an attribute of the TrajectoryResult."
            )

    def get(
        self, label: str, indices: np.ndarray = None, order: int = 0
    ) -> np.ndarray | float:
        """
        Get a parameter value or state vector component trajectory from the ODE result.

        Parameters are returned as floats, while state vector components
        are returned as arrays (corresponding to the time points of the solution).
        """

        if label in self.parameters:
            return self.parameters[label]
        elif label in self.state_vector_labels:
            idx = self.state_element_index(label)
            if order == 0:
                if indices is None:
                    indices = np.arange(self.npoints)
                return self.state_vector[idx, indices]
            else:
                if self.spline_coeffs is not None:
                    return dense_output_at_indices(
                        self.spline_coeffs,
                        t=self.t,
                        indices=indices,
                        parameter_indices=[
                            idx,
                        ],
                        order=order,
                    )[:, 0]
                else:
                    if indices is None:
                        indices = np.arange(self.npoints)
                    spl = self._get_spline_interpolant()
                    if order == 0:
                        return spl.y[idx][indices]
                    elif order == 1:
                        return spl.c1[idx][indices]
                    elif order == 2:
                        return spl.c2[idx][indices]
                    elif order == 3:
                        return spl.c3[idx][indices]
                    else:
                        raise ValueError(
                            f"Unsupported derivative order {order} for spline evaluation."
                        )
        elif label in self.initial_state_vector_labels:
            return self.state_vector[self.state_element_index(label[:-1]), 0]
        else:
            raise ValueError(
                f"{label} not found in either the parameters or the state vector."
            )

    def _get_spline_interpolant(self) -> CubicSplineInterpolant:
        """Get a cubic spline interpolant for the solution as a fallback.

        If first use, this constructs the interpolant from the adaptive solution
        and caches it for subsequent calls.

        returns:
            CubicSplineInterpolant for the solution.
        """
        if not hasattr(self, "_spline_interpolant"):
            self._spline_interpolant = CubicSplineInterpolant(
                t=self.t,
                y_all=self.state_vector,
            )
        return self._spline_interpolant

    def convert_to_boyer_lindquist(self, time: np.ndarray):
        """
        Convert the Boyer-Lindquist phases in the solution to Darwin phases, and compute the Boyer-Lindquist coordinates.

        Sets the following attributes of this `TrajectoryResult`:
            - `darwin_angles`, containing (psi, chi, phi)
            - `bl_coordinates`, containing (t, r, theta, phi)
            - `cartesian_coordinates`, containing (t, x, y, z)

        Parameters:
            time: The time points at which to compute the Boyer-Lindquist coordinates and Darwin phases.
        """

        traj_new = self.interpolate_solution(time)

        (p, e, x, Phi_phi, Phi_theta, Phi_r) = (
            traj_new[self.state_element_index("p"), :],
            traj_new[self.state_element_index("e"), :],
            traj_new[self.state_element_index("x"), :],
            traj_new[self.state_element_index("Phi_phi"), :],
            traj_new[self.state_element_index("Phi_theta"), :],
            traj_new[self.state_element_index("Phi_r"), :],
        )

        psi, chi, phi = boyer_lindquist_phases_to_darwin_phases(
            np.full_like(p, self.parameters.get("a", 0.0)),
            p,
            e,
            x,
            Phi_phi,
            Phi_theta,
            Phi_r,
        )

        self.darwin_angles = np.array([psi, chi, phi])

        r = RadialQuasiKeplerianSol(
            p,
            e,
            psi,
        )

        theta = np.acos(PolarQuasiKeplerianSol(x, chi))

        self.bl_coordinates = np.array([time, r, theta, phi])

        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta)
        self.cartesian_coordinates = np.array([time, x, y, z])

    def interpolate_solution(self, t_new: np.ndarray, order: int = 0) -> np.ndarray:
        """Evaluate the continuous solution at new time points.

        args:
            t_new: New time points at which to evaluate the solution.
            order: Derivative order of the spline to evaluate. Defaults to 0.

        returns:
            Evaluated spline at new time points.
        """

        if self.has_ODE_solver_solution:
            t_new = np.atleast_1d(t_new)
            t_in_mask = (t_new >= 0.0) & (t_new <= self.t.max())

            result = np.zeros((t_new.size, self.num_state_elements)) + np.nan
            if np.any(t_in_mask):
                result[t_in_mask, :] = evaluate_dense_output_given_coefficients(
                    t_new[t_in_mask], self.t, self.spline_coeffs, order=order
                )

            if self.integrate_backwards and order == 0:
                for key in self.phase_labels:
                    ind = self.state_element_index(key)
                    result[:, ind] -= (
                        self.state_vector[ind, -1] + self.state_vector[ind, 0]
                    )

            return result.T
        else:
            spl = self._get_spline_interpolant()
            return spl(t_new, deriv_order=order)

    def __call__(self, t_new: np.ndarray, order: int = 0) -> np.ndarray:
        """Evaluate the continuous solution at new time points.

        args:
            t_new: New time points at which to evaluate the solution.
            order: Derivative order of the spline to evaluate. Defaults to 0.

        returns:
            Evaluated spline at new time points.
        """
        return self.interpolate_solution(t_new, order=order)


def build_trajectory_result(
    rhs: InspiralBase,
    t: np.ndarray,
    state_vector: np.ndarray,
    spline_coeffs: Optional[np.ndarray] = None,
) -> TrajectoryResult:
    return TrajectoryResult(
        parameters=rhs.parameters.copy(),
        state_vector_labels=rhs.state_vector_labels.copy(),
        phase_labels=rhs.phase_labels.copy(),
        integrate_backwards=rhs.integrate_backwards,
        t=t,
        state_vector=state_vector,
        spline_coeffs=spline_coeffs,
    )
