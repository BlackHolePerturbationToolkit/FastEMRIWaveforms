from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

from ..summation.interpolant import CubicSplineInterpolant
from ..utils.citations import REFERENCE
from .conversions import (
    PolarQuasiKeplerianSol,
    RadialQuasiKeplerianSol,
    boyer_lindquist_phases_to_darwin_phases,
)
from .dopr853 import (
    dense_output_at_indices,
    evaluate_dense_output_given_coefficients,
    extend_spline_coefficients_to_final_interval,
)

if TYPE_CHECKING:
    from .ode.base import InspiralBase


@dataclass
class TrajectoryResult[Citable]:
    """
    Stores the result of an ODE integration in a consistent format for downstream use.
    Also provides access to continuous interpolation of the solution, if it is available.
    """

    parameters: dict[str, float]
    """Dictionary of parameters used for this trajectory."""
    state_vector_labels: list[str]
    """Labels for the state vector components."""
    phase_labels: list[str]
    """Labels for the phase parameters."""
    integrate_backwards: bool
    """Whether this trajectory was integrated backwards in time."""
    t: np.ndarray
    """Time points corresponding to the state vector trajectory."""
    state_vector: np.ndarray
    """State vector should be in the format (n_state_elements, n_time_points)."""
    t_max: float
    """Maximum duration of the trajectory in seconds."""
    event_trigger_locations: Optional[dict[str, list]] = None
    """Dictionary of event trigger locations for each event group."""
    spline_coeffs: Optional[np.ndarray[tuple[int, int, int], np.dtype[np.float64]]] = (
        None
    )
    """Spline coefficients for the continuous solution, if available. Should be in the format output by the DOP853 integrator."""

    def __post_init__(self):
        self.darwin_angles: Optional[np.ndarray] = None
        """Array containing the Darwin angles (psi, chi, phi) if the `convert_to_boyer_lindquist` method has been called."""
        self.bl_coordinates: Optional[np.ndarray] = None
        """Array containing the Boyer-Lindquist coordinates (t, r, theta, phi) if the `convert_to_boyer_lindquist` method has been called."""
        self.cartesian_coordinates: Optional[np.ndarray] = None
        """Array containing the Cartesian coordinates (t, x, y, z) if the `convert_to_boyer_lindquist` method has been called."""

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

    def get_spline_phase_coeffs(
        self, backwards_phase_correction: bool = True
    ) -> np.ndarray | None:
        """
        Get the spline coefficients corresponding to the phase parameters only.

        Parameters:
            backwards_phase_correction: If True, and this trajectory was integrated backwards in time,
            shifts the spline coefficients such that the interpolated solution is
            consistent with a forward integration from the termination point given the same
            initial phases. Defaults to True.
        """
        if self.spline_coeffs is None:
            return None
        inds = [self.state_element_index(name) for name in self.phase_labels]
        spline_phase_coeffs = self.spline_coeffs[:, inds, :].copy()

        if backwards_phase_correction and self.integrate_backwards:
            spline_phase_coeffs[:, :, 0] -= (
                self.state_vector[inds, -1] + self.state_vector[inds, 0]
            )[:, None]

        return spline_phase_coeffs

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
        self,
        label: str,
        indices: Optional[np.ndarray[tuple[int], np.dtype[np.int64]]] = None,
        order: int = 0,
        default: Optional[float | np.ndarray[tuple[int], np.dtype[np.float64]]] = None,
        cast_to_npoint_array: bool = False,
    ) -> np.ndarray | float:
        """
        Get a parameter value or state vector component trajectory from the ODE result.

        Parameters are returned as floats, while state vector components
        are returned as arrays (corresponding to the time points of the solution).

        Arguments:
            label: The label of the parameter or state vector component to retrieve, or "t" for the time vector.
            indices: Optional array of time point indices to retrieve for state vector components. If None, retrieves all time points.
            order: Derivative order to evaluate for state vector components. Defaults to 0 (i.e. the state vector itself).
            default: Default value to return if label is not found in either parameters or state vector. If None, raises ValueError if label is not found.
            cast_to_npoint_array: If True and the retrieved value is a scalar, cast it to an array of shape (npoints,) with the same value at each time point.
        """
        if label == "t":
            return self.t

        if label in self.parameters:
            return_value = self.parameters[label]
        elif label in self.state_vector_labels:
            idx = self.state_element_index(label)
            if order == 0:
                if indices is None:
                    indices = np.arange(self.npoints)
                return_value = self.state_vector[idx, indices]
            else:
                if self.spline_coeffs is not None:
                    return_value = dense_output_at_indices(
                        self.spline_coeffs,
                        t=self.t,
                        indices=indices,
                        parameter_indices=idx,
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
            return_value = self.state_vector[self.state_element_index(label[:-1]), 0]
        else:
            if default is not None:
                return_value = default
            else:
                raise ValueError(
                    f"{label} not found in either the parameters or the state vector."
                )

        if cast_to_npoint_array and np.isscalar(return_value):
            return_value = np.full(self.npoints, return_value)

        return return_value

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

        This function assumes that the trajectory model uses quasi-Keplerian variables (p, e, x) and associated phases (Phi_phi, Phi_theta, Phi_r),
        which are then converted to Boyer-Lindquist coordinates and Darwin phases. If the trajectory model does not use these variables, this function will not work correctly.

        Sets the following attributes of this `TrajectoryResult`:
            - `darwin_angles`, containing (psi, chi, phi)
            - `bl_coordinates`, containing (t, r, theta, phi)
            - `cartesian_coordinates`, containing (t, x, y, z)

        Parameters:
            time: The time points at which to compute the Boyer-Lindquist coordinates and Darwin phases.
        """

        traj_new = self.interpolate_solution(time)

        p = traj_new.p
        e = traj_new.get("e", default=0.0, cast_to_npoint_array=True)
        x = traj_new.get("x", default=1.0, cast_to_npoint_array=True)
        Phi_phi = traj_new.Phi_phi
        Phi_theta = traj_new.get("Phi_theta", default=0.0, cast_to_npoint_array=True)
        Phi_r = traj_new.get("Phi_r", default=0.0, cast_to_npoint_array=True)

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

    def interpolate_solution(
        self,
        t_new: np.ndarray,
        order: int = 0,
        backwards_phase_correction: bool = True,
        truncate: bool = True,
    ) -> TrajectoryResult:
        """Evaluate the continuous solution at new time points.

        args:
            t_new: New time points at which to evaluate the solution.
            order: Derivative order of the spline to evaluate. Defaults to 0.
            backwards_phase_correction: If True, shifts the phase parameters
            if this trajectory was integrated backwards in time such that the interpolated solution is
            consistent with a forward integration from the termination point given the same
            initial phases. Only applies for `order=0`. Defaults to True.
            truncate: If True, truncates the output to only include time points within the range of the original solution.
                If False, these points will contain NaNs. Defaults to True.

        returns:
            TrajectoryResult containing the interpolated solution at new time points.
        """

        if self.spline_coeffs is not None:
            t_new = np.atleast_1d(t_new)
            t_in_mask = (t_new >= 0.0) & (t_new <= self.t.max())

            result = np.zeros((t_new.size, self.num_state_elements)) + np.nan
            if np.any(t_in_mask):
                result[t_in_mask, :] = evaluate_dense_output_given_coefficients(
                    t_new[t_in_mask], self.t, self.spline_coeffs, order=order
                )

            if backwards_phase_correction and self.integrate_backwards and order == 0:
                for key in self.phase_labels:
                    ind = self.state_element_index(key)
                    result[:, ind] -= (
                        self.state_vector[ind, -1] + self.state_vector[ind, 0]
                    )

            new_traj = result.T
        else:
            spl = self._get_spline_interpolant()
            new_traj = spl(t_new, deriv_order=order)

        if truncate:
            valid_mask = (t_new >= self.t.min()) & (t_new <= self.t.max())
            t_new = t_new[valid_mask]
            new_traj = new_traj[:, valid_mask]

        return TrajectoryResult(
            parameters=self.parameters.copy(),
            state_vector_labels=self.state_vector_labels.copy(),
            phase_labels=self.phase_labels.copy(),
            integrate_backwards=self.integrate_backwards,
            t=t_new,
            state_vector=new_traj,
            t_max=self.t_max,
        )

    def to_forwards_result(self) -> TrajectoryResult:
        """
        Convert a backwards-integration TrajectoryResult to a forwards-integration result
        by reversing the time array and applying the appropriate transformations to the state vector and spline coefficients.
        Assumes the DOPR853 integrator has been used.

        Returns:
            A new TrajectoryResult corresponding to a forward integration
            with the same initial conditions and parameters as the original backwards integration.
        """
        return convert_to_forwards_result(self)

    def get_spline_coefficients_for_labels(self, labels: list[str]) -> np.ndarray:
        """
        Returns spline coefficients for the specified labels, padding with zeroes for any labels that are not
        defined in the state vector for this result.

        Arguments:
            labels: List of state vector labels for which to retrieve spline coefficients.
            If a label is not found in the state vector, the returned coefficients for that label will be zero.
        """
        if self.spline_coeffs is None:
            raise ValueError(
                "No spline coefficients available for this TrajectoryResult."
            )

        coeffs = np.zeros(
            (self.spline_coeffs.shape[0], len(labels), self.spline_coeffs.shape[2])
        )

        for i, label in enumerate(labels):
            if label in self.state_vector_labels:
                idx = self.state_element_index(label)
                coeffs[:, i, :] = self.spline_coeffs[:, idx, :]

        return coeffs

    def __add__(self, other: TrajectoryResult) -> TrajectoryResult:
        """
        Add two TrajectoryResults together by concatenating their trajectories in time.
        This requires that the parameters, state vector labels, and phase labels of the two TrajectoryResults are the same.
        It is assumed that the trajectories are contiguous in time (i.e. the end point of the first trajectory matches the
        start point of the second trajectory). Phase variables will accumulate across the two trajectories,
        and non-phase state vector components will be continuous across the two trajectories. The `t_max`
        attribute will be overwritten with that of the added `TrajectoryResult`.

        Parameters:
            other: The other TrajectoryResult to add to this one.
        Returns:
            A new TrajectoryResult containing the concatenated trajectory.
        """

        # do not compare initial conditions here
        current_pars = {
            key: self.parameters[key] for key in self.parameters if key[-1] != "0"
        }
        other_pars = {
            key: other.parameters[key] for key in other.parameters if key[-1] != "0"
        }

        if current_pars != other_pars:
            raise ValueError("Cannot add TrajectoryResults with different parameters.")
        if self.state_vector_labels != other.state_vector_labels:
            raise ValueError(
                "Cannot add TrajectoryResults with different state vector labels."
            )
        if self.phase_labels != other.phase_labels:
            raise ValueError(
                "Cannot add TrajectoryResults with different phase labels."
            )

        new_t = np.concatenate([self.t, self.t[-1] + other.t[1:]])
        state_vector_to_add = other.state_vector[:, 1:].copy()

        for key in self.phase_labels:
            idx = self.state_element_index(key)
            state_vector_to_add[idx, :] += self.state_vector[idx, -1]

        new_state_vector = np.concatenate(
            [self.state_vector, state_vector_to_add], axis=1
        )

        return TrajectoryResult(
            parameters=self.parameters.copy(),
            state_vector_labels=self.state_vector_labels.copy(),
            phase_labels=self.phase_labels.copy(),
            integrate_backwards=self.integrate_backwards,
            t=new_t,
            t_max=other.t_max,
            state_vector=new_state_vector,
        )

    def __call__(
        self, t_new: np.ndarray, order: int = 0, backwards_phase_correction: bool = True
    ) -> TrajectoryResult:
        """Evaluate the continuous solution at new time points.

        args:
            t_new: New time points at which to evaluate the solution.
            order: Derivative order of the spline to evaluate. Defaults to 0.
            backwards_phase_correction: If True, shifts the phase parameters
            if this trajectory was integrated backwards in time such that the interpolated solution is
            consistent with a forward integration from the termination point given the same
            initial phases. Only applies for `order=0`. Defaults to True.

        returns:
            TrajectoryResult containing the interpolated solution at new time points.
        """
        return self.interpolate_solution(
            t_new, order=order, backwards_phase_correction=backwards_phase_correction
        )


def build_trajectory_result(
    rhs: "InspiralBase",
    t: np.ndarray,
    state_vector: np.ndarray,
    t_max: float,
    spline_coeffs: Optional[np.ndarray] = None,
    event_trigger_locations: Optional[dict[str, list]] = None,
) -> TrajectoryResult:
    return TrajectoryResult(
        parameters=rhs.parameters.copy(),
        state_vector_labels=rhs.state_vector_labels.copy(),
        phase_labels=rhs.phase_labels.copy(),
        integrate_backwards=rhs.integrate_backwards,
        t=t,
        t_max=t_max,
        state_vector=state_vector,
        spline_coeffs=spline_coeffs,
        event_trigger_locations=event_trigger_locations,
    )


def convert_to_forwards_result(traj_result: TrajectoryResult) -> TrajectoryResult:
    """
    Convert a backwards-integration TrajectoryResult to a forwards-integration result
    by reversing the time array and applying the appropriate transformations to the state vector and spline coefficients.
    Assumes the DOPR853 integrator has been used.

    Parameters:
        traj_result: The TrajectoryResult to convert.
    Returns:
        A new TrajectoryResult corresponding to a forward integration
        with the same initial conditions and parameters as the original backwards integration.
    """
    if not traj_result.integrate_backwards:
        return traj_result

    new_t = (traj_result.t[-1] - traj_result.t[::-1]).copy()
    state_vector = traj_result.state_vector[:, ::-1].copy()
    for key in traj_result.phase_labels:
        idx = traj_result.state_element_index(key)
        state_vector[traj_result.state_element_index(key), :] -= (
            traj_result.state_vector[idx, -1] + traj_result.state_vector[idx, 0]
        )

    spline_coeffs = traj_result.spline_coeffs
    if spline_coeffs is not None:
        spline_coeffs = np.roll(spline_coeffs[::-1], axis=0, shift=-1)

        for key in traj_result.phase_labels:
            idx = traj_result.state_element_index(key)
            # spline_coeffs[:, idx, 1::2] *= -1.0
            spline_coeffs[:, idx, 0] -= (
                traj_result.state_vector[idx, -1] + traj_result.state_vector[idx, 0]
            )

        new_spline_coeffs = (
            spline_coeffs.copy()
        )  # np.roll(spline_coeffs.copy(), axis=0, shift=10)
        new_spline_coeffs[:, :, 0] = spline_coeffs[:, :, 0] + spline_coeffs[:, :, 1]
        new_spline_coeffs[:, :, 1] = -spline_coeffs[:, :, 1]
        new_spline_coeffs[:, :, 2] = spline_coeffs[:, :, 2] + spline_coeffs[:, :, 3]
        new_spline_coeffs[:, :, 3] = -spline_coeffs[:, :, 3]
        new_spline_coeffs[:, :, 4] = spline_coeffs[:, :, 4] + spline_coeffs[:, :, 5]
        new_spline_coeffs[:, :, 5] = -spline_coeffs[:, :, 5]
        new_spline_coeffs[:, :, 6] = spline_coeffs[:, :, 6] + spline_coeffs[:, :, 7]
        new_spline_coeffs[:, :, 7] = -spline_coeffs[:, :, 7]
        spline_coeffs = new_spline_coeffs

        # Update the final interval with the new continuation coefficients
        extend_spline_coefficients_to_final_interval(spline_coeffs)

    new_event_trigger_locations = dict()
    for group, locations in (traj_result.event_trigger_locations or {}).items():
        new_locations = []
        for loc in locations:
            new_loc = traj_result.t[-1] - loc
            new_locations.append(new_loc)
        new_event_trigger_locations[group] = sorted(new_locations)

    return TrajectoryResult(
        parameters=traj_result.parameters.copy(),
        state_vector_labels=traj_result.state_vector_labels.copy(),
        phase_labels=traj_result.phase_labels.copy(),
        integrate_backwards=False,
        t=new_t,
        t_max=traj_result.t_max,
        state_vector=state_vector,
        spline_coeffs=spline_coeffs,
        event_trigger_locations=new_event_trigger_locations,
    )
