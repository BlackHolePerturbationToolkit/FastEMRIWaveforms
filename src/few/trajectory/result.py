from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

from ..interpolate.piecewise import StackedCubicSplineInterpolant
from ..odeint.dopr853 import (
    dense_output_at_indices,
    evaluate_dense_output_given_coefficients,
    extend_spline_coefficients_to_final_interval,
    reverse_spline_coefficients,
    split_spline_coefficients,
)
from ..core.citations import REFERENCE
from .conversions import (
    PolarQuasiKeplerianSol,
    RadialQuasiKeplerianSol,
    boyer_lindquist_phases_to_darwin_phases,
)

if TYPE_CHECKING:
    from .models.base import InspiralPEXBase


@dataclass
class TrajectoryResult[Citable]:
    """
    Stores the result of an ODE integration in a consistent format for downstream use.
    Also provides access to continuous interpolation of the solution, if it is available.
    """

    initial_conditions: dict[str, float]
    """Dictionary of initial conditions (including parameters) used for this trajectory."""
    state_vector_labels: list[str]
    """Labels for the state vector components."""
    phase_labels: list[str]
    """Labels for the phase parameters."""
    t: np.ndarray
    """Time points corresponding to the state vector trajectory. These increase from the
    initial time for a forwards integration and decrease from it for a backwards one, so that
    the initial conditions always sit at ``t[0]``."""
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

    def get_spline_phase_coeffs(self) -> np.ndarray | None:
        """
        Get the spline coefficients corresponding to the phase parameters only.
        """
        if self.spline_coeffs is None:
            return None
        inds = [self.state_element_index(name) for name in self.phase_labels]
        spline_phase_coeffs = self.spline_coeffs[:, inds, :].copy()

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
        try:
            return self.get(label)
        except ValueError as exc:
            raise KeyError(str(exc)) from exc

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

        if label in self.state_vector_labels:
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
        elif label in self.initial_conditions:
            return_value = self.initial_conditions[label]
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

    def _get_spline_interpolant(self) -> StackedCubicSplineInterpolant:
        """Get a cubic spline interpolant for the solution as a fallback.

        If first use, this constructs the interpolant from the adaptive solution
        and caches it for subsequent calls.

        returns:
            StackedCubicSplineInterpolant for the solution.
        """
        if not hasattr(self, "_spline_interpolant"):
            self._spline_interpolant = StackedCubicSplineInterpolant(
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
            np.full_like(p, self.initial_conditions.get("chi1", 0.0)),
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
        truncate: bool = False,
    ) -> TrajectoryResult:
        """Evaluate the continuous solution at new time points.

        args:
            t_new: New time points at which to evaluate the solution.
            order: Derivative order of the spline to evaluate. Defaults to 0.
            truncate: If True, truncates the output to only include time points within the range of the original solution.
                If False, these points will contain NaNs. Defaults to False.

        returns:
            TrajectoryResult containing the interpolated solution at new time points.
        """

        if self.spline_coeffs is not None:
            t_new = np.atleast_1d(t_new)
            t_in_mask = (t_new >= self.t.min()) & (t_new <= self.t.max())

            result = np.zeros((t_new.size, self.num_state_elements)) + np.nan
            if np.any(t_in_mask):
                result[t_in_mask, :] = evaluate_dense_output_given_coefficients(
                    t_new[t_in_mask], self.t, self.spline_coeffs, order=order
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
            initial_conditions=self.initial_conditions.copy(),
            state_vector_labels=self.state_vector_labels.copy(),
            phase_labels=self.phase_labels.copy(),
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

    def new_spline_knots(self, t_new: np.ndarray) -> TrajectoryResult:
        """
        Insert additional knots t_new into the trajectory spline without changing the solution it represents. New knots that coincide with existing ones are ignored.

        Args:
            t_new: Times at which to insert new spline knots. Must be finite, one-dimensional
                and lie within the time interval spanned by ``t``.

        Returns:
            A new TrajectoryResult with the merged knots as its time array, the state vector
            evaluated at all knots, and the corresponding refined spline coefficients. Initial
            conditions, labels, ``t_max`` and event trigger locations are copied over.
        """
        if self.spline_coeffs is None:
            raise ValueError("No spline coefficients available to refine.")
        if self.t.size < 2:
            raise ValueError("At least two trajectory knots are required.")
        direction = 1 if self.t[-1] > self.t[0] else -1
        if not np.all(direction * np.diff(self.t) > 0):
            raise ValueError("Original trajectory knots must be strictly monotonic.")
        t_new = np.atleast_1d(np.asarray(t_new, dtype=float))
        if t_new.ndim != 1 or not np.all(np.isfinite(t_new)):
            raise ValueError("New spline knots must be a finite one-dimensional array.")
        if np.any((t_new < self.t.min()) | (t_new > self.t.max())):
            raise ValueError("New spline knots must lie within the trajectory interval.")

        # Remove existing knots and duplicates
        new_times = np.sort(np.setdiff1d(t_new, self.t))
        if direction < 0:
            new_times = new_times[::-1]

        interval_indices = np.searchsorted(
            direction * self.t, direction * new_times, side="right"
        ) - 1
        new_times_by_interval = np.split(
            new_times,
            np.searchsorted(interval_indices, np.arange(1, self.t.size - 1)),
        )

        fractions_by_interval = [
            (times - start) / (end - start)
            for times, start, end in zip(
                new_times_by_interval, self.t[:-1], self.t[1:]
            )
        ]

        coefficients_by_interval = [
            split_spline_coefficients(coeffs, fractions)
            if fractions.size else coeffs[None, ...].copy()
            for coeffs, fractions in zip(
                self.spline_coeffs[:-1], fractions_by_interval
            )
        ]

        new_t = np.sort(np.concatenate((self.t, new_times)))
        if direction < 0:
            new_t = new_t[::-1].copy()
        new_coeffs = np.concatenate(
            [*coefficients_by_interval, self.spline_coeffs[-1:].copy()], axis=0
        )
        if new_times.size:
            extend_spline_coefficients_to_final_interval(new_coeffs)

        original_indices = np.searchsorted(direction * new_t, direction * self.t)
        new_coeffs[original_indices, :, 0] = self.state_vector.T

        return TrajectoryResult(
            initial_conditions=deepcopy(self.initial_conditions),
            state_vector_labels=self.state_vector_labels.copy(),
            phase_labels=self.phase_labels.copy(),
            t=new_t,
            state_vector=new_coeffs[:, :, 0].T.copy(),
            t_max=self.t_max,
            event_trigger_locations=deepcopy(self.event_trigger_locations),
            spline_coeffs=new_coeffs,
        )

    def __add__(self, other: TrajectoryResult) -> TrajectoryResult:
        """
        Add two TrajectoryResults together by concatenating their trajectories in time.
        This requires that the parameters, state vector labels, and phase labels of the two TrajectoryResults are the same.
        It is assumed that the trajectories are contiguous in time (i.e. the end point of the first trajectory matches the
        start point of the second trajectory). The `t_max`
        attribute will be overwritten with that of the added `TrajectoryResult`.

        Parameters:
            other: The other TrajectoryResult to add to this one.
        Returns:
            A new TrajectoryResult containing the concatenated trajectory.
        """
        # if self.initial_conditions != other.initial_conditions:
        #     raise ValueError("Cannot add TrajectoryResults with different initial_conditions.")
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

        new_state_vector = np.concatenate(
            [self.state_vector, state_vector_to_add], axis=1
        )

        new_spline_coeffs = (
            np.concatenate([self.spline_coeffs[:-1], other.spline_coeffs], axis=0)
            if self.spline_coeffs is not None and other.spline_coeffs is not None
            else None
        )

        return TrajectoryResult(
            initial_conditions=self.initial_conditions.copy(),
            state_vector_labels=self.state_vector_labels.copy(),
            phase_labels=self.phase_labels.copy(),
            t=new_t,
            t_max=other.t_max,
            state_vector=new_state_vector,
            spline_coeffs=new_spline_coeffs,
        )

    def __call__(self, t_new: np.ndarray, order: int = 0) -> TrajectoryResult:
        """Evaluate the continuous solution at new time points.

        args:
            t_new: New time points at which to evaluate the solution.
            order: Derivative order of the spline to evaluate. Defaults to 0.

        returns:
            TrajectoryResult containing the interpolated solution at new time points.
        """
        return self.interpolate_solution(t_new, order=order)


def build_trajectory_result(
    model: "InspiralPEXBase",
    initial_conditions: dict[str, float],
    t: np.ndarray,
    state_vector: np.ndarray,
    t_max: float,
    spline_coeffs: Optional[np.ndarray] = None,
    event_trigger_locations: Optional[dict[str, list]] = None,
) -> TrajectoryResult:
    return TrajectoryResult(
        initial_conditions=initial_conditions.copy(),
        state_vector_labels=model.state_vector_labels.copy(),
        phase_labels=model.phase_labels.copy(),
        t=t,
        t_max=t_max,
        state_vector=state_vector,
        spline_coeffs=spline_coeffs,
        event_trigger_locations=event_trigger_locations,
    )


def convert_to_forwards_result(traj_result: TrajectoryResult) -> TrajectoryResult:
    """
    Convert a backwards-integration TrajectoryResult to a forwards-integration result
    by reversing the (decreasing) time array and applying the appropriate transformations to the
    state vector and spline coefficients. The converted result starts at the earliest time of the
    backwards integration and increases from there, with the original initial conditions at its
    end. Assumes the DOPR853 integrator has been used.

    Parameters:
        traj_result: The TrajectoryResult to convert.
    Returns:
        A new TrajectoryResult corresponding to a forward integration
        with the same initial conditions and parameters as the original backwards integration.
    """
    if len(traj_result) == 1:
        return traj_result

    if traj_result.t[-1] > traj_result.t[0]:
        return traj_result

    new_t = (traj_result.t[::-1] - traj_result.t[-1]).copy()
    state_vector = traj_result.state_vector[:, ::-1].copy()
    # for key in traj_result.phase_labels:
    #     idx = traj_result.state_element_index(key)
    #     state_vector[traj_result.state_element_index(key), :] -= (
    #         traj_result.state_vector[idx, -1] + traj_result.state_vector[idx, 0]
    #     )

    spline_coeffs = traj_result.spline_coeffs
    if spline_coeffs is not None:
        spline_coeffs = np.roll(spline_coeffs[::-1], axis=0, shift=-1)

        # for key in traj_result.phase_labels:
        #     idx = traj_result.state_element_index(key)
        #     # spline_coeffs[:, idx, 1::2] *= -1.0
        #     spline_coeffs[:, idx, 0] -= (
        #         traj_result.state_vector[idx, -1] + traj_result.state_vector[idx, 0]
        #     )

        spline_coeffs = reverse_spline_coefficients(spline_coeffs)

        # Update the final interval with the new continuation coefficients
        extend_spline_coefficients_to_final_interval(spline_coeffs)

    new_event_trigger_locations = dict()
    for group, locations in (traj_result.event_trigger_locations or {}).items():
        new_locations = []
        for loc in locations:
            new_loc = loc - traj_result.t[-1]
            new_locations.append(new_loc)
        new_event_trigger_locations[group] = sorted(new_locations)

    return TrajectoryResult(
        initial_conditions=traj_result.initial_conditions.copy(),
        state_vector_labels=traj_result.state_vector_labels.copy(),
        phase_labels=traj_result.phase_labels.copy(),
        t=new_t,
        t_max=traj_result.t_max,
        state_vector=state_vector,
        spline_coeffs=spline_coeffs,
        event_trigger_locations=new_event_trigger_locations,
    )
