from abc import abstractmethod
from typing import Optional, Tuple

import numpy as np

from ...utils.citations import Citable


class EventGroupBase(Citable):
    """
    A group of events that can be triggered during integration.

    This class is used to define events that can be triggered during the integration of an ODE.
    Events should be grouped according to their functionality, e.g., events with trigger conditions
    that can be evaluated together efficiently.
    To define a new event group, subclass `EventGroupBase` and implement the necessary methods:

    - `distance_to_events(t, y, spline_info, integrator)`: Returns an array describing the distance to the
        location of each event in the group. Used to monitor event status and root-find to the point at which the condition
        is satisfied. If two events are satisfied under identical conditions, only the first will be triggered.
    - `action(t, y, spline_info, integrator, idx)`: Given the input time and system state, returns a new system state.
        This allows for the state to be modified at the location of event `idx`, as well as any other desired operations.
    """

    def __init__(self):
        self.trigger_locations: dict[int, list] = {
            k: [] for k in range(self.num_events)
        }

    def initialise(self, t0, y0, spline_info, integrator):
        """
        Initialise the event state. Called at the start of each integration.
        """
        self.trigger_locations = {k: [] for k in range(self.num_events)}
        self.distances_to_events = self.get_distances_to_events(
            t0, y0, spline_info, integrator, update_previous=False
        )

    @property
    def num_events(self) -> int:
        """
        The number of events in this event group. Override this property if there are multiple events.

        Returns:
            Number of events.
        """
        return 1

    @property
    def is_terminal(self) -> bool:
        """
        Whether this event group is terminal (i.e., stops the integration when triggered).

        Returns:
            True if the event group is terminal, False otherwise.
        """
        return False

    @property
    def name(self) -> str:
        """
        The name of this event group, used for identification.
        By default, returns the class name.
        """
        return self.__class__.__name__

    @abstractmethod
    def event_distance_functions(
        self, t: float, y: np.ndarray, spline_info: tuple | None, integrator: object
    ) -> float:
        """
        Returns the distance to all events at time t and position y, given integrator state.

        Args:
            t: Current time of integrator.
            y: Current position of integrator.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object, providing access to additional state variables.

        spline_info (s, dT, y_prev, spline_coeffs):
            s: Normalised time (0 to 1) in current segment, for evaluating dense output.
            dT: Length of current segment in time, for evaluating dense output derivatives.
            y_prev: Previous position of integrator, for evaluating dense output.
            spline_coeffs: Spline coefficients corresponding to the current step, for evaluating dense output.

        Returns:
            Array of distance to all events.
        """
        raise NotImplementedError

    def get_distances_to_events(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: object,
        update_previous: bool = True,
        indices: Optional[np.ndarray | int] = None,
    ) -> np.ndarray:
        """
        Compute distance to all events and cache them for sign comparisons.

        Args:
            t: Current time of integrator.
            y: Current position of integrator.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object, providing access to additional state variables.
            update_previous: If True, update the cached previous distances. Disabled when root-finding.
            indices: Optional array of event indices to compute distances for. If None, computes for all events.
        Returns:
            Array of distances to all events.
        """
        distances_to_events = np.atleast_1d(
            self.event_distance_functions(t, y, spline_info, integrator)
        )
        if indices is not None:
            distances_to_events = distances_to_events[indices]
        if update_previous:
            if indices is None:
                self.previous_distances_to_events = getattr(
                    self, "distances_to_events", distances_to_events.copy()
                )
                self.distances_to_events = distances_to_events
            else:
                self.previous_distances_to_events[indices] = getattr(
                    self, "distances_to_events", distances_to_events.copy()
                )
                self.distances_to_events[indices] = distances_to_events

        return distances_to_events

    def get_sign_changes(self) -> np.ndarray:
        """
        Determine which events have changed sign since the last distance computation.

        Returns:
            Array of indices indicating which events in this group have changed sign.
        """
        return np.where(
            (self.distances_to_events * self.previous_distances_to_events) < 0
        )[0]

    def action(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: object,
        idx: int = 0,
    ) -> Tuple[float, np.ndarray]:
        """
        The action associated with the event `idx` of the group, modifying the state
        vector. The user should implement this method when defining a new event group.
        Terminal events cannot modify the state vector.

        Args:
            t: Time.
            y: Integrator state at event trigger.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object, providing access to additional state variables.
            idx: Index of the event in the group to apply. If None, uses the first event.

        spline_info (s, dT, y_prev, spline_coeffs):
            s: Normalised time (0 to 1) in current segment, for evaluating dense output.
            dT: Length of current segment in time, for evaluating dense output derivatives.
            y_prev: Previous position of integrator, for evaluating dense output.
            spline_coeffs: Spline coefficients corresponding to the current step, for evaluating dense output.

        Returns:
            new state vector
        """
        return y

    def apply_action(
        self,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        integrator: object,
        idx: int = 0,
    ) -> Tuple[float, np.ndarray]:
        """
        Apply the action of the event, storing the state at the event in
        `self.trigger_locations`.

        Args:
            t: Time.
            y: Integrator state at event trigger.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object, providing access to additional state variables.
            **kwargs: Additional keyword arguments for the action method, for flexibility.

        Returns:
            (new time, new position)
        """
        y = self.action(t, y, spline_info, integrator, idx=idx)
        self.trigger_locations[idx].append([t.copy(), y.copy()])
        return y
