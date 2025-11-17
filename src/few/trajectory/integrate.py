from __future__ import annotations

from abc import abstractmethod
from typing import Optional, Tuple, Type

import numpy as np
from scipy.optimize import brentq

from ..utils.baseclasses import Citable

# Python imports
from ..utils.globals import get_logger
from .dopr853 import (
    DOPR853,
    evaluate_single_dense_output_given_coefficients,
    rescale_spline_coefficients_to_new_interval,
)
from .ode import _STOCK_TRAJECTORY_OPTIONS
from .ode.base import ODEBase

INNER_THRESHOLD = 1e-10
PERCENT_STEP = 0.25
MAX_ITER = 1000


def digest_func(func):
    if isinstance(func, str):
        try:
            func = _STOCK_TRAJECTORY_OPTIONS[func]
        except KeyError:
            raise ValueError(f"The trajectory function {func} could not be found.")
    return func


class Integrate:
    """
    Interface to DOPR853 integrator for ODEs.

    This class provides an interface to a (soon-to-be) vectorised
    DOPR853 integrator for ODEs. It is designed to integrate ODEs
    defined according to the `few.trajectory.ode` class structure.

    Args:
        func: ODE base function to integrate.
        events: List of events to trigger during integration.
            Each event should be a subclass of `EventBase` and implement the
            `distance_to_boundary` and `action` methods. See the
            tutorials for more details on how to implement events.
        buffer_length: Initial buffer length for integration. Will adjust itself
            in increments of `buffer_length` if needed.
        max_iter: Maximum number of iterations for the integrator.
        **kwargs: Keyword arguments for the ODE function, ``func``.
    """

    def __init__(
        self,
        func: Type[ODEBase],
        events: Optional[list] = None,
        buffer_length: int = 10000,
        max_iter: Optional[int] = None,
        **kwargs,
    ):
        get_logger().debug(
            "Initializing integrator with func=%s, downsample=%s, buffer_length=%s",
            func,
            buffer_length,
        )
        self.buffer_length = buffer_length

        func = digest_func(func)

        self.base_func = func

        # load func
        self.func = func(**kwargs)

        self.dopr = DOPR853(
            self._dopr_ode_wrap,
            stopping_criterion=None,  # stopping_criterion,
            tmax=1e9,
            max_step=1e6,
        )

        if max_iter is None:
            self.max_iter = buffer_length
        else:
            self.max_iter = max_iter

        self.events = events

        self.status = None

    def _dopr_ode_wrap(self, t, y, ydot, additionalArgs):
        self.func(y[:, 0], out=ydot[:, 0])
        return ydot

    def take_step(
        self, t: float, h: float, y: np.ndarray
    ) -> Tuple[float, float, np.ndarray]:
        """Take a step of the integrator.

        Args:
            t: Time.
            h: Step size.
            y: Current position of integrator.

        Returns:
            (new time, new step size, new position)

        """
        return self.dopr.take_step_single(t, h, y, self.tmax, None)

    def log_failed_step(self, lastError: Exception):
        """Add to and check failed step count.

        Raises:
            ValueError: Too many failed tries.

        """
        # check for number of tries to fix this
        self.bad_num += 1
        self.bad_num_total += 1
        self.last_error = lastError
        if self.bad_num >= 100:
            raise self.last_error

    def tune_initial_step_size(self, t0: float, y0: np.ndarray, h_max: float) -> float:
        """Tune the initial step size of the integrator if using adaptive stepping.

        Adapted from scipy.integrate._ivp.common.select_initial_step

        Args:
            t0: Initial time.
            y0: Initial state.
            h_max: Largest step size permitted.

        Returns:
            Initial step size.

        """

        # Initialize step size based on the problem's scale
        scale = self.dopr.abstol

        f0 = self.func(y0)
        interval_length = self.tmax - t0

        d0 = np.linalg.norm(y0 / scale) / self.nparams**0.5
        d1 = np.linalg.norm(f0 / scale) / self.nparams**0.5

        if d0 < 1e-5 or d1 < 1e-5:
            h0 = 1e-6
        else:
            h0 = 0.01 * d0 / d1

        h0 = min(h0, interval_length)

        y1 = y0 + h0 * f0

        # It is possible for the trajectory to have already stepped past any boundaries, leading to error
        # In this case it is hard to determine a good step size, so we just return the first estimate for h0
        try:
            f1 = self.func(y1)
        except ValueError:
            return h0

        d2 = np.linalg.norm((f1 - f0) / scale) / h0 / self.nparams**0.5

        if d1 <= 1e-15 and d2 <= 1e-15:
            h1 = max(1e-6, h0 * 1e-3)
        else:
            h1 = (0.01 / max(d1, d2)) ** (1 / 8)

        return min(100 * h0, h1, interval_length, h_max)

    def integrate(self, t0: float, y0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Integrate from (t0, y0).

        Args:
            t0: Initial time.
            y0: Initial position.

        Returns:
            (Time array, Position array).


        """

        # store initial values
        t = t_prev = t0
        h = self.h_init

        y_prev = y0.copy()
        y = y0.copy()

        # add the first point
        self.save_point(t0, y)

        # run
        niter = 0
        while True:
            if niter > self.max_iter:
                raise ValueError("Integration did not converge within max_iter.")

            try:
                # take a step
                t_old = t
                h_old = np.minimum(h, self.max_step_size)
                y_old = y.copy()
                status, t, h = self.take_step(t_old, h_old, y)

            except ValueError as e:
                t = t_prev
                y[:] = y_prev[:]
                h = h_old / 2
                self.log_failed_step(e)
                continue

            if not status:  # the step failed, but we retain the step size as this is the estimate for the next attempt
                self.log_failed_step(ValueError)
                continue

            if not self.dense_stepping:
                # prepare output spline information
                spline_info = self.dopr.prep_evaluate_single(
                    t_old, y_old, h_old, t, y, None
                )
            else:
                spline_info = None

            # if it made it here, reset bad num
            self.bad_num = 0

            # action check allows user to add adjustments easily
            t, y, spline_info = self.action_function(t, y, spline_info)

            # stop check determines when to stop the integration
            stop_check = self.stop_integrate_check(t, y)

            if stop_check:
                if not self.dense_stepping:
                    self.spline_cache[self.integrator_step - 1, :, 1:] = spline_info.T
                    self.t_cache[self.integrator_step] = t

                # go back to last values
                y[:] = y_prev[:]
                t = t_prev
                break

            # for adaptive stepping, the last point in the trajectory will be at t = tmax
            if t > self.tmax:
                if not self.dense_stepping:
                    self.spline_cache[self.integrator_step - 1, :, 1:] = spline_info.T
                    self.t_cache[self.integrator_step] = t
                break

            # We did not stop or cross tmax, so save the point
            self.save_point(t, y, spline_output=spline_info)  # adds time in seconds

            t_prev = t
            y_prev[:] = y[:]

            niter += 1

        self.finishing_function(t, y)

    def _event_distance_wrap(
        self,
        t: float,
        event: object,
        dT: float,
        t_prev: float,
        y_prev: np.ndarray,
        coeffs: np.ndarray,
    ) -> float:
        """Wrapper for event distance function to be used by a root-finder."""
        s = (t - t_prev) / dT  # rescale factor for spline coefficients
        y = evaluate_single_dense_output_given_coefficients(s, y_prev, coeffs)
        spline_info = (s, dT, y_prev, coeffs)
        return event.distance_to_boundary(t, y, spline_info, self)

    def action_function(
        self, t: float, y: np.ndarray, spline_info: Optional[np.ndarray]
    ) -> None:
        """Act on the integrator.

            This function implements events that can be triggered during integration
            but do not terminate it. For example, events can be used to log the
            current position of the integrator, or to update some internal state
            corresponding to a step-wise discontinuous function.

        Args:
            t: Integration time.
            y: Current system state.
            spline_info: Spline coefficients corresponding to the taken step. Can be None in the case of
                dense stepping.
        """

        if self.events is not None:
            if self.distances_to_event_surfaces is None:
                t_prev = self.t[0]
                y_prev = self.y[:, 0]

                self.distances_to_event_surfaces = np.array(
                    [
                        ev.distance_to_boundary(
                            t_prev, y, (0, t - t_prev, y_prev, spline_info), self
                        )
                        for ev in self.events
                    ]
                )
            else:
                t_prev = self.t[-1]
                y_prev = self.y[:, -1]

            new_distances_to_event_surfaces = np.array(
                [
                    ev.distance_to_boundary(
                        t, y, (1, t - t_prev, y_prev, spline_info), self
                    )
                    for ev in self.events
                ]
            )
            crossings = (
                new_distances_to_event_surfaces * self.distances_to_event_surfaces
            ) < 0  # sign change
            if np.any(crossings):
                crossings_inds = np.where(crossings)[0]
                crossed_events = [self.events[ii] for ii in crossings_inds]

                t_prev = self.t[-1]
                dT = t - t_prev
                y_prev = self.y[:, -1]
                # compute the crossing times for all events
                t_surfs = [
                    brentq(
                        self._event_distance_wrap,  # the event distance function
                        t_prev,
                        t,
                        args=(ev, dT, t_prev, y_prev, spline_info),
                        maxiter=MAX_ITER,
                        xtol=INNER_THRESHOLD,
                        rtol=1e-13,
                        disp=True,
                    )
                    for ev in crossed_events
                ]

                event_idx = np.argmin(t_surfs)
                t_surf = t_surfs[event_idx]
                s_surf = (
                    t_surf - t_prev
                ) / dT  # rescale factor for spline coefficients

                y_surf = evaluate_single_dense_output_given_coefficients(
                    s_surf, y_prev, spline_info
                )

                event_to_call = crossed_events[
                    event_idx
                ]  # the soonest event should be applied
                # TODO generally sort out going backwards with this setup (not too difficult)

                t, y = event_to_call.action(
                    t_surf, y_surf, (s_surf, dT, y_prev, spline_info), self
                )

                # update the spline info
                if spline_info is not None:
                    if t != t_surf:
                        s_surf = (t - t_prev) / dT  # update s_surf if needed

                    # rescale the spline info to the new time interval
                    spline_info = rescale_spline_coefficients_to_new_interval(
                        spline_info.T, s_surf
                    ).T

                # set the distance here to zero
                new_distances_to_event_surfaces[crossings_inds[event_idx]] = 0.0

            self.distances_to_event_surfaces = new_distances_to_event_surfaces

        return t, y, spline_info

    def initialize_integrator(
        self,
        t0,
        y0,
        err: float = 1e-11,
        DENSE_STEPPING: bool = False,
        integrate_backwards: bool = False,
        max_step_size: Optional[float] = None,
        **kwargs,
    ):
        """Setup the integrator.

        Args:
            err: Absolute tolerance of the integrator.
            DENSE_STEPPING: If ``True``, use fixed stepping.
            integrate_backwards: If ``True``, integrate backwards.
            **kwargs: For future interoperability.

        """
        self.dopr.abstol = err
        self.dopr.fix_step = DENSE_STEPPING
        self.integrate_backwards = integrate_backwards
        self.func.integrate_backwards = integrate_backwards

        if max_step_size is None:
            self.max_step_size = lambda y: np.inf
        else:
            self.max_step_size = max_step_size

        self.dopr.previous_step_rejected = np.zeros(1, dtype=bool)

        self.t_cache = np.zeros((self.buffer_length,))
        self.spline_cache = np.zeros((self.buffer_length, self.nparams, 8))

        self.integrator_step = 0
        self.bad_num = 0
        self.bad_num_total = 0

        if not self.dense_stepping:
            # we do not allow an initial step larger than ~10% of the interval to ensure there are a few steps taken
            # this is necessary for later in waveform generation (computing cubic splines).
            self.h_init = self.tune_initial_step_size(
                t0, y0, min(self.max_step_size, self.tmax / 10)
            )
        else:
            self.h_init = self.dt

        self.stopping_distance_func = (
            self.func.distance_to_reverse_boundary
            if self.integrate_backwards
            else self.func.distance_to_forward_boundary
        )
        self.status = None

        # # reset events and distance tracking
        if self.events is not None:
            [ev.reset() for ev in self.events]
            self.distances_to_event_surfaces = None

    @property
    def tolerance(self) -> float:
        """Absolute tolerance of the integrator."""
        return self.dopr.abstol

    @property
    def dense_stepping(self) -> bool:
        """If ``True``, trajectory is using fixed stepping."""
        return self.dopr.fix_step

    @property
    def npoints(self) -> int:
        """Number of points in the trajectory."""
        return self.integrator_step

    @property
    def spline_coeffs(self) -> np.ndarray:
        """Dense output spline coefficients."""
        return self.spline_cache[: self.integrator_step - 1]

    @property
    def y(self) -> np.ndarray:
        """ODE solution values."""
        return self.spline_cache[: self.integrator_step, :, 0].T

    @property
    def t(self) -> np.ndarray:
        """ODE solution times."""
        return self.t_cache[: self.integrator_step]

    def save_point(
        self, t: float, y: np.ndarray, spline_output: Optional[np.ndarray] = None
    ) -> None:
        """Save point in trajectory array.

        Args:
            t: Time.
            y: Current position of integrator.
            spline_output: Spline coefficients from the backend.

        """
        self.t_cache[self.integrator_step] = t
        self.spline_cache[self.integrator_step, :, 0] = y

        if spline_output is not None:
            assert self.integrator_step >= 0
            self.spline_cache[self.integrator_step - 1, :, 1:] = spline_output.T

        self.integrator_step += 1
        if self.integrator_step >= self.buffer_length:
            # increase by 100
            buffer_increment = 100
            get_logger().debug(
                "trajectory buffer full [size: %d], increasing by %d",
                self.buffer_length,
                buffer_increment,
            )

            self.t_cache = np.concatenate(
                [self.t_cache, np.zeros(buffer_increment)], axis=0
            )
            self.spline_cache = np.concatenate(
                [
                    self.spline_cache,
                    np.zeros((buffer_increment, self.spline_cache.shape[1], 8)),
                ],
                axis=0,
            )

            self.buffer_length += buffer_increment

    def eval_integrator_spline(self, t_new: np.ndarray, order: int = 0) -> np.ndarray:
        """Evaluate integration at new time array.

        Args:
            t_new: New time array.
            order: Order of derivative to evaluate. Defaults to 0.

        Returns:
            New trajectory.

        """
        t_old = self.t
        t_new = np.asarray(t_new)
        t_in_mask = (t_new >= 0.0) & (t_new <= t_old.max())

        result = np.zeros((t_new.size, self.nparams)) + np.nan
        if np.any(t_in_mask):
            result[t_in_mask, :] = self.dopr.eval(
                t_new[t_in_mask], t_old, self.spline_coeffs, order=order
            )
        return result

    def stop_integrate_check(self, t: float, y: np.ndarray) -> bool:
        """Stop integration when either the forward or reverse
            stopping distance becomes negative.
        Args:
            t: Time.
            y: Current position of integrator.

        Returns:
            ``True`` if integration should be stopped. ``False`` otherwise.

        """
        return self.stopping_distance_func(y) <= 0

    def _rootfind_inner_func(self, t_step):
        """
        Evaluates the distance from the boundary at t=t_step.
        Also caches the state of the system as self._y_inner_cache.
        """
        self._y_inner_cache = self.eval_integrator_spline(t_step)[0]
        return self.stopping_distance_func(self._y_inner_cache)

    def finishing_function(self, t: float, y: np.ndarray):
        """
        This function is called when the integrator has finished due to reaching a stopping condition. The
        function identifies the stopping condition and places the final point at the stopping boundary accordingly.
        """
        if self.dense_stepping:  # do nothing, last step will be the last regularly-spaced point before termination
            return

        # advance the step counter by one temporarily to read the last spline value
        self.integrator_step += 1

        max_t = self.t[-1].copy()

        if (
            t < self.tmax
        ):  # don't step to the stopping point if we already hit the time window
            self._finishing_function_stop(t)
            self.status = "terminated"
        else:
            self._finishing_function_at_tmax()
            self.status = "tmax"

        # rescale the last trajectory spline knot coefficients according to trajectory endpoint
        # max_t (finish time) is the original end-point of the knot
        # self.t contains the two last trajectory node points
        s_new = (self.t[-1] - self.t[-2]) / (max_t - self.t[-2])

        self.spline_cache[self.integrator_step - 2] = (
            rescale_spline_coefficients_to_new_interval(
                self.spline_cache[self.integrator_step - 2], s_new
            )
        )

    def _finishing_function_stop(self, t: float):
        """
        If the integrator stops due to the stopping condition, place a point at the
        boundary and finish integration.
        """
        # if tmax occurs before the last point, we need to determine if the crossing is before t=tmax
        # essentially, both stopping conditions may have occured in the same step, and we need to check
        # which of them happened first.
        if self.t[-1] > self.tmax:
            # first, check if the crossing has happened by t=tmax (this is unlikely but can happen)
            distance_at_tmax = self._rootfind_inner_func(self.tmax)
            if distance_at_tmax > 0:
                # the trajectory didnt cross the boundary before t=tmax, so stop at t=tmax.
                # just place the point at y_at_tmax above.
                # we do not pass any spline information here as it has already been computed in the main integrator loop
                self.integrator_step -= 1  # revert the step counter to place the last (t, y) in the right place (spline info not overwritten)
                self.save_point(
                    self.tmax,
                    self._y_inner_cache,
                    spline_output=None,
                )
                # exit the finishing function
                return

        # the trajectory crosses the boundary before t=tmax. Root-find to get the crossing time.
        result = brentq(
            self._rootfind_inner_func,
            self.t[-2],  # lower bound: the current point
            self.t[-1],  # upper bound: the knot that passed the boundary
            maxiter=MAX_ITER,
            xtol=INNER_THRESHOLD,
            rtol=1e-13,
            full_output=True,
        )

        if result[1].converged:
            t_out = result[0]
            y_out = self.eval_integrator_spline(t_out)[
                0
            ]  # TODO: is this needed, or is the cached value always correct?

            self.integrator_step -= 1  # revert the step counter to place the last (t, y) in the right place (spline info not overwritten)
            self.save_point(t_out, y_out, spline_output=None)
        else:
            raise RuntimeError(
                "Stopping root-finding operation did not converge within MAX_ITER."
            )

    def _finishing_function_at_tmax(self):
        """
        If the integrator walked past tmax during the main loop, place a point at tmax and finish integration.
        """
        y_finish = self.eval_integrator_spline(self.tmax)[0]

        self.integrator_step -= 1  # revert the step counter to place the last (t, y) in the right place (spline info not overwritten)

        # we do not pass any spline information here as it has already been computed in the main integrator loop
        self.save_point(self.tmax, y_finish, spline_output=None)  # adds time in seconds

    def __call__(
        self,
        t0: float,
        y0: np.ndarray,
        const_args: Optional[dict] = None,
        dt: Optional[float] = None,
        T: Optional[float] = np.inf,
        **kwargs,
    ) -> Tuple[np.ndarray, ...]:
        """
        Call function for trajectory integration.
        """
        # set number of parameters
        self.nparams = len(y0)

        self.tmax = T
        self.dt = dt

        # Update RHS const_args
        self.func.set_static_parameters(const_args)

        # update settings, reset counters and tune initial step size
        self.initialize_integrator(t0, y0, **kwargs)

        # run integration
        self.integrate(t0, y0)

        return (self.t.copy(), self.y.copy())


class EventBase(Citable):
    """
    An event that can be triggered during integration.

    This class is used to define events that can be triggered during the integration of an ODE.
    To define a new event, subclass this class and implement the necessary methods:

    - `distance_to_boundary(t, y, spline_info, integrator)`: Returns a float describing the distance to the
        event location. Used to monitor event status and root-find to the point at which the condition is satisfied.
    - `action(t, y, spline_info, integrator)`: Given the input time and system state, returns a new time and system state.
        This allows for the time and state to be modified at the event location, as well as any other desired operations.
    """

    def reset(self):
        """
        Reset the event state. Called at the start of each integration.
        By default, does nothing (no reset procedure).
        """

    @abstractmethod
    def distance_to_boundary(
        self, t: float, y: np.ndarray, spline_info: tuple, integrator: object
    ) -> float:
        """
        Calculate the distance to the boundary at time t and position y.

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
            Distance to the boundary.
        """
        raise NotImplementedError

    @abstractmethod
    def action(
        self, t: float, y: np.ndarray, spline_info: tuple, integrator: object
    ) -> Tuple[float, np.ndarray]:
        """
        Perform the action associated with the event.

        Args:
            t: Time.
            y: Integrator state at event trigger.
            spline_info: Tuple of information for dense output evaluation.
            integrator: The integrator object, providing access to additional state variables.

        spline_info (s, dT, y_prev, spline_coeffs):
            s: Normalised time (0 to 1) in current segment, for evaluating dense output.
            dT: Length of current segment in time, for evaluating dense output derivatives.
            y_prev: Previous position of integrator, for evaluating dense output.
            spline_coeffs: Spline coefficients corresponding to the current step, for evaluating dense output.

        Returns:
            (new time, new position)
        """
        raise NotImplementedError


class MultipleEventBase(EventBase):
    """
    A set of events that can be triggered during integration.

    This class is used to define events that can be triggered during the integration of an ODE.
    Compared to the standard `EventBase` class, this class provides additional functionality for
    managing multiple events at once. This can offer improved performance in cases where the
    distance functions for multiple events can be evaluated more efficiently when done all at once.
    However, note that the integrator will assume that any two distinct events cannot be satisfied under identical conditions.
    To define a new event, subclass this class and implement the necessary methods:

    - `distance_to_boundary(t, y, spline_info, integrator, inds)`: Returns floats describing the distances to the
        locations of the events denoted by `inds`. Used to monitor event status and root-find to the point at which
        the condition is satisfied.
    - `action(t, y, spline_info, integrator)`: Given the input time and system state, returns a new time and system state.
        This allows for the time and state to be modified at the event location, as well as any other desired operations.
    """


# common methods to event classes
#   - "action" function performed on (t, y, spline_output) and returns (t, y, spline_output)
#   - "boundary_distance" function telling the integrator if the boundary is passed (tracks sign)

# each class should tell the integrator if the boundary crossed, and the integrator then calls "root-find" on each one
# this tells the integrator which one has crossed first. the integrator then calls the action function, before placing a point
# at the new boundary.
