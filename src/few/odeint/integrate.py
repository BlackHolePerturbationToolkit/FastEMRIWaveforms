from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Optional, Tuple, Type

import numpy as np
from scipy.optimize import brentq

# Python imports
from ..core.globals import get_logger
from .base import ODEBase
from .dopr853 import (
    DEFAULT_PREDICTIVE_STEP_SIZE,
    DOPR853,
    DOPR853Batched,
    DOPR853Jitted,
    evaluate_single_dense_output_given_coefficients,
    extend_spline_coefficients_to_final_interval,
    rescale_spline_coefficients_to_new_interval,
)

INNER_THRESHOLD = 1e-10
PERCENT_STEP = 0.25
MAX_ITER = 1000

DEFAULT_MAX_ITER = 10000
"""Default cap on accepted integrator steps.

Kept separate from `buffer_length`, which only sizes the initial allocation and grows on
demand: how much memory to reserve up front and how many steps to allow before declaring
non-convergence are unrelated questions, and tying them together means a smaller buffer
silently rejects long trajectories.
"""


if TYPE_CHECKING:
    from .base import EventGroupBase


class Integrate:
    """
    Interface to DOPR853 integrator for ODEs.

    This class provides an interface to a (soon-to-be) vectorised
    DOPR853 integrator for ODEs. It is designed to integrate ODEs
    defined according to the `few.trajectory.models` class structure.

    Args:
        model: ODE base class defining right-hande side to integrate.
        events: List of events to trigger during integration. Events can be
            passed uninstantiated, but must be instantiated if they have
            constructor arguments. See the
            tutorials for details on how to implement events.
        buffer_length: Initial buffer length for integration. Grows on demand, so this only
            sets how much is allocated up front; it does not limit trajectory length.
        max_iter: Maximum number of accepted steps before the integrator reports that it did
            not converge. Default is ``DEFAULT_MAX_ITER``.
        batched: Whether to use the batched version of the integrator.
        The batched version is not currently supported.
        use_rhs_kernel: If ``True``, take steps with :class:`few.odeint.dopr853.DOPR853Jitted`,
            which evaluates the JIT-compiled right-hand side supplied by the model's
            :meth:`few.odeint.base.ODEBase.get_rhs_kernel` rather than calling into
            Python at every stage of every step. Raises a ``ValueError`` if ``model`` does not
            provide a kernel.
            Default is ``False``.
        **kwargs: Keyword arguments for the ODE model class, ``model``.
    """

    def __init__(
        self,
        model: Type[ODEBase],
        events: Optional[list["EventGroupBase" | Type["EventGroupBase"]]] = None,
        buffer_length: int = 200,
        max_iter: Optional[int] = None,
        batched: bool = False,
        use_rhs_kernel: bool = False,
        **kwargs,
    ):
        get_logger().debug(
            "Initializing integrator with model=%s, buffer_length=%s",
            model,
            buffer_length,
        )
        self.buffer_length = buffer_length

        self.direction = 1.0
        """Sign of the integration direction: ``+1.0`` forwards, ``-1.0`` backwards."""

        self.base_model = model

        # load model
        self.model = model(**kwargs)

        self.batched = batched
        self.use_rhs_kernel = use_rhs_kernel

        if use_rhs_kernel:
            if batched:
                raise ValueError(
                    "The batched integrator does not support jitted RHS kernels."
                )
            rhs_kernel = self.model.get_rhs_kernel()
            if rhs_kernel is None:
                raise ValueError(
                    f"use_rhs_kernel=True was requested, but the ODE model "
                    f"{type(self.model).__name__} does not provide a jitted RHS kernel "
                    f"(get_rhs_kernel() returned None). Either implement get_rhs_kernel and "
                    f"get_rhs_kernel_args on the model, or set use_rhs_kernel=False to use the "
                    f"Python evaluation path."
                )
            self.dopr = DOPR853Jitted(
                rhs_kernel, state_vector_length=self.model.num_state_elements
            )
        elif not batched:
            self.dopr = DOPR853(
                self._dopr_ode_wrap, state_vector_length=self.model.num_state_elements
            )
        else:
            self.dopr = DOPR853Batched(
                self._dopr_ode_wrap, state_vector_length=self.model.num_state_elements
            )

        if max_iter is None:
            self.max_iter = DEFAULT_MAX_ITER
        else:
            self.max_iter = max_iter

        events = self._ensure_events_initialised(events)
        self.events = events

    def _ensure_events_initialised(
        self, events: Optional[list["EventGroupBase" | Type["EventGroupBase"]]] = None
    ) -> Optional[list["EventGroupBase"]]:
        if events is not None:
            for event_num in range(len(events)):
                if isinstance(events[event_num], Type):
                    events[event_num] = events[event_num]()  # type: ignore
        return events

    def refresh_rhs_kernel_args(self) -> None:
        """Rebuild the argument tuple passed to the jitted RHS kernel.

        The kernel arguments bake in the current model parameters, so they must be rebuilt
        whenever those parameters change: when they are first set, and after any event action
        that may have adjusted them. Does nothing when not using a jitted kernel.
        """
        if self.use_rhs_kernel:
            self.dopr.rhs_args = self.model.get_rhs_kernel_args()

    def _dopr_ode_wrap(self, t, y, ydot):
        if self.batched:
            self.model(y[:, 0], rhs=ydot[:, 0])
        else:
            self.model(y, rhs=ydot)
        return ydot

    def take_step(
        self,
        t: float,
        h: np.ndarray[tuple[Literal[1]], np.dtype[np.float64]],
        y: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> Tuple[float, float, np.ndarray]:
        """Take a step of the integrator.

        Args:
            t: Time.
            h: Step size.
            y: Current position of integrator.

        Returns:
            (new time, new step size, new position)

        """
        return self.dopr.take_step_single(t, h, y)

    def log_failed_step(
        self,
        t: float,
        y: np.ndarray[tuple[int], np.dtype[np.float64]],
        lastError: Exception,
    ) -> None:
        """Add to and check failed step count.

        Raises:
            ValueError: Too many failed tries.

        """
        get_logger().debug(
            "Integrator step failed at t = %.2g, y = %s. This is try number %d for this step.",
            t,
            y,
            self.bad_num + 1,
        )

        # check for number of tries to fix this
        self.bad_num += 1
        self.bad_num_total += 1
        self.last_error = lastError
        if self.bad_num >= 100:
            raise self.last_error

    def tune_initial_step_size(
        self, t0: float, y0: np.ndarray[tuple[int], np.dtype[np.float64]], h_max: float
    ) -> float:
        """Tune the initial step size of the integrator if using adaptive stepping.

        Adapted from scipy.integrate._ivp.common.select_initial_step

        Args:
            t0: Initial time.
            y0: Initial state.
            h_max: Largest step size permitted.

        Returns:
            Initial step size, as a magnitude. The caller applies the sign of the integration
            direction.

        """

        # Initialize step size based on the problem's scale
        scale = self.dopr.abs_tol

        f0 = self.model(y0)
        interval_length = abs(self.tmax - t0)

        d0 = np.linalg.norm(y0 / scale) / self.nparams**0.5
        d1 = np.linalg.norm(f0 / scale) / self.nparams**0.5

        if d0 < 1e-5 or d1 < 1e-5:
            h0 = 1e-6
        else:
            h0 = float(0.01 * d0 / d1)

        h0 = min(h0, interval_length)

        y1 = y0 + self.direction * h0 * f0

        # It is possible for the trajectory to have already stepped past any boundaries, leading to error
        # In this case it is hard to determine a good step size, so we just return the first estimate for h0
        try:
            f1 = self.model(y1)  # type: ignore
        except ValueError:
            return h0

        d2 = np.linalg.norm((f1 - f0) / scale) / h0 / self.nparams**0.5

        if d1 <= 1e-15 and d2 <= 1e-15:
            h1 = max(1e-6, h0 * 1e-3)
        else:
            h1 = (0.01 / max(d1, d2)) ** (1 / 8)

        return min(100 * h0, h1, interval_length, h_max)

    def integrate(self, t0: float, y0: np.ndarray[tuple[int], np.dtype[np.float64]]):
        """Integrate from (t0, y0).

        Args:
            t0: Initial time.
            y0: Initial position.

        Returns:
            (Time array, Position array).


        """

        # store initial values
        t = t_prev = np.array(t0)
        h = np.array(self.h_init)

        y_prev = y0.copy()
        y = y0.copy()

        # add the first point
        self.save_point(t0, y)

        # call once at this first point to ensure things set up, and to check the domain of validity
        self.model(y.copy(), first_eval=True)

        # run
        niter = 0
        while True:
            if niter > self.max_iter:
                raise ValueError("Integration did not converge within max_iter.")

            try:
                # take a step
                t_old = t
                h_old = self.direction * np.minimum(np.abs(h), self.max_step_size)
                y_old = y.copy()
                status, t, h = self.take_step(t_old, h_old, y)

            except ValueError as e:
                t = t_prev
                y[:] = y_prev[:]
                h = h_old / 2
                self.log_failed_step(t, y, e)
                continue

            if not status:  # the step failed, but we retain the step size as this is the estimate for the next attempt
                self.log_failed_step(
                    t,
                    y,
                    ValueError("Step failed, but integrator did not raise an error."),
                )
                continue

            if not self.fix_step_size:
                # prepare output spline information
                spline_info = self.dopr.prep_evaluate_single(t_old, y_old, h_old, t, y)
            else:
                spline_info = None

            # if it made it here, reset bad num
            self.bad_num = 0

            get_logger().debug(
                "Integrator step %d: t = %.5g, h = %.5g, y = %s",
                niter,
                t,
                h,
                y,
            )

            # handle any events that may have been triggered
            t, y, spline_info, stop_check = self.handle_events(t, y, spline_info)

            # for adaptive stepping, the last point in the trajectory will be at t = tmax
            # if a terminate event was triggered, stop integration (the finishing function handles the final save point)
            # an adaptive step landing exactly on tmax (e.g. a first step spanning the whole interval) also
            # stops here, as the finishing function saves tmax: saving it here too would duplicate the knot
            past_end = self.direction * (t - self.tmax)
            if past_end > 0 or (past_end == 0 and not self.fix_step_size) or stop_check:
                break

            # We did not stop or cross tmax, so save the point
            self.save_point(t, y, spline_output=spline_info)  # adds time in seconds

            t_prev = t
            y_prev = y[:]

            niter += 1

        self.finishing_function(t, y, spline_info, stop_check)

    def _event_distance_wrap(
        self,
        t: float,
        event: EventGroupBase,
        dT: float,
        t_prev: float,
        y_prev: np.ndarray,
        coeffs: np.ndarray,
        idx: int,
    ) -> float:
        """Wrapper for event distance function to be used by a root-finder."""
        s = (t - t_prev) / dT  # rescale factor for spline coefficients
        y = evaluate_single_dense_output_given_coefficients(s, y_prev, coeffs)
        spline_info = (s, dT, y_prev, coeffs)
        dist = event.get_distances_to_events(
            t, y, spline_info, self, indices=idx, update_previous=False
        )
        return float(dist)

    def handle_events(
        self,
        t: float,
        y: np.ndarray,
        spline_info: np.ndarray[tuple[int, int], np.dtype[np.float64]] | None = None,
    ) -> Tuple[float, np.ndarray, Optional[np.ndarray], int]:
        """
        This function implements events that can be triggered during integration.
        For example, events can be used to log the
        current position of the integrator, or to update some internal state
        corresponding to a step-wise discontinuous function.

        With adaptive stepping, the integrator will root-find to the event location to within
        the integrator tolerance, and then call the event's action method. With fixed stepping,
        events are discrete: they act at the end of the step in which they occur (see `handle_discrete_events`).
        A new time, state and (if adaptive stepping) modified spline coefficients are returned,
        along with a flag indicating whether the event requests termination of the ODE
        integration.

        Args:
            t: Integration time.
            y: Current system state.
            spline_info: Spline coefficients corresponding to the taken step. Can be None in the case of
                fixed stepping.

        Returns:
            (new time, new state, new spline coefficients, stop flag)
        """
        if not self.events:
            return t, y, spline_info, 0

        # index the caches directly rather than through the `t` and `y` properties, which build
        # a fresh slice of the whole trajectory to hand back a single point
        last = self.integrator_step - 1
        t_prev = self.t_cache[last]
        y_prev = self.spline_cache[last, :, 0]

        if self.fix_step_size:
            return self.handle_discrete_events(t, y, t_prev, y_prev)

        dT = t - t_prev

        # go one event group at a time, checking for crossings, tracking the earliest crossing
        # seen so far. Scalars rather than per-group arrays: this runs at every step, and no
        # crossing is found at almost all of them.
        # "Earliest" is measured along the integration direction, so for backwards integration
        # (dT < 0) it is the crossing with the *largest* time.
        earliest_time = self.direction * np.inf
        earliest_event_idx = -1
        earliest_group_idx = 0

        # ensure we are not at the previous time, to stop repeated event evaluation
        # TODO: Needs some twiddling... better way to do this?
        earliest_permitted_time = t_prev + 1e-9 * dT

        # brentq requires an ascending bracket, which the step is not when stepping backwards
        bracket_low, bracket_high = (t_prev, t) if dT > 0 else (t, t_prev)

        for event_idx, event_group in enumerate(self.events):
            if self.recompute_event_distances:
                s = 0.0
                event_group.get_distances_to_events(
                    t, y_prev, (s, dT, y_prev, spline_info), self, update_previous=True
                )

            s = 1.0  # rescale factor for spline coefficients
            event_group.get_distances_to_events(
                t, y, (s, dT, y_prev, spline_info), self, update_previous=True
            )
            crossings_this_group = event_group.get_sign_changes()
            # loop over all crossings to get the earliest one for this group
            for ii in crossings_this_group:
                # root-find to get crossing time
                t_cross = brentq(
                    self._event_distance_wrap,  # the event distance function
                    bracket_low,
                    bracket_high,
                    args=(event_group, dT, t_prev, y_prev, spline_info, ii),
                    maxiter=MAX_ITER,
                    xtol=INNER_THRESHOLD,
                    rtol=1e-15,
                    disp=True,
                )
                if (
                    self.direction * (t_cross - earliest_permitted_time) > 0
                    and self.direction * (t_cross - earliest_time) < 0
                ):
                    earliest_time = t_cross
                    earliest_event_idx = event_idx
                    earliest_group_idx = ii

        if earliest_event_idx < 0:
            self.recompute_event_distances = False
            return t, y, spline_info, 0

        group_idx = earliest_group_idx
        event_to_call = self.events[
            earliest_event_idx
        ]  # the soonest event should be applied

        get_logger().debug(
            "Event %s triggered at t = %.2g, y = %s",
            event_to_call.name,
            earliest_time,
            y,
        )

        # brentq returns a Python float; the event machinery (and `apply_action` in particular)
        # expects the array scalar that the previous cross-time array produced
        t_surf = np.float64(earliest_time)
        s_surf = (t_surf - t_prev) / dT  # rescale factor for spline coefficients

        y_surf = evaluate_single_dense_output_given_coefficients(
            s_surf, y_prev, spline_info
        )

        # update the spline info to match the new interval end point
        if spline_info is not None:
            # rescale the spline info to the new time interval
            spline_info = rescale_spline_coefficients_to_new_interval(
                spline_info.T, s_surf
            ).T

        # account for rescaled coefficients in action function
        s_new = 1.0
        dT_new = dT * s_surf

        if event_to_call.is_terminal:
            event_to_call.apply_action(
                t_surf, y_surf, (s_new, dT_new, y_prev, spline_info), self, group_idx
            )
            return t_surf, y_surf, spline_info, 1

        y_act = event_to_call.apply_action(
            t_surf, y_surf, (s_new, dT_new, y_prev, spline_info), self, group_idx
        )

        # the action may have adjusted the model parameters, which the kernel args bake in
        self.refresh_rhs_kernel_args()

        # now update the distances to all events (on the next iteration, in case derivative info is needed)
        self.recompute_event_distances = True

        return t_surf, y_act, spline_info, 0

    def handle_discrete_events(
        self,
        t: float,
        y: np.ndarray,
        t_prev: float,
        y_prev: np.ndarray,
    ) -> Tuple[float, np.ndarray, None, int]:
        """
        Handle events for fixed stepping, where there is no dense output to locate them with.

        Args:
            t: Integration time at the end of the step.
            y: System state at the end of the step.
            t_prev: Integration time at the start of the step.
            y_prev: System state at the start of the step.

        Returns:
            (new time, new state, None, stop flag)

        Raises:
            ValueError: If more than one event is triggered in the same step, as their order
                cannot be determined without locating them within it.
        """
        triggered = []
        for event_idx, event_group in enumerate(self.events):
            if self.recompute_event_distances:
                event_group.get_distances_to_events(
                    t_prev, y_prev, None, self, update_previous=True
                )
            event_group.get_distances_to_events(t, y, None, self, update_previous=True)
            triggered.extend(
                (event_idx, int(ii)) for ii in event_group.get_sign_changes()
            )

        if not triggered:
            self.recompute_event_distances = False
            return t, y, None, 0

        if len(triggered) > 1:
            raise ValueError(
                f"Events {[(self.events[i].name, ii) for i, ii in triggered]} were triggered in "
                f"the same fixed step, ending at t = {t}. Simultaneous events are not supported "
                f"with fixed stepping; reduce the step size dt."
            )

        ((event_idx, group_idx),) = triggered
        event_to_call = self.events[event_idx]

        get_logger().debug(
            "Event %s triggered in fixed step ending at t = %.2g, y = %s",
            event_to_call.name,
            t,
            y,
        )

        # `apply_action` copies the time, so it must be an array scalar
        t = np.float64(t)

        if event_to_call.is_terminal:
            event_to_call.apply_action(t, y, None, self, group_idx)
            return t, y, None, 1

        y_act = event_to_call.apply_action(t, y, None, self, group_idx)

        self.refresh_rhs_kernel_args()
        self.recompute_event_distances = True

        return t, y_act, None, 0

    def initialize_integrator(
        self,
        t0,
        y0,
        abs_tol: float = 1e-10,
        rel_tol: float = 0.0,
        fix_step_size: bool = False,
        integrate_backwards: bool = False,
        max_step_size: Optional[float] = None,
        predictive_step_size: bool = DEFAULT_PREDICTIVE_STEP_SIZE,
        **kwargs,
    ):
        """Setup the integrator.

        Args:
            abs_tol: Absolute tolerance of the integrator.
            rel_tol: Relative tolerance of the integrator.
            fix_step_size: If ``True``, use fixed stepping.
            integrate_backwards: If ``True``, integrate backwards. Time then *decreases* along
                the solution: the integrator steps with a negative step size from ``t0`` down to
                ``-duration``, and the times it reports are negative.
            max_step_size: Maximum step size for the integrator, as a magnitude.
                Default is None (no maximum).
            predictive_step_size: If ``True`` (default), the step-size controller also uses
                the Gustafsson predictive step-size estimate, based on the previous accepted
                step. If ``False``, only the standard error-based controller is used.
            **kwargs: For future interoperability.

        """
        self.dopr.initialise_integrator(
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            fix_step_size=fix_step_size,
            state_vector_length=len(y0),
            predictive_step_size=predictive_step_size,
        )

        get_logger().debug(
            "Integrator initialized with abs_tol=%s, rel_tol=%s, fix_step_size=%s, integrate_backwards=%s, max_step_size=%s, predictive_step_size=%s",
            abs_tol,
            rel_tol,
            fix_step_size,
            integrate_backwards,
            max_step_size,
            predictive_step_size,
        )

        self.integrate_backwards = integrate_backwards
        self.direction = -1.0 if integrate_backwards else 1.0

        # the end of the integration interval, as a signed time: backwards integration runs
        # from t0 down to -duration
        self.tmax = self.direction * self.duration

        if max_step_size is None:
            self.max_step_size = np.inf
        else:
            self.max_step_size = max_step_size

        self.t_cache = np.zeros((self.buffer_length,))
        self.spline_cache = np.zeros((self.buffer_length, self.nparams, 8))

        self.integrator_step = 0
        self.bad_num = 0
        self.bad_num_total = 0

        # check the initial state against the domain before anything evaluates the model there
        # (tuning the step size does), so that an invalid start is reported as such
        if self.model.check_initial_bounds:
            self.model.check_state_element_bounds(y0)

        if not self.fix_step_size:
            self.h_init = self.direction * self.tune_initial_step_size(
                t0, y0, self.max_step_size
            )
        elif self.dt is not None:
            self.h_init = self.direction * self.dt
        else:
            raise ValueError("If using fixed stepping, dt must be provided.")

        get_logger().debug("Initial step size set to %s", self.h_init)

        self.status = None

        # # reset events and distance tracking
        if self.events is not None:
            [ev.initialise(t0, y0, None, self) for ev in self.events]
            self.recompute_event_distances = True

    @property
    def tolerance(self) -> float:
        """Absolute tolerance of the integrator."""
        return self.dopr.abs_tol

    @property
    def fix_step_size(self) -> bool:
        """If ``True``, trajectory is using fixed stepping."""
        return self.dopr.fix_step

    @property
    def npoints(self) -> int:
        """Number of points in the trajectory."""
        return self.integrator_step

    @property
    def spline_coeffs(self) -> np.ndarray:
        """Dense output spline coefficients."""
        return self.spline_cache[: self.integrator_step]

    @property
    def y(self) -> np.ndarray:
        """ODE solution values."""
        return self.spline_cache[: self.integrator_step, :, 0].T

    @property
    def t(self) -> np.ndarray:
        """ODE solution times."""
        return self.t_cache[: self.integrator_step]

    @property
    def event_trigger_locations(self) -> dict:
        """Get the event trigger locations.

        Returns:
            Dictionary of event names and their trigger locations.

        """
        event_locations = {}
        if self.events is not None:
            for event in self.events:
                event_locations[event.name] = event.trigger_locations
        return event_locations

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
            # Grow geometrically. Each growth copies the whole cache, so a fixed increment makes
            # a trajectory that overshoots the buffer by a large factor pay quadratically for it.
            buffer_increment = max(100, self.buffer_length)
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

    def finishing_function(
        self,
        t: float,
        y: np.ndarray,
        spline_info: Optional[np.ndarray],
        stopping_condition_triggered: bool,
    ) -> None:
        get_logger().debug(
            "Finishing function called with t = %s, y = %s, stopping_condition_triggered = %s",
            t,
            y,
            stopping_condition_triggered,
        )

        if self.fix_step_size:  # do nothing, last step will be the last regularly-spaced point before termination
            return

        if not stopping_condition_triggered:
            # the step crossed tmax
            t_prev = self.t[-1]
            s_end = (self.tmax - t_prev) / (t - t_prev)
            y = evaluate_single_dense_output_given_coefficients(
                s_end, self.y[:, -1], spline_info
            )
            t = self.tmax
            spline_info = rescale_spline_coefficients_to_new_interval(
                spline_info.T, s_end
            ).T

        self.save_point(t, y, spline_output=spline_info)

        # update final spline coefficients to be consistent with previous point, for pointwise derivative evaluations
        extend_spline_coefficients_to_final_interval(self.spline_coeffs)

    def __call__(
        self,
        t0: float,
        y0: np.ndarray,
        const_args: Optional[dict] = None,
        dt: Optional[float] = None,
        duration: float = np.inf,
        **kwargs,
    ) -> Tuple[np.ndarray, ...]:
        """
        Call function for trajectory integration.
        """
        # set number of parameters
        self.nparams = len(y0)

        self.duration = duration
        self.dt = dt

        # Update model const_args
        self.model.set_parameters(const_args)
        self.refresh_rhs_kernel_args()

        # update settings, reset counters and tune initial step size
        self.initialize_integrator(t0, y0, **kwargs)

        # run integration
        self.integrate(t0, y0)

        return (self.t.copy(), self.y.copy())
