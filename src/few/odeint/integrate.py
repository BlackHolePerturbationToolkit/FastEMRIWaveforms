from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal, Optional, Tuple, Type

import numpy as np
from scipy.optimize import brentq

# Python imports
from ..core.globals import get_config, get_logger
from ..numerics.tolerance import OUTER_EDGE_MARGIN
from .base import ODEBase
from .dopr853 import (
    DEFAULT_ABS_TOL,
    DEFAULT_PREDICTIVE_STEP_SIZE,
    DEFAULT_REL_TOL,
    DOPR853,
    DOPR853Batched,
    DOPR853Jitted,
    evaluate_single_dense_output_given_coefficients,
    extend_spline_coefficients_to_final_interval,
    rescale_spline_coefficients_to_new_interval,
)

INNER_THRESHOLD = 1e-10
EVENT_COINCIDENCE_RTOL = 1e-9
"""Events located within this fraction of the step length of each other are treated as occurring
at the same point. This is also the window after a node in which an event applied there is not
triggered again."""
PERCENT_STEP = 0.25
MAX_ITER = 1000

MAX_CONSECUTIVE_FAILED_STEPS = 100
"""Number of consecutive failed step attempts after which the integration gives up."""

MAX_INITIAL_STEP_SHRINKS = 8
"""Number of times the trial step used to tune the initial step size is shrunk (tenfold each
time) to keep it inside the domain of the model, before that step size is used as it is."""

MAX_INITIAL_STEP_INTERVAL_FRACTION = 1 / 3
"""Largest initial step size, as a fraction of the integration interval."""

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
        batched: Whether to step with :class:`few.odeint.dopr853.DOPR853Batched` (as a batch of
            a single system) rather than :class:`few.odeint.dopr853.DOPR853`. Batches of more
            than one system are not supported yet. Note the batched stepper does not implement
            the predictive step-size controller, so its knots differ slightly from those of the
            default stepper. Default is ``False``.
        use_rhs_kernel: If ``True``, take steps with :class:`few.odeint.dopr853.DOPR853Jitted`,
            which evaluates the JIT-compiled right-hand side supplied by the model's
            :meth:`few.odeint.base.ODEBase.get_rhs_kernel` rather than calling into
            Python at every stage of every step. Raises a ``ValueError`` if ``model`` does not
            provide a kernel. If ``False``, always use the Python right-hand side. If ``None``
            (the default), use the kernel whenever the model provides one.
            With the kernel, adaptive integrations whose only event is the default boundary
            stopping condition also run their stepping loop in JIT-compiled code if the model
            provides a boundary kernel (:meth:`few.odeint.base.ODEBase.get_boundary_kernel`),
            returning to Python only to locate the boundary and finish the integration.
        **kwargs: Keyword arguments for the ODE model class, ``model``.
    """

    def __init__(
        self,
        model: Type[ODEBase],
        events: Optional[list["EventGroupBase" | Type["EventGroupBase"]]] = None,
        buffer_length: int = 200,
        max_iter: Optional[int] = None,
        batched: bool = False,
        use_rhs_kernel: Optional[bool] = None,
        **kwargs,
    ):
        # Ensure FEW's configuration and logger are initialized before checking
        # log levels (e.g. analytic models like PN5 do not trigger FileManager or
        # BackendsManager initialization on their own).
        get_config()
        get_logger().debug(
            "Initializing integrator with model=%s, buffer_length=%s",
            model,
            buffer_length,
        )
        self._initial_buffer_length = buffer_length
        self.buffer_length = buffer_length
        self.last_error: Optional[Exception] = None

        self.direction = 1.0
        """Sign of the integration direction: ``+1.0`` forwards, ``-1.0`` backwards."""

        self.base_model = model

        # load model
        self.model = model(**kwargs)

        self.batched = batched
        if use_rhs_kernel is None:
            use_rhs_kernel = not batched and self.model.get_rhs_kernel() is not None
            if not use_rhs_kernel and not self.model.rhs_kernel_matches_python_rhs:
                get_logger().info(
                    "%s replaces the Python right-hand side of its parent; integrating it "
                    "in Python, as the parent's jitted RHS kernel would ignore the change.",
                    type(self.model).__name__,
                )
        self.use_rhs_kernel = use_rhs_kernel

        if use_rhs_kernel:
            if batched:
                raise ValueError(
                    "The batched integrator does not support jitted RHS kernels."
                )
            rhs_kernel = self.model.get_rhs_kernel()
            if rhs_kernel is None:
                reason = (
                    ""
                    if self.model.rhs_kernel_matches_python_rhs
                    else " It overrides a method of the Python right-hand side "
                    "(see ODEBase.rhs_kernel_matches_python_rhs), which the kernel of its "
                    "parent would ignore."
                )
                raise ValueError(
                    f"use_rhs_kernel=True was requested, but the ODE model "
                    f"{type(self.model).__name__} does not provide a jitted RHS kernel "
                    f"(get_rhs_kernel() returned None).{reason} Either implement "
                    f"get_rhs_kernel and get_rhs_kernel_args on the model, or set "
                    f"use_rhs_kernel=False to use the Python evaluation path."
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
                if events[event_num].is_passive and events[event_num].is_terminal:
                    raise ValueError(
                        f"Event {events[event_num].name} is both passive and terminal: passive "
                        f"events cannot affect the integration, so they cannot stop it."
                    )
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
        if self.bad_num >= MAX_CONSECUTIVE_FAILED_STEPS:
            raise self.last_error

    def tune_initial_step_size(
        self, t0: float, y0: np.ndarray[tuple[int], np.dtype[np.float64]], h_max: float
    ) -> float:
        """Tune the initial step size of the integrator if using adaptive stepping.

        Follows the structure of scipy.integrate._ivp.common.select_initial_step (Hairer,
        Norsett & Wanner, Solving ODEs I, II.4), but with a step size estimate that is
        consistent in its units of time.

        With the derivative norms scaled by the tolerances, :math:`d_1 = \\|f / s\\|` and
        :math:`d_2 = \\|f' / s\\|`, the derivative of the state changes on a time scale
        :math:`\\tau = d_1 / d_2`. Modelling the higher derivatives as
        :math:`y^{(k)} \\sim f / \\tau^{k - 1}`, the error norm of an eighth-order step of
        size `h` scales as :math:`h\\, d_1 (h / \\tau)^7`, so the step that meets the
        tolerance is

        .. math:: h = \\tau \\, (\\tau d_1)^{-1/8} = (d_1^6 / d_2^7)^{1/8}.

        The estimate is never taken below Hairer's, which remains the fallback where the
        model above breaks down (e.g. for a state starting at rest, with :math:`d_1 \\approx 0`).

        Args:
            t0: Initial time.
            y0: Initial state.
            h_max: Largest step size permitted.

        Returns:
            Initial step size, as a magnitude. The caller applies the sign of the integration
            direction.

        """

        # scale the state as the error norm of the integrator does
        scale = self.dopr.abs_tol + np.abs(y0) * self.dopr.rel_tol

        f0 = self.model(y0)
        interval_length = abs(self.tmax - t0)
        norm = self.nparams**0.5

        d1 = np.linalg.norm(f0 / scale) / norm

        def derivative_change(h0: float) -> tuple[float, float] | None:
            """Scaled norm of f' from an Euler step of size `h0`, and the step size used.

            The Euler step can leave the domain of the model, e.g. for a start close to a
            plunge, so it is shrunk until it stays inside: starting with a step that is known
            to cross the boundary would only cost rejections.
            """
            for _ in range(MAX_INITIAL_STEP_SHRINKS):
                try:
                    f1 = self.model(y0 + self.direction * h0 * f0)  # type: ignore
                except ValueError:
                    h0 *= 0.1
                    continue
                if np.all(np.isfinite(f1)):
                    return np.linalg.norm((f1 - f0) / scale) / h0 / norm, h0
                h0 *= 0.1
            return None

        h0 = 1e-6 if d1 < 1e-5 else (0.01 / d1) ** (1 / 8)
        found = derivative_change(min(h0, interval_length))
        if found is None:
            return min(
                h0 * 0.1**MAX_INITIAL_STEP_SHRINKS,
                MAX_INITIAL_STEP_INTERVAL_FRACTION * interval_length,
                h_max,
            )
        d2, h0 = found

        if d1 > 1e-15 and d2 > 1e-15:
            # difference again over a fixed fraction of the time scale tau = d1 / d2, which
            # the first, short step may resolve poorly against noise in the RHS
            h_tau = min(0.01 * d1 / d2, interval_length)
            if h_tau > h0:
                found = derivative_change(h_tau)
                if found is not None:
                    d2, h0 = found

        if d1 <= 1e-15 and d2 <= 1e-15:
            h1 = max(1e-6, h0 * 1e-3)
        elif d2 <= 1e-15:
            # the derivative does not change: no limit from the error
            h1 = np.inf
        else:
            # (d1**6 / d2**7) ** (1 / 8), without the overflow of the powers, capped at tau
            h1 = min(d1**0.75 / d2**0.875, d1 / d2) if d1 > 1e-15 else 0.0
            h1 = max(h1, (0.01 / max(d1, d2)) ** (1 / 8))

        # a short integration is still split into a few steps, so that quantities interpolated
        # between the knots (e.g. mode amplitudes) are not just interpolated linearly
        return min(h1, MAX_INITIAL_STEP_INTERVAL_FRACTION * interval_length, h_max)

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

        # a start on a terminal surface (e.g. exactly on the domain edge) is already the end:
        # the triggered events act there (running any custom action),
        # but the finishing function is skipped, as the trajectory is the single initial point
        if self.events:
            started_on = [
                (event, idx)
                for event in self.events
                if event.is_terminal
                and event.stops_when_started_on_surface
                and (idx := event.initial_surface_index()) is not None
            ]
            if started_on:
                get_logger().info(
                    "Initial state lies on a terminal event surface; integration ends at t0."
                )
                for event, idx in started_on:
                    # `apply_action` copies the time, so it must be an array scalar; there is
                    # no step yet, so no dense output
                    event.apply_action(np.array(t0), y.copy(), None, self, idx)
                return

        # run
        niter = 0
        use_step_loop = self._step_loop_supported()
        resume_step_loop = use_step_loop
        while True:
            if resume_step_loop:
                # take as many steps as possible in compiled code; it hands back (uncommitted) the
                # first step that needs the Python loop below
                resume_step_loop = False
                t, h, niter, committed, failed = self._run_step_loop(t, h, y, niter)
                if failed:
                    # the Python loop handles the failing step; a kernel that failed once is
                    # likely to fail again on the steps that follow (they lie near a domain
                    # edge), so they are left to the Python loop too
                    use_step_loop = False
                if committed:
                    t_prev = t
                    y_prev = y[:]
                    # the cached event distances belong to the start of the integration
                    self.recompute_event_distances = True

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
            self.last_error = None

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
            resume_step_loop = use_step_loop

        self.finishing_function(t, y, spline_info, stop_check)

    def _step_loop_supported(self) -> bool:
        """Whether this integration can take its steps in the JIT-compiled loop
        (:meth:`few.odeint.dopr853.DOPR853Jitted.run_steps`).

        This needs adaptive stepping with the jitted RHS kernel, and no events other than the
        model-boundary stopping condition, for which the model must provide a boundary kernel.
        Debug logging, which records every step, keeps the integration in Python.
        """
        if not self.use_rhs_kernel or self.fix_step_size:
            return False
        if get_logger().isEnabledFor(logging.DEBUG):
            return False
        events = self.events or []
        if not all(event.is_model_boundary for event in events):
            return False
        if events and self.model.get_boundary_kernel() is None:
            return False
        return True

    def _run_step_loop(
        self, t: np.ndarray, h: np.ndarray, y: np.ndarray, niter: int
    ) -> Tuple[np.ndarray, np.ndarray, int, int, bool]:
        """Take steps in the JIT-compiled loop, committing them to the trajectory buffers.

        A kernel raising a ``ValueError`` (e.g. a root-finder failing to converge near a domain
        edge) is the failure the Python loop treats as a failed step: the steps committed before
        it stand, and the caller continues from there in Python. Any other exception is a
        defect, e.g. a numba typing error in a kernel or a mismatched argument tuple, and
        propagates.

        Args:
            t: Current time.
            h: Proposed size of the next step.
            y: Current state, updated in place.
            niter: Number of steps taken so far.

        Returns:
            (new time, new proposed step size, new step count, number of steps committed,
            whether a kernel raised)
        """
        if self.events:
            boundary_kernel = self.model.get_boundary_kernel()
            boundary_args = self.model.get_boundary_kernel_args()
        else:
            boundary_kernel = boundary_args = None

        float_state = np.array([float(t), float(h), 0.0, 0.0])
        int_state = np.array(
            [0, self.bad_num, self.bad_num_total, niter, self.integrator_step],
            dtype=np.int64,
        )
        step_before = self.integrator_step
        failed = False
        try:
            self.dopr.run_steps(
                boundary_kernel,
                boundary_args,
                self.integrate_backwards,
                y,
                float_state,
                int_state,
                self.t_cache,
                self.spline_cache,
                self.tmax,
                self.direction,
                self.max_step_size,
                self.max_iter,
                MAX_CONSECUTIVE_FAILED_STEPS,
            )
        except ValueError as error:
            # resume from the last committed step; the Python loop reports any genuine failure
            failed = True
            get_logger().info(
                "Compiled integration loop raised %r at t = %.6g; continuing in Python for "
                "the rest of the integration.",
                error,
                float_state[0],
            )

        self.bad_num = int(int_state[1])
        self.bad_num_total = int(int_state[2])
        self.integrator_step = int(int_state[4])
        return (
            np.array(float_state[0]),
            np.array(float_state[1]),
            int(int_state[3]),
            self.integrator_step - step_before,
            failed,
        )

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
        the integrator tolerance, and then call the event's action method. For non-passive events,
        a trajectory node is placed. Events occurring at the same point are subject to the
        restrictions described in `EventGroupBase`. With fixed stepping,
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

        # Gather every crossing in the step.
        # Each entry is (crossing time, event group index, index within group).
        crossings: list[tuple[float, int, int]] = []

        # an event applied at the previous node may be found again just after it, as its distance
        # there is ~0 and of uncertain sign: such repeat triggers are discarded
        retrigger_window = EVENT_COINCIDENCE_RTOL * abs(dT)

        # brentq requires an ascending bracket, which the step is not when stepping backwards
        bracket_low, bracket_high = (t_prev, t) if dT > 0 else (t, t_prev)

        for event_idx, event_group in enumerate(self.events):
            if self.recompute_event_distances:
                s = 0.0
                event_group.get_distances_to_events(
                    t_prev,
                    y_prev,
                    (s, dT, y_prev, spline_info),
                    self,
                    update_previous=True,
                )

            s = 1.0  # rescale factor for spline coefficients
            event_group.get_distances_to_events(
                t, y, (s, dT, y_prev, spline_info), self, update_previous=True
            )
            for ii in event_group.get_sign_changes():
                ii = int(ii)
                distance_args = (event_group, dT, t_prev, y_prev, spline_info, ii)
                distance_at_start = self._event_distance_wrap(t_prev, *distance_args)
                at_boundary = (
                    distance_at_start * event_group.distances_to_events[ii] >= 0
                )
                if at_boundary:
                    # The event is at the start of the step, to within rounding. Place it a
                    # coincidence tolerance after the start rather than exactly on it, which
                    # would make a node segment of zero length.
                    # This is assumed from the cached and re-evaluated distances at the start
                    # disagreeing in sign; their size is not checked, so a stale cached distance
                    # would also land here. Log both so that case can be spotted.
                    get_logger().debug(
                        "Event %s[%d] taken to be at the start of the step (t = %.17g): cached "
                        "distance there %.6g, re-evaluated %.6g, distance at end of step %.6g",
                        event_group.name,
                        ii,
                        t_prev,
                        event_group.previous_distances_to_events[ii],
                        distance_at_start,
                        event_group.distances_to_events[ii],
                    )
                    t_cross = t_prev + self.direction * min(
                        self._event_coincidence_tolerance(t_prev, dT), 0.5 * abs(dT)
                    )
                else:
                    # root-find to get crossing time
                    t_cross = brentq(
                        self._event_distance_wrap,  # the event distance function
                        bracket_low,
                        bracket_high,
                        args=distance_args,
                        maxiter=MAX_ITER,
                        xtol=INNER_THRESHOLD,
                        rtol=1e-15,
                        disp=True,
                    )
                if (event_idx, ii) in self._events_at_previous_node and (
                    at_boundary
                    or self.direction * (t_cross - t_prev) <= retrigger_window
                ):
                    continue
                # a step may overshoot the end of the integration: events beyond it do not occur
                if self.direction * (t_cross - self.tmax) > 0:
                    continue
                crossings.append((t_cross, event_idx, ii))

        if not crossings:
            self.recompute_event_distances = False
            self._events_at_previous_node = set()
            return t, y, spline_info, 0

        # order along the integration direction (stable, so ties keep the order of self.events)
        crossings.sort(key=lambda crossing: self.direction * crossing[0])

        # the step is cut short at the earliest event that is not passive
        node_crossings = [c for c in crossings if not self.events[c[1]].is_passive]
        if node_crossings:
            t_node = node_crossings[0][0]
            tolerance = self._event_coincidence_tolerance(t_node, dT)
            node_crossings = [
                c
                for c in node_crossings
                if self.direction * (c[0] - t_node) <= tolerance
            ]
            self._check_simultaneous_events(
                node_crossings, f"at the same point (t = {t_node})"
            )
            # passive events coinciding with the node are applied there
            passive_crossings = [
                (min(c[0], t_node) if self.direction > 0 else max(c[0], t_node), *c[1:])
                for c in crossings
                if self.events[c[1]].is_passive
                and self.direction * (c[0] - t_node) <= tolerance
            ]
        else:
            passive_crossings = crossings

        for t_cross, event_idx, group_idx in passive_crossings:
            s_cross = (t_cross - t_prev) / dT
            y_cross = evaluate_single_dense_output_given_coefficients(
                s_cross, y_prev, spline_info
            )
            self._apply_passive_action(
                self.events[event_idx],
                t_cross,
                y_cross,
                (s_cross, dT, y_prev, spline_info),
                group_idx,
            )

        if not node_crossings:
            # passive events leave the step untouched, and the distances computed at its end stand
            self.recompute_event_distances = False
            self._events_at_previous_node = set()
            return t, y, spline_info, 0

        # brentq returns a Python float; the event machinery (and `apply_action` in particular)
        # expects an array scalar
        t_surf = np.float64(t_node)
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

        self._events_at_previous_node = {
            (event_idx, group_idx)
            for _, event_idx, group_idx in node_crossings + passive_crossings
        }

        y_act, stop = self._apply_node_actions(
            t_surf, y_surf, (s_new, dT_new, y_prev, spline_info), node_crossings
        )
        return t_surf, y_act, spline_info, stop

    def _event_coincidence_tolerance(self, t: float, dT: float) -> float:
        """Separation in time below which two events are considered to occur at the same point.

        Covers the accuracy of the root-finder, and the resolution of floating point at ``t``.
        """
        return max(
            4 * INNER_THRESHOLD,
            EVENT_COINCIDENCE_RTOL * abs(dT),
            4 * np.spacing(abs(t)),
        )

    def _check_simultaneous_events(
        self, node_crossings: list[tuple[float, int, int]], where: str
    ) -> None:
        """Check that non-passive events occurring at the same point can all be applied.

        Args:
            node_crossings: (time, event group index, index within group) of each event.
            where: Description of where the events occurred, for the error message.

        Raises:
            ValueError: If the events cannot be applied together.
        """
        if len(node_crossings) < 2:
            return
        if all(
            self.events[event_idx].is_terminal for _, event_idx, _ in node_crossings
        ):
            return
        described = [
            (self.events[event_idx].name, group_idx)
            for _, event_idx, group_idx in node_crossings
        ]
        raise ValueError(
            f"Events {described} were triggered {where}, and at least one "
            f"of them modifies the state of the integration. The result would depend on the "
            f"order in which they are applied, so this is not supported."
        )

    def _apply_passive_action(
        self,
        event: EventGroupBase,
        t: float,
        y: np.ndarray,
        spline_info: tuple | None,
        group_idx: int,
    ) -> None:
        """Apply the action of a passive event, checking that it leaves the state unchanged.

        Raises:
            ValueError: If the action changes the state.
        """
        get_logger().debug(
            "Passive event %s triggered at t = %.2g, y = %s", event.name, t, y
        )
        # a copy, so that the integration state is safe from an action that changes it in place
        y_out = event.apply_action(
            np.float64(t), y.copy(), spline_info, self, group_idx
        )
        if not np.array_equal(y_out, y):
            raise ValueError(
                f"Passive event {event.name} changed the state at t = {t}, from {y} to "
                f"{y_out}. Passive events must leave the state unchanged; set `is_passive` to "
                f"False for events that modify it."
            )

    def _apply_node_actions(
        self,
        t: np.float64,
        y: np.ndarray,
        spline_info: tuple | None,
        node_crossings: list[tuple[float, int, int]],
    ) -> Tuple[np.ndarray, int]:
        """Apply the actions of the non-passive events at a trajectory node.

        These have already been checked by `_check_simultaneous_events`, so are either a single
        modifying event or any number of terminal events.

        Returns:
            (new state, stop flag)
        """
        for _, event_idx, group_idx in node_crossings:
            get_logger().debug(
                "Event %s triggered at t = %.2g, y = %s",
                self.events[event_idx].name,
                t,
                y,
            )

        if self.events[node_crossings[0][1]].is_terminal:
            for _, event_idx, group_idx in node_crossings:
                self.events[event_idx].apply_action(t, y, spline_info, self, group_idx)
            return y, 1

        ((_, event_idx, group_idx),) = node_crossings
        y_act = self.events[event_idx].apply_action(t, y, spline_info, self, group_idx)

        # the action may have adjusted the model parameters, which the kernel args bake in
        self.refresh_rhs_kernel_args()

        # now update the distances to all events (on the next iteration, in case derivative info is needed)
        self.recompute_event_distances = True

        return y_act, 0

    def handle_discrete_events(
        self,
        t: float,
        y: np.ndarray,
        t_prev: float,
        y_prev: np.ndarray,
    ) -> Tuple[float, np.ndarray, None, int]:
        """
        Handle events for fixed stepping, where there is no dense output to locate them with.

        All events triggered within a step are applied at its end. As their order within the step
        is unknown, they are subject to the same restrictions as events occurring at the same
        point with adaptive stepping (see `EventGroupBase`).

        Args:
            t: Integration time at the end of the step.
            y: System state at the end of the step.
            t_prev: Integration time at the start of the step.
            y_prev: System state at the start of the step.

        Returns:
            (new time, new state, None, stop flag)

        Raises:
            ValueError: If events triggered in the same step cannot be applied together.
        """
        # the step overshot the end of the integration, and will be discarded
        if self.direction * (t - self.tmax) > 0:
            return t, y, None, 0

        triggered = []
        for event_idx, event_group in enumerate(self.events):
            if self.recompute_event_distances:
                event_group.get_distances_to_events(
                    t_prev, y_prev, None, self, update_previous=True
                )
            event_group.get_distances_to_events(t, y, None, self, update_previous=True)
            triggered.extend(
                (t, event_idx, int(ii)) for ii in event_group.get_sign_changes()
            )

        if not triggered:
            self.recompute_event_distances = False
            return t, y, None, 0

        node_crossings = [c for c in triggered if not self.events[c[1]].is_passive]
        self._check_simultaneous_events(
            node_crossings,
            f"in the same fixed step, ending at t = {t}. With fixed stepping, their order "
            f"within the step is unknown; reduce the step size dt to separate them",
        )

        for _, event_idx, group_idx in triggered:
            if self.events[event_idx].is_passive:
                self._apply_passive_action(
                    self.events[event_idx], t, y, None, group_idx
                )

        if not node_crossings:
            self.recompute_event_distances = False
            return t, y, None, 0

        # `apply_action` copies the time, so it must be an array scalar
        y_act, stop = self._apply_node_actions(np.float64(t), y, None, node_crossings)
        return t, y_act, None, stop

    def initialize_integrator(
        self,
        t0,
        y0,
        abs_tol: float = DEFAULT_ABS_TOL,
        rel_tol: float = DEFAULT_REL_TOL,
        fix_step_size: bool = False,
        integrate_backwards: bool = False,
        max_step_size: Optional[float] = None,
        predictive_step_size: bool = DEFAULT_PREDICTIVE_STEP_SIZE,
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

        self.buffer_length = self._initial_buffer_length
        self.t_cache = np.zeros((self.buffer_length,))
        self.spline_cache = np.zeros((self.buffer_length, self.nparams, 8))

        self.integrator_step = 0
        self.bad_num = 0
        self.bad_num_total = 0
        self.last_error = None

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
        self._events_at_previous_node: set[tuple[int, int]] = set()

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

    def _release_buffers(self) -> None:
        """Release trajectory scratch buffers and restore the initial buffer length."""
        self.t_cache = np.empty((0,), dtype=np.float64)
        self.spline_cache = np.empty((0, self.nparams, 8), dtype=np.float64)
        self.integrator_step = 0
        self.buffer_length = self._initial_buffer_length
        self.last_error = None
        if self.events is not None:
            for ev in self.events:
                ev.trigger_locations = {k: [] for k in range(ev.num_events)}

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

        # an initial state tolerated just outside its bounds starts on them instead
        y0 = self.model.normalise_state_vector(y0)

        self.duration = duration
        self.dt = dt

        # Update model const_args
        self.model.set_parameters(const_args)
        # a backward integration may step slightly beyond an outer edge of the model's domain
        # (evaluated on the edge), so the step crossing the backward boundary can complete and
        # the boundary event locate the crossing; reset afterwards, so that the model evaluated
        # directly is unaffected
        backwards = kwargs.get("integrate_backwards", False)
        self.model.outer_edge_margin = OUTER_EDGE_MARGIN if backwards else 0.0
        try:
            self.refresh_rhs_kernel_args()

            # update settings, reset counters and tune initial step size
            self.initialize_integrator(t0, y0, **kwargs)

            # run integration
            self.integrate(t0, y0)
        except Exception:
            self._release_buffers()
            raise
        finally:
            self.model.outer_edge_margin = 0.0
            self.refresh_rhs_kernel_args()

        return (self.t.copy(), self.y.copy())
