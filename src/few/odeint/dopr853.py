from typing import Optional

import numpy as np
from scipy.integrate._ivp import dop853_coefficients

from ..core.jit import jit, jit_no_cache
from .base import RHS_KERNEL_FAILURE, RHS_KERNEL_SUCCESS

# Multiply steps computed from asymptotic behaviour of errors by this.
SAFETY = 0.9

MIN_FACTOR = 0.2  # Minimum allowed decrease in a step size.
MAX_FACTOR = 10  # Maximum allowed increase in a step size.
# Floor on the remembered error, to bound the predictive step-size factor.
MIN_ERROR_ACCEPTED = 1e-2

# Default integrator settings, used by `initialise_integrator`.
DEFAULT_ABS_TOL = 1e-9
"""Default absolute tolerance of the integrator. The single definition of the default: the
trajectory interface (:class:`few.trajectory.base.TrajectoryBase`) and
:meth:`few.odeint.integrate.Integrate.initialize_integrator` default to it too."""
DEFAULT_REL_TOL = 0.0
"""Default relative tolerance of the integrator, shared as for :data:`DEFAULT_ABS_TOL`."""
DEFAULT_FIX_STEP_SIZE = False
DEFAULT_PREDICTIVE_STEP_SIZE = True

# Initial step-size controller state, restored whenever the integrator is (re)initialised.
DEFAULT_PREVIOUS_STEP_REJECTED = False
# Size of the last accepted step. Zero means no step has been accepted yet, which disables
# the predictive (Gustafsson) controller for the first step.
DEFAULT_H_ACCEPTED = 0.0
# Error norm of the last accepted step (only used once `h_accepted` is non-zero).
DEFAULT_ERROR_NORM_ACCEPTED = 1.0

# Some additional constants for the controller
beta = 0.0
alpha = 1.0 / 8.0 - beta * 0.2
safe = 0.9
minscale = 1.0 / 3.0
maxscale = 6.0


def dense_output_at_indices(
    spline_coeffs: np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
    t: Optional[np.ndarray[tuple[int], np.dtype[np.float64]]] = None,
    indices: np.ndarray[tuple[int], np.dtype[np.int64]] | int | None = None,
    parameter_indices: Optional[np.ndarray[tuple[int], np.dtype[np.int64]]] = None,
    order: int = 0,
) -> np.ndarray:
    """
    Evaluate the dense output at specific indices, directly from spline coefficients.
    No interpolation over time is done here (but is implicit in the derivatives, which
    still depend on the continuous solution).

    Args:
        spline_coeffs: The spline coefficients, of shape (nsegments, nparams, 8).
        t: The time values corresponding to the spline segments. Must be provided for derivatives.
        indices (Optional): The indices of the spline segments to evaluate. If None, all segments are evaluated.
        parameter_indices (Optional): The parameter indices to evaluate. If None, all parameters are evaluated.
        order: The order of the derivative to compute. Defaults to 0.
    Returns:
        np.ndarray: The evaluated dense output at the specified indices.
    """
    if indices is None:
        indices = np.arange(spline_coeffs.shape[0])
    if parameter_indices is None:
        parameter_indices = np.arange(spline_coeffs.shape[1])

    spline_coeffs_of_interest = spline_coeffs[
        np.atleast_1d(indices)[:, None], np.atleast_1d(parameter_indices), :
    ]

    if order == 0:
        return spline_coeffs_of_interest[:, np.atleast_1d(parameter_indices), 0]

    else:
        if t is None:
            raise ValueError(
                "Time values 't' must be provided for derivative evaluation."
            )

        rcont2 = spline_coeffs_of_interest[:, :, 1]
        rcont3 = spline_coeffs_of_interest[:, :, 2]
        rcont4 = spline_coeffs_of_interest[:, :, 3]
        rcont5 = spline_coeffs_of_interest[:, :, 4]
        rcont6 = spline_coeffs_of_interest[:, :, 5]
        rcont7 = spline_coeffs_of_interest[:, :, 6]

        if order == 1:
            d_by_ds = rcont2 + rcont3
        elif order == 2:
            d_by_ds = -2 * (rcont3 - rcont4 - rcont5)
        elif order == 3:
            d_by_ds = -6 * (rcont4 + 2 * rcont5 - rcont6 - rcont7)
        else:
            raise ValueError(
                f"Order {order} is not supported. Supported orders are 0, 1, 2, and 3."
            )

        # Scale by dt/ds = diffs (x) to get derivative with respect to t
        derivative = (
            d_by_ds
            / np.diff(t, append=t[-1] + (t[-1] - t[-2]))[np.atleast_1d(indices)][
                :, None
            ]
            ** order
        )

        return derivative


@jit
def _evaluate_single_dense_output(
    s, s2, s3, s4, s5, s6, y, spline_coeffs, order, scale
):
    """JIT kernel of `evaluate_single_dense_output_given_coefficients`, for coefficients of
    shape ``(7, nparams)``, given the powers ``s2, ..., s6`` of ``s`` and the scale
    ``scale = dt**order`` of the derivative."""
    num_elements = y.shape[0]
    y_out = np.empty(num_elements)

    if order == 0:
        for j in range(num_elements):
            value = 0.0
            for i in range(7):
                value += spline_coeffs[6 - i, j]
                if i % 2 == 0:
                    value *= s
                else:
                    value *= 1 - s
            y_out[j] = value + y[j]
        return y_out

    # the weights of rcont2, ..., rcont8 in the derivative with respect to s
    weights = np.zeros(7)
    if order == 1:
        weights[0] = 1.0
        weights[1] = 1 - 2 * s
        weights[2] = 2 * s - 3 * s2
        weights[3] = 2 * s - 6 * s2 + 4 * s3
        weights[4] = 3 * s2 - 8 * s3 + 5 * s4
        weights[5] = 3 * s2 - 12 * s3 + 15 * s4 - 6 * s5
        weights[6] = 4 * s3 - 15 * s4 + 18 * s5 - 7 * s6
        first = 0
    elif order == 2:
        weights[1] = -2.0
        weights[2] = 2 - 6 * s
        weights[3] = 2 - 12 * s + 12 * s2
        weights[4] = 6 * s - 24 * s2 + 20 * s3
        weights[5] = 6 * s - 36 * s2 + 60 * s3 - 30 * s4
        weights[6] = 12 * s2 - 60 * s3 + 90 * s4 - 42 * s5
        first = 1
    else:
        weights[2] = -6.0
        weights[3] = -12 + 24 * s
        weights[4] = 6 - 48 * s + 60 * s2
        weights[5] = 6 - 72 * s + 180 * s2 - 120 * s3
        weights[6] = 24 * s - 180 * s2 + 360 * s3 - 210 * s4
        first = 2

    # scale by dt/ds to get the derivative with respect to t
    for j in range(num_elements):
        d_by_ds = spline_coeffs[first, j] * weights[first]
        for i in range(first + 1, 7):
            d_by_ds += spline_coeffs[i, j] * weights[i]
        y_out[j] = d_by_ds / scale
    return y_out


def evaluate_single_dense_output_given_coefficients(
    s: float,
    y: np.ndarray,
    spline_coeffs: np.ndarray,
    order: int = 0,
    dt: Optional[float] = None,
) -> np.ndarray:
    """
    Evaluate the dense output given the spline coefficients for a single point.
    This is optimised for evaluation in a single spline segment.
    Args:
        s (float): The normalised time during the segment (between 0 and 1).
        y (np.ndarray): The initial value at the start of the segment.
        spline_coeffs (np.ndarray): The spline coefficients, of shape (7, nparams).
        order (int): The order of the derivative to compute. Defaults to 0.
        dt (float): The length of the segment in time, required for derivatives.
    """
    assert spline_coeffs.ndim == 2 and spline_coeffs.shape[0] == 7
    if order not in (0, 1, 2, 3):
        raise ValueError(
            f"Order {order} is not supported. Supported orders are 0, 1, 2, and 3."
        )
    if order > 0 and dt is None:
        raise ValueError("dt must be provided for derivative evaluation.")

    s = float(s)
    return _evaluate_single_dense_output(
        s,
        s**2,
        s**3,
        s**4,
        s**5,
        s**6,
        np.asarray(y, dtype=np.float64),
        spline_coeffs,
        order,
        1.0 if order == 0 else dt**order,
    )


def evaluate_dense_output_given_coefficients(
    t_new: np.ndarray, t_old: np.ndarray, spline_coeffs: np.ndarray, order: int = 0
) -> np.ndarray:
    """
    Evaluate the dense output given the spline coefficients.
    Args:
        t_new (np.ndarray): The new time values to evaluate.
        t_old (np.ndarray): The old time values used for the spline. May be either increasing
            (forwards integration) or decreasing (backwards integration).
        spline_coeffs (np.ndarray): The spline coefficients, of shape (nsegments, nparams, 8).
        order (int): The order of the derivative to compute. Defaults to 0.
    Returns:
        np.ndarray: The evaluated dense output.
    """

    t_min = t_old.min()
    t_max = t_old.max()

    if not np.all((t_min <= t_new) & (t_new <= t_max)):
        raise ValueError(
            f"All t_new values must be between t_min ({t_min}) and t_max ({t_max})."
        )

    npoints = t_old.shape[0]
    if t_old[-1] < t_old[0]:  # backwards integration: time decreases along the solution
        segments = npoints - 1 - np.searchsorted(t_old[::-1], t_new, side="left")
        np.clip(segments, 0, npoints - 2, out=segments)
    else:
        segments = np.searchsorted(t_old, t_new, side="right") - 1
        segments[t_new == t_max] = npoints - 2  # there is 1 less spline segment

    # NOT MEMORY EFFICIENT
    tmp_coeffs = spline_coeffs[segments, :, 1:]
    tmp_t_old = t_old[segments]
    x = ((t_new - tmp_t_old) / np.diff(t_old)[segments])[:, None]

    assert spline_coeffs.ndim == 3 and spline_coeffs.shape[-1] == 8

    y_out = np.zeros(
        (
            len(x),
            tmp_coeffs.shape[1],
        ),
    )

    if order == 0:
        tmp_y_old = spline_coeffs[segments, :, 0]

        for i, f in enumerate(reversed(tmp_coeffs.transpose(2, 1, 0))):
            y_out += f.T
            if i % 2 == 0:
                y_out *= x
            else:
                y_out *= 1 - x

        y_out += tmp_y_old

        return y_out

    else:
        rcont2 = tmp_coeffs[:, :, 0]
        rcont3 = tmp_coeffs[:, :, 1]
        rcont4 = tmp_coeffs[:, :, 2]
        rcont5 = tmp_coeffs[:, :, 3]
        rcont6 = tmp_coeffs[:, :, 4]
        rcont7 = tmp_coeffs[:, :, 5]
        rcont8 = tmp_coeffs[:, :, 6]

        s = x
        s2 = s**2
        s3 = s**3
        s4 = s**4
        s5 = s**5
        s6 = s**6

        if order == 1:
            d_by_ds = (
                rcont2
                + rcont3 * (1 - 2 * s)
                + rcont4 * (2 * s - 3 * s2)
                + rcont5 * (2 * s - 6 * s2 + 4 * s3)
                + rcont6 * (3 * s2 - 8 * s3 + 5 * s4)
                + rcont7 * (3 * s2 - 12 * s3 + 15 * s4 - 6 * s5)
                + rcont8 * (4 * s3 - 15 * s4 + 18 * s5 - 7 * s6)
            )
        elif order == 2:
            d_by_ds = (
                -2 * rcont3
                + rcont4 * (2 - 6 * s)
                + rcont5 * (2 - 12 * s + 12 * s2)
                + rcont6 * (6 * s - 24 * s2 + 20 * s3)
                + rcont7 * (6 * s - 36 * s2 + 60 * s3 - 30 * s4)
                + rcont8 * (12 * s2 - 60 * s3 + 90 * s4 - 42 * s5)
            )
        elif order == 3:
            d_by_ds = (
                -6 * rcont4
                + rcont5 * (-12 + 24 * s)
                + rcont6 * (6 - 48 * s + 60 * s2)
                + rcont7 * (6 - 72 * s + 180 * s2 - 120 * s3)
                + rcont8 * (24 * s - 180 * s2 + 360 * s3 - 210 * s4)
            )
        else:
            raise ValueError(
                f"Order {order} is not supported. Supported orders are 0, 1, 2, and 3."
            )

        # Scale by dt/ds = diffs (x) to get derivative with respect to t
        derivative = d_by_ds / np.diff(t_old)[segments][:, None] ** order

        return derivative


@jit
def _rescale_spline_coefficients_scalar(spline_coeffs, s_new, out):
    """Scalar kernel for `rescale_spline_coefficients_to_new_interval`, for 2D
    coefficients whose last axis ends with the seven dense-output coefficients (any leading
    entries, such as the node value, are copied unchanged).
    """
    n, length = spline_coeffs.shape
    first = length - 7
    s = s_new
    s2 = s**2
    s3 = s**3.0
    s4 = s**4.0
    s5 = s**5.0
    s6 = s**6.0
    s7 = s**7.0
    for i in range(n):
        c = spline_coeffs[i, first:]
        o = out[i, first:]
        for j in range(first):
            out[i, j] = spline_coeffs[i, j]
        rcont2 = c[0]
        rcont3 = c[1]
        rcont4 = c[2]
        rcont5 = c[3]
        rcont6 = c[4]
        rcont7 = c[5]
        rcont8 = c[6]
        o[0] = s * (
            rcont2
            - (-1 + s)
            * (
                rcont3
                + s
                * (
                    rcont4
                    - (-1 + s)
                    * (rcont5 + s * (rcont6 - (-1 + s) * (rcont7 + rcont8 * s)))
                )
            )
        )
        o[1] = s2 * (
            rcont3
            + (-1 + s)
            * (
                rcont4
                - (-1 + s) * (rcont5 + s * (rcont6 - (-1 + s) * (rcont7 + rcont8 * s)))
            )
        )
        o[2] = s3 * (
            rcont4
            + (-1 + s)
            * (
                -2 * rcont5
                + rcont6
                - 3 * rcont6 * s
                + (-1 + s) * (rcont7 * (-1 + 4 * s) + rcont8 * s * (-2 + 5 * s))
            )
        )
        o[3] = s4 * (
            rcont5
            - (-1 + s)
            * (-2 * rcont6 + (-1 + s) * (3 * rcont7 - rcont8 + 4 * rcont8 * s))
        )
        o[4] = s5 * (rcont6 - 3 * (-1 + s) * (rcont7 + rcont8 * (-1 + 2 * s)))
        o[5] = (rcont7 + 3 * rcont8 * (-1 + s)) * s6
        o[6] = rcont8 * s7
    return out


def rescale_spline_coefficients_to_new_interval(
    spline_coeffs: np.ndarray, s_new: float | np.ndarray
):
    assert spline_coeffs.ndim in (2, 3)

    if (
        spline_coeffs.ndim == 2
        and spline_coeffs.shape[-1] >= 7
        and np.ndim(s_new) == 0
        and spline_coeffs.dtype == np.float64
    ):
        # the common case (one step, rescaled once per event), without the array overheads
        return _rescale_spline_coefficients_scalar(
            spline_coeffs, float(s_new), np.empty_like(spline_coeffs)
        )

    s_new = np.asarray(s_new)
    if s_new.ndim > 0:
        s_new = s_new[..., None]

    # Extract the coefficients of the spline over the last time step
    rcont2 = spline_coeffs[..., -7]
    rcont3 = spline_coeffs[..., -6]
    rcont4 = spline_coeffs[..., -5]
    rcont5 = spline_coeffs[..., -4]
    rcont6 = spline_coeffs[..., -3]
    rcont7 = spline_coeffs[..., -2]
    rcont8 = spline_coeffs[..., -1]

    spline_coeffs = spline_coeffs.copy()

    # Update the spline info (computed in by Niels in the Mathematica FEW_splines.nb)
    spline_coeffs[..., -7] = s_new * (
        rcont2
        - (-1 + s_new)
        * (
            rcont3
            + s_new
            * (
                rcont4
                - (-1 + s_new)
                * (rcont5 + s_new * (rcont6 - (-1 + s_new) * (rcont7 + rcont8 * s_new)))
            )
        )
    )
    spline_coeffs[..., -6] = s_new**2 * (
        rcont3
        + (-1 + s_new)
        * (
            rcont4
            - (-1 + s_new)
            * (rcont5 + s_new * (rcont6 - (-1 + s_new) * (rcont7 + rcont8 * s_new)))
        )
    )
    spline_coeffs[..., -5] = s_new**3 * (
        rcont4
        + (-1 + s_new)
        * (
            -2 * rcont5
            + rcont6
            - 3 * rcont6 * s_new
            + (-1 + s_new)
            * (rcont7 * (-1 + 4 * s_new) + rcont8 * s_new * (-2 + 5 * s_new))
        )
    )
    spline_coeffs[..., -4] = s_new**4 * (
        rcont5
        - (-1 + s_new)
        * (-2 * rcont6 + (-1 + s_new) * (3 * rcont7 - rcont8 + 4 * rcont8 * s_new))
    )
    spline_coeffs[..., -3] = s_new**5 * (
        rcont6 - 3 * (-1 + s_new) * (rcont7 + rcont8 * (-1 + 2 * s_new))
    )
    spline_coeffs[..., -2] = (rcont7 + 3 * rcont8 * (-1 + s_new)) * s_new**6
    spline_coeffs[..., -1] = rcont8 * s_new**7

    return spline_coeffs


def extend_spline_coefficients_to_final_interval(spline_coeffs: np.ndarray) -> None:
    """
    Extends the spline coefficients to the final node, allowing for derivative evaluation at the final time step.
    This uses the spline coefficients of the previous node, setting the new coefficients such that the first
    three derivative orders can be evaluated in the usual way (with `dense_output_at_indices`) at the final time step.

    Parameters
    ----------
    spline_coeffs : np.ndarray
        The spline coefficients, of shape (nsegments, nparams, 8). The last segment is the one to be extended.
        Is updated in-place to contain the extended coefficients.
    """
    spline_coeffs[-1, :, :] = 0
    spline_coeffs[-1, :, 0] = spline_coeffs[-2, :, 0] + spline_coeffs[-2, :, 1]
    spline_coeffs[-1, :, 1] = (
        spline_coeffs[-2, :, 1] - spline_coeffs[-2, :, 2] - spline_coeffs[-2, :, 3]
    )
    spline_coeffs[-1, :, 3] = (
        -spline_coeffs[-2, :, 2]
        - 2 * spline_coeffs[-2, :, 3]
        + spline_coeffs[-2, :, 4]
        + spline_coeffs[-2, :, 5]
    )
    spline_coeffs[-1, :, 5] = (
        spline_coeffs[-1, :, 3]
        - spline_coeffs[-2, :, 3]
        + 2 * spline_coeffs[-2, :, 4]
        + 3 * spline_coeffs[-2, :, 5]
        - spline_coeffs[-2, :, 6]
        - spline_coeffs[-2, :, 7]
    )


def reverse_spline_coefficients(spline_coeffs: np.ndarray) -> np.ndarray:
    """TODO: add docstring"""
    new_spline_coeffs = (
        spline_coeffs.copy()
    )  # np.roll(spline_coeffs.copy(), axis=0, shift=10)
    new_spline_coeffs[..., 0] = spline_coeffs[..., 0] + spline_coeffs[..., 1]
    new_spline_coeffs[..., 1] = -spline_coeffs[..., 1]
    new_spline_coeffs[..., 2] = spline_coeffs[..., 2] + spline_coeffs[..., 3]
    new_spline_coeffs[..., 3] = -spline_coeffs[..., 3]
    new_spline_coeffs[..., 4] = spline_coeffs[..., 4] + spline_coeffs[..., 5]
    new_spline_coeffs[..., 5] = -spline_coeffs[..., 5]
    new_spline_coeffs[..., 6] = spline_coeffs[..., 6] + spline_coeffs[..., 7]
    new_spline_coeffs[..., 7] = -spline_coeffs[..., 7]

    return new_spline_coeffs


def split_spline_coefficients(spline_coeffs, frac):
    """TODO: add docstring"""
    frac = np.atleast_1d(np.asarray(frac, dtype=float))
    if not np.all((0 < frac) & (frac < 1)):
        raise ValueError("New spline knots must be between 0 and 1")

    edges = np.concatenate(([0.0], frac, [1.0]))
    a, b = edges[:-1], edges[1:]

    coeffs_batch = np.broadcast_to(spline_coeffs, (len(a), *spline_coeffs.shape))

    # For a subinterval [a,b], the polynomial P(a+(b-a)*u)
    new_spline_coefs = rescale_spline_coefficients_to_new_interval(coeffs_batch, b)
    new_spline_coefs = reverse_spline_coefficients(new_spline_coefs)
    new_spline_coefs = rescale_spline_coefficients_to_new_interval(
        new_spline_coefs, (b - a) / b
    )
    new_spline_coefs = reverse_spline_coefficients(new_spline_coefs)

    return new_spline_coefs


class DOPR853:
    """
    Dormand-Prince 8(5,3) integrator helper class for solving ODEs and constructing dense output coefficients.

    This class is designed to be used with a callable ODE object that takes the form `f(t, y, dydt)` where `dydt` is an output array
    that the ODE call fills with the derivatives.

    For use with `few.odeint.integrate.Integrate` --- as an end user, you should not need to interact with this class directly.

    Args:
        ode: Callable ``ode(x, y, dydx)`` that writes the derivatives at ``(x, y)`` into ``dydx``.
        state_vector_length: Length of the state vector, if known ahead of time, so that the
            stage buffers can be allocated up front.
    """

    # `K` is a view of the first stages of `K_extended`, and the steps write through it. Pickling
    # would turn the two into independent copies, silently corrupting the dense output, so the
    # view is dropped and re-created instead.
    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("K", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "K_extended" in state:
            self.K = self.K_extended[: self.n_stages + 1]

    def __init__(self, ode, state_vector_length=None):
        self.ode = ode
        """callable: ``ode(x, y, dydx)``, writing the derivatives at ``(x, y)`` into ``dydx``."""

        self.n_stages = n_stages = dop853_coefficients.N_STAGES
        """int: Number of Runge-Kutta stages in a step, excluding the final derivative
        evaluation at the end of the step."""
        self.order = 8
        """int: Order of the propagated solution."""
        self.error_estimator_order = 7
        """int: Order used for the error estimate when adapting the step size."""
        self.error_exponent = -1 / (self.error_estimator_order + 1)
        """float: Exponent applied to the error norm by the step-size controller."""
        self.A = np.asarray(dop853_coefficients.A[:n_stages, :n_stages])
        """np.ndarray: Butcher tableau stage coupling matrix, shape ``(n_stages, n_stages)``.
        Stage ``s`` is evaluated at ``y + h * sum_q A[s, q] * K[q]``."""
        self.B = np.asarray(dop853_coefficients.B)
        """np.ndarray: Butcher tableau weights combining the stages into the 8th-order solution
        at the end of the step, ``y + h * sum_q B[q] * K[q]``."""
        self.C = np.asarray(dop853_coefficients.C[:n_stages])
        """np.ndarray: Butcher tableau nodes: stage ``s`` is evaluated at ``x + C[s] * h``."""
        self.E3 = np.asarray(dop853_coefficients.E3)
        """np.ndarray: Stage weights for the embedded 3rd-order error estimate."""
        self.E5 = np.asarray(dop853_coefficients.E5)
        """np.ndarray: Stage weights for the embedded 5th-order error estimate."""
        self.D = np.asarray(dop853_coefficients.D)
        """np.ndarray: Matrix mapping the extended stages ``K_extended`` onto the higher-order
        dense-output coefficients (rows ``3:`` of ``F``)."""

        self.A_EXTRA = np.asarray(dop853_coefficients.A[n_stages + 1 :])
        """np.ndarray: Stage coupling coefficients for the extra stages needed for dense
        output (the rows of ``K_extended`` beyond ``K``)."""
        self.C_EXTRA = np.asarray(dop853_coefficients.C[n_stages + 1 :])
        """np.ndarray: Nodes (fractions of ``h``) for the extra dense-output stages."""
        self.INTERPOLATOR_POWER = dop853_coefficients.INTERPOLATOR_POWER
        """int: Number of dense-output coefficients per state element (rows of ``F``)."""
        self.fix_step = DEFAULT_FIX_STEP_SIZE
        """bool: If ``True``, every step is accepted and the step size is never adapted."""
        self.predictive_step_size = DEFAULT_PREDICTIVE_STEP_SIZE
        """bool: Whether the step-size controller also uses the Gustafsson predictive
        estimate, based on the previous accepted step."""
        self._reset_step_size_controller()

        self.E53arr = np.array([self.E5, self.E3]).T
        """np.ndarray: ``E5`` and ``E3`` stacked as columns, shape ``(n_stages + 1, 2)``, so
        both error estimates come from a single product with ``K``."""

        self.state_vector_length = state_vector_length
        """int: Length of the state vector the buffers are currently sized for."""
        if state_vector_length is not None:
            self.K_extended = np.empty(
                (dop853_coefficients.N_STAGES_EXTENDED, state_vector_length),
            )
            """np.ndarray: Stage derivatives ``dy/dx`` of the current step, one row per
            stage, including the extra stages evaluated for dense output."""
            self.K = self.K_extended[: self.n_stages + 1]
            """np.ndarray: View of the first ``n_stages + 1`` rows of ``K_extended``: the
            stage derivatives used to take the step, with the derivative at the end of the
            step in ``K[-1]``. Must remain a view, as steps write through it."""
            self.F = np.empty(
                (dop853_coefficients.INTERPOLATOR_POWER, state_vector_length),
            )
            """np.ndarray: Dense-output (interpolating polynomial) coefficients for the most
            recent step, shape ``(INTERPOLATOR_POWER, state_vector_length)``."""
            self.state_vector_length = -1  # make numeric to enable comparisons later

    def _reset_step_size_controller(self):
        """Restore the step-size controller state to that before the first step."""
        self.previous_step_rejected = DEFAULT_PREVIOUS_STEP_REJECTED
        """bool: Whether the last attempted step was rejected; if so, the next step size is
        not allowed to grow."""
        self.h_accepted = DEFAULT_H_ACCEPTED
        """float: Size of the last accepted step (negative when integrating backwards), or
        zero before the first accepted step, which disables the predictive controller."""
        self.error_norm_accepted = DEFAULT_ERROR_NORM_ACCEPTED
        """float: Error norm of the last accepted step, floored at `MIN_ERROR_ACCEPTED`."""

    def initialise_integrator(
        self,
        abs_tol=DEFAULT_ABS_TOL,
        rel_tol=DEFAULT_REL_TOL,
        fix_step_size=DEFAULT_FIX_STEP_SIZE,
        state_vector_length=None,
        predictive_step_size=DEFAULT_PREDICTIVE_STEP_SIZE,
    ):
        """Set the integrator options and reset the step-size controller.

        Args:
            abs_tol: Absolute error tolerance, scalar or per state element.
            rel_tol: Relative error tolerance, scalar or per state element.
            fix_step_size: If ``True``, every step is accepted and ``h`` is never adapted.
            state_vector_length: Length of the state vector. Required.
            predictive_step_size: If ``True``, combine the standard error-based step-size
                controller with the Gustafsson predictive controller, which uses the previous
                accepted step and its error.
        """
        self.abs_tol = abs_tol
        """float | np.ndarray: Absolute error tolerance, scalar or per state element."""
        self.rel_tol = rel_tol
        """float | np.ndarray: Relative error tolerance, scalar or per state element."""
        self.fix_step = fix_step_size
        self.predictive_step_size = predictive_step_size
        self._reset_step_size_controller()

        assert state_vector_length is not None
        self.state_vector_length = state_vector_length

    def dormandPrinceSteps(
        self,
        x,
        solOld,
        h,
    ):
        """Evaluate the Runge-Kutta stages and advance the solution by one step of size `h`.

        Fills ``self.K`` with the stage derivatives (including the derivative at the end of the
        step, in ``K[-1]``) and overwrites `solOld` in-place with the 8th-order solution at
        ``x + h``. No error control is done here.

        Args:
            x: Value of the independent variable (time) at the start of the step.
            solOld: State vector at `x`; overwritten with the state at ``x + h``.
            h: Step size in `x`; negative when integrating backwards.
        """
        arg = solOld.copy()
        xCurrent = x.copy()

        self.ode(xCurrent, arg, self.K[0])
        for s, (a, c) in enumerate(zip(self.A[1:], self.C[1:]), start=1):
            dy = (
                np.dot(
                    self.K[:s].T,
                    a[:s],
                ).T
                * h
            )
            xCurrent = x + c * h
            arg = solOld + dy
            self.ode(xCurrent, arg, self.K[s])

        arg = solOld + h * np.dot(self.K[:-1].T, self.B).T
        xCurrent = x + h
        self.ode(xCurrent, arg, self.K[-1])

        solOld[:] = arg[:]

    # Error calculation
    def error(
        self,
        solOld,
        solNew,
        h,
    ):
        """Scaled error norm of the step just taken, from the embedded 5th/3rd-order estimates.

        Uses the stage derivatives left in ``self.K`` by `dormandPrinceSteps`. Each element is
        scaled by ``abs_tol + max(|solOld|, |solNew|) * rel_tol``, so a value below 1 means the
        step meets the requested tolerance.

        Args:
            solOld: State vector at the start of the step.
            solNew: State vector at the end of the step.
            h: Size of the step taken.

        Returns:
            The (non-negative) error norm; zero if the error estimate vanishes identically.
        """
        scale = self.abs_tol + np.maximum(np.abs(solOld), np.abs(solNew)) * self.rel_tol

        err53 = (
            np.dot(self.K.T, self.E53arr).T / scale
        )  # element 1 is E5, element 2 is E3
        err53_norm_2 = np.square(err53).sum(1)

        denom = err53_norm_2[0] + 0.01 * err53_norm_2[1]
        if denom == 0.0:
            return 0.0

        return np.abs(h) * err53_norm_2[0] / np.sqrt(denom * scale.shape[0])

    def take_step_single(
        self,
        xTemp,
        hTemp,
        solOldTemp,
    ):
        """Attempt one adaptive step, and propose the size of the next one.

        Unless ``fix_step`` is set, the step is accepted if its error norm is below 1. The next
        step size is ``hTemp`` scaled by a factor from the error-based controller (optionally
        limited by the Gustafsson predictive controller), clamped to
        ``[MIN_FACTOR, MAX_FACTOR]`` and not allowed to grow directly after a rejection. If the
        step produced NaNs it is rejected and the step size is halved.

        Args:
            xTemp: Value of the independent variable at the start of the step (0-d array).
            hTemp: Size of the step to attempt (0-d array); negative when integrating
                backwards.
            solOldTemp: State vector at `xTemp`; overwritten in-place with the new state if the
                step is accepted, otherwise left unchanged.

        Returns:
            ``(step_accepted, x, h)``: whether the step was accepted, the value of the
            independent variable after the step (unchanged on rejection), and the proposed size
            of the next step (or of the retry, on rejection).
        """
        state_vector_length = solOldTemp.shape[0]
        if state_vector_length != self.state_vector_length:
            self.K_extended = np.empty(
                (dop853_coefficients.N_STAGES_EXTENDED, state_vector_length),
            )
            self.K = self.K_extended[: self.n_stages + 1]
            self.state_vector_length = state_vector_length

        xTemp = xTemp.copy()
        hOldTemp = hTemp.copy()
        solNewTemp = solOldTemp.copy()

        self.dormandPrinceSteps(
            xTemp,
            solNewTemp,
            hTemp,
        )

        if not self.fix_step:
            error_norm = self.error(
                solOldTemp,
                solNewTemp,
                hTemp,
            )

            if np.isnan(error_norm) or np.any(np.isnan(solNewTemp)):
                step_accepted = False
                hTemp = hOldTemp / 2.0
            else:
                factor = SAFETY * error_norm**self.error_exponent
                factor = min(factor, MAX_FACTOR)

                if self.previous_step_rejected:
                    factor = min(factor, 1.0)

                step_accepted = error_norm < 1
                if not step_accepted:
                    factor = max(factor, MIN_FACTOR)
                elif error_norm == 0:
                    factor = MAX_FACTOR
                elif self.predictive_step_size and self.h_accepted != 0.0:
                    # Gustafsson controller (h_accepted == 0 only before the first accepted
                    # step; the step size is negative when integrating backwards)
                    factor_predicted = (
                        SAFETY
                        * (hOldTemp.item() / self.h_accepted)
                        * (self.error_norm_accepted / (error_norm * error_norm))
                        ** (-self.error_exponent)
                    )
                    factor = min(factor, max(factor_predicted, MIN_FACTOR))

                hTemp *= factor
                if step_accepted:
                    solOldTemp[:] = solNewTemp[:]
                    xTemp += hOldTemp
                    self.h_accepted = hOldTemp.item()
                    self.error_norm_accepted = max(error_norm, MIN_ERROR_ACCEPTED)

            self.previous_step_rejected = not step_accepted

        else:  # Not controlling for error so return successes and advance xTemp for all
            step_accepted = True
            xTemp += hOldTemp
            solOldTemp[:] = solNewTemp[:]

        return step_accepted, xTemp, hTemp

    def prep_evaluate_single(self, x0, y0, h0, x1, y1):
        """Compute the dense-output coefficients for the most recent accepted step.

        Evaluates the extra interpolation stages, reusing the stage derivatives left in
        ``self.K`` by the step, so this must be called before the next step is attempted.

        Args:
            x0: Value of the independent variable at the start of the step.
            y0: State vector at `x0`.
            h0: Size of the step taken, so the step ends at ``x0 + h0``.
            x1: Value of the independent variable at the end of the step (unused; implied by
                ``x0 + h0``).
            y1: State vector at the end of the step.

        Returns:
            Array ``F`` of shape ``(INTERPOLATOR_POWER, state_vector_length)`` holding the
            interpolating polynomial coefficients for the step.
        """
        assert not self.fix_step
        state_vector_length = y0.shape[0]
        if state_vector_length != self.state_vector_length:
            self.F = np.empty(
                (dop853_coefficients.INTERPOLATOR_POWER, state_vector_length),
                dtype=y0.dtype,
            )
            self.state_vector_length = state_vector_length

        K = self.K_extended
        h = h0

        f = self.K[-1]
        for s, (a, c) in enumerate(
            zip(self.A_EXTRA, self.C_EXTRA), start=self.n_stages + 1
        ):
            dy = (
                np.dot(
                    K[:s].T,
                    a[:s],
                ).T
                * h
            )
            xCurrent = x0 + c * h
            arg = y0 + dy
            self.ode(xCurrent, arg, K[s])

        f_old = K[0]
        delta_y = y1 - y0

        self.F[0] = delta_y
        self.F[1] = h * f_old - delta_y
        self.F[2] = 2 * delta_y - h * (f + f_old)
        self.F[3:] = h * np.matmul(K.T, self.D.T).T
        return self.F

    def eval(
        self, t_new: np.ndarray, t_old: np.ndarray, spline_coeffs: np.ndarray, order=0
    ):
        assert not self.fix_step
        return evaluate_dense_output_given_coefficients(
            t_new, t_old, spline_coeffs, order=order
        )


class DOPR853Batched:
    """
    A batched version of DOPR853, laid out to take steps for several systems at once.

    Only batch size 1 is currently supported: :meth:`take_step` and
    :meth:`prep_evaluate` raise :class:`NotImplementedError` for more than one system.

    Its attributes have the same meaning as those of :class:`DOPR853`, with an extra trailing
    axis over the systems in the batch (e.g. ``K`` has shape ``(n_stages + 1, nODE, numSys)``).
    Tolerances given per state component (shape ``(nODE,)``) apply along the state axis.

    The predictive (Gustafsson) step-size controller is not implemented here; only the
    error-based controller is used.
    """

    # `K` is a view of the first stages of `K_extended`, and the steps write through it. Pickling
    # would turn the two into independent copies, silently corrupting the dense output, so the
    # view is dropped and re-created instead.
    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("K", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "K_extended" in state:
            self.K = self.K_extended[: self.n_stages + 1]

    def __init__(
        self,
        ode,
        use_gpu=False,
        state_vector_length=None,  # not used
    ):
        self.ode = ode
        self.use_gpu = use_gpu

        self.n_stages = n_stages = dop853_coefficients.N_STAGES
        self.order = 8
        self.error_estimator_order = 7
        self.error_exponent = -1 / (self.error_estimator_order + 1)
        self.A = self.xp.asarray(dop853_coefficients.A[:n_stages, :n_stages])
        self.B = self.xp.asarray(dop853_coefficients.B)
        self.C = self.xp.asarray(dop853_coefficients.C[:n_stages])
        self.E3 = self.xp.asarray(dop853_coefficients.E3)
        self.E5 = self.xp.asarray(dop853_coefficients.E5)
        self.D = self.xp.asarray(dop853_coefficients.D)

        self.A_EXTRA = self.xp.asarray(dop853_coefficients.A[n_stages + 1 :])
        self.C_EXTRA = self.xp.asarray(dop853_coefficients.C[n_stages + 1 :])
        self.INTERPOLATOR_POWER = dop853_coefficients.INTERPOLATOR_POWER
        self.fix_step = DEFAULT_FIX_STEP_SIZE

        self.E53arr = self.xp.array([self.E5, self.E3]).T

        self.initialise_integrator()

    def initialise_integrator(
        self,
        abs_tol=DEFAULT_ABS_TOL,
        rel_tol=DEFAULT_REL_TOL,
        fix_step_size=DEFAULT_FIX_STEP_SIZE,
        state_vector_length=None,
        predictive_step_size=DEFAULT_PREDICTIVE_STEP_SIZE,
    ):
        """Set the integrator options and reset the step-size controller.

        Args:
            abs_tol: Absolute error tolerance.
            rel_tol: Relative error tolerance.
            fix_step_size: If ``True``, every step is accepted and ``h`` is never adapted.
            state_vector_length: Length of the state vector.
            predictive_step_size: Accepted for interface compatibility with :class:`DOPR853`,
                but has no effect: the batched integrator does not implement the predictive
                step-size controller.
        """
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.fix_step = fix_step_size
        # stored for introspection only; not used by `take_step`
        self.predictive_step_size = predictive_step_size
        self.state_vector_length = state_vector_length
        self.previous_step_rejected = self.xp.zeros(
            1, dtype=bool
        )  # will be updated to correct size on first step

    @property
    def xp(self):
        return np  # xp if self.use_gpu else np

    def _per_component(self, tol):
        """A tolerance broadcastable against states of shape ``(nODE, numSys)``: a scalar is
        returned as it is, and one value per state component becomes a broadcasted column,
        so that it applies along the state axis"""
        tol = self.xp.asarray(tol, dtype=np.float64)
        return tol[:, None] if tol.ndim == 1 else tol

    @staticmethod
    def _check_single_system(num_systems: int) -> None:
        if num_systems > 1:
            raise NotImplementedError(
                f"DOPR853Batched currently supports a batch of a single system only; got "
                f"{num_systems} systems."
            )

    def dormandPrinceSteps(
        self,
        x,
        solOld,
        h,
    ):
        # Create temporary index for use in loops

        # Step 1
        arg = solOld.copy()
        xCurrent = x.copy()

        self.ode(xCurrent, arg, self.K[0])
        for s, (a, c) in enumerate(zip(self.A[1:], self.C[1:]), start=1):
            dy = (
                self.xp.dot(
                    self.K[:s].T,
                    a[:s],
                ).T
                * h[None, :]
            )
            xCurrent = x + c * h
            arg = solOld + dy
            self.ode(xCurrent, arg, self.K[s])

        arg = solOld + h * self.xp.dot(self.K[:-1].T, self.B).T
        xCurrent = x + h
        self.ode(xCurrent, arg, self.K[-1])

        solOld[:] = arg[:]

    # Error calculation
    def error(
        self,
        solOld,
        solNew,
        h,
    ):
        scale = self._per_component(self.abs_tol) + self.xp.maximum(
            self.xp.abs(solOld), self.xp.abs(solNew)
        ) * self._per_component(self.rel_tol)

        err53 = (
            self.xp.dot(self.K.T, self.E53arr).T / scale
        )  # element 1 is E5, element 2 is E3

        err53_norm_2 = self.xp.square(self.xp.linalg.norm(err53, axis=1))

        denom = err53_norm_2[0] + 0.01 * err53_norm_2[1]

        err = self.xp.abs(h) * err53_norm_2[0] / self.xp.sqrt(denom * scale.shape[0])
        err[(denom == 0.0)] = 0.0

        return err

    def take_step_single(
        self,
        x,
        h,
        y,
    ):
        xTemp = np.array([x])
        hTemp = np.array([h])
        solOldTemp = np.array([y.copy()]).T

        flagSuccess = self.take_step(
            xTemp,
            hTemp,
            solOldTemp,
            inds=None,
        )

        # inplace update to y
        y[:] = solOldTemp[:, 0]
        return (flagSuccess[0], xTemp[0], hTemp[0])

    def take_step(
        self,
        xTemp,
        hTemp,
        solOldTemp,
        inds=None,
    ):
        hOldTemp = hTemp.copy()

        if inds is None:
            inds = np.arange(hTemp.shape[0])

        nODE, numSysTemp = solOldTemp.shape
        self._check_single_system(numSysTemp)

        self.K_extended = self.xp.empty(
            (dop853_coefficients.N_STAGES_EXTENDED, nODE, numSysTemp),
        )
        self.K = self.K_extended[: self.n_stages + 1]
        solNewTemp = solOldTemp.copy()

        self.dormandPrinceSteps(
            xTemp,
            solNewTemp,
            hTemp,
        )

        if not self.fix_step:
            error_norm = self.error(
                solOldTemp,
                solNewTemp,
                hTemp,
                # numEq,
                # nargs,
            )

            factor = SAFETY * error_norm**self.error_exponent
            factor[factor > MAX_FACTOR] = MAX_FACTOR

            factor[(factor > 1) & self.previous_step_rejected] = 1.0

            step_accepted = error_norm < 1

            factor[(error_norm == 0)] = MAX_FACTOR

            factor[(error_norm >= 1) & (factor < MIN_FACTOR)] = MIN_FACTOR

            hTemp *= factor
            fix_nan = self.xp.isnan(error_norm) | self.xp.any(self.xp.isnan(solNewTemp))
            hTemp[fix_nan] = hOldTemp[fix_nan] / 2.0
            step_accepted[fix_nan] = False

            solOldTemp[:, step_accepted] = solNewTemp.reshape(nODE, numSysTemp)[
                :, step_accepted
            ]

            xTemp[step_accepted] += hOldTemp[step_accepted]

            self.previous_step_rejected[inds] = ~step_accepted

        else:  # Not controlling for error so return successes and advance xTemp for all
            step_accepted = np.ones_like(xTemp, dtype=bool)
            xTemp += hOldTemp
            solOldTemp[:] = solNewTemp.reshape(nODE, numSysTemp)

        return step_accepted

    def prep_evaluate_single(self, x0, y0, h0, x1, y1):
        assert not self.fix_step

        x0_tmp = np.array([x0])
        y0_tmp = y0[:, None].copy()
        h0_tmp = np.array([h0])
        x1_tmp = np.array([x1])
        y1_tmp = y1[:, None].copy()

        spline_output = self.prep_evaluate(x0_tmp, y0_tmp, h0_tmp, x1_tmp, y1_tmp)

        return spline_output[:, :, 0]

    def prep_evaluate(self, x0, y0, h0, x1, y1):
        assert not self.fix_step
        nODE = y0.shape[0]
        numSysTemp = y0.shape[1]
        self._check_single_system(numSysTemp)
        K = self.K_extended
        h = h0

        f = self.K[-1]
        for s, (a, c) in enumerate(
            zip(self.A_EXTRA, self.C_EXTRA), start=self.n_stages + 1
        ):
            dy = (
                self.xp.dot(
                    K[:s].T,
                    a[:s],
                ).T
                * h[None, :]
            )
            xCurrent = x0 + c * h
            arg = y0 + dy
            self.ode(xCurrent, arg, K[s])

        F = self.xp.empty(
            (dop853_coefficients.INTERPOLATOR_POWER, nODE, numSysTemp), dtype=y0.dtype
        )

        f_old = K[0]
        delta_y = y1 - y0

        F[0] = delta_y
        F[1] = h * f_old - delta_y
        F[2] = 2 * delta_y - h * (f + f_old)
        F[3:] = h * self.xp.matmul(K.T, self.D.T[None, ...]).T
        return F

    def eval(
        self, t_new: np.ndarray, t_old: np.ndarray, spline_coeffs: np.ndarray, order=0
    ):
        assert not self.fix_step
        return evaluate_dense_output_given_coefficients(
            t_new, t_old, spline_coeffs, order=order
        )


@jit
def _dopr853_error_norm(sol_old, sol_new, h, K, E53arr, abs_tol, rel_tol):
    """JIT equivalent of `DOPR853.error`.

    `E53arr` holds E5 in its first column and E3 in its second, as in `DOPR853`.

    This contraction is kept as a `np.dot` because it is dominated by cancellation -- around
    fourteen digits cancel for the phase variables -- so the summation order determines the
    result. Going through the same BLAS call as `DOPR853.error` reproduces its error estimate
    bit-for-bit, which keeps the two integrators taking the same steps whenever their stage
    derivatives agree. The copy made by `ascontiguousarray` is what makes the BLAS call match,
    and also avoids a numba performance warning; it costs one 13-by-n copy per step.
    """
    num_elements = sol_old.shape[0]
    err53 = np.dot(np.ascontiguousarray(K.T), E53arr)

    norm5 = 0.0
    norm3 = 0.0
    for i in range(num_elements):
        scale = abs_tol[i] + max(abs(sol_old[i]), abs(sol_new[i])) * rel_tol[i]
        norm5 += (err53[i, 0] / scale) ** 2
        norm3 += (err53[i, 1] / scale) ** 2

    denominator = norm5 + 0.01 * norm3
    if denominator == 0.0:
        return 0.0

    return abs(h) * norm5 / np.sqrt(denominator * num_elements)


def _build_steppers(rhs):
    """Compile stepping functions specialised to the RHS kernel `rhs`.

    Arguments:
        rhs: The jitted RHS kernel, following the contract documented on
            `few.odeint.base.ODEBase.get_rhs_kernel`.

    Returns:
        ``(take_step, prep_evaluate)``, the JIT-compiled equivalents of
        `DOPR853.take_step_single` and `DOPR853.prep_evaluate_single`.
    """

    @jit_no_cache
    def stages(rhs_args, x, sol, h, K, A, B, C):
        """JIT equivalent of `DOPR853.dormandPrinceSteps`.

        Advances `sol` in-place to the end of the step and fills `K` with the stage
        derivatives. Returns `RHS_KERNEL_FAILURE` if any stage evaluation failed, else
        `RHS_KERNEL_SUCCESS`.

        The stage combinations are accumulated explicitly rather than through `np.dot`. BLAS
        does not reproduce its own result bit-for-bit across the array layouts available here,
        so there is nothing to gain in fidelity, and the explicit form is substantially cheaper
        on state vectors this small.
        """
        num_elements = sol.shape[0]
        n_stages = A.shape[0]
        arg = np.empty(num_elements)
        status = RHS_KERNEL_SUCCESS

        if rhs(x, sol, K[0], rhs_args) != RHS_KERNEL_SUCCESS:
            status = RHS_KERNEL_FAILURE

        for stage in range(1, n_stages):
            for i in range(num_elements):
                accumulator = 0.0
                for q in range(stage):
                    accumulator += K[q, i] * A[stage, q]
                arg[i] = sol[i] + accumulator * h
            if rhs(x + C[stage] * h, arg, K[stage], rhs_args) != RHS_KERNEL_SUCCESS:
                status = RHS_KERNEL_FAILURE

        for i in range(num_elements):
            accumulator = 0.0
            for q in range(n_stages):
                accumulator += K[q, i] * B[q]
            arg[i] = sol[i] + h * accumulator
        if rhs(x + h, arg, K[n_stages], rhs_args) != RHS_KERNEL_SUCCESS:
            status = RHS_KERNEL_FAILURE

        for i in range(num_elements):
            sol[i] = arg[i]

        return status

    @jit_no_cache
    def take_step(
        rhs_args,
        x,
        h,
        sol_old,
        sol_new,
        K,
        A,
        B,
        C,
        E53arr,
        abs_tol,
        rel_tol,
        fix_step,
        previous_step_rejected,
        error_exponent,
        h_accepted,
        error_norm_accepted,
        predictive_step_size,
    ):
        """JIT equivalent of `DOPR853.take_step_single`.

        The step-size controller state lives on the Python object, so it is passed in and
        returned explicitly rather than read from / written to attributes.

        Arguments:
            rhs_args: Argument tuple for the RHS kernel.
            x: Value of the independent variable at the start of the step.
            h: Size of the step to attempt.
            sol_old: State vector at `x`; updated in-place if the step is accepted.
            sol_new: Scratch buffer for the trial state at ``x + h``.
            K: Buffer for the stage derivatives, shape ``(n_stages + 1, len(sol_old))``.
            A, B, C: Butcher tableau (stage coupling matrix, solution weights, stage nodes).
            E53arr: Embedded error-estimate weights, with columns ``[E5, E3]``.
            abs_tol, rel_tol: Per-element absolute and relative tolerances.
            fix_step: If ``True``, accept every step and do not adapt `h`.
            previous_step_rejected: Whether the previous attempt was rejected; if so the step
                size is not allowed to grow.
            error_exponent: Exponent applied to the error norm in the step-size controller,
                ``-1 / (error_estimator_order + 1)``.
            h_accepted: Size of the last accepted step, or 0 if there has been none.
            error_norm_accepted: Error norm of the last accepted step (floored at
                `MIN_ERROR_ACCEPTED`).
            predictive_step_size: Whether to use the Gustafsson predictive controller.

        Returns:
            ``(step_accepted, new_x, new_h, previous_step_rejected, h_accepted,
            error_norm_accepted)``, with the last three being the updated controller state.
        """
        num_elements = sol_old.shape[0]
        h_old = h
        for i in range(num_elements):
            sol_new[i] = sol_old[i]

        stages(rhs_args, x, sol_new, h, K, A, B, C)

        if not fix_step:
            error_norm = _dopr853_error_norm(
                sol_old, sol_new, h, K, E53arr, abs_tol, rel_tol
            )

            solution_is_nan = False
            for i in range(num_elements):
                if np.isnan(sol_new[i]):
                    solution_is_nan = True

            if np.isnan(error_norm) or solution_is_nan:
                step_accepted = False
                h = h_old / 2.0
            else:
                factor = SAFETY * error_norm**error_exponent
                factor = min(factor, MAX_FACTOR)

                if previous_step_rejected:
                    factor = min(factor, 1.0)

                step_accepted = error_norm < 1
                if not step_accepted:
                    factor = max(factor, MIN_FACTOR)
                elif error_norm == 0:
                    factor = MAX_FACTOR
                elif predictive_step_size and h_accepted != 0.0:
                    # Gustafsson controller (h_accepted == 0 only before the first accepted
                    # step; the step size is negative when integrating backwards)
                    factor_predicted = (
                        SAFETY
                        * (h_old / h_accepted)
                        * (error_norm_accepted / (error_norm * error_norm))
                        ** (-error_exponent)
                    )
                    factor = min(factor, max(factor_predicted, MIN_FACTOR))

                h = h * factor
                if step_accepted:
                    for i in range(num_elements):
                        sol_old[i] = sol_new[i]
                    x = x + h_old
                    h_accepted = h_old
                    error_norm_accepted = max(error_norm, MIN_ERROR_ACCEPTED)

            previous_step_rejected = not step_accepted

        else:  # not controlling for error, so always accept and advance
            step_accepted = True
            x = x + h_old
            for i in range(num_elements):
                sol_old[i] = sol_new[i]

        return (
            step_accepted,
            x,
            h,
            previous_step_rejected,
            h_accepted,
            error_norm_accepted,
        )

    @jit_no_cache
    def prep_evaluate(
        rhs_args,
        x0,
        y0,
        h,
        y1,
        K_extended,
        F,
        A_EXTRA,
        C_EXTRA,
        D_T,
        n_stages,
    ):
        """JIT equivalent of `DOPR853.prep_evaluate_single`.

        Fills `F` in-place with the dense output coefficients for the step, using the stage
        derivatives left in `K_extended` by `stages` plus the extra interpolation stages.
        `D_T` is the transpose of `DOPR853.D`.
        """
        num_elements = y0.shape[0]
        arg = np.empty(num_elements)

        for row in range(A_EXTRA.shape[0]):
            stage = n_stages + 1 + row
            for i in range(num_elements):
                accumulator = 0.0
                for q in range(stage):
                    accumulator += K_extended[q, i] * A_EXTRA[row, q]
                arg[i] = y0[i] + accumulator * h
            rhs(x0 + C_EXTRA[row] * h, arg, K_extended[stage], rhs_args)

        for i in range(num_elements):
            f = K_extended[n_stages, i]
            f_old = K_extended[0, i]
            delta_y = y1[i] - y0[i]
            F[0, i] = delta_y
            F[1, i] = h * f_old - delta_y
            F[2, i] = 2 * delta_y - h * (f + f_old)

        tail = np.dot(np.ascontiguousarray(K_extended.T), D_T)
        for row in range(D_T.shape[1]):
            for i in range(num_elements):
                F[3 + row, i] = h * tail[i, row]

        return F

    return take_step, prep_evaluate


_STEPPER_CACHE = {}
"""Compiled stepping functions, keyed by RHS kernel, so each kernel is compiled only once."""


def get_steppers(rhs):
    """Return the stepping functions specialised to `rhs`, compiling them if necessary.

    Arguments:
        rhs: The jitted RHS kernel to specialise against.

    Returns:
        ``(take_step, prep_evaluate)`` as built by `_build_steppers`.
    """
    if rhs not in _STEPPER_CACHE:
        _STEPPER_CACHE[rhs] = _build_steppers(rhs)
    return _STEPPER_CACHE[rhs]


# Reasons for which `run_steps` returns control to the Python integration loop. In every case
# the step that prompted the return has not been committed: the Python loop takes it again.
FAST_LOOP_MAX_ITER = 1
"""The step cap was exceeded."""
FAST_LOOP_BUFFER_FULL = 2
"""Committing another step would fill the trajectory buffer."""
FAST_LOOP_REJECTIONS = 3
"""Another rejected attempt would reach the cap on consecutive failed steps."""
FAST_LOOP_END_REACHED = 4
"""The step reaches or crosses the end of the integration interval."""
FAST_LOOP_BOUNDARY = 5
"""The step ends within `BOUNDARY_HANDBACK_MARGIN` of the boundary of the model domain, or
beyond it (or its distance is NaN)."""

BOUNDARY_HANDBACK_MARGIN = 1e-10
"""Steps ending this close to the model boundary (by the boundary kernel) are handed back to the
Python loop, which checks them with the model's Python distances."""


@jit_no_cache
def _no_boundary(y, integrate_backwards, args):
    """Placeholder boundary kernel for integrations without a boundary stopping condition."""
    return np.inf


def _build_step_loop(rhs, boundary):
    """Compile a loop taking adaptive steps entirely in JIT-compiled code.

    The loop reproduces the per-step work of `few.odeint.integrate.Integrate.integrate` when
    the only event is the model-boundary stopping condition: it takes steps with the jitted
    stepper, builds the dense output, checks the distance to the boundary with the model's
    boundary kernel, and saves each step into the trajectory buffers. When required,
    it returns before committing the step and the Python loop takes it
    instead, so event location and the finishing logic stay in one place.

    State is written back only as steps are committed (or rejected), so if the loop raises, the
    caller can resume from the last committed state.

    Arguments:
        rhs: The jitted RHS kernel.
        boundary: The jitted boundary kernel (see `few.odeint.base.ODEBase.get_boundary_kernel`).

    Returns:
        The compiled ``run_steps`` function.
    """
    take_step, prep_evaluate = get_steppers(rhs)

    @jit_no_cache
    def run_steps(
        rhs_args,
        boundary_args,
        check_boundary,
        integrate_backwards,
        y,
        float_state,
        int_state,
        t_cache,
        spline_cache,
        tmax,
        direction,
        max_step_size,
        max_iter,
        max_bad,
        K_extended,
        F,
        sol_new,
        y_work,
        A,
        B,
        C,
        E53arr,
        A_EXTRA,
        C_EXTRA,
        D_T,
        abs_tol,
        rel_tol,
        error_exponent,
        predictive_step_size,
        fix_step,
    ):
        """Take and commit adaptive steps until one must be handed back to Python.

        Arguments:
            y: Committed state vector, updated in place.
            float_state: ``[t, h, h_accepted, error_norm_accepted]``, updated in place.
            int_state: ``[previous_step_rejected, bad_num, bad_num_total, niter,
                integrator_step]``, updated in place.
            fix_step: Always False, as the loop only supports adaptive stepping. Passed in
                rather than written as a constant so that `take_step` is called with the same
                argument types as from Python, sharing one compiled specialisation.
            Others: as for the stepping functions and `Integrate`.

        Returns:
            One of the ``FAST_LOOP_*`` reasons.
        """
        n_stages = A.shape[0]
        K = K_extended[: n_stages + 1]
        num_elements = y.shape[0]
        num_coeffs = F.shape[0]
        buffer_length = t_cache.shape[0]

        t = float_state[0]
        h = float_state[1]
        h_accepted = float_state[2]
        error_norm_accepted = float_state[3]
        previous_step_rejected = int_state[0] != 0
        bad_num = int_state[1]
        bad_num_total = int_state[2]
        niter = int_state[3]
        step = int_state[4]

        while True:
            if niter > max_iter:
                return FAST_LOOP_MAX_ITER
            # `Integrate.save_point` grows the buffers once they are full
            if step + 1 >= buffer_length:
                return FAST_LOOP_BUFFER_FULL

            h_try = direction * min(abs(h), max_step_size)
            for i in range(num_elements):
                y_work[i] = y[i]
            (
                accepted,
                t_new,
                h_new,
                previous_step_rejected_new,
                h_accepted_new,
                error_norm_accepted_new,
            ) = take_step(
                rhs_args,
                t,
                h_try,
                y_work,
                sol_new,
                K,
                A,
                B,
                C,
                E53arr,
                abs_tol,
                rel_tol,
                fix_step,
                previous_step_rejected,
                error_exponent,
                h_accepted,
                error_norm_accepted,
                predictive_step_size,
            )

            if not accepted:
                if bad_num + 1 >= max_bad:
                    return FAST_LOOP_REJECTIONS
                # a rejection keeps the time and state, and retries with the proposed size
                h = h_new
                previous_step_rejected = previous_step_rejected_new
                h_accepted = h_accepted_new
                error_norm_accepted = error_norm_accepted_new
                bad_num += 1
                bad_num_total += 1
                float_state[1] = h
                float_state[2] = h_accepted
                float_state[3] = error_norm_accepted
                int_state[0] = previous_step_rejected
                int_state[1] = bad_num
                int_state[2] = bad_num_total
                continue

            if direction * (t_new - tmax) >= 0:
                return FAST_LOOP_END_REACHED

            if check_boundary:
                distance = boundary(y_work, integrate_backwards, boundary_args)
                if not distance > BOUNDARY_HANDBACK_MARGIN:
                    return FAST_LOOP_BOUNDARY

            prep_evaluate(
                rhs_args,
                t,
                y,
                h_try,
                y_work,
                K_extended,
                F,
                A_EXTRA,
                C_EXTRA,
                D_T,
                n_stages,
            )

            # commit the step, as `Integrate.save_point` would
            t = t_new
            h = h_new
            previous_step_rejected = previous_step_rejected_new
            h_accepted = h_accepted_new
            error_norm_accepted = error_norm_accepted_new
            bad_num = 0

            t_cache[step] = t
            for i in range(num_elements):
                y[i] = y_work[i]
                spline_cache[step, i, 0] = y_work[i]
                for j in range(num_coeffs):
                    spline_cache[step - 1, i, 1 + j] = F[j, i]
            step += 1
            niter += 1

            float_state[0] = t
            float_state[1] = h
            float_state[2] = h_accepted
            float_state[3] = error_norm_accepted
            int_state[0] = previous_step_rejected
            int_state[1] = bad_num
            int_state[3] = niter
            int_state[4] = step

    return run_steps


_STEP_LOOP_CACHE = {}
"""Compiled step loops, keyed by (RHS kernel, boundary kernel)."""


def get_step_loop(rhs, boundary):
    """Return the step loop specialised to `rhs` and `boundary`, compiling it if necessary."""
    key = (rhs, boundary)
    if key not in _STEP_LOOP_CACHE:
        _STEP_LOOP_CACHE[key] = _build_step_loop(rhs, boundary)
    return _STEP_LOOP_CACHE[key]


class DOPR853Jitted(DOPR853):
    """
    A variant of :class:`DOPR853` whose stepping and dense-output construction are performed
    entirely inside JIT-compiled code.

    Instead of a Python callable, this class takes the numba-jitted right-hand side kernel
    supplied by an ODE model through
    :meth:`few.odeint.base.ODEBase.get_rhs_kernel`, together with the corresponding
    argument tuple from :meth:`few.odeint.base.ODEBase.get_rhs_kernel_args`. The
    stepping functions are compiled against that kernel on first use, so a full step -- all
    sixteen right-hand side evaluations, the error estimate and the dense output coefficients --
    runs without returning to the interpreter.

    The public interface matches :class:`DOPR853`, so
    :class:`few.odeint.integrate.Integrate` can use either interchangeably.

    Args:
        rhs_kernel: The jitted RHS kernel to integrate.
        rhs_args: The argument tuple consumed by `rhs_kernel`. Must be refreshed whenever the
            model parameters change; :class:`few.odeint.integrate.Integrate` does this
            when parameters are set and after any event action.
        state_vector_length: Length of the state vector, if known ahead of time.
    """

    def __init__(
        self,
        rhs_kernel,
        rhs_args: tuple = (),
        state_vector_length: Optional[int] = None,
    ):
        # the inherited Python `ode` callable is unused; stepping goes through `rhs_kernel`
        super().__init__(None, state_vector_length=state_vector_length)
        self.rhs_kernel = rhs_kernel
        self.rhs_args = rhs_args
        self._take_step, self._prep_evaluate = get_steppers(rhs_kernel)
        self._sol_new = None
        self._D_T = np.ascontiguousarray(self.D.T)

    def initialise_integrator(
        self,
        abs_tol=DEFAULT_ABS_TOL,
        rel_tol=DEFAULT_REL_TOL,
        fix_step_size=DEFAULT_FIX_STEP_SIZE,
        state_vector_length=None,
        predictive_step_size=DEFAULT_PREDICTIVE_STEP_SIZE,
    ):
        super().initialise_integrator(
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            fix_step_size=fix_step_size,
            state_vector_length=state_vector_length,
            predictive_step_size=predictive_step_size,
        )
        # the kernels index tolerances per state element, so broadcast scalars up front
        self.abs_tol_array = np.broadcast_to(
            np.asarray(abs_tol, dtype=np.float64), (state_vector_length,)
        ).copy()
        self.rel_tol_array = np.broadcast_to(
            np.asarray(rel_tol, dtype=np.float64), (state_vector_length,)
        ).copy()

    def _ensure_buffers(self, state_vector_length: int) -> None:
        """(Re)allocate the stage and dense-output buffers for this state vector length."""
        if (
            self._sol_new is not None
            and self.K_extended.shape[1] == state_vector_length
        ):
            return
        self.K_extended = np.empty(
            (dop853_coefficients.N_STAGES_EXTENDED, state_vector_length)
        )
        self.K = self.K_extended[: self.n_stages + 1]
        self.F = np.empty((dop853_coefficients.INTERPOLATOR_POWER, state_vector_length))
        self._sol_new = np.empty(state_vector_length)
        self.state_vector_length = state_vector_length

    def take_step_single(self, xTemp, hTemp, solOldTemp):
        self._ensure_buffers(solOldTemp.shape[0])

        (
            step_accepted,
            x_new,
            h_new,
            previous_step_rejected,
            self.h_accepted,
            self.error_norm_accepted,
        ) = self._take_step(
            self.rhs_args,
            float(xTemp),
            float(hTemp),
            solOldTemp,
            self._sol_new,
            self.K,
            self.A,
            self.B,
            self.C,
            self.E53arr,
            self.abs_tol_array,
            self.rel_tol_array,
            self.fix_step,
            self.previous_step_rejected,
            self.error_exponent,
            self.h_accepted,
            self.error_norm_accepted,
            self.predictive_step_size,
        )
        self.previous_step_rejected = previous_step_rejected

        # return 0-d arrays to match the types produced by `DOPR853.take_step_single`
        return step_accepted, np.array(x_new), np.array(h_new)

    def prep_evaluate_single(self, x0, y0, h0, x1, y1):
        assert not self.fix_step
        self._ensure_buffers(y0.shape[0])

        return self._prep_evaluate(
            self.rhs_args,
            float(x0),
            y0,
            float(h0),
            y1,
            self.K_extended,
            self.F,
            self.A_EXTRA,
            self.C_EXTRA,
            self._D_T,
            self.n_stages,
        )

    def run_steps(
        self,
        boundary_kernel,
        boundary_args: tuple,
        integrate_backwards: bool,
        y: np.ndarray,
        float_state: np.ndarray,
        int_state: np.ndarray,
        t_cache: np.ndarray,
        spline_cache: np.ndarray,
        tmax: float,
        direction: float,
        max_step_size: float,
        max_iter: int,
        max_bad: int,
    ) -> int:
        """Take adaptive steps in JIT-compiled code until a step must be returned to Python.

        See `_build_step_loop`. The step-size controller state is read from and written back to
        this object; the remaining state is passed in `float_state` (``[t, h]`` followed by
        scratch) and `int_state` (``[_, bad_num, bad_num_total, niter, integrator_step]``).

        Arguments:
            boundary_kernel: The model's jitted boundary kernel, or None if the integration has
                no boundary stopping condition.
            boundary_args: Argument tuple for `boundary_kernel`.

        Returns:
            One of the ``FAST_LOOP_*`` reasons.
        """
        assert not self.fix_step
        num_elements = y.shape[0]
        self._ensure_buffers(num_elements)
        if (
            getattr(self, "_y_work", None) is None
            or self._y_work.shape[0] != num_elements
        ):
            self._y_work = np.empty(num_elements)

        check_boundary = boundary_kernel is not None
        if not check_boundary:
            boundary_kernel = _no_boundary
            boundary_args = ()
        run = get_step_loop(self.rhs_kernel, boundary_kernel)

        float_state[2] = self.h_accepted
        float_state[3] = self.error_norm_accepted
        int_state[0] = self.previous_step_rejected
        try:
            reason = run(
                self.rhs_args,
                boundary_args,
                check_boundary,
                integrate_backwards,
                y,
                float_state,
                int_state,
                t_cache,
                spline_cache,
                float(tmax),
                float(direction),
                float(max_step_size),
                int(max_iter),
                int(max_bad),
                self.K_extended,
                self.F,
                self._sol_new,
                self._y_work,
                self.A,
                self.B,
                self.C,
                self.E53arr,
                self.A_EXTRA,
                self.C_EXTRA,
                self._D_T,
                self.abs_tol_array,
                self.rel_tol_array,
                self.error_exponent,
                self.predictive_step_size,
                bool(self.fix_step),
            )
        finally:
            # the committed controller state, also if the loop raised
            self.h_accepted = float(float_state[2])
            self.error_norm_accepted = float(float_state[3])
            self.previous_step_rejected = bool(int_state[0])
        return reason
