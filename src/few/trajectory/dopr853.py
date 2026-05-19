from typing import Optional

import numpy as np
from scipy.integrate._ivp import dop853_coefficients

# Multiply steps computed from asymptotic behaviour of errors by this.
SAFETY = 0.9

MIN_FACTOR = 0.2  # Minimum allowed decrease in a step size.
MAX_FACTOR = 10  # Maximum allowed increase in a step size.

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
        spline_coeffs (np.ndarray): The spline coefficients, of shape (nparams, 7).
        order (int): The order of the derivative to compute. Defaults to 0.
    """

    spline_coeffs = spline_coeffs.T

    assert spline_coeffs.ndim == 2 and spline_coeffs.shape[-1] == 7
    y_out = np.zeros_like(y)
    if order == 0:
        for i, f in enumerate(reversed(spline_coeffs.T)):
            y_out += f.T
            if i % 2 == 0:
                y_out *= s
            else:
                y_out *= 1 - s
        y_out += y
        return y_out

    else:
        rcont2 = spline_coeffs[:, 0]
        rcont3 = spline_coeffs[:, 1]
        rcont4 = spline_coeffs[:, 2]
        rcont5 = spline_coeffs[:, 3]
        rcont6 = spline_coeffs[:, 4]
        rcont7 = spline_coeffs[:, 5]
        rcont8 = spline_coeffs[:, 6]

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
        if dt is None:
            raise ValueError("dt must be provided for derivative evaluation.")
        derivative = d_by_ds / dt**order
        return derivative


def evaluate_dense_output_given_coefficients(
    t_new: np.ndarray, t_old: np.ndarray, spline_coeffs: np.ndarray, order: int = 0
) -> np.ndarray:
    """
    Evaluate the dense output given the spline coefficients.
    Args:
        t_new (np.ndarray): The new time values to evaluate.
        t_old (np.ndarray): The old time values used for the spline.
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

    segments = np.searchsorted(t_old, t_new, side="right") - 1
    segments[t_new == t_max] = t_old.shape[0] - 2  # there is 1 less spline segment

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


def rescale_spline_coefficients_to_new_interval(
    spline_coeffs: np.ndarray, s_new: float
):
    assert spline_coeffs.ndim == 2

    # Extract the coefficients of the spline over the last time step
    rcont2 = spline_coeffs[:, -7]
    rcont3 = spline_coeffs[:, -6]
    rcont4 = spline_coeffs[:, -5]
    rcont5 = spline_coeffs[:, -4]
    rcont6 = spline_coeffs[:, -3]
    rcont7 = spline_coeffs[:, -2]
    rcont8 = spline_coeffs[:, -1]

    spline_coeffs = spline_coeffs.copy()

    # Update the spline info (computed in by Niels in the Mathematica FEW_splines.nb)
    spline_coeffs[:, -7] = s_new * (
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
    spline_coeffs[:, -6] = s_new**2 * (
        rcont3
        + (-1 + s_new)
        * (
            rcont4
            - (-1 + s_new)
            * (rcont5 + s_new * (rcont6 - (-1 + s_new) * (rcont7 + rcont8 * s_new)))
        )
    )
    spline_coeffs[:, -5] = s_new**3 * (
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
    spline_coeffs[:, -4] = s_new**4 * (
        rcont5
        - (-1 + s_new)
        * (-2 * rcont6 + (-1 + s_new) * (3 * rcont7 - rcont8 + 4 * rcont8 * s_new))
    )
    spline_coeffs[:, -3] = s_new**5 * (
        rcont6 - 3 * (-1 + s_new) * (rcont7 + rcont8 * (-1 + 2 * s_new))
    )
    spline_coeffs[:, -2] = (rcont7 + 3 * rcont8 * (-1 + s_new)) * s_new**6
    spline_coeffs[:, -1] = rcont8 * s_new**7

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


class DOPR853:
    """
    Dormand-Prince 8(5,3) integrator helper class for solving ODEs and constructing dense output coefficients.

    This class is designed to be used with a callable ODE object that takes the form `f(t, y, dydt)` where `dydt` is an output array
    that the ODE call fills with the derivatives.

    For use with `few.trajectory.integrate.Integrate` --- as an end user, you should not need to interact with this class directly.
    """

    def __init__(self, ode, state_vector_length=None):
        self.ode = ode

        self.n_stages = n_stages = dop853_coefficients.N_STAGES
        self.order = 8
        self.error_estimator_order = 7
        self.error_exponent = -1 / (self.error_estimator_order + 1)
        self.A = np.asarray(dop853_coefficients.A[:n_stages, :n_stages])
        self.B = np.asarray(dop853_coefficients.B)
        self.C = np.asarray(dop853_coefficients.C[:n_stages])
        self.E3 = np.asarray(dop853_coefficients.E3)
        self.E5 = np.asarray(dop853_coefficients.E5)
        self.D = np.asarray(dop853_coefficients.D)

        self.A_EXTRA = np.asarray(dop853_coefficients.A[n_stages + 1 :])
        self.C_EXTRA = np.asarray(dop853_coefficients.C[n_stages + 1 :])
        self.INTERPOLATOR_POWER = dop853_coefficients.INTERPOLATOR_POWER
        self.fix_step = False
        self.previous_step_rejected = False

        self.E53arr = np.array([self.E5, self.E3]).T

        self.state_vector_length = state_vector_length
        if state_vector_length is not None:
            self.K_extended = np.empty(
                (dop853_coefficients.N_STAGES_EXTENDED, state_vector_length),
            )
            self.K = self.K_extended[: self.n_stages + 1]
            self.F = np.empty(
                (dop853_coefficients.INTERPOLATOR_POWER, state_vector_length),
            )
            self.state_vector_length = -1  # make numeric to enable comparisons later

    def initialise_integrator(
        self,
        abs_tol=1e-11,
        rel_tol=0.0,
        fix_step_size=False,
        state_vector_length=None,
    ):
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.fix_step = fix_step_size
        self.previous_step_rejected = False

        assert state_vector_length is not None
        self.state_vector_length = state_vector_length

    def dormandPrinceSteps(
        self,
        x,
        solOld,
        h,
    ):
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

                hTemp *= factor
                if step_accepted:
                    solOldTemp[:] = solNewTemp[:]
                    xTemp += hOldTemp

            self.previous_step_rejected = not step_accepted

        else:  # Not controlling for error so return successes and advance xTemp for all
            step_accepted = True
            xTemp += hOldTemp
            solOldTemp[:] = solNewTemp[:]

        return step_accepted, xTemp, hTemp

    def prep_evaluate_single(self, x0, y0, h0, x1, y1):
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
    A batched version of DOPR853, which can take multiple steps at once.
    This is not currently supported but may be implemented in future.
    """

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
        self.fix_step = False

        self.E53arr = self.xp.array([self.E5, self.E3]).T

        self.initialise_integrator()

    def initialise_integrator(
        self,
        abs_tol=1e-10,
        rel_tol=0.0,
        fix_step_size=False,
        state_vector_length=None,
    ):
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.fix_step = fix_step_size
        self.state_vector_length = state_vector_length
        self.previous_step_rejected = self.xp.zeros(
            1, dtype=bool
        )  # will be updated to correct size on first step

    @property
    def xp(self):
        return np  # xp if self.use_gpu else np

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
        scale = (
            self.abs_tol
            + self.xp.maximum(self.xp.abs(solOld), self.xp.abs(solNew)) * self.rel_tol
        )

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
