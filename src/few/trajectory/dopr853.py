import numpy as np
from scipy.integrate._ivp import dop853_coefficients
from typing import Optional

# Tolerances
rtol = 0.0
atol = 1e-11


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


def evaluate_single_dense_output_given_coefficients(
        s: float,
        y: np.ndarray,
        spline_coeffs: np.ndarray,
        order: int = 0,
        dt: Optional[float] = None) -> np.ndarray:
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
        derivative = d_by_ds / dt ** order
        return derivative

def evaluate_dense_output_given_coefficients(
        t_new: np.ndarray, 
        t_old: np.ndarray, 
        spline_coeffs: np.ndarray, 
        order: int = 0) -> np.ndarray:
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
    tmp_coeffs = spline_coeffs[segments,:,1:]
    tmp_t_old = t_old[segments]
    x = ((t_new - tmp_t_old) / np.diff(t_old)[segments])[:,None]

    assert spline_coeffs.ndim == 3 and spline_coeffs.shape[-1] == 8

    y_out = np.zeros(
        (
            len(x),
            tmp_coeffs.shape[1],
        ),
    )

    if order == 0:
        tmp_y_old = spline_coeffs[segments,:,0]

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
        derivative = d_by_ds / np.diff(t_old)[segments][:,None] ** order

        return derivative

def rescale_spline_coefficients_to_new_interval(spline_coeffs: np.ndarray, s_new: float):
    assert spline_coeffs.ndim == 2

    # Extract the coefficients of the spline over the last time step
    rcont2 = spline_coeffs[:,  -7]
    rcont3 = spline_coeffs[:,  -6]
    rcont4 = spline_coeffs[:,  -5]
    rcont5 = spline_coeffs[:,  -4]
    rcont6 = spline_coeffs[:,  -3]
    rcont7 = spline_coeffs[:,  -2]
    rcont8 = spline_coeffs[:,  -1]

    spline_coeffs = spline_coeffs.copy()

    # Update the spline info (computed in by Niels in the Mathematica FEW_splines.nb)
    spline_coeffs[:, -7] = s_new*(rcont2 - (-1 + s_new)*(rcont3 + s_new*(rcont4 - (-1 + s_new)*(rcont5 + s_new*(rcont6 - (-1 + s_new)*(rcont7 + rcont8*s_new))))))
    spline_coeffs[:, -6] = s_new**2*(rcont3 + (-1 + s_new)*(rcont4 - (-1 + s_new)*(rcont5 + s_new*(rcont6 - (-1 + s_new)*(rcont7 + rcont8*s_new)))))
    spline_coeffs[:, -5] = s_new**3*(rcont4 + (-1 + s_new)*(-2*rcont5 + rcont6 - 3*rcont6*s_new + (-1 + s_new)*(rcont7*(-1 + 4*s_new) + rcont8*s_new*(-2 + 5*s_new))))
    spline_coeffs[:, -4] = s_new**4*(rcont5 - (-1 + s_new)*(-2*rcont6 + (-1 + s_new)*(3*rcont7 - rcont8 + 4*rcont8*s_new)))
    spline_coeffs[:, -3] = s_new**5*(rcont6 - 3*(-1 + s_new)*(rcont7 + rcont8*(-1 + 2*s_new)))
    spline_coeffs[:, -2] = (rcont7 + 3*rcont8*(-1 + s_new))*s_new**6
    spline_coeffs[:, -1] = rcont8*s_new**7

    return spline_coeffs


class DOPR853:
    def __init__(
        self,
        ode,
        stopping_criterion=None,
        tmax=1e300,
        max_step=int(1e6),
        use_gpu=False,
        read_out_to_cpu=True,
    ):
        self.ode = ode
        self.stopping_criterion = stopping_criterion
        self.tmax, self.max_step = tmax, max_step
        self.use_gpu = use_gpu
        self.read_out_to_cpus = read_out_to_cpu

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
        self.abstol = atol
        self.reltol = rtol

        self.f = None

        self.E53arr = self.xp.array([self.E5, self.E3]).T

    @property
    def abstol(self):
        return self._abstol

    @abstol.setter
    def abstol(self, abstol):
        self._abstol = abstol

    @property
    def xp(self):
        return xp if self.use_gpu else np

    @property
    def xp_read_out(self):
        return np if self.read_out_to_cpus else xp

    def dormandPrinceSteps(
        self,
        x,
        solOld,
        h,
        additionalArgs,
    ):
        # Create temporary index for use in loops

        # Step 1
        arg = solOld.copy()
        xCurrent = x.copy()

        self.ode(xCurrent, arg, self.K[0], additionalArgs)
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
            self.ode(xCurrent, arg, self.K[s], additionalArgs)

        arg = solOld + h * self.xp.dot(self.K[:-1].T, self.B).T
        xCurrent = x + h
        self.ode(xCurrent, arg, self.K[-1], additionalArgs)

        solOld[:] = arg[:]

    # Error calculation
    def error(
        self,
        solOld,
        solNew,
        h,
    ):
        scale = (
            self.abstol
            + self.xp.maximum(self.xp.abs(solOld), self.xp.abs(solNew)) * self.reltol
        )

        err53 = self.xp.dot(self.K.T, self.E53arr).T / scale  # element 1 is E5, element 2 is E3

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
        tmax_dimensionless,
        additional_args,
    ):
        xTemp = np.array([x])
        hTemp = np.array([h])
        solOldTemp = np.array([y.copy()]).T
        additionalArgsTemp = np.array([additional_args])

        flagSuccess = self.take_step(
            xTemp,
            hTemp,
            solOldTemp,
            tmax_dimensionless,
            additionalArgsTemp,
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
        tmax_dimensionless,
        additionalArgsTemp,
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
            additionalArgsTemp,
        )

        if not self.fix_step:

            error_norm = self.error(
                solOldTemp,
                solNewTemp,
                hTemp,
                # numEq,
                # nargs,
            )

            factor = SAFETY * error_norm ** self.error_exponent
            factor[factor > MAX_FACTOR] = MAX_FACTOR

            factor[(factor > 1) & self.previous_step_rejected] = 1.
            
            step_accepted = error_norm < 1

            factor[(error_norm == 0)] = MAX_FACTOR

            factor[(error_norm >= 1) & (factor < MIN_FACTOR)] = MIN_FACTOR 

            hTemp *= factor
            fix_nan = (self.xp.isnan(error_norm) | self.xp.any(self.xp.isnan(solNewTemp)))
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

    def prep_evaluate_single(self, x0, y0, h0, x1, y1, additionalArgs):
        assert not self.fix_step

        x0_tmp = np.array([x0])
        y0_tmp = y0[:, None].copy()
        h0_tmp = np.array([h0])
        x1_tmp = np.array([x1])
        y1_tmp = y1[:, None].copy()

        spline_output = self.prep_evaluate(
            x0_tmp, y0_tmp, h0_tmp, x1_tmp, y1_tmp, additionalArgs
        )

        return spline_output[:, :, 0]

    def prep_evaluate(self, x0, y0, h0, x1, y1, additionalArgs):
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
            self.ode(xCurrent, arg, K[s], additionalArgs)

        F = self.xp.empty(
            (dop853_coefficients.INTERPOLATOR_POWER, nODE, numSysTemp),
            dtype = y0.dtype
        )

        f_old = K[0]
        delta_y = y1 - y0

        F[0] = delta_y 
        F[1] = h * f_old - delta_y
        F[2] = 2 * delta_y - h * (f + f_old)
        F[3:] = h * self.xp.matmul(K.T, self.D.T[None,...]).T
        return F

    def eval(self, t_new: np.ndarray, t_old: np.ndarray, spline_coeffs: np.ndarray, order=0):
        assert not self.fix_step
        return evaluate_dense_output_given_coefficients(t_new, t_old, spline_coeffs, order=order)

    # Solver
    def integrate(
        self,
        condBound,  # Initial condition stored as a vector
        argsData,
        hInit=None,  # Initial spacing
        step_num=None,
        denseOutput=None,
        denseOutputLoc=None,
        fix_step=False,
    ):
        """
        # Declare all shared memory
        # Vectors for current solution
        CUDA_SHARED double solOldData[BLOCK * NMAX]
        CUDA_SHARED double solNewData[BLOCK * NMAX]

        # Vectors to store current position and spacing
        CUDA_SHARED double x[BLOCK]
        CUDA_SHARED double h[BLOCK]

        # Arguements for use in ODE
        CUDA_SHARED double additionalArgs[BLOCK * MAXARGS]

        # Vectors for use in stepping
        CUDA_SHARED double k1[BLOCK * NMAX]
        CUDA_SHARED double k2[BLOCK * NMAX]
        CUDA_SHARED double k3[BLOCK * NMAX]
        CUDA_SHARED double k4[BLOCK * NMAX]
        CUDA_SHARED double k5[BLOCK * NMAX]
        CUDA_SHARED double k6[BLOCK * NMAX]
        CUDA_SHARED double k7[BLOCK * NMAX]
        CUDA_SHARED double k8[BLOCK * NMAX]
        CUDA_SHARED double k9[BLOCK * NMAX]
        CUDA_SHARED double k10[BLOCK * NMAX]

        # Vectors for recovering dense output
        CUDA_SHARED double rcont1[BLOCK * NMAX]
        CUDA_SHARED double rcont2[BLOCK * NMAX]
        CUDA_SHARED double rcont3[BLOCK * NMAX]
        CUDA_SHARED double rcont4[BLOCK * NMAX]
        CUDA_SHARED double rcont5[BLOCK * NMAX]
        CUDA_SHARED double rcont6[BLOCK * NMAX]
        CUDA_SHARED double rcont7[BLOCK * NMAX]
        CUDA_SHARED double rcont8[BLOCK * NMAX]

        # Vectors used for temp values
        CUDA_SHARED double arg[BLOCK * NMAX]
        CUDA_SHARED double xCurrent[BLOCK]
        CUDA_SHARED double newDer[BLOCK * NMAX]

        # Error tracking
        CUDA_SHARED double err[BLOCK]
        CUDA_SHARED double errOld[BLOCK]

        # Flag to determine if the step made was a success
        CUDA_SHARED bool flagSuccess[BLOCK]

        # Temporary values for x and h, need these for dense storage
        CUDA_SHARED double xOld[BLOCK], hOld[BLOCK]

        # Check if the previous step was rejected
        CUDA_SHARED bool previousReject[BLOCK]
        """
        if (
            denseOutput is not None
            or denseOutput is not None
            or denseOutput is not None
        ):
            if denseOutput is None:
                raise ValueError(
                    "If providing denseOutputLoc/denseOutput/step_num, must provide all."
                )

        if denseOutput is None:
            solOld = self.xp.asarray(condBound)  # boundary conditions
            nODE, numSys = solOld.shape
            denseOutput = self.xp_read_out.zeros((self.max_step, nODE, numSys))
            denseOutputLoc = self.xp_read_out.zeros((self.max_step, numSys))
            step_num = self.xp.zeros(numSys, dtype=int)
            x = self.xp.zeros(numSys)
            if self.use_gpu and self.read_out_to_cpu:
                denseOutput[0, :, :] = solOld.get()
                denseOutputLoc[0, :] = x.get()
            else:
                denseOutput[0, :, :] = solOld
                denseOutputLoc[0, :] = x

        else:
            assert denseOutput.ndim == 3
            max_steps, nODE, numSys = denseOutput.shape
            # adjust max_steps
            self.max_steps = max_steps
            assert denseOutputLoc.shape == (self.max_step, numSys)
            assert step_num.shape[0] == numSys
            x = denseOutputLoc[(step_num, self.xp.arange(numSys))]

            solOld = (
                denseOutput[
                    (
                        self.xp.repeat(step_num, nODE),
                        self.xp.tile(self.xp.arange(4), (numSys, 1)).flatten(),
                        self.xp.repeat(self.xp.arange(numSys), nODE),
                    )
                ]
                .reshape(numSys, nODE)
                .T
            )

        if self.stopping_criterion is not None and hasattr(
            self.stopping_criterion, "setup"
        ):
            self.stopping_criterion.setup(numSys)

        additionalArgs = self.xp.asarray(argsData)

        if hInit is None:
            hInit = 0.01

        # hInit_orig = self.xp.full(numSys, hInit)
        h = self.xp.full_like(x, hInit)

        # xOld = self.xp.zeros_like(x)
        # hOld = self.xp.zeros_like(h)

        # Set pointers to these that can be swapped
        # solNew = self.xp.zeros_like(solOld)

        # Loop while true
        loopFlag = True

        # Set an initial error value
        errOld = self.xp.zeros_like(x)
        errOld[:] = 1e-04

        # Check if the previous step was rejected
        previousReject = self.xp.zeros_like(x, dtype=bool)
        previousReject[:] = False

        # Current output step
        # denseCurrent = 0

        # Current output location
        # denseCurrentLoc = 0.0  # denseOutputLoc[denseCurrent * eqNUM + eqSysNum]

        # Calculate the max and min of a window
        # We need to do this to account for whether we're moving forwards or backwards in the domain
        # double windowMax
        # double windowMin

        # numDensePointsHere = (numDensePoints + 1)/2

        # TODO: dense sampling
        # Dense output variables
        # double s, s1

        # Indexing for output
        # indexOut
        # index

        # for (j = 0 j < N j++)
        # {
        #    denseOutput[j * max_step + step_num] = solOld[j * BLOCK + i]
        # }
        # denseOutputLoc[step_num] = x[i]
        # Use a while loop as it is easier to keep stepping regardless of

        individual_loop_flag = self.xp.ones_like(step_num, dtype=bool)

        # ii = 0
        jj = 0

        stop = self.xp.ones_like(x, dtype=bool)
        self.stop_info = self.xp.zeros_like(x, dtype=int)
        while loopFlag:
            # num_current = np.sum(individual_loop_flag)
            xTemp = x[individual_loop_flag]
            hTemp = h[individual_loop_flag]
            # xOldTemp = self.xp.zeros_like(xTemp)
            # hOldTemp = self.xp.zeros_like(hTemp)
            solOldTemp = solOld[:, individual_loop_flag]  # .flatten()
            # solNewTemp = solNew[:, individual_loop_flag]  # .flatten()
            errOldTemp = errOld[individual_loop_flag]
            previousRejectTemp = previousReject[individual_loop_flag]
            additionalArgsTemp = additionalArgs[:, individual_loop_flag]  # .flatten()

            numSysTemp = xTemp.shape[0]
            # (
            #     k1,
            #     k2,
            #     k3,
            #     k4,
            #     k5,
            #     k6,
            #     k7,
            #     k8,
            #     k9,
            #     k10,
            # ) = [self.xp.zeros((nODE, numSysTemp)) for _ in range(10)]
            # err = self.xp.zeros(numSysTemp)
            flagSuccess = self.xp.zeros(numSysTemp, dtype=bool)
            # 0.000857

            # xCurrent_buffer = self.xp.zeros_like(xTemp)
            # arg_buffer = self.xp.zeros_like(solOldTemp)
            # ak_term_buffer = self.xp.zeros_like(solOldTemp)
            # err = self.xp.zeros_like(xTemp)

            # nargs = nODE
            # numEq = numSysTemp
            # num_add_args = additionalArgs.shape[0]
            # Compute the steps to iterate to the next timestep

            # index_here = self.xp.arange(individual_loop_flag.shape[0])[
            #     individual_loop_flag
            # ].astype(self.xp.int32)

            if fix_step:
                raise NotImplementedError

            flagSuccess = self.take_step(
                xTemp,
                hTemp,
                solOldTemp,
                tMax,
                additionalArgsTemp,
                fix_step=fix_step,
                inds=np.arange(numSys)[individual_loop_flag],
            )

            if fix_step:
                raise NotImplementedError

            """
            self.dormandPrinceSteps(xTemp, solOldTemp, hTemp, additionalArgsTemp, *ks)


        # 0.00344 (~0.00258)
            # TODO: improve
            ks_error = [ks[i - 1] for i in [1, 2, 3, 6, 7, 8, 9, 10]]

            # Compute the error
            self.error(err, solOldTemp, solNewTemp, hTemp, *ks_error)
        # 0.00427 (0.000808)

            # Store the old values


            # # Check if the error was acceptable
            self.controllerSuccess(flagSuccess, err, errOldTemp, previousRejectTemp, hTemp, xTemp)

        # 0.00648 (0.00221)
            """
            x[individual_loop_flag] = xTemp
            h[individual_loop_flag] = hTemp
            solOld[:, individual_loop_flag] = solOldTemp
            errOld[individual_loop_flag] = errOldTemp
            previousReject[individual_loop_flag] = previousRejectTemp

            # 0.00749475707532838 (0.001)

            index_update = self.xp.arange(individual_loop_flag.shape[0])[
                individual_loop_flag
            ][flagSuccess]

            step_num[index_update] += 1

            read_out_step = self.xp.tile(step_num[index_update], nODE)
            read_out_index_update = self.xp.tile(index_update, nODE)
            read_out_ode_dim = self.xp.repeat(self.xp.arange(nODE), len(index_update))

            # 0.007710501374676823 (0.00022)
            if self.use_gpu and self.read_out_to_cpu:
                denseOutput[
                    (
                        read_out_step.get(),
                        read_out_ode_dim.get(),
                        read_out_index_update.get(),
                    )
                ] = solOld[:, index_update].flatten().get()
                denseOutputLoc[(step_num[index_update].get(), index_update.get())] = x[
                    index_update
                ].get()
            else:
                denseOutput[
                    (read_out_step, read_out_ode_dim, read_out_index_update)
                ] = solOld[:, index_update].flatten()
                denseOutputLoc[(step_num[index_update], index_update)] = x[index_update]

            if self.stopping_criterion is not None and len(index_update) > 0:
                stop_temp = self.xp.asarray(
                    self.stopping_criterion(
                        step_num,
                        solOld[:, index_update],
                        additionalArgs[:, index_update],
                        index_update,
                    )
                )
            else:
                stop_temp = self.xp.zeros(len(index_update), dtype=bool)

            # TODO: add max step size 0.05
            # for checking how it stopped
            self.stop_info[index_update] = stop_temp.copy()
            stop[index_update] = stop_temp.astype(bool)

            individual_loop_flag[
                (x >= self.tmax) | (step_num >= self.max_step - 1) | stop
            ] = False  #  | (solNew[0] < 6.0)] = False
            # self.xp.cuda.runtime.deviceSynchronize()
            if self.xp.all(~individual_loop_flag):
                loopFlag = False

            jj += 1
            # print("CHECKING", jj)
            # if jj >= 281:
            #    break
            # if ii % 1 == 0:
            # et = time.perf_counter()
            # print((et - st)/ ii)
            # print(ii)
            # 0.008480359460227191 (0.0.00077)

        if self.stopping_criterion is not None and hasattr(
            self.stopping_criterion, "reset"
        ):
            self.stopping_criterion.reset()

        return (denseOutputLoc, denseOutput, step_num)  # denseDerivOutput


def stopping_criterion(step_num, denseOutput):
    stop = xp.zeros_like(step_num, dtype=bool)
    num_diff = 10
    for i, step in enumerate(step_num):
        if step > num_diff:
            if xp.all(
                xp.abs(
                    denseOutput[step - num_diff : step, :, i]
                    / xp.abs(denseOutput[:, :, i]).max(axis=0)
                )
                < 1e-3
            ):
                stop[i] = True
    return stop


"""
        # If check if we accept the step
        if (flagSuccess[i])

        {
            windowMax = max(xOld[i], xOld[i] + h0)
            windowMin = min(xOld[i], xOld[i] + h0)

            /*
            # Check if our current dense output is in range - we have this here to avoid computing extra steps when not needed
            if (denseCurrentLoc > windowMin && denseCurrentLoc < windowMax)
            {
                # Prepare dense output variables
                densePrepare(arg, xCurrent, newDer, rcont1, rcont2, rcont3, rcont4, rcont5, rcont6, rcont7, rcont8, k1, k2, k3, k6, k7, k8, k9, k10, solOld, solNew, xOld, hOld, additionalArgs)

                # Loop over the current range of xOld to x to fill any dense entries

                while (denseCurrentLoc > windowMin && denseCurrentLoc < windowMax)
                {
                    # Output the data to the desired location
                    double h = h0
                    s = (denseCurrentLoc - xOld[i]) / h
                    s1 = 1.0 - s

                    for (j = 0 j < N j++)
                    {
                        index = j * BLOCK + i
                        indexOut = (denseCurrent * N * eqNUM) + j * eqNUM + eqSysNum

                        # evaluating solution to the 4 ODES at densely sampled points in the libration region
                        denseOutput[indexOut] = rcont1[index] + s * (rcont2[index] + s1 * (rcont3[index] + s * (rcont4[index] + s1 * (rcont5[index] + s * (rcont6[index] + s1 * (rcont7[index] + s * rcont8[index]))))))

                        denseDerivOutput[indexOut] = (rcont2[index] + rcont3[index] - 2*rcont3[index]*s + rcont4[index]*(2 - 3*s)*s - (-1 + s)*s*(rcont5[index]*(2 - 4*s) + rcont6[index]*(3 - 5*s)*s + (-1 + s)*s*(rcont7[index]*(-3 + 6*s) + rcont8[index]*s*(-4 + 7*s))))/h

                        if ((eqSysNum == 0) && ((j == 0) || (j == 2)) && (denseCurrent == 0)) printf("CHECK %d %d %d %.18e, %.18e, %.18e\n", j, eqSysNum, denseCurrent, denseCurrentLoc, denseOutput[indexOut], denseDerivOutput[indexOut])
                        #if ((denseCurrent == 5) && (eqSysNum == 10)) printf("%d, %d, %e %e %e %e %e %e %e %e %e %e %e %e %e %e\n", i, j, denseOutput[indexOut], solOld[index], solNew[index], deriv_out, k1[index], k2[index], k3[index], k4[index], k5[index], k6[index], k7[index], k8[index], k9[index], k10[index])
                    }

                    # Move to next position
                    denseCurrent++

                    if (denseCurrent < numDensePointsHere)
                    {
                        denseCurrentLoc = denseOutputLoc[denseCurrent * eqNUM + eqSysNum]
                    }
                    else
                    {
                        break
                    }
                }
            }*/


            # Update values to the next step
            swap(&solOld, &solNew)
            solOld[:] = solNew

            x[:] = xOld + hOld

            denseOutput[step_num] = solNew

            denseOutputLoc[step_num] = x
        }
        # If we don't accept the step then keep going
        else
        {
            continue
        }


        # If all output now complete we're done
        #if (denseCurrent >= numDensePointsHere)
        if ((x[i] >= tMax) || (step_num >= max_step - 1) || (solNew[0 * BLOCK + i] < 6.0))
        {
            num_steps[eqSysNum] = step_num
            loopFlag = false
            break
        }
        step_num += 1
    }
}
    """


if __name__ == "__main__":
    numSys = 100
    nODE = 2

    xp = np  # xp if gpu_available else np

    x = xp.zeros(numSys)

    b = xp.full(numSys, 0.25)
    c = xp.full(numSys, 5.0)
    additionalArgs = xp.array([b, c])
    solOld = xp.array([xp.random.rand(numSys) * xp.pi - xp.pi / 2.0, xp.zeros(numSys)])
    # self.ode(x, arg, solOld, additionalArgs)
    h = xp.full(numSys, 0.01)

    """
    ks = [xp.zeros((nODE, numSys)) for _ in range(10)]
    dormandPrinceSteps(
        arg,
        x,
        solOld,
        h,
        additionalArgs,
        *ks
    )

    errOld = xp.zeros(numSys)

    err = xp.zeros(numSys)
    solNew = xp.zeros_like(solOld)
    ks_error = [ks[i - 1] for i in [1, 2, 3, 6, 7, 8, 9, 10]]
    error(
        err,
        solOld,
        solNew,
        h,
        *ks_error
    )

    flagSuccess = xp.zeros(numSys, dtype=bool)
    previousReject = xp.zeros(numSys, dtype=bool)
    controllerSuccess(flagSuccess, err, errOld, previousReject, h, x)
    """
    tMax = 10000.0
    max_step = 2000

    # TODO: grow this array as needed might be better

    num_steps = xp.zeros(numSys, dtype=int)

    solOld_check = solOld.copy()

    dopr = DOPR853(
        ODE_pendulum,
        stopping_criterion=None,  # stopping_criterion,
        tmax=tMax,
        max_step=max_step,
    )
    denseOutputLoc, denseOutput, step_num = dopr.integrate(
        solOld,  # Initial condition stored as a vector
        additionalArgs,
    )

    breakpoint()
