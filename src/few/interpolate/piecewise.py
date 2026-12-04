# Piecewise spline interpolation

# Cython/C++ imports
# Python imports
from ..core.globals import get_logger
from ..core.modules import (
    ParallelModuleBase,
    xp_ndarray,
)

MIN_SPLINE_KNOTS = 5
"""int: Fewest knots for which the banded spline solve is used. cuSPARSE's batched
tridiagonal solver requires at least 5 rows, and the not-a-knot end conditions are
degenerate below 4, so shorter inputs fall back to :meth:`_polynomial_coefficients`."""


class StackedCubicSplineInterpolant(ParallelModuleBase):
    """Interpolant class for multiple stacked cubic splines on a GPU or CPU.

    This class produces multiple cubic splines on a GPU. It has a CPU option
    as well. The cubic splines are produced with "not-a-knot" boundary
    conditions.

    This class can be run out of Python similar to
    `scipy.interpolate.CubicSpline <https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html#cubicspline>`_.
    However, the most efficient way to use this method is in a customized
    cuda kernel. See the
    `source code for the interpolated summation <https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms/blob/master/src/few/cutils/interpolate.cu>`_
    in cuda for an example of this.

    This class can be run on GPUs and CPUs.

    args:
        t: t values as input for the spline. If 2D, must have shape (ninterps, length).
        y_all: y values for the spline; shape is (length,) or (ninterps, length).
        precision: Floating-point precision of the fit, "double" (default) or "single". The
            knots, the values and the stored coefficients are double precision either way, but
            "single" solves the spline equations in single precision. The interpolated values differ 
            from the double-precision fit by up to ~4e-7 of each interpolant's peak magnitude. 
            Inputs with fewer than :data:`MIN_SPLINE_KNOTS` knots are always fitted in double precision.
        **kwargs: Optional keyword arguments for the base class:
            :class:`few.core.modules.ParallelModuleBase`.
    """

    def __init__(
        self,
        t: "xp_ndarray",
        y_all: "xp_ndarray",
        precision: str = "double",
        **kwargs,
    ):
        ParallelModuleBase.__init__(self, **kwargs)

        if precision not in ("double", "single"):
            raise ValueError(
                f"precision must be 'double' or 'single', got {precision!r}."
            )
        self.precision = precision
        """str: Floating-point precision of the fit, "double" or "single"."""

        if self.xp.iscomplexobj(y_all):
            raise TypeError(
                "y_all must be real-valued; interpolate the real and imaginary parts separately."
            )

        y_all = self.xp.atleast_2d(y_all)

        # hardcoded,only cubic spline is available
        self.degree = 3
        """int: Degree of the spline. Only cubic splines are available."""

        # get quantities related to how many interpolations
        ninterps, length = y_all.shape
        self.ninterps = ninterps
        """int: Number of interpolants."""
        self.length = length
        """int: Length of the input t array."""

        # store this for reshaping flattened arrays
        self.reshape_shape = (self.degree + 1, ninterps, length)
        """tuple: Shape of the spline coefficients array."""

        # interp array is (y, c1, c2, c3)
        interp_array = self.xp.zeros(self.reshape_shape)

        # fill y
        interp_array[0] = y_all

        interp_array = interp_array.flatten()

        # arrays to store banded matrix and solution, in the precision of the fit
        B = self.xp.zeros(
            (ninterps * length,),
            dtype=self.xp.float32 if precision == "single" else self.xp.float64,
        )
        upper_diag = self.xp.zeros_like(B)
        diag = self.xp.zeros_like(B)
        lower_diag = self.xp.zeros_like(B)

        # all interpolants on one grid (t given in 1D): _get_inds needs a single search
        self.shared_t = t.ndim == 1
        """bool: Whether all interpolants share the same t array."""

        if t.ndim == 1:
            if len(t) < 2:
                raise ValueError("t must have length greater than 2.")

            # could save memory by adjusting c code to treat 1D differently
            self.t = self.xp.tile(t, (ninterps, 1)).flatten().astype(self.xp.float64)

        elif t.ndim == 2:
            if t.shape[1] < 2:
                raise ValueError("t must have length greater than 2 along time axis.")

            self.t = t.flatten().copy().astype(self.xp.float64)

        else:
            raise ValueError("t must be 1 or 2 dimensions.")

        # knots must be strictly monotonic along each row: repeated knots give zero-width
        # intervals (division by zero in the solve).
        # Comparisons are False for NaN, so NaN knots fail too.
        dt_knots = self.xp.diff(self.t.reshape(ninterps, length), axis=1)
        monotonic = self.xp.all(dt_knots > 0, axis=1) | self.xp.all(
            dt_knots < 0, axis=1
        )
        if not self.xp.all(monotonic):
            raise ValueError(
                "t must be strictly monotonic along each row (no repeated knots)."
            )

        if length < MIN_SPLINE_KNOTS:
            # too few knots for the banded solvers: interpolate with a single polynomial
            interp_array = self._polynomial_coefficients(
                self.t.reshape(ninterps, length), y_all
            ).flatten()
        else:
            single = precision == "single"
            if single:
                # Normalise each interpolant to a peak magnitude in [0.5, 1) before the fit.
                scale = self._power_of_two_scale(y_all)
                interp_array = interp_array.reshape(self.reshape_shape)
                interp_array[0] /= scale
                interp_array = interp_array.flatten()

            # perform interpolation
            self.interpolate_arrays(
                self.t,
                interp_array,
                ninterps,
                length,
                B,
                upper_diag,
                diag,
                lower_diag,
                single_precision=single,
            )

            if single:
                interp_array = interp_array.reshape(self.reshape_shape)
                interp_array[1:] *= scale
                # the input values exactly (the scaling round trip is exact, but skip it)
                interp_array[0] = y_all
                interp_array = interp_array.flatten()

        # set up storage of necessary arrays

        self.interp_array = self.xp.transpose(
            interp_array.reshape(self.reshape_shape), [0, 2, 1]
        ).flatten()

        self.interp_array
        """Flattened array containing all spline coefficients."""

        # update reshape_shape
        self.reshape_shape = (self.degree + 1, length, ninterps)
        self.t = self.t.reshape((ninterps, length))

    def _power_of_two_scale(self, y: "xp_ndarray") -> "xp_ndarray":
        """Per-interpolant power of two at or above the peak of ``|y|``, shape (ninterps, 1).

        Rows that are all zero (or not finite) get a scale of 1."""
        peak = self.xp.max(self.xp.abs(y), axis=1, keepdims=True)
        ok = self.xp.isfinite(peak) & (peak > 0)
        _, exponent = self.xp.frexp(self.xp.where(ok, peak, 1.0))
        return self.xp.where(ok, self.xp.ldexp(1.0, exponent), 1.0)

    def _polynomial_coefficients(
        self, t: "xp_ndarray", y: "xp_ndarray"
    ) -> "xp_ndarray":
        """Spline coefficients for inputs with too few knots for the banded spline solve.

        Each of the ``ninterps`` rows is interpolated by the unique polynomial of degree
        ``length - 1`` (at most 3) through its knots. The polynomial is then
        expanded as a Taylor series about every knot, giving coefficients in the same layout
        as the banded solve, including the extrapolated coefficients at the final knot.

        args:
            t: Knots with shape (ninterps, length).
            y: Values with shape (ninterps, length).

        returns:
            Coefficients ``(y, c1, c2, c3)`` with shape (4, ninterps, length).
        """
        length = t.shape[1]

        # Newton divided differences: newton[k] = f[t_0, ..., t_k]
        newton = [y[:, 0]]
        table = y.copy()
        for k in range(1, length):
            table = (table[:, 1:] - table[:, :-1]) / (t[:, k:] - t[:, :-k])
            newton.append(table[:, 0])

        # Polynomials in s are stored as coefficient arrays poly[j] (coefficient of s^j).
        shifted = t[:, None, :] - t[:, :, None]  # (ninterps, eval knot i, node j)
        poly = self.xp.zeros((self.degree + 1, *t.shape))
        poly[0] = newton[-1][:, None]
        for k in range(length - 2, -1, -1):
            e_k = shifted[:, :, k]
            # multiply by (s - e_k), then add the next Newton coefficient
            poly[1:] = poly[:-1] - e_k * poly[1:]
            poly[0] = -e_k * poly[0] + newton[k][:, None]

        # the constant term is the knot value by construction; use the input exactly
        poly[0] = y
        return poly

    @property
    def interpolate_arrays(self) -> callable:
        """GPU or CPU waveform generation."""
        return self.backend.interpolate_arrays_wrap

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    @property
    def y(self) -> "xp_ndarray":
        """y values associated with the spline"""
        return self.interp_array.reshape(self.reshape_shape)[0].T

    @property
    def c1(self) -> "xp_ndarray":
        """constants for the linear term"""
        return self.interp_array.reshape(self.reshape_shape)[1].T

    @property
    def c2(self) -> "xp_ndarray":
        """constants for the quadratic term"""
        return self.interp_array.reshape(self.reshape_shape)[2].T

    @property
    def c3(self) -> "xp_ndarray":
        """constants for the cubic term"""
        return self.interp_array.reshape(self.reshape_shape)[3].T

    def _get_inds(
        self, tnew: "xp_ndarray"
    ) -> tuple["xp_ndarray", "xp_ndarray", "xp_ndarray"]:
        # find where in the old t array the new t values split

        if self.shared_t:
            # one search for all interpolants (a Python loop over them costs a few kernel
            # launches and a device synchronisation per interpolant on GPUs)
            t = self.t[0]
            inds = (
                self.xp.searchsorted(t, tnew.ravel(), side="right").reshape(tnew.shape)
                - 1
            )
            # fix end value
            inds = self.xp.where(tnew == t[-1], len(t) - 2, inds)
        else:
            inds = self.xp.zeros((self.ninterps, tnew.shape[1]), dtype=int)
            for i, (t, tnew_i) in enumerate(zip(self.t, tnew)):
                inds[i] = self.xp.searchsorted(t, tnew_i, side="right") - 1

                # fix end value
                inds[i][tnew_i == t[-1]] = len(t) - 2

        # get values outside the edges
        inds_bad_left = tnew < self.t[:, 0][:, None]
        inds_bad_right = tnew > self.t[:, -1][:, None]

        if self.xp.any(inds < 0) or self.xp.any(inds >= self.t.shape[1]):
            get_logger().warning(
                "(CubicSplineInterpolant) Warning: New t array outside bounds of input t array. These points are filled with edge values."
            )
        return inds, inds_bad_left, inds_bad_right

    def __call__(self, tnew: "xp_ndarray", deriv_order: int = 0) -> "xp_ndarray":
        """Evaluation function for the spline

        Put in an array of new t values at which all interpolants will be
        evaluated. If t values are outside of the original t values, edge values
        are used to fill the new array at these points.

        args:
            tnew: Array of new t values. All of these new
                t values must be within the bounds of the input t values,
                including the beginning t and **excluding** the ending t. If tnew is 1D
                and :code:`self.t` is 2D, tnew will be cast to 2D.
            deriv_order: Order of the derivative to evaluate. Default
                is 0 meaning the basic spline is evaluated. deriv_order of 1, 2, and 3
                correspond to their respective derivatives of the spline. Unlike :code:`scipy`,
                this is purely an evaluation of the derivative values, not a new class to evaluate
                for the derivative.

        raises:
            ValueError: a new t value is not in the bounds of the input t array.

        returns:
            1D or 2D array of evaluated spline values (or derivatives).

        """

        tnew = self.xp.atleast_1d(tnew)

        if tnew.ndim == 2:
            if tnew.shape[0] != self.t.shape[0]:
                raise ValueError(
                    "If providing a 2D tnew array, must have same number of interpolants as was entered during initialization."
                )

        # copy input to all splines
        elif tnew.ndim == 1:
            tnew = self.xp.tile(tnew, (self.t.shape[0], 1))

        tnew = self.xp.atleast_2d(tnew)

        # get indices into spline
        inds, inds_bad_left, inds_bad_right = self._get_inds(tnew)

        # x value for spline

        # indexes for which spline
        inds0 = self.xp.tile(self.xp.arange(self.ninterps), (tnew.shape[1], 1)).T
        t_here = self.t[(inds0.flatten(), inds.flatten())].reshape(
            self.ninterps, tnew.shape[1]
        )

        x = tnew - t_here
        x2 = x * x
        x3 = x2 * x

        # get spline coefficients
        y = self.y[(inds0.flatten(), inds.flatten())].reshape(
            self.ninterps, tnew.shape[1]
        )
        c1 = self.c1[(inds0.flatten(), inds.flatten())].reshape(
            self.ninterps, tnew.shape[1]
        )
        c2 = self.c2[(inds0.flatten(), inds.flatten())].reshape(
            self.ninterps, tnew.shape[1]
        )
        c3 = self.c3[(inds0.flatten(), inds.flatten())].reshape(
            self.ninterps, tnew.shape[1]
        )

        # evaluate spline
        if deriv_order == 0:
            out = y + c1 * x + c2 * x2 + c3 * x3
            # fix bad values
            if self.xp.any(inds_bad_left):
                temp = self.xp.tile(self.y[:, 0], (tnew.shape[1], 1)).T
                out[inds_bad_left] = temp[inds_bad_left]

            if self.xp.any(inds_bad_right):
                temp = self.xp.tile(self.y[:, -1], (tnew.shape[1], 1)).T
                out[inds_bad_right] = temp[inds_bad_right]

        else:
            # derivatives
            if self.xp.any(inds_bad_right) or self.xp.any(inds_bad_left):
                raise ValueError(
                    "x points outside of the domain of the spline are not supported when taking derivatives."
                )
            if deriv_order == 1:
                out = c1 + 2 * c2 * x + 3 * c3 * x2
            elif deriv_order == 2:
                out = 2 * c2 + 6 * c3 * x
            elif deriv_order == 3:
                out = 6 * c3
            else:
                raise ValueError("deriv_order must be within 0 <= deriv_order <= 3.")

        return out.squeeze()
