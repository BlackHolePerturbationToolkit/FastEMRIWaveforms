# Interpolated summation of modes in python for the FastEMRIWaveforms Package

from typing import Callable

import numpy as np

from few.utils.globals import get_logger

# Python imports
from ..utils.baseclasses import ParallelModuleBase, xp_ndarray
from .base import SummationBase


class CubicSplineInterpolant(ParallelModuleBase):
    """GPU-accelerated Multiple Cubic Splines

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
        **kwargs: Optional keyword arguments for the base class:
            :class:`few.utils.baseclasses.ParallelModuleBase`.
    """

    def __init__(self, t: np.ndarray, y_all: np.ndarray, **kwargs):
        ParallelModuleBase.__init__(self, **kwargs)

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

        # arrays to store banded matrix and solution
        B = self.xp.zeros((ninterps * length,))
        upper_diag = self.xp.zeros_like(B)
        diag = self.xp.zeros_like(B)
        lower_diag = self.xp.zeros_like(B)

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
        )

        # set up storage of necessary arrays

        self.interp_array = self.xp.transpose(
            interp_array.reshape(self.reshape_shape), [0, 2, 1]
        ).flatten()

        self.interp_array
        """Flattened array containing all spline coefficients."""

        # update reshape_shape
        self.reshape_shape = (self.degree + 1, length, ninterps)
        self.t = self.t.reshape((ninterps, length))

    @property
    def interpolate_arrays(self) -> callable:
        """GPU or CPU waveform generation."""
        return self.backend.interpolate_arrays_wrap

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    @property
    def y(self) -> np.ndarray:
        """y values associated with the spline"""
        return self.interp_array.reshape(self.reshape_shape)[0].T

    @property
    def c1(self) -> np.ndarray:
        """constants for the linear term"""
        return self.interp_array.reshape(self.reshape_shape)[1].T

    @property
    def c2(self) -> np.ndarray:
        """constants for the quadratic term"""
        return self.interp_array.reshape(self.reshape_shape)[2].T

    @property
    def c3(self) -> np.ndarray:
        """constants for the cubic term"""
        return self.interp_array.reshape(self.reshape_shape)[3].T

    def _get_inds(self, tnew: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # find where in the old t array the new t values split

        inds = self.xp.zeros((self.ninterps, tnew.shape[1]), dtype=int)

        # Optional TODO: remove loop ? if speed needed
        for i, (t, tnew_i) in enumerate(zip(self.t, tnew)):
            inds[i] = self.xp.searchsorted(t, tnew_i, side="right") - 1

            # fix end value
            inds[i][tnew_i == t[-1]] = len(t) - 2

        # get values outside the edges
        inds_bad_left = tnew < self.t[:, 0][:, None]
        inds_bad_right = tnew > self.t[:, -1][:, None]

        if np.any(inds < 0) or np.any(inds >= self.t.shape[1]):
            get_logger().warning(
                "(CubicSplineInterpolant) Warning: New t array outside bounds of input t array. These points are filled with edge values."
            )
        return inds, inds_bad_left, inds_bad_right

    def __call__(self, tnew: np.ndarray, deriv_order: int = 0) -> np.ndarray:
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
        inds0 = np.tile(np.arange(self.ninterps), (tnew.shape[1], 1)).T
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


class InterpolatedModeSum(SummationBase):
    """Create waveform by interpolating mode amplitudes and phases and summing them together.

    On initialisation, this class creates cubic spline interpolants for the mode amplitudes.
    Then, when called, these interpolants are evaluated at the requested time nodes and summed
    together with the appropriate ylm values to create the final waveform.

    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # TODO: write a custom method for constructing this array that pads missing phases in an input list of labels with zeroes
        # ------
        phase_interp_coeffs = self.trajectory_result.spline_coeffs[
            :,
            [
                self.trajectory_result.state_element_index("Phi_phi"),
                self.trajectory_result.state_element_index("Phi_phi"),
                self.trajectory_result.state_element_index("Phi_r"),
            ],
            :,
        ]

        self.phase_interp_array = self.xp.transpose(
            self.xp.asarray(phase_interp_coeffs), [2, 0, 1]
        ).flatten()
        # ------

        teuk_modes = self.mode_result.amplitudes
        y_all = self.xp.concatenate((teuk_modes.T.real, teuk_modes.T.imag), axis=0)

        self.t_knots = self.xp.asarray(self.trajectory_result.t, dtype=np.float64)
        spline = self.build_with_same_backend(
            CubicSplineInterpolant, args=[self.t_knots, y_all]
        )
        self.spline = spline

    @property
    def get_waveform(self) -> Callable:
        """GPU or CPU waveform generation."""
        return self.backend.get_waveform_wrap

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    @property
    def output_domain(self) -> str:
        return "td"

    def _setup_kernel_args(
        self,
        dt: float | None = None,
        t_out: xp_ndarray | None = None,
    ) -> tuple[xp_ndarray, xp_ndarray, bool, bool, xp_ndarray | None, int]:
        dt = 0.0 if t_out is not None else dt
        if dt is None:
            raise ValueError("Must provide dt or t_out for interpolated summation.")

        unsorted = False
        # Set up custom grid and knot boundary indices for interpolation in the kernel
        if t_out is None:
            custom_t_grid = self.xp.zeros(
                1, dtype=np.float64
            )  # the kernel expects an array
            use_custom_t_grid = False

            dense_knot_boundary_inds = self.xp.ceil(
                (self.t_knots - self.t_knots[0]) / dt
            ).astype(np.int32)
            if self.t_knots[-1] % dt == 0:
                dense_knot_boundary_inds[-1] += 1
            dense_knot_boundary_inds = self.xp.clip(
                dense_knot_boundary_inds, 0, self.num_pts
            )
            inverse_sort_order = None

        else:
            use_custom_t_grid = True

            # check if t_out is unsorted: if so, sort and unsort after interpolation
            # TODO: determine if we want to support this, as even just checking may increase runtime
            custom_t_grid = self.xp.asarray(t_out, dtype=np.float64)
            t_out_order = self.xp.argsort(custom_t_grid)

            if not self.xp.all(t_out_order == self.xp.arange(self.num_pts)):
                get_logger().warning(
                    "t_out is unsorted. The output waveform will require additional sorting operations after summation, which may increase memory costs and runtime."
                )
                unsorted = True
                inverse_sort_order = self.xp.argsort(t_out_order)
                custom_t_grid = custom_t_grid[t_out_order]

            dense_knot_boundary_inds = self.xp.searchsorted(
                custom_t_grid, self.t_knots, side="right"
            ).astype(np.int32)
            dense_knot_boundary_inds[0] = 0  # ensure first knot is included
            dense_knot_boundary_inds = self.xp.clip(
                dense_knot_boundary_inds, 0, self.num_pts
            )

        device = self.xp.get_device() if self.backend.uses_gpu else -1

        return (
            dense_knot_boundary_inds,
            custom_t_grid,
            use_custom_t_grid,
            unsorted,
            inverse_sort_order,
            device,
        )

    def _get_polarisations(
        self, /, dt: float | None = None, t_out: xp_ndarray | None = None, **kwargs
    ):
        self.out = self.xp.zeros(
            (self.num_pts + self.num_pts_pad,), dtype=self.xp.complex128
        )
        self._check_allocated_output_memory()

        (
            dense_knot_boundary_inds,
            custom_t_grid,
            use_custom_t_grid,
            unsorted,
            inverse_sort_order,
            device,
        ) = self._setup_kernel_args(dt=dt, t_out=t_out)

        self.get_waveform(
            self.out,
            self.t_knots,
            self.spline.interp_array,
            self.xp.asarray(self.phase_interp_array),
            self.xp.asarray(self.mode_result.ylms),
            self.xp.asarray(self.mode_result.modes_arr.T).flatten().astype(np.int32),
            dense_knot_boundary_inds,
            len(self.trajectory_result),
            self.spline.ninterps
            // 2,  # number of modes is half the number of interpolants since we stacked real and imag parts
            self.out.shape[-1],
            use_custom_t_grid,
            custom_t_grid,
            dt,
            False,
            1,
            self.xp.zeros(
                1, dtype=np.int32
            ),  # dummy group_inds since not grouping modes
            device,
        )

        if unsorted:
            self.out[:] = self.out[inverse_sort_order]

    def _get_modes(
        self, *args, dt: float | None = None, t_out: xp_ndarray | None = None, **kwargs
    ):
        (
            dense_knot_boundary_inds,
            custom_t_grid,
            use_custom_t_grid,
            unsorted,
            inverse_sort_order,
            device,
        ) = self._setup_kernel_args(dt=dt, t_out=t_out)

    def _get_multipoles(
        self,
        *args,
        dt: float | None = None,
        t_out: xp_ndarray | None = None,
        multipoles_to_include: xp_ndarray | None = None,
        **kwargs,
    ):
        unique_modes, self.mode_groups = self.xp.unique(
            self.mode_result.modes_arr[:, :2], axis=0, return_inverse=True
        )
        self.num_mode_groups = 2 * len(unique_modes)  # include conjugate modes
        self.mode_groups = self.mode_groups.astype(np.int32)
        self.out = self.xp.zeros(
            (self.num_mode_groups, self.num_pts + self.num_pts_pad),
            dtype=self.xp.complex128,
        )
        self._check_allocated_output_memory()

        (
            dense_knot_boundary_inds,
            custom_t_grid,
            use_custom_t_grid,
            unsorted,
            inverse_sort_order,
            device,
        ) = self._setup_kernel_args(dt=dt, t_out=t_out)

    # def sum(
    #     self,
    #     /,
    #     dt: float | None = None,
    #     t_out: xp_ndarray | None = None,
    #     **kwargs,
    # ):
    #     r"""Construct waveform with desired output cadence from interpolation data constructed
    #     on initialisation.

    #     Arguments:
    #         dt: Time spacing between observations in seconds. Ignored if t_out is provided.
    #         t_out: Custom output time nodes, for time-domain output. Time nodes out of the interpolation
    #         domain will be filled with zeroes.
    #         **kwargs: For flexibility, not used in this module.
    #     """

    #     group_modes = self.mode_groups is not None
    #     if group_modes:
    #         group_inds = self.xp.asarray(self.mode_groups)
    #         num_mode_groups = self.num_mode_groups
    #     else:
    #         group_inds = self.xp.zeros(1, dtype=np.int32)
    #         num_mode_groups = 0

    #     self.get_waveform(
    #         self.out.reshape(
    #             -1, copy=False
    #         ),  # ensure output is C-contiguous when flattened
    #         self.t_knots,
    #         self.spline.interp_array,
    #         self.xp.asarray(self.phase_interp_array),
    #         self.xp.asarray(self.mode_result.ylms),
    #         self.xp.asarray(self.mode_result.modes_arr.T).flatten().astype(np.int32),
    #         dense_knot_boundary_inds,
    #         len(self.trajectory_result),
    #         self.spline.ninterps
    #         // 2,  # number of modes is half the number of interpolants since we stacked real and imag parts
    #         self.out.shape[-1],
    #         use_custom_t_grid,
    #         custom_t_grid,
    #         dt,
    #         group_modes,
    #         num_mode_groups // 2,
    #         group_inds,
    #         device,
    #     )

    #     if unsorted:
    #         if self.mode_groups is not None:
    #             self.out[:] = self.out[:, inverse_sort_order]
    #         else:
    #             self.out[:] = self.out[inverse_sort_order]
