from typing import TYPE_CHECKING, Callable

import numpy as np

from .base import InterpolatedTDSummationBase, SummationBase
from .interpolant import CubicSplineInterpolant

if TYPE_CHECKING:
    from ..utils.baseclasses import xp_ndarray


class LMKNInterpolatedTDModeSum(InterpolatedTDSummationBase):
    """Create waveform by interpolating mode amplitudes and phases and summing them together.
    Assumes input mode amplitudes are Fourier modes specified according to the `(l, m, k, n)` convention.

    On initialisation, this class creates cubic spline interpolants for the mode amplitudes.
    Then, when called, these interpolants are evaluated at the requested time nodes and summed
    together with the appropriate ylm values to create the final waveform.

    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # TODO: write a custom method for constructing this array that pads missing phases in an input list of labels with zeroes
        # ------
        phase_interp_coeffs = self.trajectory_result.get_spline_coefficients_for_labels(
            ["Phi_phi", "Phi_phi", "Phi_r"]
        )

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
    def mode_grouping_options(self) -> list[str]:
        return ["l", "m", "multipole"]

    def perform_custom_mode_grouping(self, group_modes_by: str):
        if group_modes_by == "l":
            _, self.mode_groups = self.xp.unique(
                self.mode_result.modes_arr[:, 0], return_inverse=True
            )
        elif group_modes_by == "m":
            _, self.mode_groups = self.xp.unique(
                self.mode_result.modes_arr[:, 1], return_inverse=True
            )
        elif group_modes_by == "multipole":
            _, self.mode_groups = self.xp.unique(
                self.mode_result.modes_arr[:, :2], axis=0, return_inverse=True
            )

    def sum(
        self,
        /,
        dt: float | None = None,
        t_out: "xp_ndarray | None" = None,
        **kwargs,
    ):
        r"""Construct waveform with desired output cadence from interpolation data constructed
        on initialisation.

        Arguments:
            dt: Time spacing between observations in seconds. Ignored if t_out is provided.
            t_out: Custom output time nodes, for time-domain output. Time nodes out of the interpolation
            domain will be filled with zeroes.
            **kwargs: For flexibility, not used in this module.
        """

        (
            dense_knot_boundary_inds,
            custom_t_grid,
            use_custom_t_grid,
            unsorted,
            inverse_sort_order,
            device,
        ) = self._setup_kernel_args(dt=dt, t_out=t_out)

        if self.mode_groups is not None and self.num_mode_groups is not None:
            group_modes = True
            num_mode_groups = self.num_mode_groups
            group_inds = self.xp.asarray(self.mode_groups).flatten().astype(np.int32)
        else:
            group_modes = False
            num_mode_groups = 1
            group_inds = self.xp.zeros(
                1, dtype=np.int32
            )  # dummy group_inds since not grouping modes

        if use_custom_t_grid:
            dt = 1.0  # dummy dt since not using regular grid, but kernel expects a float for dt

        self.get_waveform(
            self.out.reshape(
                -1, copy=False
            ),  # ensure output is C-contiguous when flattened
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
            group_modes,
            num_mode_groups // 2,
            group_inds,
            device,
        )

        if unsorted:
            if self.mode_groups is not None:
                self.out[:] = self.out[:, inverse_sort_order]
            else:
                self.out[:] = self.out[inverse_sort_order]


class LMKNDirectTDModeSum(SummationBase):
    """Create waveform by direct summation.

    This class sums the amplitude and phase information as received;
    no interpolation with respect to time is performed.

    `LMKNDirectTDModeSum` does not currently support mode grouping.
    Only waveform polarisations can be returned.
    """

    @classmethod
    def supported_backends(cls):
        return cls.CPU_RECOMMENDED_WITH_GPU_SUPPORT()  # TODO: why is this?

    @property
    def output_domain(self) -> str:
        return "td"

    def sum(
        self,
        /,
        t_out: None = None,
        **kwargs,
    ):
        r"""Direct summation module.

        This function directly sums the amplitude and phase information, weighting modes by
        their corresponding spin-weighted spherical harmonics.

        Arguments:
            t_out: Ignored. Added for flexibility, but not used in this module as no interpolation is performed.
            **kwargs: For flexibility, not used in this module.

        """
        if self.mode_groups is not None:
            raise NotImplementedError(
                "Mode grouping is not implemented for LMKNDirectTDModeSum."
            )

        if t_out is not None:
            from few import get_logger

            get_logger().warning(
                "t_out is provided but will be ignored in LMKNDirectTDModeSum, as no interpolation is performed."
            )

        Phi_phi = self.xp.asarray(
            self.trajectory_result.get(
                "Phi_phi", default=0.0, cast_to_npoint_array=True
            )
        )
        Phi_theta = self.xp.asarray(
            self.trajectory_result.get(
                "Phi_theta", default=0.0, cast_to_npoint_array=True
            )
        )
        Phi_r = self.xp.asarray(
            self.trajectory_result.get("Phi_r", default=0.0, cast_to_npoint_array=True)
        )

        amplitudes = self.xp.asarray(self.mode_result.amplitudes)
        ylms = self.xp.asarray(self.mode_result.ylms)

        (l_arr, m_arr, k_arr, n_arr) = self.xp.asarray(self.mode_result.modes_arr.T)

        # waveform with m >= 0
        w1 = self.xp.sum(
            ylms[self.xp.newaxis, : amplitudes.shape[1]]
            * amplitudes
            * self.xp.exp(
                -1j
                * (
                    m_arr[self.xp.newaxis, :] * Phi_phi[:, self.xp.newaxis]
                    + k_arr[self.xp.newaxis, :] * Phi_theta[:, self.xp.newaxis]
                    + n_arr[self.xp.newaxis, :] * Phi_r[:, self.xp.newaxis]
                )
            ),
            axis=1,
        )

        inds = self.xp.where(m_arr > 0)[0]

        # waveform sum where m < 0
        w2 = self.xp.sum(
            (m_arr[self.xp.newaxis, inds] > 0)
            * (-1) ** l_arr[self.xp.newaxis, inds]
            * ylms[self.xp.newaxis, amplitudes.shape[1] :][:, inds]
            * self.xp.conj(amplitudes[:, inds])
            * self.xp.exp(
                -1j
                * (
                    -m_arr[self.xp.newaxis, inds] * Phi_phi[:, self.xp.newaxis]
                    - k_arr[self.xp.newaxis, inds] * Phi_theta[:, self.xp.newaxis]
                    - n_arr[self.xp.newaxis, inds] * Phi_r[:, self.xp.newaxis]
                )
            ),
            axis=1,
        )

        # they can be directly summed
        # the base class function __call__ will return the waveform
        self.out[: self.num_pts] = w1 + w2
