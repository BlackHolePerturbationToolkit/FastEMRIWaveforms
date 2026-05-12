# Direct summation of modes in python for the FastEMRIWaveforms Package

from .base import SummationBase


class DirectModeSum(SummationBase):
    """Create waveform by direct summation.

    This class sums the amplitude and phase information as received;
    no interpolation with respect to time is performed.

    args:
        *args (list, placeholder): Added for flexibility.
        **kwargs (dict, placeholder):  Added for flexibility.

    """

    @classmethod
    def supported_backends(cls):
        return cls.CPU_RECOMMENDED_WITH_GPU_SUPPORT()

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

        This function directly sums the amplitude and phase information, as well
        as the spin-weighted spherical harmonic values.

        Arguments:
            t_out: Ignored. Added for flexibility, but not used in this module as no interpolation is performed.
            **kwargs: For flexibility, not used in this module.

        """
        if self.mode_groups is not None:
            raise NotImplementedError(
                "Mode grouping is not implemented for DirectModeSum."
            )

        if t_out is not None:
            from few import get_logger

            get_logger().warning(
                "t_out is provided but will be ignored in DirectModeSum, as no interpolation is performed."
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
