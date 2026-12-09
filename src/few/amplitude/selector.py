# Online mode selection for FastEMRIWaveforms Packages

from typing import Optional

from ..amplitude.library import ModeLibrary
from ..amplitude.result import AmplitudeResult, ModeHarmonicResult
from ..core.lazy import Lazy, peek_lazy
from ..core.modules import BackendLike, ParallelModuleBase, xp_ndarray
from .result import LazyModeQuantity, ModeResult


class _DeferredModeSNR:
    """The mode SNR^2 estimates of a fixed-mode result, computed (once) only if read."""

    def __init__(self, selector, amplitude_result, ylms, include_minus_modes, t):
        self.selector = selector
        self.amplitude_result = amplitude_result
        self.ylms = ylms
        self.include_minus_modes = include_minus_modes
        self.t = t
        self._snr2 = None

    def snr2(self):
        if self._snr2 is None:
            xp = self.selector.xp
            node_times = xp.abs(xp.diff(xp.asarray(self.t)))
            self._snr2 = self.selector._mode_snr2_estimates(
                self.amplitude_result, self.ylms, self.include_minus_modes, node_times
            )
        return self._snr2


def _deferred_mode_snr(snr: _DeferredModeSNR):
    return snr.selector.xp.sqrt(snr.snr2())


def _deferred_sort_by_snr(snr: _DeferredModeSNR):
    # with every mode kept, the selection's inverse indices are the descending SNR order
    return snr.selector.xp.argsort(snr.snr2())[::-1]


class ModeSelector(ParallelModuleBase):
    r"""Filter waveform modes based on power contribution.

    This module generates waveform modes and their associated ylms given an input
    trajectory, then filters these modes according to either a list of requested modes or the
    the power contribution from each mode. Mode filtering is performed to (roughly) achieve the
    requested mismatch with the minimum number of modes. If a sensitivity curve is provided, mode filtering
    is weighted according to this sensitivity curve.

    The mode filtering is a major contributing factor to the speed of FEW
    waveforms, as it removes large numbers of useless modes from the final
    summation calculation.

    args:
        mode_library: ModeLibrary object containing the mode indices and labels for the modes to be generated.
            for the modes based on the l and m indices.
        sensitivity_fn: Sensitivity curve function that takes
            a frequency (Hz) array as input and returns the Power Spectral Density (PSD)
            of the sensitivity curve. Default is None. If this is not none, this
            sennsitivity is used to weight the mode values when determining which
            modes to keep. **Note**: if the sensitivity function is provided,
            and GPUs are used, then this function must accept CuPy arrays as input.
        sky_average: If True, then the modes are sky-averaged during mode selection. Default is False.
        include_minus_modes: If True, then include :math:`(-m, -k, -n)` mode when
            computing a :math:`(m, k, n)` mode. This only affects modes if :code:`mode_selection`
            is a list of specific modes when the class is called. If True, this list of modes
            provided at call time must only contain :math:`m\geq 0`. Default is True.
        mode_selection_threshold: Fractional accuracy of the total power used
            to determine the contributing modes. Lowering this value will
            calculate more modes slower the waveform down, but generally
            improving accuracy. Increasing this value removes modes from
            consideration and can have a considerable affect on the speed of
            the waveform, albeit at the cost of some accuracy (usually an
            acceptable loss). Default that gives good mismatch qualities is
            1e-5. If None, then all modes are kept.
        threshold_specific_modes: If True, ``mode_selection_threshold`` is also applied when a
            specific list of modes was requested, further filtering that list by power. If False
            (default), a specific mode list is kept in full.
        **kwargs: Optional keyword arguments for the base class:
            :class:`few.core.modules.ParallelModuleBase`.

    """

    def __init__(
        self,
        mode_library: ModeLibrary,
        sensitivity_fn: Optional[object] = None,
        sky_average: Optional[bool] = False,
        include_minus_modes: Optional[bool] = True,
        mode_selection_threshold: Optional[float] = 1e-5,
        threshold_specific_modes: Optional[bool] = False,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend, **kwargs)

        self.mode_library = mode_library

        self.sky_average = sky_average
        """bool: If True, then the modes are sky-averaged during mode selection. Default is False."""

        self.sensitivity_fn = sensitivity_fn
        """function: Sensitivity curve function that takes a frequency (Hz) array as input and returns the Power Spectral Density (PSD) of the sensitivity curve."""

        self.include_minus_modes = include_minus_modes
        """bool: If True, then include minus frequency modes with plus frequency
                modes, e.g., :math:`(-m, -k, -n)` mode when computing a :math:`(m, k, n)` mode. """

        self.mode_selection_threshold = (
            mode_selection_threshold if mode_selection_threshold is not None else 0.0
        )
        """float: Target waveform mismatch used to determine the contributing modes.
        0.0 (or a None passed at construction) keeps all modes."""

        self.threshold_specific_modes = bool(threshold_specific_modes)
        """bool: If True, apply ``mode_selection_threshold`` to a specific mode list too."""

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __getattr__(self, name):
        if not (name.startswith("__") and name.endswith("__")):
            mode_library = self.__dict__.get("mode_library")
            if mode_library is not None and hasattr(mode_library, name):
                return getattr(mode_library, name)
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    def _mode_snr2_estimates(
        self, amplitude_result, ylms, include_minus_modes, node_times
    ):
        """Estimated SNR^2 contribution of each mode: its power along the trajectory, weighted by
        the sensitivity if one is set, summed over the trajectory segments."""
        amplitudes = amplitude_result.amplitudes
        num_amplitudes = amplitudes.shape[1]
        # create a mask for m = 0 modes that have no negative counterparts
        amp_m_zero_filter_mask = ~amplitude_result.m_zero_mask

        power = self.xp.abs(amplitudes * ylms[:num_amplitudes]) ** 2

        # if including minus m modes, add the power from the minus m modes to the power from the plus m modes.
        # Note that the ylms are ordered such that the first num_amplitudes are the +m modes, and the next num_amplitudes are the -m modes for m !=0, in the same order as the +m modes. So we can just take ylms[num_amplitudes:] to get the -m modes in the correct order to add to the +m modes.
        if include_minus_modes:
            # filter out m = 0 modes to avoid double counting them
            power[:, amp_m_zero_filter_mask] += (
                self.xp.abs(
                    self.xp.conj(amplitudes[:, amp_m_zero_filter_mask])
                    * ylms[num_amplitudes:]
                )
                ** 2
            )

        # build the PSD for each mode. If a sensitivity function is not provided we assume a flat PSD.
        if self.sensitivity_fn is None:
            mode_psds = 1.0  # no weights applied
        else:
            # obtain the PSD for each mode in each time segment
            mode_freqs = self.xp.abs(amplitude_result.mode_frequencies)

            mode_psds = self.sensitivity_fn(mode_freqs.flatten()).reshape(
                mode_freqs.shape
            )

            zero_modes = self.xp.where(power == 0.0)
            mode_psds[zero_modes] = (
                1.0  # avoid division by zero for modes that have no power
            )

        # estimate the SNR^2 contribution of each mode in each time segment, then sum over time segments to get total SNR^2 contribution of each mode
        mode_snr2_ests = ((power / mode_psds)[:-1] * node_times[:, None]).sum(0)

        return mode_snr2_ests

    def _keep_fixed_modes(
        self,
        amplitude_result,
        harmonic_result,
        t,
        include_minus_modes,
        sky_average,
        plan,
    ) -> ModeResult:
        """Mode result keeping every mode of a fixed list (no threshold): the selection is the
        identity, so the amplitudes are passed through and the harmonics are laid out with the
        index precomputed in `plan`. The mode SNR estimates, which no selection needs, are
        deferred until read."""
        amplitudes = amplitude_result.amplitudes
        if sky_average:
            ylms = plan.unit_harmonics
        else:
            ylms = harmonic_result.harmonics
        if ylms.shape[0] != plan.num_harmonics or amplitudes.shape[1] != plan.num_modes:
            raise ValueError(
                "Inconsistent number of modes in amplitude result and harmonic result. "
            )

        ylms_out = self.xp.ascontiguousarray(
            ylms[plan.harmonic_keep], dtype=self.xp.complex128
        )
        if not include_minus_modes:
            ylms_out[plan.num_modes :] = 0.0 + 0.0j

        snr = _DeferredModeSNR(self, amplitude_result, ylms, include_minus_modes, t)
        return ModeResult(
            modes=amplitude_result.modes,
            amplitudes=amplitudes,
            frame=amplitude_result.frame,
            mass_distance_amplitude_scale_factor=amplitude_result.mass_distance_amplitude_scale_factor,
            harmonics=ylms_out,
            polarization_angle=self._polarization_angle(
                amplitude_result, harmonic_result
            ),
            backend=self.backend,
            estimated_mode_snr=Lazy(_deferred_mode_snr, snr),
            sort_by_snr_indices=Lazy(_deferred_sort_by_snr, snr),
            mode_frequencies=peek_lazy(amplitude_result, "mode_frequencies"),
            selection_weights=plan.selection_weights[bool(include_minus_modes)],
            modes_arr=amplitude_result.modes_arr,
            l_arr=amplitude_result.l_arr,
            m_arr=amplitude_result.m_arr,
            m_zero_mask=amplitude_result.m_zero_mask,
        )

    @staticmethod
    def _polarization_angle(amplitude_result, harmonic_result):
        polarization_angle = harmonic_result.polarization_angle
        if amplitude_result.frame == "detector" and polarization_angle is not None:
            # polarization_angle rotates source -> detector. When the amplitudes are already in
            # the detector frame, negate it so it rotates detector -> source instead.
            polarization_angle = -polarization_angle
        return polarization_angle

    def __call__(
        self,
        amplitude_result: AmplitudeResult,
        harmonic_result: Optional[ModeHarmonicResult] = None,
        t: Optional[xp_ndarray] = None,
        include_minus_modes: Optional[bool] = None,
        mode_selection_threshold: Optional[float] = None,
        sky_average: Optional[bool] = None,
        specific_modes_requested: bool = False,
        threshold_specific_modes: Optional[bool] = None,
        fixed_mode_plan=None,
    ) -> ModeResult:
        r"""Call to sort and filter waveform modes.

        This is the call function that takes an inspiral trajectory and
        returns the waveform modes and spherical harmonics required to produce a waveform
        of either a given mismatch or the requested mode content.

        args:
            include_minus_modes: If True, then include minus frequency modes with plus frequency
                modes, e.g., :math:`(-m, -k, -n)` mode when computing a :math:`(m, k, n)` mode.
                This only affects modes if :code:`mode_selection`
                is a list of specific modes. Default is True.
            mode_selection_threshold: Target waveform mismatch used
                to determine the contributing modes. Lowering this value will
                calculate more modes, slowing the waveform generation down, but generally
                improving accuracy. Increasing this value removes modes from
                consideration and can have a considerable affect on the speed of
                the waveform, albeit at the cost of some accuracy (usually an
                acceptable loss). Default that gives good mismatch qualities is
                1e-5.
            specific_modes_requested: True if the amplitude result holds a user-requested list of
                specific modes rather than the full mode set. Such a list is not thresholded
                unless :code:`threshold_specific_modes` is True. Set by
                :class:`~few.amplitude.generator.ModeGenerator`.
            threshold_specific_modes: If True, apply :code:`mode_selection_threshold` to a specific
                mode list as well. If None, the value set at construction (default False) is used.
            fixed_mode_plan: Bookkeeping of the specific modes precomputed by
                :class:`~few.amplitude.generator.ModeGenerator` for its default modes. When every
                mode is kept, it lets the selection be skipped.
        """
        if mode_selection_threshold is None:
            mode_selection_threshold = self.mode_selection_threshold
        if threshold_specific_modes is None:
            threshold_specific_modes = self.threshold_specific_modes
        if mode_selection_threshold < 0.0 or mode_selection_threshold > 1.0:
            raise ValueError(
                f"Mode selection threshold must be between 0 and 1. Got {mode_selection_threshold}."
            )
        if include_minus_modes is None:
            include_minus_modes = self.include_minus_modes
        if specific_modes_requested and not threshold_specific_modes:
            # keep every requested mode
            mode_selection_threshold = 0.0

        # duration of each trajectory segment, used to estimate the SNR per segment
        # (time decreases along a backwards trajectory, so take the magnitude)
        if t is None:
            t = amplitude_result.t
            if t is None:
                raise ValueError(
                    "Time samples 't' must be provided either in the amplitude result or as an argument to the call method."
                )

        if sky_average is None:
            sky_average = self.sky_average

        if (
            fixed_mode_plan is not None
            and specific_modes_requested
            and mode_selection_threshold == 0.0
        ):
            return self._keep_fixed_modes(
                amplitude_result,
                harmonic_result,
                t,
                include_minus_modes,
                sky_average,
                fixed_mode_plan,
            )

        node_times = self.xp.abs(self.xp.diff(t))

        # get amplitudes
        amplitudes = amplitude_result.amplitudes

        num_amplitudes = amplitudes.shape[1]
        num_m_zero_amplitudes = amplitude_result.m_zero_mask.sum()
        total_num_amplitudes = (
            2 * num_amplitudes - num_m_zero_amplitudes
        )  # consider +m and -m, then remove m=0 modes that have no negative counterparts

        # get ylms
        # if sky_average is True, then we don't need to compute the ylms, as they will be averaged over the sky. So we just set them to 1.0 for all modes.
        if sky_average:
            ylms = self.xp.ones(total_num_amplitudes, dtype=amplitudes.dtype)
        else:
            ylms = harmonic_result.harmonics

        num_ylms = ylms.shape[0]
        if total_num_amplitudes != num_ylms:
            raise ValueError(
                "Inconsistent number of modes in amplitude result and harmonic result. "
            )

        mode_snr2_ests = self._mode_snr2_estimates(
            amplitude_result, ylms, include_minus_modes, node_times
        )

        # sort the power for a cumulative summation
        inds_sort = self.xp.argsort(mode_snr2_ests)[
            ::-1
        ]  # sort in descending order of SNR^2 contribution
        sorted_mode_snr2_ests = mode_snr2_ests[
            inds_sort
        ]  # sort the SNR^2 estimates in descending order of contribution
        cumsum = self.xp.cumsum(
            sorted_mode_snr2_ests
        )  # cumulative sum of the SNR^2 contributions of the modes in descending order

        # initialize and indices array for keeping modes
        inds_keep = self.xp.full(cumsum.shape, True)

        # keep modes that add to within the fractional square SNR (1 - kappa)^2
        if mode_selection_threshold is not None and mode_selection_threshold > 0.0:
            inds_keep[1:] = (
                cumsum[:-1] < cumsum[-1] * (1 - mode_selection_threshold) ** 2
            )

        # finds indices of each mode to be kept
        keep_modes_temp = inds_sort[inds_keep]

        # essentially sorts the indices of the modes to be kept, removes duplicates, and
        # provides the inverse indices to undo the sorting.
        keep_modes, inv_inds = self.xp.unique(
            keep_modes_temp,
            return_index=False,
            return_counts=False,
            return_inverse=True,
        )

        # set ylms
        # adust temp arrays specific to ylm setup
        # first make copy of all m = 0 modes we are keeping
        keep_minus_m_modes = keep_modes * (keep_modes < num_m_zero_amplitudes)

        # now add all m > 0 modes we are keeping, but adjust their position to be the corresponding -m modes.
        # Note that the -m modes are ordered such that they come immediately after the +m modes, so we can just
        # add (num_amplitudes - num_m_zero_amplitudes) to the indices of the +m modes to get the corresponding -m modes.
        keep_minus_m_modes += (
            keep_modes + (num_amplitudes - num_m_zero_amplitudes)
        ) * (keep_modes >= num_m_zero_amplitudes)

        # ylm duplicates the m = 0 unlike teuk_modes
        num_kept = keep_modes.shape[0]
        ylmkeep = self.xp.concatenate([keep_modes, keep_minus_m_modes])
        ylms_out = self.xp.ascontiguousarray(ylms[ylmkeep], dtype=self.xp.complex128)
        selection_weights_out = self.xp.ones(2 * num_kept, dtype=self.xp.complex128)

        # throw out minus mkn modes if required
        if not include_minus_modes:
            ylms_out[num_kept:] = 0.0 + 0.0j
            selection_weights_out[num_kept:] = 0.0 + 0.0j

        # setup up mode values that have been kept
        modes_out = {
            key: val[keep_modes] for key, val in amplitude_result.modes.items()
        }

        amplitudes_out = amplitudes[:, keep_modes]

        estimated_mode_snr_out = self.xp.sqrt(mode_snr2_ests[keep_modes])

        # mode frequencies that are still deferred are narrowed to the kept modes, so they are
        # only ever computed for those
        mode_frequencies_out = peek_lazy(amplitude_result, "mode_frequencies")
        if isinstance(mode_frequencies_out, LazyModeQuantity):
            mode_frequencies_out = mode_frequencies_out.select(keep_modes)
        elif mode_frequencies_out is not None:
            mode_frequencies_out = mode_frequencies_out[:, keep_modes]

        polarization_angle = self._polarization_angle(amplitude_result, harmonic_result)

        # setup up teuk mode and ylm returns
        mode_data = ModeResult(
            modes=modes_out,
            amplitudes=amplitudes_out,
            frame=amplitude_result.frame,
            mass_distance_amplitude_scale_factor=amplitude_result.mass_distance_amplitude_scale_factor,
            harmonics=ylms_out,
            polarization_angle=polarization_angle,
            backend=self.backend,
            estimated_mode_snr=estimated_mode_snr_out,
            sort_by_snr_indices=inv_inds,
            mode_frequencies=mode_frequencies_out,
            selection_weights=selection_weights_out,
        )

        return mode_data
