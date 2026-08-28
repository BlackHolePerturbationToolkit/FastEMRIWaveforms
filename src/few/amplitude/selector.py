# Online mode selection for FastEMRIWaveforms Packages

from typing import Optional

from ..amplitude.result import AmplitudeResult, ModeHarmonicResult
from ..amplitude.library import ModeLibrary
from ..utils.baseclasses import ParallelModuleBase
from ..utils.baseclasses import BackendLike, xp_ndarray
from .result import ModeResult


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
        amplitude_result: Object that generates the amplitudes
            for the waveform modes. This should be an instance of a class that has a
            :code:`__call__` method that takes in model parameters or trajectory data
            and returns the amplitudes for the modes.
            It should also have mode-related attributes obtained from subclassing
            `few.utils.baseclasses.SphericalHarmonic`.
        harmonic_result: Object that generates the spherical harmonic values for the modes.
            This should be an instance of a class that has a
            :code:`__call__` method that takes the parameters :math:`(l, m, \theta, \phi)`
            and returns the spherical harmonic values for the modes.
            Default is :class:`few.utils.ylm.SpinWeightedSphericalHarmonics`, which generates spherical harmonic values
            for the modes based on the l and m indices.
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
            1e-5.
        sensitivity_fn: Sensitivity curve function that takes
            a frequency (Hz) array as input and returns the Power Spectral Density (PSD)
            of the sensitivity curve. Default is None. If this is not none, this
            sennsitivity is used to weight the mode values when determining which
            modes to keep. **Note**: if the sensitivity function is provided,
            and GPUs are used, then this function must accept CuPy arrays as input.

        **kwargs: Optional keyword arguments for the base class:
            :class:`few.utils.baseclasses.ParallelModuleBase`.

    """

    def __init__(
        self,
        mode_library: ModeLibrary,
        sensitivity_fn: Optional[object] = None,
        sky_average: Optional[bool] = False,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend, **kwargs)

        self.mode_library = mode_library

        self.sky_average = sky_average
        """bool: If True, then the modes are sky-averaged during mode selection. Default is False."""

        self.sensitivity_fn = sensitivity_fn
        """function: Sensitivity curve function that takes a frequency (Hz) array as input and returns the Power Spectral Density (PSD) of the sensitivity curve."""

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()
    
    def __getattr__(self, name):
        # Only called when normal attribute lookup fails
        if hasattr(self.mode_library, name):
            return getattr(self.mode_library, name)
        raise AttributeError(f"'ModeSelector' has no attribute '{name}'")

    def __call__(
        self,
        amplitude_result: AmplitudeResult,
        harmonic_result: Optional[ModeHarmonicResult] = None,
        t: Optional[xp_ndarray] = None,
        include_minus_modes: Optional[bool] = True,
        mode_selection_threshold: Optional[float] = 1e-5,
        sky_average: Optional[bool] = None,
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
        """
        if mode_selection_threshold is None:
            mode_selection_threshold = 0.0
        if mode_selection_threshold < 0.0 or mode_selection_threshold > 1.0:
            raise ValueError(
                f"Mode selection threshold must be between 0 and 1. Got {mode_selection_threshold}."
            )

        # duration of each trajectory segment, used to estimate the SNR per segment
        if t is None:
            t = amplitude_result.t
            if t is None:
                raise ValueError("Time samples 't' must be provided either in the amplitude result or as an argument to the call method.")
        node_times = self.xp.diff(t)

        # get amplitudes
        amplitudes = amplitude_result.amplitudes

        num_amplitudes = amplitudes.shape[1]
        num_m_zero_amplitudes = amplitude_result.m_zero_mask.sum()
        total_num_amplitudes = 2 * num_amplitudes - num_m_zero_amplitudes  # consider +m and -m, then remove m=0 modes that have no negative counterparts

        # get ylms
        if sky_average is None:
            sky_average = self.sky_average

        # if sky_average is True, then we don't need to compute the ylms, as they will be averaged over the sky. So we just set them to 1.0 for all modes.
        if sky_average:
            ylms = self.xp.ones(total_num_amplitudes, dtype=amplitudes.dtype)
        else:
            ylms = harmonic_result.harmonics

        num_ylms = ylms.shape[0]
        if total_num_amplitudes != num_ylms:
            raise ValueError("Inconsistent number of modes in amplitude result and harmonic result. ")

        # create a mask for m = 0 modes that have no negative counterparts
        amp_m_zero_filter_mask = (~amplitude_result.m_zero_mask)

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
            mode_psds[zero_modes] = 1.0  # avoid division by zero for modes that have no power

        # estimate the SNR^2 contribution of each mode in each time segment, then sum over time segments to get total SNR^2 contribution of each mode
        mode_snr2_ests = ((power / mode_psds)[:-1] * node_times[:, None]).sum(0)

        # sort the power for a cumulative summation
        inds_sort = self.xp.argsort(mode_snr2_ests)[::-1] # sort in descending order of SNR^2 contribution
        sorted_mode_snr2_ests = mode_snr2_ests[inds_sort]  # sort the SNR^2 estimates in descending order of contribution
        cumsum = self.xp.cumsum(sorted_mode_snr2_ests) # cumulative sum of the SNR^2 contributions of the modes in descending order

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
            return_index = False,
            return_counts = False,
            return_inverse = True,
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
        modes_out = {key: val[keep_modes] for key, val in amplitude_result.modes.items()}

        amplitudes_out = amplitudes[:, keep_modes]

        estimated_mode_snr_out = self.xp.sqrt(mode_snr2_ests[keep_modes])

        mode_frequencies_out = amplitude_result.mode_frequencies
        if mode_frequencies_out is not None:
            mode_frequencies_out = mode_frequencies_out[:, keep_modes]

        # setup up teuk mode and ylm returns
        mode_data = ModeResult(
            amplitudes = amplitudes_out,
            harmonics = ylms_out,
            modes = modes_out,
            backend = self.backend,
            estimated_mode_snr = estimated_mode_snr_out,
            sort_by_snr_indices = inv_inds,
            mode_frequencies = mode_frequencies_out,
            applied_mass_distance_amplitude_scaling = getattr(
                amplitude_result, "applied_mass_distance_amplitude_scaling", None
            ),
            mass_distance_amplitude_scale_factor = getattr(
                amplitude_result, "mass_distance_amplitude_scale_factor", None
            ),
            applied_polarization_angle = getattr(
                harmonic_result, "applied_polarization_angle", None
            ),
            polarization = getattr(harmonic_result, "polarization", None),
        )

        return mode_data
