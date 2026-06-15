# Online mode selection for FastEMRIWaveforms Packages

from dataclasses import dataclass, KW_ONLY
from typing import Optional, Union

import numpy as np

from ..amplitude.result import AmplitudeResultBase, AmplitudeResult, SphericalHarmonicResult
from ..amplitude.base import ModeLibrary
from ..trajectory.interface import EvolveTrajectory
from ..trajectory.result import TrajectoryResult
from ..utils.baseclasses import ParallelModuleBase, ParallelResultBase
from ..utils.baseclasses import BackendLike, xp_ndarray
from ..utils.globals import get_logger
from .ylm import GetYlms


def get_mode_frequencies(f_phi, f_theta, f_r, m, k, n):
    return (
        f_phi[:, None] * m[None, :]
        + f_theta[:, None] * k[None, :]
        + f_r[:, None] * n[None, :]
    )


@dataclass
class ModeResultBase:
    ylms: xp_ndarray

@dataclass
class ModeResultOptional:
    estimated_mode_snr: Optional[xp_ndarray] = None
    sort_by_snr_indices: Optional[xp_ndarray] = None

@dataclass
class ModeResult(ModeResultOptional, AmplitudeResult, ParallelResultBase, ModeResultBase, AmplitudeResultBase):
    """
    Results from the ModeGenerator class. Contains the teukolsky amplitudes, ylms, mode indices, and optionally 
    the estimated SNR of each mode and the indices to sort modes by SNR.

    """
    # no need to define extended functionality here, as the ModeResultOptional dataclass is inherited and provides the optional fields. We just need to inherit from it.
    pass


class ModeSelector(ParallelModuleBase):
    r"""Filter teukolsky amplitudes based on power contribution.

    This module generates teukolsky modes and their associated ylms given an input
    trajectory, then filters these modes according to either a list of requested modes or the
    the power contribution from each mode. Mode filtering is performed to (roughly) achieve the
    requested mismatch with the minimum number of modes. If a sensitivity curve is provided, mode filtering
    is weighted according to this sensitivity curve.

    The mode filtering is a major contributing factor to the speed of FEW
    waveforms, as it removes large numbers of useless modes from the final
    summation calculation.

    args:
        mode_library: ModeLibrary object containing the mode indices and labels for the modes to be generated.
        amplitude_result: Object that generates the teukolsky amplitudes
            for the modes. This should be an instance of a class that has a
            :code:`__call__` method that takes the parameters :math:`(a, p, e, x)`
            and returns the teukolsky amplitudes for the modes.
            It should also have mode-related attributes obtained from subclassing
            `few.utils.baseclasses.SphericalHarmonic`.
        ylm_result: Object that generates the Ylm values for the modes.
            This should be an instance of a class that has a
            :code:`__call__` method that takes the parameters :math:`(l, m, \theta, \phi)`
            and returns the Ylm values for the modes.
            Default is :class:`few.utils.ylm.GetYlms`, which generates Ylm values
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
        force_backend: BackendLike = None,
        **kwargs,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend, **kwargs)

        self.mode_library = mode_library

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
        ylm_result: Optional[SphericalHarmonicResult] = None,
        t: Optional[xp_ndarray] = None,
        include_minus_modes: Optional[bool] = True,
        mode_selection_threshold: Optional[float] = 1e-5,
    ) -> ModeResult:
        r"""Call to sort and filer teukolsky modes.

        This is the call function that takes an inspiral trajectory and
        returns the teukolsky modes and ylms required to produce a waveform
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
        # duration of each trajectory segment, used to estimate the SNR per segment
        if t is None:
            t = amplitude_result.t
            if t is None:
                raise ValueError("Time samples 't' must be provided either in the amplitude result or as an argument to the call method.")
        node_times = self.xp.diff(t)

        # get amplitudes
        amplitudes = amplitude_result.amplitudes

        # get ylms
        ylms = ylm_result.ylms

        num_amplitudes = amplitudes.shape[1]
        num_m_zero_amplitudes = amplitude_result.m_zero_mask.sum()
        total_num_amplitudes = 2 * num_amplitudes - num_m_zero_amplitudes  # consider +m and -m, then remove m=0 modes that have no negative counterparts

        num_ylms = ylms.shape[0]
        if total_num_amplitudes != num_ylms:
            raise ValueError("Inconsistent number of modes in amplitude result and ylm result. ")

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

        # estimate the SNR^2 contribution of each mode in each time segment, then sum over time segments to get total SNR^2 contribution of each mode
        mode_snr2_ests = ((power / mode_psds)[:-1] * node_times[:, None]).sum(0)

        # sort the power for a cumulative summation
        inds_sort = self.xp.argsort(mode_snr2_ests)[::-1]
        mode_snr2_ests = mode_snr2_ests[inds_sort] 
        cumsum = self.xp.cumsum(mode_snr2_ests)

        # initialize and indices array for keeping modes
        inds_keep = self.xp.full(cumsum.shape, True)

        # keep modes that add to within the fractional square SNR (1 - kappa)^2
        inds_keep[1:] = (
            cumsum[:-1] < cumsum[-1] * (1 - mode_selection_threshold) ** 2
        )

        # finds indices of each mode to be kept
        keep_modes_temp = inds_sort[inds_keep]

        # # adjust the index arrays to make -m indices equal to +m indices
        # # if +m or -m contributes, we keep both because of structure of CUDA kernel
        # keep_modes_temp = keep_modes_temp * (
        #     keep_modes_temp < self.mode_library.num_m_zero_up
        # ) + (keep_modes_temp - self.mode_library.num_m_1_up) * (
        #     keep_modes_temp >= self.mode_library.num_m_zero_up
        # )
        # # if keep_modes_temp < self.mode_library.num_m_zero_up set to zero
        # keep_modes_temp2 = keep_modes_temp * (
        #     keep_modes_temp < self.mode_library.num_m_zero_up
        # )
        # # if keep_modes_temp >= self.mode_library.num_m_zero_up, set to keep_modes_temp - self.mode_library.num_m_1_up
        # # note that these indices will have been set to zero in the previous line, so this will just add the correct indices back in
        # keep_modes_temp2 += (keep_modes_temp - self.mode_library.num_m_1_up) * (
        #     keep_modes_temp >= self.mode_library.num_m_zero_up
        # )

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
        ylmkeep = self.xp.concatenate([keep_modes, keep_minus_m_modes])
        ylms_out = ylms[ylmkeep]

        # throw out minus mkn modes if required
        if not include_minus_modes:
            ylms_out[keep_minus_m_modes] = 0.0 + 0.0j

        # setup up mode values that have been kept
        modes_out = {key: val[keep_modes] for key, val in amplitude_result.modes.items()}

        amplitudes_out = amplitudes[:, keep_modes]

        estimated_mode_snr_out = np.sqrt(mode_snr2_ests[inds_keep])

        # setup up teuk mode and ylm returns
        mode_data = ModeResult(
            amplitudes = amplitudes_out,
            ylms = ylms_out,
            modes = modes_out,
            backend = self.backend,
            estimated_mode_snr = estimated_mode_snr_out,
            sort_by_snr_indices = inv_inds,
        )

        return mode_data


def get_selected_modes_from_initial_conditions(
    mode_selector_module: ModeSelector,
    traj_module: EvolveTrajectory,
    m1: float,
    m2: float,
    a: float,
    p0: float,
    e0: float,
    x0: float,
    theta: float,
    phi: float,
    traj_args: Optional[list] = None,
    traj_kwargs: Optional[dict] = None,
    mode_selector_kwargs: Optional[dict] = None,
) -> tuple[np.ndarray]:
    """
    Get the selected modes from the initial conditions of an EMRI trajectory.
    This function uses the provided trajectory module to generate the trajectory
    and the mode selector module to select the modes based on the trajectory.

    args:
        mode_selector_module: Instance of the ModeGenerator class.
        traj_module: Instance of the EvolveTrajectory class.
        m1: Mass of the primary black hole in solar masses.
        m2: Mass of the secondary black hole in solar masses.
        a: Dimensionless spin parameter of the primary black hole.
        p0: Initial semi-latus rectum of the trajectory.
        e0: Initial eccentricity of the trajectory.
        x0: Initial cosine(inclination) for the trajectory.
        theta: Polar source-frame viewing angle.
        phi: Azimuthal source-frame viewing angle.
        traj_args: Additional arguments to pass to the trajectory module.
        traj_kwargs: Additional keyword arguments to pass to the trajectory module.
        mode_selector_kwargs: Additional keyword arguments to pass to the mode selector module.
    returns:
        dict: A dict containing the selected teuk_modes, ylms, their indices (ls, ms, ks, ns), the trajectory `traj` and the `online_mode_selection_args`.
    """
    if traj_args is None:
        traj_args = []
    if traj_kwargs is None:
        traj_kwargs = {}
    if mode_selector_kwargs is None:
        mode_selector_kwargs = {}

    y0 = [p0, e0, x0, 0.0, 0.0, 0.0]  # initial conditions for the trajectory
    const_args = dict(m1=m1, m2=m2)
    t, y = traj_module(y0, const_args, **traj_kwargs)
    p, e, x, Phi_phi, Phi_theta, Phi_r = y

    freqs = traj_module.interpolate(t, order=1)[:, 3:6] / 2 / np.pi

    online_mode_selection_args = dict(
        f_phi=freqs[:, 0],
        f_theta=freqs[:, 1],
        f_r=freqs[:, 2],
    )

    if mode_selector_kwargs.get("return_sort_inds", False):
        teuk_modes_out, ylms_out, ls, ms, ks, ns, inds_sort = mode_selector_module(
            t,
            a,
            p,
            e,
            x,
            theta,
            phi,
            online_mode_selection_args=online_mode_selection_args,
            **mode_selector_kwargs,
        )
    else:
        teuk_modes_out, ylms_out, ls, ms, ks, ns = mode_selector_module(
            t,
            a,
            p,
            e,
            x,
            theta,
            phi,
            online_mode_selection_args=online_mode_selection_args,
            **mode_selector_kwargs,
        )
        inds_sort = None

    return_dict = dict(
        teuk_modes=teuk_modes_out,
        ylms=ylms_out,
        ls=ls,
        ms=ms,
        ks=ks,
        ns=ns,
        trajectory=(t, y),
        online_mode_selection_args=online_mode_selection_args,
        inds_sort=inds_sort,
    )

    return return_dict
