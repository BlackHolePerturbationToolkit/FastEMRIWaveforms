# Online mode selection for FastEMRIWaveforms Packages

from dataclasses import dataclass, KW_ONLY
from typing import Optional, Union

import numpy as np

from ..amplitude.result import AmplitudeResultBase, AmplitudeResult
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


class ModeGenerator(ParallelModuleBase):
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
        amplitude_generator: Object that generates the teukolsky amplitudes
            for the modes. This should be an instance of a class that has a
            :code:`__call__` method that takes the parameters :math:`(a, p, e, x)`
            and returns the teukolsky amplitudes for the modes.
            It should also have mode-related attributes obtained from subclassing
            `few.utils.baseclasses.SphericalHarmonic`.
        ylm_generator: Object that generates the Ylm values for the modes.
            This should be an instance of a class that has a
            :code:`__call__` method that takes the parameters :math:`(l, m, \theta, \phi)`
            and returns the Ylm values for the modes.
            Default is :class:`few.utils.ylm.GetYlms`, which generates Ylm values
            for the modes based on the l and m indices.
        mode_selection: Determines the type of mode
            filtering to perform. If None, use default mode filtering provided
            by :code:`mode_selector`. If 'all', it will run all modes without
            filtering. If 'threshold' it will override other options to filter by the
            threshold value set by :code:`mode_selection_threshold`. If a list of tuples (or lists) of
            mode indices (e.g. [(:math:`l_1,m_1,k_1,n_1`), (:math:`l_2,m_2,k_2,n_2`)]) is
            provided, it will return those modes combined into a
            single waveform.
            Default is 'threshold'.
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
        amplitude_generator: object,
        ylm_generator: Optional[object] = None,
        mode_selection: Union[str, list, xp_ndarray] = "threshold",
        include_minus_modes: Optional[bool] = True,
        mode_selection_threshold: float = 1e-5,
        sensitivity_fn: Optional[object] = None,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend, **kwargs)

        self.amplitude_generator = amplitude_generator

        if ylm_generator is None:
            self.ylm_generator = GetYlms()
        else:
            self.ylm_generator = ylm_generator

        self.mode_arr = self.amplitude_generator.mode_arr_no_mask
        self.m_arr = self.amplitude_generator.m_arr_no_mask

        self.unique_l = self.amplitude_generator.unique_l
        self.unique_m = self.amplitude_generator.unique_m
        self.inverse_lm = self.amplitude_generator.inverse_lm

        assert self.xp.all(self.m_arr >= 0), "ModeGenerator only supports m >= 0."

        # store information releated to m values
        # the order is m = 0, m > 0, m < 0
        self.m0mask = self.amplitude_generator.m0mask
        """array: Mask for m=0 modes."""
        self.num_m_zero_up = len(self.m0mask)
        r"""int: Number of modes with :math:`m\geq0`."""
        self.num_m_1_up = len(self.xp.arange(len(self.m0mask))[self.m0mask])
        r"""int: Number of modes with :math:`m\geq1`."""
        self.num_m0 = len(self.xp.arange(len(self.m0mask))[~self.m0mask])
        """int: Number of modes with :math:`m=0`."""
        self.sensitivity_fn = sensitivity_fn
        """object: sensitivity generating function for power-weighting."""

        self.include_minus_modes = include_minus_modes
        """bool: Whether to include modes with m < 0 in the output."""
        """Note that the module always outputs m>=0 Teukolsky amplitudes, but +m and -m Ylms.
        Instead m<0 Teukolsky amplitudes are included in the mode sum via mode symmetry.
        Therefore, to include m<0 Teukolsky amplitudes in the waveform
        but NOT m>0, we set the m>0 Ylm to zero."""

        self.mode_selection = mode_selection
        self.negative_m_flag = False  # flag to check if m < 0 modes are included
        """bool: Specifies whether there are negative m-modes in mode_selection."""

        if isinstance(self.mode_selection, str) and self.mode_selection not in [
            "all",
            "threshold",
        ]:
            raise ValueError(
                "If mode_selection is a string, it must be either 'all', 'threshold', or None."
            )
        elif isinstance(self.mode_selection, list):
            # Do not allow empty lists
            if len(self.mode_selection) == 0:
                raise ValueError("If mode selection is a list, cannot be empty.")

            # Do not allow duplicate modes
            if self.xp.any(
                self.xp.unique(
                    self.xp.asarray(mode_selection), return_counts=True, axis=0
                )[1]
                > 1
            ):
                raise ValueError("Mode selection has duplicate modes.")

            # Check if m < 0 modes are included. Warn user of potential errors this might cause if true.
            self.mode_select_arr = self.xp.asarray(self.mode_selection)
            if self.xp.any(self.mode_select_arr[:, 1] < 0):
                get_logger().warning(
                    "(ModeGenerator) Warning: Only supports mode_selection with m < 0 if include_minus_modes = False. May lead to error during evaluation."
                )
                self.negative_m_flag = True
            if self.xp.any(self.xp.abs(self.mode_select_arr[:, 1]) > self.mode_select_arr[:, 0]):
                raise ValueError("Mode selection has unphysical |m| > l mode(s).")
            if self.xp.any(self.mode_select_arr[:, 0] < 2):
                raise ValueError("Mode selection has unphysical l < 2 mode(s).")

        else:
            self.mode_select_arr = None

        self.mode_selection_threshold = mode_selection_threshold
        """float: Target mismatch threshold for mode selection. Modes will be selected such that the mismatch is approximately equal to this value."""

        # if modeinds_map is None:
        #     self.modeinds_map = self.amplitude_generator.index_map_arr
        # else:
        #     self.modeinds_map = self.xp.asarray(modeinds_map)
        #     assert self.modeinds_map.ndim == 4, "Modeinds map must be a 4D array."

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def _set_defaults_and_check_inputs(
        self,
        mode_selection,
        mode_selection_threshold,
        include_minus_modes,
    ):
        if include_minus_modes is None:
            include_minus_modes = self.include_minus_modes

        # If mode_selection is None, default to values specified at instantiation
        if mode_selection is None:
            mode_selection = self.mode_selection
            mode_arr = self.mode_select_arr
            if self.negative_m_flag and include_minus_modes:
                raise ValueError(
                    "Only supports mode_selection with m >= 0 when include_minus_modes = True."
                )

        # if it is a string, check if it is 'all' or 'eps'. If so, return all modes
        elif isinstance(mode_selection, str) and mode_selection not in [
            "all",
            "threshold",
        ]:
            raise ValueError(
                "If mode_selection is a string, it must be either 'all', 'threshold', or None."
            )
        # if it is a list of modes, make sure it passes checks
        elif isinstance(mode_selection, list):
            if len(mode_selection) == 0:
                raise ValueError("If mode selection is a list, cannot be empty.")

            # warn if mode selection is large and user provides a list of tuples
            if len(mode_selection) > 50:
                # warnings.warn("Mode selection is large. Instantiate class with mode selection rather than providing it at call time for better performance.")
                get_logger().warning(
                    "(ModeGenerator) Warning: Mode selection is large. Instantiate class with mode selection rather than providing it at call time for better performance."
                )

            if self.xp.any(
                self.xp.unique(
                    self.xp.asarray(mode_selection), return_counts=True, axis=0
                )[1]
                > 1
            ):
                raise ValueError("Mode selection has duplicate modes.")

            mode_arr = self.xp.asarray(mode_selection)
            if include_minus_modes:
                if self.xp.any(mode_arr[:, 1] < 0):
                    raise ValueError(
                        "Only supports mode_selection with m >= 0 when include_minus_modes = True."
                    )
            if self.xp.any(self.xp.abs(mode_arr[:, 1]) > mode_arr[:, 0]):
                raise ValueError("Mode selection has unphysical |m| > l mode(s).")
            if self.xp.any(mode_arr[:, 0] < 2):
                raise ValueError("Mode selection has unphysical l < 2 mode(s).")
        else:
            mode_arr = None

        if mode_selection_threshold is None:
            mode_selection_threshold = self.mode_selection_threshold

        if not include_minus_modes and not isinstance(mode_selection, list):
            get_logger().warning(
                "(ModeGenerator) Warning: Overriding include_minus_modes to True as mode_selection is not a list."
            )

        return mode_selection, mode_selection_threshold, include_minus_modes, mode_arr

    def __call__(
        self,
        parameters: Union[dict, TrajectoryResult],
        theta,
        phi,
        mode_selection: Optional[Union[str, list, np.ndarray]] = None,
        include_minus_modes: Optional[bool] = None,
        mode_selection_threshold: float = None,
    ) -> ModeResult:
        r"""Call to sort and filer teukolsky modes.

        This is the call function that takes an inspiral trajectory and
        returns the teukolsky modes and ylms required to produce a waveform
        of either a given mismatch or the requested mode content.

        args:
            parameters: Dictionary or TrajectoryResult containing the time-evolving
                trajectory parameters. The dictionary or TrajectoryResult must contain
                the time-evolving parameters expected from the amplitude generator and
                the time samples :code:`'t'`.
            theta: Polar source-frame viewing angle.
            phi: Azimuthal source-frame viewing angle.
            mode_selection: Determines the type of mode
                filtering to perform. If None, use default mode filtering provided
                by :code:`mode_selector`. If 'all', it will run all modes without
                filtering. If 'threshold' it will override other options to filter by the
                threshold value set by :code:`mode_selection_threshold`. If a list of tuples (or lists) of
                mode indices (e.g. [(:math:`l_1,m_1,k_1,n_1`), (:math:`l_2,m_2,k_2,n_2`)]) is
                provided, it will return those modes combined into a
                single waveform. If :code:`include_minus_modes = True`, we require that :math:`m \geq 0` for this list.
                Default is None.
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

        # set defaults, check inputs are consistent, etc.
        mode_selection, mode_selection_threshold, include_minus_modes, mode_arr = (
            self._set_defaults_and_check_inputs(
                mode_selection, mode_selection_threshold, include_minus_modes
            )
        )

        if mode_selection == "all":
            # get teuk modes
            amp_data = self.amplitude_generator(parameters)
            teuk_modes = amp_data.amplitudes

            # get ylms
            ylms = self.ylm_generator(self.unique_l, self.unique_m, theta, phi)[
                self.inverse_lm
            ]

            # get mode indices
            keep_modes = self.xp.arange(teuk_modes.shape[1])
            temp2 = keep_modes * (keep_modes < self.num_m0) + (
                keep_modes + self.num_m_1_up
            ) * (keep_modes >= self.num_m0)

            ylmkeep = self.xp.concatenate([keep_modes, temp2])
            ylms_out = ylms[ylmkeep]
            teuk_modes_out = teuk_modes

            modes_out = amp_data.modes

            mode_data = ModeResult(
                amplitudes=teuk_modes_out,
                ylms=ylms_out,
                modes=modes_out,
                backend = self.backend,
            )

        # if mode selection is a list, compute only these modes for efficiency
        elif isinstance(mode_selection, list) or isinstance(mode_selection, self.xp.ndarray):
            # get teuk modes only for the desired modes
            amp_data = self.amplitude_generator(parameters, specific_modes=mode_selection)
            teuk_modes = amp_data.amplitudes

            # get ylms, only for the desired modes (needs to include -m modes in general, so we pass the kwarg)
            ylms_out = self.ylm_generator(
                amp_data.get("l"), amp_data.get("m"), theta, phi, include_minus_m=True
            )

            # if include_minus_modes is False, we need to zero out the latter half of this array
            if not include_minus_modes:
                # zero out the -m modes
                # ylms[keep_modes >= self.num_m_zero_up] = 0.0 + 0.0j
                ylms_out[teuk_modes.shape[1] :] = 0.0 + 0.0j
            else:
                assert self.xp.all(amp_data.get("m") >= 0), "ModeGenerator only supports m >= 0 when include_minus_modes = True."

            modes_out = amp_data.modes

            mode_data = ModeResult(
                amplitudes=teuk_modes,
                ylms=ylms_out,
                modes=modes_out,
                backend = self.backend,
            )

        else:
            # get teuk modes
            amp_data = self.amplitude_generator(parameters)
            teuk_modes = amp_data.amplitudes

            # get ylms
            ylms = self.ylm_generator(self.unique_l, self.unique_m, theta, phi)[
                self.inverse_lm
            ]

            # get the power contribution of each mode including m < 0 --- make more efficient?
            power = self.xp.abs(teuk_modes * ylms[: teuk_modes.shape[1]]) ** 2
            power[:, self.m0mask] += (
                self.xp.abs(
                    self.xp.conj(teuk_modes[:, self.m0mask])
                    * ylms[teuk_modes.shape[1] :]
                )
                ** 2
            )

            if self.sensitivity_fn is None:
                mode_psds = 1.0  # no weights applied
            else:
                # obtain the PSD for each mode in each time segment

                # note that the following code is not generalized to arbitrary mode labels
                m_arr = amp_data.get("m")
                k_arr = amp_data.get("k")
                n_arr = amp_data.get("n")

                # TODO: Fix code so that derivatives are given for the last point
                if isinstance(parameters, TrajectoryResult):
                    f_phi = parameters.get("Phi_phi", order = 0)
                    f_phi[:-1] = parameters.get("Phi_phi", order=1)
                    f_phi[-1] = f_phi[-2]  # set last value to second to last value to avoid issues with diff and time segments
                    
                    if self.xp.any(k_arr != 0):
                        f_theta = parameters.get("Phi_theta", order = 0)
                        f_theta[:-1] = parameters.get("Phi_theta", order=1)
                        f_theta[-1] = f_theta[-2] 
                    else:
                        f_theta = parameters.get("Phi_theta", default = 0.0, cast_to_npoint_array=True)

                    if self.xp.any(n_arr != 0):
                        f_r = parameters.get("Phi_r", order = 0)
                        f_r[:-1] = parameters.get("Phi_r", order=1)
                        f_r[-1] = f_r[-2]
                    else:
                        f_r = parameters.get("Phi_r", default = 0.0, cast_to_npoint_array=True)
                    
                else:
                    f_phi = parameters.get("f_phi")
                    f_theta = parameters.get("f_theta")
                    f_r = parameters.get("f_r")

                mode_freqs = self.xp.abs(
                    get_mode_frequencies(
                        f_phi,
                        f_theta,
                        f_r,
                        m_arr,
                        k_arr,
                        n_arr,
                    )
                )
                mode_psds = self.sensitivity_fn(mode_freqs.flatten()).reshape(
                    mode_freqs.shape
                )

            # duration of each trajectory segment, used to estimate the SNR per segment
            t = parameters.get("t")
            if t is None:
                raise ValueError("Trajectory time samples 't' must be provided in parameters.")
            node_times = self.xp.diff(t)

            mode_snr2_ests = ((power / mode_psds)[:-1] * node_times[:, None]).sum(0)

            # sort the power for a cumulative summation
            inds_sort = self.xp.argsort(mode_snr2_ests)[::-1]
            mode_snr2_ests = self.xp.sort(mode_snr2_ests)[::-1]
            cumsum = self.xp.cumsum(mode_snr2_ests)

            # initialize and indices array for keeping modes
            inds_keep = self.xp.full(cumsum.shape, True)

            # keep modes that add to within the fractional square SNR (1 - kappa)^2
            inds_keep[1:] = (
                cumsum[:-1] < cumsum[-1] * (1 - mode_selection_threshold) ** 2
            )

            # finds indices of each mode to be kept
            keep_modes_temp = inds_sort[inds_keep]

            # adjust the index arrays to make -m indices equal to +m indices
            # if +m or -m contributes, we keep both because of structure of CUDA kernel
            keep_modes_temp = keep_modes_temp * (
                keep_modes_temp < self.num_m_zero_up
            ) + (keep_modes_temp - self.num_m_1_up) * (
                keep_modes_temp >= self.num_m_zero_up
            )

            # if +m or -m contributes, we keep both because of structure of CUDA kernel
            keep_modes, indices, inv_inds, counts = self.xp.unique(
                keep_modes_temp,
                return_index=True,
                return_counts=True,
                return_inverse=True,
            )

            # find minus mkn modes that need to be removed
            if include_minus_modes:  # if true then we do not want to exclude any modes
                exclude_minus_modes = []
            else:
                # check if the mode_selection array includes both (m,k,n) and (-m,-k,-n) modes
                # if it does, we keep all of these modes and only search for (m,k,n) modes without
                # their negative counterparts
                indices_count_1 = indices[counts == 1]

                # exclude m > 0 modes if m < 0 is selected
                exclude_positive = self.xp.where((mode_arr[:, 1] < 0)[indices_count_1])[
                    0
                ]
                # exclude m < 0 modes if m > 0 is selected
                exclude_negative = self.xp.where((mode_arr[:, 1] > 0)[indices_count_1])[
                    0
                ] + len(keep_modes)
                # concatenate the two arrays
                exclude_minus_modes = self.xp.concatenate(
                    [exclude_positive, exclude_negative]
                )

            # set ylms
            # adust temp arrays specific to ylm setup
            temp2 = keep_modes * (keep_modes < self.num_m0) + (
                keep_modes + self.num_m_1_up
            ) * (keep_modes >= self.num_m0)

            # ylm duplicates the m = 0 unlike teuk_modes
            ylmkeep = self.xp.concatenate([keep_modes, temp2])
            ylms_out = ylms[ylmkeep]

            # throw out minus mkn modes if required
            ylms_out[exclude_minus_modes] = 0.0 + 0.0j

            # setup up mode values that have been kept
            modes_out = {key: val[keep_modes] for key, val in amp_data.modes.items()}

            # setup up teuk mode and ylm returns
            mode_data = ModeResult(
                amplitudes=teuk_modes[:, keep_modes],
                ylms=ylms_out,
                modes=modes_out,
                backend = self.backend,
                estimated_mode_snr = np.sqrt(mode_snr2_ests[inds_keep]),
                sort_by_snr_indices = inv_inds,
            )

        return mode_data


def get_selected_modes_from_initial_conditions(
    mode_selector_module: ModeGenerator,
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
