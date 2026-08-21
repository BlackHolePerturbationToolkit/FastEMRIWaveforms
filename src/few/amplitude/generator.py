# Online mode selection for FastEMRIWaveforms Packages

from dataclasses import dataclass, KW_ONLY
from typing import Optional, Union

import numpy as np

from .base import AmplitudeBase
from ..trajectory.interface import EvolveTrajectory
from ..trajectory.result import TrajectoryResult
from ..utils.baseclasses import ParallelModuleBase
from ..utils.baseclasses import BackendLike, xp_ndarray
from ..utils.globals import get_logger
from ..utils.utility import unique_rows
from ..utils.constants import MRSUN_SI, GPC_SI
from .ylm import ModeHarmonicGenerator
from .selector import ModeSelector
from .result import AmplitudeResult, SphericalHarmonicResult, ModeResult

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
            Default is :class:`few.utils.ylm.SpinWeightedSphericalHarmonics`, which generates Ylm values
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
        apply_mass_distance_amplitude_scaling: Whether to apply mass and distance scaling to the amplitudes. 
        If True, the amplitudes will be scaled by (m1 * m2) / (m1 + m2) / distance. Default is False.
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
        amplitude_generator: AmplitudeBase,
        ylm_generator: Optional[ModeHarmonicGenerator] = None,
        specific_modes: Optional[xp_ndarray] = None,
        include_minus_modes: Optional[bool] = True,
        mode_selection_threshold: float = 1e-5,
        sensitivity_fn: Optional[object] = None,
        apply_mass_distance_amplitude_scaling: Optional[bool] = False,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend, **kwargs)

        self.amplitude_generator = amplitude_generator
        self.mode_library = amplitude_generator.mode_library

        if ylm_generator is None:
            self.ylm_generator = ModeHarmonicGenerator(mode_library = self.mode_library, force_backend = force_backend, **kwargs)
        else:
            self.ylm_generator = ylm_generator

        self.mode_selector = ModeSelector(self.mode_library, sensitivity_fn = sensitivity_fn, force_backend = force_backend, **kwargs)

        self.mode_arr = self.mode_library.mode_arr_no_mask
        self.m_arr = self.mode_library.m_arr_no_mask

        self.unique_l = self.mode_library.unique_l
        self.unique_m = self.mode_library.unique_m
        self.inverse_lm = self.mode_library.inverse_lm

        assert self.xp.all(self.m_arr >= 0), "ModeGenerator only supports m >= 0."

        self.include_minus_modes = include_minus_modes
        """bool: Whether to include modes with m < 0 in the output."""
        """Note that the module always outputs m>=0 Teukolsky amplitudes, but +m and -m Ylms.
        Instead m<0 Teukolsky amplitudes are included in the mode sum via mode symmetry.
        Therefore, to include m<0 Teukolsky amplitudes in the waveform
        but NOT m>0, we set the m>0 Ylm to zero."""

        self.specific_modes = specific_modes
        """bool: Specifies whether there are negative m-modes in specific_modes."""

        if self.specific_modes is not None:
            # Do not allow empty lists
            if len(self.specific_modes) == 0:
                raise ValueError("If specific_modes is a list, cannot be empty.")

            mode_select_arr = self.xp.asarray(self.specific_modes)

            # Do not allow duplicate modes
            if unique_rows(self.xp, mode_select_arr)[0].shape[0] != len(
                mode_select_arr
            ):
                raise ValueError("Mode selection has duplicate modes.")

            # Check if m < 0 modes are included. Warn user of potential errors this might cause if true.
            if self.xp.any(mode_select_arr[:, 1] < 0):
                get_logger().warning(
                    "(ModeGenerator) Warning: Only supports specific_modes with m < 0 if include_minus_modes = False. May lead to error during evaluation."
                )
            if self.xp.any(self.xp.abs(mode_select_arr[:, 1]) > mode_select_arr[:, 0]):
                raise ValueError("Mode selection has unphysical |m| > l mode(s).")
            if self.xp.any(mode_select_arr[:, 0] < 2):
                raise ValueError("Mode selection has unphysical l < 2 mode(s).")

        self.mode_selection_threshold = mode_selection_threshold
        """float: Target mismatch threshold for mode selection. Modes will be selected such that the mismatch is approximately equal to this value."""

        self.apply_mass_distance_amplitude_scaling = apply_mass_distance_amplitude_scaling
        """bool: Whether to apply mass and distance scaling to the amplitudes. If True, the amplitudes will be scaled by (m1 * m2) / (m1 + m2) / distance."""

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def _set_defaults_include_minus_modes(
        self,
        include_minus_modes
    ):
        if include_minus_modes is None:
            include_minus_modes = self.include_minus_modes
        return include_minus_modes

    def _set_defaults_mode_selection_threshold(
        self,
        mode_selection_threshold
    ):
        if mode_selection_threshold is None:
            mode_selection_threshold = self.mode_selection_threshold
        return mode_selection_threshold

    def _set_defaults_apply_mass_distance_amplitude_scaling(
        self,
        apply_mass_distance_amplitude_scaling
    ):
        if apply_mass_distance_amplitude_scaling is None:
            apply_mass_distance_amplitude_scaling = self.apply_mass_distance_amplitude_scaling
        return apply_mass_distance_amplitude_scaling

    def _set_defaults_and_check_specific_modes(
        self,
        specific_modes
    ):
        # If specific_modes is None, default to values specified at instantiation
        if specific_modes is None:
            specific_modes = self.specific_modes
        else:
            if len(specific_modes) == 0:
                raise ValueError("If specific_modes is a list, cannot be empty.")

    def _set_defaults_and_check_inputs(
        self,
        specific_modes,
        mode_selection_threshold,
        include_minus_modes,
        apply_mass_distance_amplitude_scaling
    ):
        include_minus_modes = self._set_defaults_include_minus_modes(include_minus_modes)
        mode_selection_threshold = self._set_defaults_mode_selection_threshold(mode_selection_threshold)
        specific_modes = self._set_defaults_and_check_specific_modes(specific_modes)
        apply_mass_distance_amplitude_scaling = self._set_defaults_apply_mass_distance_amplitude_scaling(apply_mass_distance_amplitude_scaling)

        return specific_modes, mode_selection_threshold, include_minus_modes, apply_mass_distance_amplitude_scaling

    def _mass_distance_scaling(
            self, 
            parameters: Union[dict, TrajectoryResult],
            distance: Optional[float] = None
        ) -> float:
        """
        Get the mass and distance scaling factor for the amplitudes.

        Args:
            parameters (Union[dict, TrajectoryResult]): Dictionary or TrajectoryResult containing the time-evolving trajectory parameters. The dictionary or TrajectoryResult must contain the time-evolving parameters expected from the amplitude generator and the time samples :code:`'t'`.
            distance (Optional[float]): Distance to the source in Gpc. If None, it will be taken from the parameters dictionary.
            
        Returns:
            float: The scaling factor for the amplitudes based on mass and distance.
        """
        m1 = parameters.get("m1", None)
        m2 = parameters.get("m2", None)

        param_distance = parameters.get("distance", None)
        if distance is None:
            distance = param_distance
        elif param_distance is not None and distance != param_distance:
            get_logger().warning(
                "(ModeGenerator) Warning: Distance provided as argument does not match distance in parameters. Using distance provided as argument."
            )

        if m1 is None or m2 is None:
            raise ValueError("Parameters must contain 'm1' and 'm2'.")
        if distance is None:
            raise ValueError("Parameters must contain 'distance' or it must be provided as an argument.")

        # Calculate the scaling factor based on mass and distance
        scaling_factor = (m1 * m2) / (m1 + m2) / (distance)
        scaling_factor *= (MRSUN_SI / GPC_SI)  # Convert to SI units

        return scaling_factor

    def get_amplitude_result(
        self,
        parameters: Union[dict, TrajectoryResult],
        distance: Optional[float] = None,
        specific_modes: Optional[Union[str, list, np.ndarray]] = None,
        apply_mass_distance_amplitude_scaling: Optional[bool] = None,
    ):
        specific_modes = self._set_defaults_and_check_specific_modes(specific_modes)
        apply_mass_distance_amplitude_scaling = self._set_defaults_apply_mass_distance_amplitude_scaling(apply_mass_distance_amplitude_scaling)

        scale_factor = None
        if apply_mass_distance_amplitude_scaling:
            scale_factor = self._mass_distance_scaling(parameters, distance)
            
        return self.amplitude_generator(parameters, specific_modes = specific_modes, scale_factor = scale_factor)

    def get_harmonic_result(
        self,
        parameters: Union[dict, TrajectoryResult],
        theta: Optional[float] = None,
        specific_modes: Optional[Union[str, list, np.ndarray]] = None,
        override_source_frame_convention_phi_value: Optional[float] = None,
    ):
        """
        Get the harmonic result for the given theta angle.

        Args:
            theta (float): Polar source-frame viewing angle. Defaults to None, in which case it will be taken from the parameters dictionary.
            specific_modes (Optional[Union[str, list, np.ndarray]]): Determines the type of mode filtering to perform. 
                If None, use default mode filtering provided by :code:`mode_selector`. If 'all', it will run all modes without filtering.
                If 'threshold' it will override other options to filter by the threshold value set by :code:`mode_selection_threshold`.
            override_source_frame_convention_phi_value (Optional[float]): Optional float to override the default source frame convention phi value of -pi/2. 
                If None, uses -pi/2. Defaults to None.
        """
        specific_modes = self._set_defaults_and_check_specific_modes(specific_modes)
        param_theta = parameters.get("theta", None)
        if theta is None:
            theta = param_theta
        elif param_theta is not None and theta != param_theta:
            get_logger().warning(
                "(ModeGenerator) Warning: Theta angle provided as argument does not match theta in parameters. Using theta provided as argument."
            )

        param_phi = parameters.get("phi", None)
        if param_phi is not None:
            get_logger().warning(
                "(ModeGenerator) Warning: Phi angle provided in parameters. This will be ignored and the default source frame convention phi value of -pi/2 will be used unless override_source_frame_convention_phi_value is provided."
            )

        return self.ylm_generator(theta, specific_modes = specific_modes, override_source_frame_convention_phi_value = override_source_frame_convention_phi_value)

    def get_mode_result(
        self,
        amplitude_result: AmplitudeResult,
        harmonic_result: SphericalHarmonicResult,
        t: Optional[np.ndarray] = None,
        include_minus_modes: Optional[bool] = None,
        mode_selection_threshold: Optional[float] = None,
    ):
        """
        Get the ModeResult for the given amplitude and harmonic results.
        """
        include_minus_modes = self._set_defaults_include_minus_modes(include_minus_modes)
        mode_selection_threshold = self._set_defaults_mode_selection_threshold(mode_selection_threshold)

        if mode_selection_threshold is None:
            mode_data = ModeResult(
                amplitudes = amplitude_result.amplitudes,
                harmonics = harmonic_result.harmonics,
                modes = amplitude_result.modes,
                backend = self.backend,
            )
        else:
            if t is None:
                if amplitude_result.t is not None:
                    t = amplitude_result.t
                else:
                    raise ValueError("If amplitude result must include time samples.")
                
            mode_data = self.mode_selector(
                amplitude_result, 
                harmonic_result, 
                t = t,
                include_minus_modes = include_minus_modes, 
                mode_selection_threshold = mode_selection_threshold
            )
        
        return mode_data
        

    def __call__(
        self,
        parameters: Union[dict, TrajectoryResult],
        theta: Optional[float] = None,
        distance: Optional[float] = None,
        specific_modes: Optional[Union[str, list, np.ndarray]] = None,
        include_minus_modes: Optional[bool] = None,
        mode_selection_threshold: float = None,
        apply_mass_distance_amplitude_scaling: Optional[bool] = None,
        override_source_frame_convention_phi_value: Optional[float] = None,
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
            specific_modes: Determines the type of mode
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
            apply_mass_distance_amplitude_scaling: Whether to apply mass and distance scaling to the amplitudes.
            override_source_frame_convention_phi_value: Optional float to override the default source frame convention phi value of -pi/2. If None, uses -pi/2. Defaults to None.
        """

        amplitude_result = self.get_amplitude_result(parameters, specific_modes = specific_modes, distance = distance, apply_mass_distance_amplitude_scaling = apply_mass_distance_amplitude_scaling)
        harmonic_result = self.get_harmonic_result(parameters, theta=theta, specific_modes = specific_modes, override_source_frame_convention_phi_value = override_source_frame_convention_phi_value)

        t = amplitude_result.get("t", None)
        if t is None:
            t = parameters.get("t", None)

        return self.get_mode_result(amplitude_result, harmonic_result, t, include_minus_modes, mode_selection_threshold)

class CachedModeGenerator(ModeGenerator):
    r"""Cached version of the ModeGenerator class.

    This class is a wrapper around the :class:`ModeGenerator` class that caches the results of the mode generation.
    It is useful for generating waveforms for multiple trajectories with the same parameters, as it avoids recalculating
    the modes for each trajectory.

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
            Default is :class:`few.utils.ylm.SpinWeightedSphericalHarmonics`, which generates Ylm values
            for the modes based on the l and m indices.
        specific_modes: Determines the type of mode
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
        sensitivity_fn: Sensitivity curve function that takes
            a frequency (Hz) array as input and returns the Power Spectral Density (PSD)
            of the sensitivity curve. Default is None. If this is not none, this
            sennsitivity is used to weight the mode values when determining which
            modes to keep. **Note**: if the sensitivity function is provided,
            and GPUs are used, then this function must accept CuPy arrays as input.

        **kwargs: Optional keyword arguments for the base class:
            :class:`few.utils.baseclasses.ParallelModuleBase`.
    """
    _cached_amplitude_result: Optional[AmplitudeResult] = None
    _cached_harmonic_result: Optional[SphericalHarmonicResult] = None

    def cache_amplitude_result(
        self, 
        *args,
        **kwargs
    ):
        self._cached_amplitude_result = self.get_amplitude_result(*args, **kwargs)

    def cache_harmonic_result(
        self,
        *args,
        **kwargs
    ):
        self._cached_harmonic_result = self.get_harmonic_result(*args, **kwargs)

    def __call__(
        self,
        *kwargs,
    ):
        if self._cached_amplitude_result is None:
            raise ValueError("Cached amplitude result is None. Please call cache_amplitude_result() first.")
        if self._cached_harmonic_result is None:
            raise ValueError("Cached harmonic result is None. Please call cache_harmonic_result() first.")

        t = self._cached_amplitude_result.get("t", None)
        if t is None:
            raise ValueError("Cached amplitude result does not contain time samples.")

        return self.get_mode_result(
            self._cached_amplitude_result,
            self._cached_harmonic_result,
            t,
            **kwargs
        )

def get_selected_modes_from_initial_conditions(
    amplitude_module: AmplitudeBase,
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
        amplitude_module: Instance of the AmplitudeBase class.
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
    traj_result = traj_module(y0, const_args, **traj_kwargs)

    mode_gen = ModeGenerator(amplitude_generator=amplitude_module, **mode_selector_kwargs)
    mode_result = mode_gen(traj_result)

    return_dict = dict(
        modes = mode_result.modes,
        ylms = mode_result.ylms,
        ls = mode_result.ls,
        ms = mode_result.ms,
        ks = mode_result.ks,
        ns = mode_result.ns,
        trajectory=(traj_result.t, traj_result.y),
        inds_sort=mode_result.sort_by_snr_indices,
    )

    return return_dict
