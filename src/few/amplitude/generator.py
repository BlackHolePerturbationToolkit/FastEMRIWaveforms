# Online mode selection for FastEMRIWaveforms Packages

from typing import Optional, Union

import numpy as np

from .base import AmplitudeBase
from ..trajectory.result import TrajectoryResult
from ..core.modules import ParallelModuleBase
from ..core.modules import BackendLike, xp_ndarray
from ..core.globals import get_logger
from ..numerics.arrays import unique_rows
from ..constants import MRSUN_SI, GPC_SI
from .ylm import ModeHarmonicGenerator, UniformModeHarmonicGenerator
from .selector import ModeSelector
from .result import AmplitudeResult, ModeHarmonicResult, ModeResult

class ModeGenerator(ParallelModuleBase):
    r"""Generate the waveform modes along a trajectory.

    This module combines three components into a single :class:`~few.amplitude.result.ModeResult`:
    the amplitude model (:code:`amplitude_generator`), which evaluates the mode amplitudes along
    the input trajectory; the harmonic generator (:code:`harmonic_generator`), which evaluates the
    harmonics (by default spin-weighted spherical harmonics) paired with each mode; and the mode
    selector (:code:`mode_selector`, a :class:`~few.amplitude.selector.ModeSelector`), which
    decides which modes to keep, either from a list of requested modes or from each mode's power
    contribution.

    args:
        amplitude_generator: Object that generates the teukolsky amplitudes
            for the modes. This should be an instance of a class that has a
            :code:`__call__` method that takes the parameters :math:`(a, p, e, x)`
            and returns the teukolsky amplitudes for the modes.
            It should also have mode-related attributes obtained from subclassing
            :class:`few.amplitude.base.AmplitudeBase`.
        harmonic_generator: Object that generates the spherical harmonics values for the modes.
            This should be an instance of a class that has a
            :code:`__call__` method that takes the parameters :math:`(l, m, \theta, \phi)`
            and returns the spherical harmonics values for the modes.
            Default is :class:`few.amplitude.ylm.ModeHarmonicGenerator`, which generates Ylm values
            for the modes based on the l and m indices.
        specific_modes: If None (default), modes are filtered by power contribution via
            :code:`mode_selector`. If a 2D array of mode-index tuples
            (e.g. [[l1, m1, k1, n1], [l2, m2, k2, n2], ...]) is provided, exactly those modes are used.
        mode_selection_threshold: Fractional accuracy of the total power used
            to determine the contributing modes. Lowering this value will
            calculate more modes slower the waveform down, but generally
            improving accuracy. Increasing this value removes modes from
            consideration and can have a considerable affect on the speed of
            the waveform, albeit at the cost of some accuracy (usually an
            acceptable loss). Default that gives good mismatch qualities is
            1e-5.
        require_mass_distance_amplitude_scaling: Whether to compute mass and distance scaling for the amplitudes. 
        If True, the amplitudes will be scaled by (m1 * m2) / (m1 + m2) / distance. Default is False.
        harmonic_generator_kwargs: Optional dictionary of keyword arguments to pass to the harmonic generator.
        mode_selection_kwargs: Optional dictionary of keyword arguments to pass to the mode selector.
        force_backend: Optional argument to force the backend to be used.

        **kwargs: Optional keyword arguments for the base class:
            :class:`few.core.modules.ParallelModuleBase`.

    """

    def __init__(
        self,
        amplitude_generator: AmplitudeBase,
        harmonic_generator: Optional[ModeHarmonicGenerator] = None,
        mode_selector: Optional[ModeSelector] = None,
        specific_modes: Optional[xp_ndarray] = None,
        require_mass_distance_amplitude_scaling: Optional[bool] = None,
        harmonic_generator_kwargs: Optional[dict] = None,
        mode_selection_kwargs: Optional[dict] = None,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.amplitude_generator = amplitude_generator
        self.mode_library = amplitude_generator.mode_library

        if harmonic_generator is None:
            self.harmonic_generator = ModeHarmonicGenerator(mode_library = self.mode_library, force_backend = force_backend, **(harmonic_generator_kwargs or {}))
        else:
            if harmonic_generator_kwargs is not None:
                get_logger().warning("ModeGenerator: harmonic_generator_kwargs will be ignored in favor of the user-supplied harmonic_generator.")
            self.harmonic_generator = harmonic_generator

        if mode_selector is None:
            self.mode_selector = ModeSelector(self.mode_library, force_backend = force_backend, **(mode_selection_kwargs or {}))
        else:
            if mode_selection_kwargs is not None:
                get_logger().warning("ModeGenerator: mode_selection_kwargs will be ignored in favor of the user-supplied mode_selector.")
            self.mode_selector = mode_selector

        self.mode_arr = self.mode_library.mode_arr_no_mask
        self.m_arr = self.mode_library.m_arr_no_mask

        self.unique_l = self.mode_library.unique_l
        self.unique_m = self.mode_library.unique_m
        self.inverse_lm = self.mode_library.inverse_lm

        assert self.xp.all(self.m_arr >= 0), "ModeGenerator only supports m >= 0."

        self.specific_modes = specific_modes
        """Optional[xp_ndarray]: Default 2D array of mode-index tuples to use, or None to filter by power."""

        if self.specific_modes is not None:
            self._check_specific_modes(self.specific_modes)

        self.require_mass_distance_amplitude_scaling = (
            require_mass_distance_amplitude_scaling
            if require_mass_distance_amplitude_scaling is not None
            else True
        )
        """Optional[bool]: Default forwarded to the amplitude generator. If None, set to True. 
            If True, amplitudes are scaled by (m1 * m2) / (m1 + m2) / distance."""

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def _check_specific_modes(self, specific_modes: xp_ndarray):
        if len(specific_modes) == 0:
            raise ValueError("If specific_modes is a list, cannot be empty.")

        # TODO: Double check if this is too expensive on GPU. CUPY unique is not as fast as numpy unique, but this is only done once per call.
        # Do not allow duplicate modes
        if self.xp.any(
            self.xp.unique(
                self.xp.asarray(specific_modes), return_counts=True, axis=0
            )[1]
            > 1
        ):
            raise ValueError("Mode selection has duplicate modes.")

        # Check if m < 0 modes are included. Warn user of potential errors this might cause if true.
        mode_select_arr = self.xp.asarray(specific_modes)
        if self.xp.any(mode_select_arr[:, 1] < 0):
            get_logger().warning(
                "(ModeGenerator) Warning: Only supports specific_modes with m < 0 if include_minus_modes = False. May lead to error during evaluation."
            )
        if self.xp.any(self.xp.abs(mode_select_arr[:, 1]) > mode_select_arr[:, 0]):
            raise ValueError("Mode selection has unphysical |m| > l mode(s).")
        if self.xp.any(mode_select_arr[:, 0] < 2):
            raise ValueError("Mode selection has unphysical l < 2 mode(s).")

    def _set_defaults_and_check_specific_modes(
        self,
        specific_modes
    ):
        # If specific_modes is None, default to values specified at instantiation
        if specific_modes is None:
            specific_modes = self.specific_modes
        else:
            self._check_specific_modes(specific_modes)

        return specific_modes

    def get_amplitude_result(
        self,
        parameters: Union[dict, TrajectoryResult],
        specific_modes: Optional[Union[list, np.ndarray]] = None,
        require_mass_distance_amplitude_scaling: Optional[bool] = None,
    ):
        """
        Get the amplitude result for the given parameters.

        The mass/distance amplitude scaling is owned by the amplitude generator; this method only
        forwards the (possibly None) override, falling back to the value set on this instance.
        """
        specific_modes = self._set_defaults_and_check_specific_modes(specific_modes)
        if require_mass_distance_amplitude_scaling is None:
            require_mass_distance_amplitude_scaling = self.require_mass_distance_amplitude_scaling

        return self.amplitude_generator(
            parameters,
            specific_modes = specific_modes,
            require_mass_distance_amplitude_scaling = require_mass_distance_amplitude_scaling,
        )

    def get_harmonic_result(
        self,
        parameters: Union[dict, TrajectoryResult],
        specific_modes: Optional[Union[list, np.ndarray]] = None,
        override_angle_conventions: Optional[bool] = False,
    ):
        """
        Get the harmonic result for the given parameters.

        The polarization-angle rotation is owned by the harmonic generator; this method only
        forwards the (possibly None) override, falling back to the value set on this instance.

        Args:
            parameters (Union[dict, TrajectoryResult]): The parameters for the inspiral trajectory.
            specific_modes (Optional[Union[str, list, np.ndarray]]): Determines the type of mode filtering to perform.
                If None, use default mode filtering provided by :code:`mode_selector`. If 'all', it will run all modes without filtering.
                If 'threshold' it will override other options to filter by the threshold value set by :code:`mode_selection_threshold`.
            override_angle_conventions (Optional[bool]): Optional boolean to override the default angle conventions.
                If False, uses the default angle conventions. Defaults to False.
        """
        specific_modes = self._set_defaults_and_check_specific_modes(specific_modes)

        return self.harmonic_generator(
            parameters,
            specific_modes = specific_modes,
            override_angle_conventions = override_angle_conventions,
        )

    def get_mode_result(
        self,
        amplitude_result: AmplitudeResult,
        harmonic_result: ModeHarmonicResult,
        **mode_selector_kwargs,
    ):
        """
        Get the ModeResult for the given amplitude and harmonic results.
        """

        mode_data = self.mode_selector(
            amplitude_result,
            harmonic_result,
            **mode_selector_kwargs
        )

        return mode_data
        

    def __call__(
        self,
        parameters: Union[dict, TrajectoryResult],
        specific_modes: Optional[Union[list, np.ndarray]] = None,
        require_mass_distance_amplitude_scaling: Optional[bool] = None,
        override_angle_conventions: Optional[bool] = None,
        mode_selector_kwargs: Optional[dict] = None,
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
            specific_modes: If None (default), modes are filtered by power contribution via
                :code:`mode_selector`. If a 2D array of mode-index tuples
                (e.g. [[l1, m1, k1, n1], ...]) is provided, exactly those modes are used;
                with :code:`include_minus_modes = True` this list must contain only :math:`m \geq 0`.
            require_mass_distance_amplitude_scaling: Whether to compute the mass and distance scaling of the amplitudes by (m1 * m2) / (m1 + m2) / distance.
                If None, the amplitude generator's own default is used.
            override_angle_conventions: Optional boolean to override the default (locked) angle conventions.
                Defaults to None (treated as False).
            mode_selector_kwargs: Extra keyword arguments forwarded to the mode selector call
                (e.g. :code:`include_minus_modes`, :code:`mode_selection_threshold`, :code:`sky_average`,
                :code:`threshold_specific_modes`). When specific modes are requested the threshold is
                not applied to them unless :code:`threshold_specific_modes=True`.
        """

        specific_modes_requested = specific_modes is not None or self.specific_modes is not None
        amplitude_result = self.get_amplitude_result(parameters, specific_modes = specific_modes, require_mass_distance_amplitude_scaling = require_mass_distance_amplitude_scaling)
        harmonic_result = self.get_harmonic_result(parameters, specific_modes = specific_modes, override_angle_conventions = override_angle_conventions)

        mode_selector_kwargs = dict(mode_selector_kwargs or {})
        mode_selector_kwargs.setdefault("specific_modes_requested", specific_modes_requested)
        return self.get_mode_result(amplitude_result, harmonic_result, **mode_selector_kwargs)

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
            :class:`few.amplitude.base.AmplitudeBase`.
        harmonic_generator: Object that generates the harmonic values for the modes.
            This should be an instance of a class that has a
            :code:`__call__` method that takes the parameters :math:`(l, m, \theta, \phi)`
            and returns the harmonic values for the modes.
            Default is :class:`few.amplitude.ylm.ModeHarmonicGenerator`, which generates Ylm values
            for the modes based on the l and m indices.
        specific_modes: If None (default), modes are filtered by power contribution via
            :code:`mode_selector`. If a 2D array of mode-index tuples
            (e.g. [[l1, m1, k1, n1], ...]) is provided, exactly those modes are used.
        sensitivity_fn: Sensitivity curve function that takes
            a frequency (Hz) array as input and returns the Power Spectral Density (PSD)
            of the sensitivity curve. Default is None. If this is not none, this
            sensitivity is used to weight the mode values when determining which
            modes to keep. **Note**: if the sensitivity function is provided,
            and GPUs are used, then this function must accept CuPy arrays as input.

        **kwargs: Optional keyword arguments for the base class:
            :class:`few.core.modules.ParallelModuleBase`.
    """
    _cached_amplitude_result: Optional[AmplitudeResult] = None
    _cached_harmonic_result: Optional[ModeHarmonicResult] = None

    def cache_amplitude_result(
        self, 
        *args,
        **kwargs
    ):
        self._cached_amplitude_result = self.get_amplitude_result(*args, **kwargs)
        specific_modes = args[1] if len(args) > 1 else kwargs.get("specific_modes")
        self._cached_specific_modes_requested = (
            specific_modes if specific_modes is not None else self.specific_modes
        ) is not None

    def cache_harmonic_result(
        self,
        *args,
        **kwargs
    ):
        self._cached_harmonic_result = self.get_harmonic_result(*args, **kwargs)

    def __call__(
        self,
        **mode_selector_kwargs,
    ):
        if self._cached_amplitude_result is None:
            raise ValueError("Cached amplitude result is None. Please call cache_amplitude_result() first.")
        if self._cached_harmonic_result is None:
            raise ValueError("Cached harmonic result is None. Please call cache_harmonic_result() first.")

        t = self._cached_amplitude_result.get("t", None)
        if t is None:
            raise ValueError("Cached amplitude result does not contain time samples.")

        mode_selector_kwargs.setdefault("t", t)
        mode_selector_kwargs.setdefault(
            "specific_modes_requested", getattr(self, "_cached_specific_modes_requested", False)
        )

        return self.get_mode_result(
            self._cached_amplitude_result,
            self._cached_harmonic_result,
            **mode_selector_kwargs
        )
    
class MultipoleModeGenerator(ModeGenerator):
    r"""Multipole mode generator for generating modes for multiple multipoles.

    This class is a wrapper around the :class:`ModeGenerator` class that generates modes for multiple multipoles.
    It is useful for generating waveforms for multiple multipoles with the same parameters, as it avoids recalculating
    the modes for each multipole.
    """
    def __init__(
        self,
        amplitude_generator: AmplitudeBase,
        specific_modes: Optional[xp_ndarray] = None,
        require_mass_distance_amplitude_scaling: Optional[bool] = None,
        force_backend: Optional[BackendLike] = None,
        **kwargs,
    ):
        harmonic_generator = UniformModeHarmonicGenerator(mode_library = amplitude_generator.mode_library, force_backend = force_backend, **kwargs)
        super().__init__(
            amplitude_generator=amplitude_generator,
            harmonic_generator=harmonic_generator,
            specific_modes=specific_modes,
            require_mass_distance_amplitude_scaling=require_mass_distance_amplitude_scaling,
            force_backend=force_backend,
        )
