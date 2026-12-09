# Online mode selection for FastEMRIWaveforms Packages

from typing import Optional, Union

import numpy as np

from ..core.globals import get_logger
from ..core.modules import BackendLike, ParallelModuleBase, xp_ndarray
from ..trajectory.result import TrajectoryResult
from .base import AmplitudeBase
from .result import AmplitudeResult, ModeHarmonicResult, ModeResult
from .selector import ModeSelector
from .ylm import ModeHarmonicGenerator


class FixedModePlan:
    """The per-call bookkeeping of a :class:`ModeGenerator`'s fixed list of modes, done once.

    Holds the modes on the device, the harmonic bookkeeping of
    :meth:`~few.amplitude.ylm.ModeHarmonicGenerator.prepare_specific_modes`, the index laying the
    harmonics out as the mode selector returns them when every mode is kept, and the amplitude
    model's mode layouts (filled per orbit orientation on first use).
    """

    def __init__(self, mode_generator: "ModeGenerator", specific_modes):
        xp = mode_generator.xp
        modes = (
            specific_modes.get()
            if hasattr(specific_modes, "get")
            else np.asarray(specific_modes)
        )
        modes = modes.astype(np.int32)
        self.modes = xp.asarray(modes)
        self.num_modes = modes.shape[0]

        num_m0 = int(np.sum(modes[:, 1] == 0))
        self.num_harmonics = 2 * self.num_modes - num_m0
        # as in the mode selector: each kept mode, then its minus-m partner (m = 0 modes, which
        # come first, see ModeGenerator._order_specific_modes, are their own partner)
        index = np.arange(self.num_modes)
        minus = np.where(index < num_m0, index, index + self.num_modes - num_m0)
        self.harmonic_keep = xp.asarray(np.concatenate([index, minus]))
        # the selection weights when every mode is kept, by include_minus_modes (the minus-m
        # block is zeroed when the minus modes are excluded)
        ones, zeros = np.ones(self.num_modes), np.zeros(self.num_modes)
        # the harmonics with sky averaging (all ones)
        self.unit_harmonics = xp.ones(self.num_harmonics, dtype=xp.complex128)
        self.selection_weights = {
            True: xp.asarray(np.concatenate([ones, ones]), dtype=xp.complex128),
            False: xp.asarray(np.concatenate([ones, zeros]), dtype=xp.complex128),
        }

        harmonic_generator = mode_generator.harmonic_generator
        self.harmonics = (
            harmonic_generator.prepare_specific_modes(modes)
            if isinstance(harmonic_generator, ModeHarmonicGenerator)
            else None
        )
        self.amplitude_layouts: dict = {}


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
            self.harmonic_generator = ModeHarmonicGenerator(
                mode_library=self.mode_library,
                force_backend=force_backend,
                **(harmonic_generator_kwargs or {}),
            )
        else:
            if harmonic_generator_kwargs is not None:
                get_logger().warning(
                    "ModeGenerator: harmonic_generator_kwargs will be ignored in favor of the user-supplied harmonic_generator."
                )
            self.harmonic_generator = harmonic_generator

        if mode_selector is None:
            self.mode_selector = ModeSelector(
                self.mode_library,
                force_backend=force_backend,
                **(mode_selection_kwargs or {}),
            )
        else:
            if mode_selection_kwargs is not None:
                get_logger().warning(
                    "ModeGenerator: mode_selection_kwargs will be ignored in favor of the user-supplied mode_selector."
                )
            self.mode_selector = mode_selector

        self.mode_arr = self.mode_library.mode_arr_no_mask
        self.m_arr = self.mode_library.m_arr_no_mask

        self.unique_l = self.mode_library.unique_l
        self.unique_m = self.mode_library.unique_m
        self.inverse_lm = self.mode_library.inverse_lm

        assert self.xp.all(self.m_arr >= 0), "ModeGenerator only supports m >= 0."

        self.require_mass_distance_amplitude_scaling = (
            require_mass_distance_amplitude_scaling
            if require_mass_distance_amplitude_scaling is not None
            else True
        )
        """Optional[bool]: Default forwarded to the amplitude generator. If None, set to True.
            If True, amplitudes are scaled by (m1 * m2) / (m1 + m2) / distance."""

        self._all_modes_layouts: dict = {}
        self.specific_modes = (
            specific_modes  # checked, ordered and planned by the setter
        )

    @property
    def specific_modes(self) -> Optional[xp_ndarray]:
        """Default 2D array of mode-index tuples to use, or None to filter by power. The modes
        are reordered with the m = 0 modes first (see :meth:`_order_specific_modes`)."""
        return self._specific_modes

    @specific_modes.setter
    def specific_modes(self, specific_modes):
        if specific_modes is not None:
            self._check_specific_modes(specific_modes)
            specific_modes = self._order_specific_modes(specific_modes)
        self._specific_modes = specific_modes
        # the per-call bookkeeping of the default modes, done once here and reused by every call
        # that uses them
        self._fixed_mode_plan = (
            FixedModePlan(self, specific_modes) if specific_modes is not None else None
        )

    def _order_specific_modes(self, specific_modes) -> xp_ndarray:
        """`specific_modes` as an array with the m = 0 modes first, the order otherwise kept.

        The mode selector lays the harmonics out as ``[modes | minus-m partners]`` and finds the
        partner of each mode on the assumption that the m = 0 modes (their own partners) come
        first; any other order would pair modes with the wrong harmonics."""
        modes = (
            specific_modes.get()
            if hasattr(specific_modes, "get")
            else np.asarray(specific_modes)
        )
        order = np.argsort(modes[:, 1] != 0, kind="stable")
        return self.xp.asarray(modes[order])

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def _check_specific_modes(self, specific_modes: xp_ndarray):
        if len(specific_modes) == 0:
            raise ValueError("If specific_modes is a list, cannot be empty.")

        # TODO: Double check if this is too expensive on GPU. CUPY unique is not as fast as numpy unique, but this is only done once per call.
        # Do not allow duplicate modes
        if self.xp.any(
            self.xp.unique(self.xp.asarray(specific_modes), return_counts=True, axis=0)[
                1
            ]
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

    def _set_defaults_and_check_specific_modes(self, specific_modes):
        # If specific_modes is None, default to values specified at instantiation
        if specific_modes is None:
            specific_modes = self.specific_modes
        else:
            self._check_specific_modes(specific_modes)
            specific_modes = self._order_specific_modes(specific_modes)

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
            require_mass_distance_amplitude_scaling = (
                self.require_mass_distance_amplitude_scaling
            )

        return self.amplitude_generator(
            parameters,
            specific_modes=specific_modes,
            require_mass_distance_amplitude_scaling=require_mass_distance_amplitude_scaling,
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
            specific_modes=specific_modes,
            override_angle_conventions=override_angle_conventions,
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
            amplitude_result, harmonic_result, **mode_selector_kwargs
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

        specific_modes_requested = (
            specific_modes is not None or self.specific_modes is not None
        )
        mode_selector_kwargs = dict(mode_selector_kwargs or {})
        mode_selector_kwargs.setdefault(
            "specific_modes_requested", specific_modes_requested
        )

        if specific_modes is None:
            # the default modes, whose bookkeeping is done once
            return self._call_with_default_modes(
                parameters,
                require_mass_distance_amplitude_scaling,
                override_angle_conventions,
                mode_selector_kwargs,
            )

        amplitude_result = self.get_amplitude_result(
            parameters,
            specific_modes=specific_modes,
            require_mass_distance_amplitude_scaling=require_mass_distance_amplitude_scaling,
        )
        harmonic_result = self.get_harmonic_result(
            parameters,
            specific_modes=specific_modes,
            override_angle_conventions=override_angle_conventions,
        )

        return self.get_mode_result(
            amplitude_result, harmonic_result, **mode_selector_kwargs
        )

    def _selector_sky_averages(self, mode_selector_kwargs: dict) -> bool:
        """Whether the mode selector will sky average (and so not use the harmonics themselves),
        for the built-in harmonic generator and mode selector."""
        if not (
            isinstance(self.harmonic_generator, ModeHarmonicGenerator)
            and isinstance(self.mode_selector, ModeSelector)
        ):
            return False
        sky_average = mode_selector_kwargs.get("sky_average")
        return bool(
            self.mode_selector.sky_average if sky_average is None else sky_average
        )

    def _call_with_default_modes(
        self,
        parameters,
        require_mass_distance_amplitude_scaling,
        override_angle_conventions,
        mode_selector_kwargs,
    ) -> ModeResult:
        plan = self._fixed_mode_plan
        if require_mass_distance_amplitude_scaling is None:
            require_mass_distance_amplitude_scaling = (
                self.require_mass_distance_amplitude_scaling
            )

        # The harmonics come first: they are evaluated on the host and copied to the device, and
        # on a GPU that copy would otherwise wait for the amplitude kernels queued before it.
        harmonic_kwargs = dict(
            specific_modes=None if plan is None else plan.modes,
            override_angle_conventions=override_angle_conventions,
        )
        if plan is not None and plan.harmonics is not None:
            harmonic_kwargs["prepared"] = plan.harmonics
        if self._selector_sky_averages(mode_selector_kwargs):
            # the selector replaces the harmonics by ones, so they need not be evaluated
            harmonic_kwargs["sky_average"] = True
        harmonic_result = self.harmonic_generator(parameters, **harmonic_kwargs)

        amplitude_kwargs = dict(
            specific_modes=None if plan is None else plan.modes,
            require_mass_distance_amplitude_scaling=require_mass_distance_amplitude_scaling,
        )
        if isinstance(self.amplitude_generator, AmplitudeBase):
            amplitude_kwargs["mode_layout_cache"] = (
                self._all_modes_layouts if plan is None else plan.amplitude_layouts
            )
        amplitude_result = self.amplitude_generator(parameters, **amplitude_kwargs)

        if plan is not None and isinstance(self.mode_selector, ModeSelector):
            mode_selector_kwargs.setdefault("fixed_mode_plan", plan)
        return self.get_mode_result(
            amplitude_result, harmonic_result, **mode_selector_kwargs
        )
