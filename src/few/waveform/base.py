from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Literal, Tuple, Type, overload

import numpy as np

from ..amplitude.generator import ModeGenerator
from ..amplitude.ylm import ModeHarmonicGenerator
from ..core.modules import BackendLike, ParallelModuleBase
from ..core.sharing import get_shared_module
from ..parameters.inputs import check_input_names
from ..parameters.masses import populate_dict_with_mass_parameters
from ..summation.lmkn import LMKNInterpolatedFDModeSum, LMKNInterpolatedTDModeSum
from ..trajectory import EvolveTrajectory

if TYPE_CHECKING:
    from ..amplitude.base import AmplitudeBase
    from ..amplitude.generator import ModeResult
    from ..core.modules import xp_ndarray
    from ..summation.base import SummationBase
    from ..trajectory.base import TrajectoryBase
    from ..trajectory.models.base import MultiscaleBinaryODEBase
    from ..trajectory.result import TrajectoryResult


class WaveformModelBase(ParallelModuleBase):
    """
    Base class for all FEW waveform models. This class defines the interface that all waveform models must implement, which
    maps a dictionary of input parameters to a :class:`WaveformGenerator` object that provides methods for generating
    waveform-related quantities.

    This base class defines the following properties that should be implemented when defining a new model:

    - :attr:`trajectory_model`: The trajectory model (from :mod:`few.trajectory.models`) associated with this waveform
      model. This constructs the compact binary dynamics given a set of input parameters.
    - :attr:`amplitude_model`: The amplitude model (from :mod:`few.amplitude.models`) associated with this waveform
      model. This computes the amplitude of each mode given the phase-space trajectory and other parameters.

    The following optional properties can also be implemented if further customisation is required:

    - :attr:`summation_options`: A dictionary mapping output domains (e.g. ``"td"``, ``"fd"``) to the mode summation
      class that should be used to construct the waveform in that domain. By default, time-domain summation uses
      :class:`~few.summation.lmkn.LMKNInterpolatedTDModeSum` and frequency-domain summation uses
      :class:`~few.summation.lmkn.LMKNInterpolatedFDModeSum`, for use with interpolated self-force models.
      Users will typically not need to modify this unless either implementing a new summation method
      or building a model that uses the AAK waveform generation scheme.
    - :attr:`mode_generator_class`: The mode generator class associated with this waveform model.
      This selects the modes that contribute to the waveform and pairs them with their respective spin-weighted
      spherical harmonics. By default, the :class:`~few.amplitude.generator.ModeGenerator` class is used, which is
      designed to work with the in-built amplitude models.
    - :attr:`harmonic_generator_class`: The class used to generate the harmonics paired with each mode. By default,
      this is :class:`~few.amplitude.ylm.ModeHarmonicGenerator`, which evaluates spin-weighted spherical harmonics.
      Override it for a model whose mode basis is not the standard spin-weighted spherical harmonics.
    - :attr:`trajectory_interface`: The class interfacing the trajectory model with the FEW integrator. By default,
      this is the :class:`~few.trajectory.interface.EvolveTrajectory` class, which is designed to work with in-built
      trajectory models.

    Threads and processes: a waveform model instance must not be called from several threads at once (its trajectory
    generator keeps per-call state), so give each host thread its own instance. Instances share their amplitude
    generator and its data through a process-wide cache (see ``share_amplitude_generator``), so this costs little
    memory. To hand a model to other processes without copying its GPU data, see
    :func:`few.core.sharing.export_model`.
    """

    trajectory_generator: "TrajectoryBase"
    """Instance of the trajectory module"""

    amplitude_generator: "AmplitudeBase | None"
    """Instance of the amplitude module"""

    harmonic_generator: ModeHarmonicGenerator | None
    """Instance of the harmonic generator (that of the mode generator), built from
    `harmonic_generator_class`"""

    mode_generator: "ModeGenerator | None"
    """Instance of the mode selector module"""

    @property
    def trajectory_interface(self):
        """
        The class interfacing the trajectory model with the FEW integrator.
        By default, this is the `few.trajectory.EvolveTrajectory` class, which is designed to
        work with all in-built trajectory models.
        """
        return EvolveTrajectory

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    @property
    def mode_generator_class(self):
        """
        The mode generator class associated with this waveform model.
        By default, this is the `few.amplitude.generator.ModeGenerator` class, which is designed to
        work with all in-built mode amplitude models. Note that the mode generator will not
        be used if `amplitude_model` is set to `None`.
        """
        return ModeGenerator

    @property
    def harmonic_generator_class(self):
        """
        The class used to generate the harmonics paired with each mode. By default, this is
        `few.amplitude.ylm.ModeHarmonicGenerator`, which evaluates spin-weighted spherical harmonics.
        This should be overridden if the mode basis of the `amplitude_model` is not the standard
        spin-weighted spherical harmonics, or if a different method for computing the harmonics is
        desired.

        It is constructed as ``harmonic_generator_class(mode_library=..., force_backend=...,
        **harmonic_generator_kwargs)`` and handed to the mode generator, unless a
        ``harmonic_generator`` instance is given in ``mode_generator_kwargs``, which takes
        precedence.
        """
        return ModeHarmonicGenerator

    @property
    @abstractmethod
    def trajectory_model(self) -> Type["MultiscaleBinaryODEBase"]:
        """
        The trajectory model class associated with this waveform model.
        """

    @property
    @abstractmethod
    def amplitude_model(self):
        """
        The amplitude model class associated with this waveform model.
        For waveform models which proceed directly to the summation step,
        this property should be set to `None` to indicate it is not required.
        """

    @property
    def summation_options(self) -> dict:
        """
        A dictionary mapping output domains (e.g. "td", "fd") to the mode summation class that should be
        used to construct the waveform in that domain. By default, time-domain summation uses
        `LMKNInterpolatedTDModeSum` and frequency-domain summation uses
        `LMKNInterpolatedFDModeSum`, both for use with interpolated self-force models.
        """
        return {"td": LMKNInterpolatedTDModeSum, "fd": LMKNInterpolatedFDModeSum}

    def __init__(
        self,
        /,
        trajectory_model_kwargs: dict[str, Any] | None = None,
        amplitude_model_kwargs: dict[str, Any] | None = None,
        mode_generator_kwargs: dict[str, Any] | None = None,
        force_backend: BackendLike = None,
        share_amplitude_generator: bool = True,
    ):
        """
        Build the trajectory, amplitude and mode generators of this model.

        Each generator gets only its own options: they are distinct from the ``trajectory_kwargs``
        and ``amplitude_kwargs`` of :meth:`__call__`, which are passed when the generators are
        run rather than built.

        Parameters:
            trajectory_model_kwargs: Keyword arguments for the trajectory interface and model
                only, e.g. ``use_rhs_kernel``, ``downsample`` or ``bounded``.
            amplitude_model_kwargs: Keyword arguments for the amplitude model only, e.g.
                ``filename`` or ``downsample_Z``.
            mode_generator_kwargs: Keyword arguments for the mode generator only, e.g.
                ``harmonic_generator`` (an instance, taking precedence over `harmonic_generator_class`),
                ``harmonic_generator_kwargs`` (passed to `harmonic_generator_class`), ``mode_selector`` or
                ``specific_modes``.
            force_backend: The backend to use, passed to every generator.
            share_amplitude_generator: If True (default), and the amplitude model is
                ``shareable``, take the amplitude generator from the process-wide module cache
                (:mod:`few.core.sharing`): every waveform model in this process built with the
                same amplitude model, ``amplitude_model_kwargs``, backend and GPU then uses one
                amplitude generator, so its data is loaded and stored once. Set it to False for
                a private copy, e.g. to modify the amplitude generator.
        """
        super().__init__(force_backend=force_backend)

        def with_backend(options):
            options = dict(options or {})
            if force_backend is not None:
                options.setdefault("force_backend", force_backend)
            return options

        # trajectories run on the CPU only, so they are not given the backend
        self.trajectory_generator = self.trajectory_interface(
            model=self.trajectory_model, **(trajectory_model_kwargs or {})
        )

        amplitude_kwargs = with_backend(amplitude_model_kwargs)
        if self.amplitude_model is None:
            self.amplitude_generator = None
        elif share_amplitude_generator and getattr(
            self.amplitude_model, "shareable", False
        ):
            self.amplitude_generator = get_shared_module(
                self.amplitude_model, amplitude_kwargs
            )
        else:
            self.amplitude_generator = self.amplitude_model(**amplitude_kwargs)

        self.mode_generator = None
        if self.amplitude_generator is not None:
            mode_generator_kwargs = with_backend(mode_generator_kwargs)
            if mode_generator_kwargs.get("harmonic_generator") is None:
                mode_generator_kwargs["harmonic_generator"] = (
                    self.harmonic_generator_class(
                        mode_library=self.amplitude_generator.mode_library,
                        force_backend=force_backend,
                        **(
                            mode_generator_kwargs.pop("harmonic_generator_kwargs", None)
                            or {}
                        ),
                    )
                )
            self.mode_generator = self.mode_generator_class(
                self.amplitude_generator, **mode_generator_kwargs
            )

        self.harmonic_generator = (
            self.mode_generator.harmonic_generator
            if self.mode_generator is not None
            else None
        )

    extra_input_parameters: tuple[str, ...] = ()
    """Names accepted in the input parameters besides those declared by the trajectory and
    amplitude models, the mass parameters, the viewing angles and the distance. Set it on a
    model whose stages read other parameters."""

    def _names_read_after_the_trajectory(self) -> set[str]:
        names = set(self.extra_input_parameters)
        model_parameters = getattr(self.amplitude_generator, "model_parameters", None)
        if model_parameters is not None:
            names |= model_parameters.known_input_names
        angle_parameters = getattr(self.harmonic_generator, "angle_params", None)
        if angle_parameters is not None:
            names |= set(angle_parameters.source_angles)
            names |= set(angle_parameters.observer_angles)
        return names

    @property
    def known_input_parameters(self) -> "set[str] | None":
        """Names understood in the dictionary of input parameters, or ``None`` if they cannot
        be listed (the trajectory model does not declare its parameters). A dictionary with any
        other key is rejected when the model is called, as the key would be ignored."""
        known = getattr(self.trajectory_generator, "known_input_parameters", None)
        if known is None:
            return None
        return set(known) | self._names_read_after_the_trajectory()

    def __call__(
        self,
        /,
        input_parameters: dict[str, float],
        output_domain: str = "td",
        output_frame: str = "detector",
        trajectory_kwargs: dict[str, Any] | None = None,
        amplitude_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> "WaveformGenerator":
        """
        Constructs a `WaveformGenerator` object given the input parameter dictionary.

        Parameters:
            input_parameters: A dictionary mapping input parameter names to their values. The required keys will depend on
                the constituent trajectory and amplitude models. Users should refer to the documentation for this waveform
                model for details on the required parameters.
                A key which no stage of the model understands (see `known_input_parameters`) is
                reported according to the ``unused_kwargs`` configuration option (by default a
                `ValueError`), as it would otherwise be ignored.
            output_domain: The output domain for the waveform generator. This selects the mode summation method to be used in the `WaveformGenerator` object. If
                set to None, no summation method will be selected (i.e., only the trajectory and amplitudes are generated).
            output_frame: The frame in which the waveform is to be output. Must be "source" or "detector". Defaults to "detector".
            trajectory_kwargs: A dictionary of keyword arguments to be passed to the trajectory generator.
            amplitude_kwargs: A dictionary of keyword arguments to be passed to the amplitude generator.
            **kwargs: Additional keyword arguments to be passed to the `WaveformGenerator` constructor.
        """
        # the trajectory generator is handed the whole parameter dictionary: tell it the names
        # read by the other stages, so that it only rejects those no stage understands
        if hasattr(self.trajectory_generator, "extra_input_parameters"):
            self.trajectory_generator.extra_input_parameters |= (
                self._names_read_after_the_trajectory()
            )
        known = self.known_input_parameters
        if known is not None:
            check_input_names(input_parameters, known, type(self).__name__)

        # work on a copy: the derived masses are added to it, not to the caller's dict
        input_parameters = dict(input_parameters)
        populate_dict_with_mass_parameters(input_parameters)

        if output_domain is None:
            summation_class = None
        else:
            summation_class = self.summation_options.get(output_domain, None)
            if summation_class is None:
                raise ValueError(
                    f"Output domain '{output_domain}' not supported for this waveform model."
                )

        trajectory_result = self.trajectory_generator(
            input_parameters, **(trajectory_kwargs or {})
        )

        if summation_class is not None and trajectory_result.npoints < 2:
            triggered = [
                name
                for name, hits in (
                    trajectory_result.event_trigger_locations or {}
                ).items()
                if any(hits.values())
            ]
            reason = (
                f"it started on the surface of the terminal event(s) {triggered}"
                if triggered
                else "it has zero duration"
            )
            raise ValueError(
                "Cannot generate a waveform: the trajectory has a single point, as "
                f"{reason}. Start the inspiral inside the model's domain (e.g. at a larger p) "
                "or before the stopping condition."
            )

        mode_result = (
            self.mode_generator(
                trajectory_result,
                **(amplitude_kwargs or {}),
            )
            if self.mode_generator is not None
            else None
        )  # TODO: Mode Generator: if mode selection is set to None, then just generate all the modes

        return WaveformGenerator(
            input_parameters=input_parameters,
            trajectory_result=trajectory_result,
            mode_result=mode_result,
            summation_class=summation_class,
            output_frame=output_frame,
            force_backend=self.backend,
            **kwargs,
        )


class WaveformGenerator(ParallelModuleBase):
    """
    Waveform generator class, instantiated with trajectory and mode amplitude information corresponding to a specific system, as well
    as a specified output domain.

    Waveform generators are not usually built directly: they are returned by calling a waveform model (see
    :meth:`WaveformModelBase.__call__`).

    This class provides methods for constructing waveform modes / multipoles / polarisations in either the source frame
    (where supported) or detector (SSB) frame. Waveform generation flexibility depends on the underlying summation module;
    see :mod:`few.summation` for further information. In general, the following methods may be supported:

    - :meth:`get_polarisations`: Returns the two gravitational wave polarisations as functions of time or frequency.
    - :meth:`get_modes`: Returns waveform modes as functions of time or frequency.
    - :meth:`get_multipoles`: Returns waveform multipoles as functions of time or frequency.
    - :meth:`get_interpolation_coefficients`: Returns the coefficients of the spline interpolants used for waveform
      generation, for use in external applications.

    The intermediate results are kept as the attributes ``trajectory_result`` (a
    :class:`~few.trajectory.result.TrajectoryResult`) and ``mode_result`` (a
    :class:`~few.amplitude.result.ModeResult`, or ``None`` for models without an amplitude model).
    """

    def __init__(
        self,
        /,
        input_parameters: dict[str, float],
        trajectory_result: "TrajectoryResult",
        summation_class: "Type[SummationBase] | None",
        mode_result: "ModeResult | None" = None,
        output_frame: str = "detector",
        **kwargs,
    ):
        """
        Initialises the waveform generator with the provided trajectory and mode information,
        as well as the summation class to be used for generating modes/polarisations/multipoles in the specified output domain.

        Parameters:
            input_parameters: A dictionary containing the original input parameters used to construct the result classes,
                as well as any additional parameters required for waveform generation that were not needed for the
                trajectory or amplitude generation steps.
            trajectory_result: The trajectory generation result object, containing the phase-space trajectory and other
                relevant information about the system dynamics.
            summation_class: The class to be used for mode summation in the specified output domain.
                If None, no summation method will be selected (i.e., only the trajectory and amplitudes are generated).
            mode_result: The result of the mode generation step, containing mode amplitudes and indices.
                This should be set to `None` for waveform models that proceed directly to the summation step.
            output_frame: The frame in which the waveform is to be output. Must be "source" or "detector". Defaults to "detector".
        """
        force_backend = kwargs.get("force_backend", None)
        super().__init__(force_backend=force_backend)

        self.input_parameters = input_parameters
        self.trajectory_result = trajectory_result
        self.mode_result = mode_result
        self.summation_class = summation_class
        self.output_frame = output_frame
        if self.summation_class is not None:
            self.instantiated_summation_module = self.build_with_same_backend(
                self.summation_class,
                args=[self.trajectory_result, self.mode_result, self.output_frame],
                kwargs=kwargs,
            )
        else:
            self.instantiated_summation_module = None

        self.polarization_angle = (
            self.mode_result.polarization_angle if self.mode_result is not None else 0.0
        )
        self.rescaling_factor = (
            self.mode_result.mass_distance_amplitude_scale_factor
            if self.mode_result is not None
            else 1.0
        )

    def _to_frame(self, frame: str, complex_strain: "xp_ndarray") -> "xp_ndarray":
        if self.instantiated_summation_module is None:
            raise ValueError(
                "No summation module instantiated; cannot convert to source or detector frame."
            )

        module_frame = self.instantiated_summation_module.output_frame

        # the summation module already emits strain in its configured output frame (it applies
        # the polarization rotation and mass/distance scaling for that frame), so a request for
        # the same frame is returned unchanged.
        if frame == module_frame:
            return complex_strain

        if frame == "detector" and module_frame == "source":
            # apply polarisation rotation and mass/distance scaling
            if self.mode_result is None:
                raise NotImplementedError(
                    "Detector frame output requires a mode result to take the polarization angle from."
                )
            if self.rescaling_factor is None:
                raise ValueError(
                    "Detector frame output requires 'm1', 'm2' and 'distance' in the input parameters."
                )
            psi = self.polarization_angle or 0.0
            complex_strain *= self.rescaling_factor * np.exp(-2j * psi)
            return complex_strain

        # frame == "source" and module_frame == "detector": the detector-frame polarization
        # rotation cannot be undone here.
        raise NotImplementedError(
            "Source frame output is not currently supported for waveform generators "
            "instantiated with a detector-frame summation module."
        )

    def get_interpolation_coefficients(self) -> Tuple["xp_ndarray", ...]:
        if self.instantiated_summation_module is None:
            raise ValueError(
                "No summation module instantiated, so no interpolation coefficients available."
            )
        return self.instantiated_summation_module.coefficients

    @overload
    def get_modes(
        self,
        *args,
        group_modes_by: "str | xp_ndarray",
        output_frame: str = "source",
        return_dict: Literal[False] = False,
        apply_harmonics: bool = False,
        **kwargs,
    ) -> "xp_ndarray": ...

    @overload
    def get_modes(
        self,
        *args,
        group_modes_by: "str | xp_ndarray",
        output_frame: str = "source",
        return_dict: Literal[True] = True,
        apply_harmonics: bool = False,
        **kwargs,
    ) -> "dict[int | tuple[int, ...], xp_ndarray]": ...

    def get_modes(
        self,
        *args,
        group_modes_by: "str | xp_ndarray",
        output_frame: str = "source",
        return_dict: bool = False,
        apply_harmonics: bool = False,
        **kwargs,
    ) -> "xp_ndarray | dict[int | tuple[int, ...], xp_ndarray]":
        """
        Returns waveform modes as functions of time or frequency, in either the source or detector frame.

        By default the modes are not weighted by the spin-weighted spherical harmonics, so they
        carry no dependence on the viewing angles.

        Parameters:
            *args: Positional arguments to be passed to the underlying summation module.
            group_modes_by: Grouping of modes in the summation. See `few.summation.base.SummationBase`
                for the supported options.
            output_frame: The frame in which to return the waveform modes. Can be either "source" or "detector".
            return_dict: Whether to return the modes in a dictionary keyed by mode indices, or as a single
                array containing all modes. Requires `group_modes_by` to name a grouping option.
            apply_harmonics: If True, weight the modes by the spin-weighted spherical harmonics at the
                source-frame viewing angles. Default is False.
            kwargs: Keyword arguments to be passed to the underlying summation module.
        """
        if self.instantiated_summation_module is None:
            raise ValueError(
                "No summation module instantiated; cannot generate modes. Please ensure the waveform model is instantiated with a valid output_domain corresponding to a supported summation method."
            )
        if return_dict and not isinstance(group_modes_by, str):
            raise ValueError(
                "return_dict=True requires group_modes_by to name a grouping option; "
                f"got {group_modes_by!r}."
            )
        out = self.instantiated_summation_module(
            *args,
            group_modes_by=group_modes_by,
            apply_harmonics=apply_harmonics,
            **kwargs,
        )
        if output_frame != "source":
            raise ValueError(
                "We currently do not support mode or multipole output in non-source frames."
            )
        # out = self._to_frame(output_frame, out)
        if return_dict:
            return self.instantiated_summation_module.get_mode_group_dict(out)
        else:
            return out

    @overload
    def get_multipoles(
        self,
        *args,
        output_frame: str = "source",
        return_dict: Literal[False] = False,
        apply_harmonics: bool = False,
        **kwargs,
    ) -> "xp_ndarray": ...

    @overload
    def get_multipoles(
        self,
        *args,
        output_frame: str = "source",
        return_dict: Literal[True] = True,
        apply_harmonics: bool = False,
        **kwargs,
    ) -> "dict[tuple[int, int], xp_ndarray]": ...

    def get_multipoles(
        self,
        *args,
        output_frame: str = "source",
        return_dict: bool = False,
        apply_harmonics: bool = False,
        **kwargs,
    ) -> "xp_ndarray | dict[tuple[int, int], xp_ndarray]":
        """
        Returns the waveform multipoles as functions of time or frequency, in either the source or detector frame.

        By default the multipoles are not weighted by the spin-weighted spherical harmonics, so they
        carry no dependence on the viewing angles.

        Parameters:
            *args: Positional arguments to be passed to the underlying summation module.
            output_frame: The frame in which to return the waveform multipoles. Can be either "source" or "detector".
            return_dict: Whether to return the multipoles in a dictionary keyed by `(l, m)`, or as a single array containing all multipoles.
            apply_harmonics: If True, weight the multipoles by the spin-weighted spherical harmonics at the
                source-frame viewing angles. Default is False.
            kwargs: Keyword arguments to be passed to the underlying summation module.
        """
        if self.instantiated_summation_module is None:
            raise ValueError(
                "No summation module instantiated; cannot generate multipoles. Please ensure the waveform model is instantiated with a valid output_domain corresponding to a supported summation method."
            )
        out = self.instantiated_summation_module(
            *args,
            group_modes_by="multipole",
            apply_harmonics=apply_harmonics,
            **kwargs,
        )
        if output_frame != "source":
            raise ValueError(
                "We currently do not support mode or multipole output in non-source frames."
            )
        # out = self._to_frame(output_frame, out)
        if return_dict:
            return self.instantiated_summation_module.get_mode_group_dict(out)
        else:
            return out

    def get_polarisations(
        self, *args, output_frame: str = "detector", **kwargs
    ) -> "xp_ndarray":
        """
        Returns complex strain containing the two gravitational wave polarisations in either the source or detector frame.
        The output is of the form `h = h_plus - i * h_cross`, where `h_plus` and `h_cross` are the plus and cross polarisations respectively.

        Parameters:
            args: Positional arguments to be passed to the underlying summation module.
            output_frame: The frame in which to return the waveform polarisations. Can be either "source" or "detector".
            kwargs: Keyword arguments to be passed to the underlying summation module.
        """
        if self.instantiated_summation_module is None:
            raise ValueError(
                "No summation module instantiated; cannot generate polarisations. Please ensure the waveform model is instantiated with a valid output_domain corresponding to a supported summation method."
            )
        out = self.instantiated_summation_module(
            *args,
            apply_harmonics=True,
            **kwargs,
        )
        out = self._to_frame(output_frame, out)
        return out
