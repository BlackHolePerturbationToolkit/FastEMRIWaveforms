from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Type

from ..amplitude.modegenerator import ModeGenerator
from ..amplitude.ylm import GetYlms
from ..summation.fdinterp import FDInterpolatedModeSum
from ..summation.interpolatedmodesum import InterpolatedModeSum
from ..trajectory import EvolveTrajectory
from ..utils.baseclasses import ParallelModuleBase

if TYPE_CHECKING:
    from ..amplitude.base import AmplitudeBase
    from ..amplitude.modegenerator import ModeResult
    from ..summation.base import SummationBase
    from ..trajectory.base import TrajectoryBase
    from ..trajectory.ode.base import MultiscaleBinaryODEBase
    from ..trajectory.result import TrajectoryResult
    from ..utils.baseclasses import BackendLike, xp_ndarray


class WaveformBase(ParallelModuleBase):
    """
    Base class for all FEW waveform models. This class defines the interface that all waveform models must implement, which
    maps a dictionary of input parameters to a `WaveformGenerator` object that provides methods for generating waveform-related quantities.

    This base class defines the following properties that should be implemented when defining a new model:
    - `trajectory_model`: The trajectory model (from `few.trajectory.models`) associated with this waveform model.
        This constructs the compact binary dynamics given a set of input parameters.
    - `amplitude_model`: The amplitude model (from `few.amplitude.models`) associated with this waveform model.
        This computes the amplitude of each mode given the phase-space trajectory and other parameters.

    The following optional properties can also be implemented if further customisation is required:
    - `summation_options`: A dictionary mapping output domains (e.g. "td", "fd") to the mode summation class that should be
        used to construct the waveform in that domain. By default, time-domain summation uses
        `few.summation.InterpolatedModeSum` and frequency-domain summation uses
        `few.summation.FDInterpolatedModeSum`, for use with interpolated self-force models.
        Users will typically not need to modify this unless either implementing a new summation method
        or building a model that uses the AAK waveform generation scheme.
    - `mode_generator_class`: The mode generator class associated with this waveform model.
        This selects the modes that contribute to the waveform and pairs them with their respective spin-weighted spherical harmonics.
        By default, the `few.amplitude.modeselector.ModeGenerator` class is used, which is designed to work with the in-built
        amplitude models.
    - `ylm_generator`: The class used to generate the spin-weighted spherical harmonics given mode indices. By default, this is the
        `few.amplitude.ylm.GetYlms` class, which uses the `spherical` package to construct spin-weighted spherical harmonics.
    - `trajectory_interface`: The class interfacing the trajectory model with the FEW integrator. By default, this is the
        `few.trajectory.EvolveTrajectory` class, which is designed to work with in-built trajectory models.
    """

    trajectory_generator: "TrajectoryBase"
    """Instance of the trajectory module"""

    amplitude_generator: "AmplitudeBase | None"
    """Instance of the amplitude module"""

    ylm_gen: GetYlms
    """Instance of the Ylm module"""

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

    @property
    def mode_generator_class(self):
        """
        The mode generator class associated with this waveform model.
        By default, this is the `few.amplitude.modeselector.ModeGenerator` class, which is designed to
        work with all in-built mode amplitude models. Note that the mode generator will not
        be used if `amplitude_model` is set to `None`.
        """
        return ModeGenerator

    @property
    def ylm_generator(self):
        """
        The class used to generate the spin-weighted spherical harmonics given mode indices. By default, this is the `few.amplitude.ylm.GetYlms`
        class, which uses the `spherical` package to construct spin-weighted spherical harmonics. This should be overridden if the mode basis of
        the `amplitude_model` is not the standard spin-weighted spherical harmonics, or if a different method for computing the
        harmonics is desired.
        """
        return GetYlms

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
        `few.summation.InterpolatedModeSum` and frequency-domain summation uses
        `few.summation.FDInterpolatedModeSum`, for use with interpolated self-force models.
        """
        return {"td": InterpolatedModeSum, "fd": FDInterpolatedModeSum}

    def __init__(self, /, **kwargs):
        force_backend = kwargs.get("force_backend", None)
        super().__init__(force_backend=force_backend)

        self.trajectory_generator = self.trajectory_interface(
            rhs=self.trajectory_model, **kwargs
        )

        self.amplitude_generator = (
            self.amplitude_model(**kwargs) if self.amplitude_model is not None else None
        )

        self.ylm_gen = self.ylm_generator(**kwargs)

        self.mode_generator = (
            self.mode_generator_class(
                self.amplitude_generator, ylm_generator=self.ylm_gen, **kwargs
            )
            if self.amplitude_generator is not None
            else None
        )

    def __call__(
        self,
        /,
        input_parameters: dict[str, float],
        output_domain: str = "td",
        **kwargs: Any,
    ) -> "WaveformGenerator":
        """
        Constructs a `WaveformGenerator` object given the input parameter dictionary.

        Parameters:
            input_parameters: A dictionary mapping input parameter names to their values. The required keys will depend on the constituent
            trajectory and amplitude models. Users should refer to the documentation for this waveform model for details on the required parameters.
            output_domain: The output domain for the waveform generator. This selects the mode summation method to be used in the `WaveformGenerator` object.
            kwargs: Additional keyword arguments to be passed to the trajectory and amplitude generators.
        """
        trajectory_result = self.trajectory_generator(input_parameters, **kwargs)
        mode_result = (
            self.mode_generator(trajectory_result, **kwargs)
            if self.mode_generator is not None
            else None
        )
        summation_class = self.summation_options.get(output_domain, None)
        if summation_class is None:
            raise ValueError(
                f"Output domain '{output_domain}' not supported for this waveform model."
            )
        return WaveformGenerator(
            trajectory_result=trajectory_result,
            mode_result=mode_result,
            summation_class=summation_class,
            force_backend=self.backend,
            **kwargs,
        )


class WaveformGenerator(ParallelModuleBase):
    """
    Waveform generator class, instantiated with trajectory and mode amplitude information corresponding to a specific system, as well
    as a specified output domain.

    This class provides methods for constructing waveform modes / multipoles / polarisations in either the source frame (where supported) or
    detector (SSB) frame. Waveform generation flexibility depends on the underlying summation module; see the documentation for further information.
    In general, the following methods may be supported:
    - `get_polarisations`: Returns the two gravitational wave polarisations as functions of time or frequency, in either the source or detector frame.
    - `get_modes`: Returns waveform modes as functions of time or frequency, in either the source or detector frame.
    - `get_multipoles`: Returns waveform multipoles as functions of time or frequency, in either the source or detector frame.
    - `get_interpolation_coefficients`: Returns the coefficients of the spline interpolants used for waveform generation, for use in external applications.

    """

    def __init__(
        self,
        /,
        trajectory_result: "TrajectoryResult",
        summation_class: Type[SummationBase],
        mode_result: "ModeResult | None" = None,
        force_backend: "str | BackendLike | None" = None,
        **kwargs,
    ):
        super().__init__(force_backend=force_backend)

        self.trajectory_result = trajectory_result
        self.mode_result = mode_result
        self.summation_class = summation_class
        self.instantiated_summation_module = self.build_with_same_backend(
            self.summation_class,
            kwargs=dict(
                trajectory_result=self.trajectory_result,
                mode_result=self.mode_result,
                **kwargs,
            ),
        )

    def _get_polarisations(self, *args, **kwargs):
        pass

    def __call__(
        self,
        output_type: str = "polarisations",
        output_frame: str = "source",
        T: float | None = None,
        dt: float | None = None,
        pad_output: bool = True,
        out: "xp_ndarray | None" = None,
        t_out: "xp_ndarray | None" = None,
        f_out: "xp_ndarray | None" = None,
    ):
        """
        Returns the two gravitational wave polarisations as functions of time or frequency, in either the source or detector frame.
        The exact behaviour of this method will depend on the underlying summation module; users should refer to the documentation for the summation module for details.
        """
        # if hasattr(self.instantiated_summation_module, "get_polarisations"):
        #     return self.instantiated_summation_module(*args, **kwargs)
        # else:
        #     raise NotImplementedError(
        #         "The instantiated summation module does not support polarisation generation."
        #     )
