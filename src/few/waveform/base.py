from abc import abstractmethod
from typing import Any, Type

from ..amplitude.base import AmplitudeBase
from ..amplitude.modegenerator import ModeGenerator
from ..amplitude.ylm import GetYlms
from ..summation.fdinterp import FDInterpolatedModeSum
from ..summation.interpolatedmodesum import InterpolatedModeSum
from ..trajectory import EvolveTrajectory
from ..trajectory.base import TrajectoryBase
from ..trajectory.ode.base import ODEBase
from ..utils.baseclasses import ParallelModuleBase
from .result import WaveformResult


class WaveformBase(ParallelModuleBase):
    """
    Base class for all FEW waveform models. This class defines the interface that all waveform models must implement, which
    maps a dictionary of input parameters to a WaveformResult object that provides access to waveform output methods.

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
        This selects the modes that contribute to the waveform and pairs them with their respective spherical harmonics.
        By default, the `few.amplitude.modeselector.ModeGenerator` class is used, which is designed to work with all in-built
        amplitude models.
    - `ylm_generator`: The class used to generate the spherical harmonics given mode indices. By default, this is the
        `few.amplitude.ylm.GetYlms` class, which uses the `spherical` package to construct spherical harmonics.
    - `trajectory_interface`: The class interfacing the trajectory model with the FEW integrator. By default, this is the
        `few.trajectory.EvolveTrajectory` class, which is designed to work with all in-built trajectory models.
    """

    trajectory_generator: TrajectoryBase
    """Instance of the trajectory module"""

    amplitude_generator: AmplitudeBase | None
    """Instance of the amplitude module"""

    ylm_gen: GetYlms
    """Instance of the Ylm module"""

    mode_generator: ModeGenerator | None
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
        The class used to generate the spherical harmonics given mode indices. By default, this is the `few.amplitude.ylm.GetYlms`
        class, which uses the `spherical` package to construct spherical harmonics. This should be overridden if the mode basis of
        the `amplitude_model` is not the standard spin-weighted spherical harmonics, or if a different method for computing the
        harmonics is desired.
        """
        return GetYlms

    @property
    @abstractmethod
    def trajectory_model(self) -> Type[ODEBase]:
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
        self, /, input_parameters: dict[str, float], dt: float, T: float, **kwargs: Any
    ) -> WaveformResult:
        return WaveformResult()
