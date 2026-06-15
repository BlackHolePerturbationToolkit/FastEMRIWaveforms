# Online mode selection for FastEMRIWaveforms Packages

from dataclasses import dataclass, KW_ONLY
from typing import Optional, Union

import numpy as np

from .result import AmplitudeResultBase, AmplitudeResult
from .base import AmplitudeBase
from ..trajectory.interface import EvolveTrajectory
from ..trajectory.result import TrajectoryResult
from ..utils.baseclasses import ParallelModuleBase, ParallelResultBase
from ..utils.baseclasses import BackendLike, xp_ndarray
from ..utils.globals import get_logger
from .ylm import SphericalHarmonicGenerator
from .selector import ModeSelector, ModeResult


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
        amplitude_generator: AmplitudeBase,
        ylm_generator: Optional[SphericalHarmonicGenerator] = None,
        specific_modes: Optional[xp_ndarray] = None,
        include_minus_modes: Optional[bool] = True,
        mode_selection_threshold: float = 1e-5,
        sensitivity_fn: Optional[object] = None,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend, **kwargs)

        self.amplitude_generator = amplitude_generator
        self.mode_library = amplitude_generator.mode_library

        if ylm_generator is None:
            self.ylm_generator = SphericalHarmonicGenerator(mode_library = self.mode_library, force_backend = force_backend, **kwargs)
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

            # Do not allow duplicate modes
            if self.xp.any(
                self.xp.unique(
                    self.xp.asarray(self.specific_modes), return_counts=True, axis=0
                )[1]
                > 1
            ):
                raise ValueError("Mode selection has duplicate modes.")

            # Check if m < 0 modes are included. Warn user of potential errors this might cause if true.
            mode_select_arr = self.xp.asarray(self.specific_modes)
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

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def _set_defaults_and_check_inputs(
        self,
        specific_modes,
        mode_selection_threshold,
        include_minus_modes,
    ):
        if include_minus_modes is None:
            include_minus_modes = self.include_minus_modes

        # If specific_modes is None, default to values specified at instantiation
        if specific_modes is None:
            specific_modes = self.specific_modes
        else:
            if len(specific_modes) == 0:
                raise ValueError("If specific_modes is a list, cannot be empty.")

        if mode_selection_threshold is None:
            mode_selection_threshold = self.mode_selection_threshold

        return specific_modes, mode_selection_threshold, include_minus_modes

    def __call__(
        self,
        parameters: Union[dict, TrajectoryResult],
        theta,
        phi,
        specific_modes: Optional[Union[str, list, np.ndarray]] = None,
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
        """

        # set defaults, check inputs are consistent, etc.
        specific_modes, mode_selection_threshold, include_minus_modes = (
            self._set_defaults_and_check_inputs(
                specific_modes, mode_selection_threshold, include_minus_modes
            )
        )

        amplitude_result = self.amplitude_generator(parameters, specific_modes = specific_modes)
        ylm_result = self.ylm_generator(theta, phi, specific_modes = specific_modes)

        if mode_selection_threshold is None:
            mode_data = ModeResult(
                amplitudes = amplitude_result.amplitudes,
                ylms = ylm_result.ylms,
                modes = amplitude_result.modes,
                backend = self.backend,
            )

        else:
            t = None
            if amplitude_result.t is None:
                t = parameters.get("t", None)
                if t is None:
                    raise ValueError("If amplitude generator does not return time samples, they must be provided in the input parameters.")
                
            mode_data = self.mode_selector(
                amplitude_result, 
                ylm_result, 
                t = t,
                include_minus_modes = include_minus_modes, 
                mode_selection_threshold = mode_selection_threshold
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
