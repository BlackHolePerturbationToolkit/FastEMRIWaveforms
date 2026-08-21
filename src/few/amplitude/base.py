from dataclasses import dataclass
from typing import Optional, Union
from abc import ABC, abstractmethod

import numpy as np
import h5py

from ..utils.baseclasses import ParallelModuleBase, xp_ndarray, BackendLike
from ..utils.definitions import COMMON_DEFINITIONS
from ..utils.globals import get_logger, get_file_manager
from .result import AmplitudeResult
from ..trajectory.result import TrajectoryResult
from ..interpolate.bsplines import StackedLinearBicubicBSplineEvaluator
class ModeLibrary(ParallelModuleBase):
    r"""Class for sorting (l,m,...) mode indices.
    """
    lmax: int
    """Maximum l value for the model."""

    mmax: int
    """Maximum m value for the model."""

    num_modes: int
    """Total number of modes in the model"""

    num_stored_modes: int
    """Number of stored complex waveform modes in the model."""

    m0sort: xp_ndarray
    """1D Array of sorted mode indices with m=0 first, then m<0, then m>0."""

    mode_arr_no_mask: xp_ndarray
    """2D Array of mode indices before masking."""

    l_arr_no_mask: xp_ndarray
    """1D Array of l values for each mode before masking."""
    m_arr_no_mask: xp_ndarray
    """1D Array of m values for each mode before masking."""

    m0mask: xp_ndarray
    """1D Array Mask for m == 0."""

    num_m_zero_up: int
    """Number of modes with m >= 0."""
    num_m0: int
    """Number of modes with m == 0."""
    num_m_1_up: int
    """Number of modes with m > 0."""

    mode_arr: xp_ndarray
    """2D Array of mode indices including negative m modes."""

    l_arr: xp_ndarray
    """1D Array of l values for each mode."""
    m_arr: xp_ndarray
    """1D Array of m values for each mode."""

    m_zero_up_mask: xp_ndarray
    """1D Mask for m >= 0."""

    unique_l: xp_ndarray
    """1D Array of unique l values."""
    unique_m: xp_ndarray
    """1D Array of unique m values."""
    num_unique_lm: int
    """Number of unique (l,m) values."""
    
    def __init__(self, 
        mode_numbers: xp_ndarray, 
        mode_labels: list[str], 
        force_backend: BackendLike = None
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)
        assert len(mode_labels) == len(mode_numbers[0]), "Number of mode labels must match number of mode numbers."

        self.mode_labels = mode_labels

        self.modemax = self.xp.max(self.xp.abs(mode_numbers), axis=0)

        self.lmax = self.modemax[0]
        self.mmax = self.modemax[1]

        # total number of modes in the model
        self.num_modes = len(mode_numbers)
        self.num_stored_modes = self.num_modes

        # mask for m == 0
        self.m0mask = m0mask = self.xp.array(
            [
                mode[1] == 0
                for mode in mode_numbers
            ]
        )
        # aliases for m0mask
        self.m0_mask = self.m0mask
        self.m_zero_mask = self.m0mask

        # sorts so that order is m=0, m>0
        self.m0sort = m0sort = self.xp.concatenate(
            [
                self.xp.arange(self.num_stored_modes)[m0mask],
                self.xp.arange(self.num_stored_modes)[~m0mask],
            ]
        )

        # alias for m0sort
        self.m_zero_sort = self.m0sort

        # check that the mode indices are already sorted by m=0, m>0. If not, raise an error.
        md = self.xp.asarray(mode_numbers).T[:, m0sort].astype(self.xp.int32)
        assert self.xp.all(mode_numbers == md.T), "Mode numbers must be sorted by m=0, m<0, m>0. Currently they are not."

        self.mode_arr_no_mask = md.T

        # store l m and n values
        self.l_arr_no_mask = self.mode_arr_no_mask[:, 0]
        self.m_arr_no_mask = self.mode_arr_no_mask[:, 1]

        # number of m >= 0
        self.num_m_zero_up = len(self.m_arr_no_mask)

        # number of m == 0
        self.num_m0 = len(self.xp.arange(self.num_stored_modes)[m0mask])

        # alias for num_m0
        self.num_m_zero = self.num_m0

        # number of m > 0
        self.num_m_1_up = self.num_m_zero_up - self.num_m0

        # create final arrays to include -m modes: appended block is (l, m, k, n) -> (l, -m, -k, -n)
        negative_block = md[:, ~m0mask].copy()
        negative_block[1:] *= -1
        self.mode_arr = self.xp.concatenate([md, negative_block], axis=1).T
        
        self.l_arr = self.mode_arr[:, 0]
        self.m_arr = self.mode_arr[:, 1]

        # mask for m >= 0
        self.m_zero_up_mask = (self.m_arr >= 0)

        # find unique sets of (l,m)
        # create inverse array to build full (l,m,n) from unique l and m
        # also adjust for cupy
        if self.backend.uses_cupy:
            temp, self.inverse_lm = np.unique(
                np.asarray([self.l_arr.get(), self.m_arr.get()]).T,
                axis=0,
                return_inverse=True,
            )
        else:
            temp, self.inverse_lm = np.unique(
                np.asarray([self.l_arr, self.m_arr]).T, axis=0, return_inverse=True
            )

        # unique values of l and m
        unique_l, unique_m = self.xp.asarray(temp).T
        self.unique_l = unique_l
        self.unique_m = unique_m

        # number of unique values
        self.num_unique_lm = len(self.unique_l)

        # mode indices for all positive m-modes
        self.mode_indices = self.xp.linspace(
            0, self.num_stored_modes - 1, self.num_stored_modes, dtype=int
        )

        # creates special map to the modes: (l, m, k, n) tuple -> index of its m > 0 conjugate.
        # m == 0 modes map to themselves.
        self.special_index_map = {}

        # l (index 0) is never negative; m, k, n (index 1+) can be, so their
        # array dimension must be sized to fit numpy's negative-index wraparound
        special_index_shape = self.modemax.copy()
        special_index_shape[:1] += 1
        special_index_shape[1:] = special_index_shape[1:] * 2 + 1
        self.special_index_map_arr = (
            self.xp.zeros(
                tuple(self.xp.asnumpy(special_index_shape) if hasattr(self.xp, 'asnumpy') else special_index_shape),
                dtype=self.xp.int32,
            )
            - 1
        )

        # m > 0 mask aligned with mode_arr_no_mask / md
        m_positive_mask = self.m_arr_no_mask > 0

        # vectorized fill for the m >= 0 modes themselves
        self.special_index_map_arr[tuple(self.mode_arr_no_mask.T)] = self.mode_indices

        # vectorized fill for the m > 0 modes' negative-m conjugates: (l,m,k,n) -> (l,-m,-k,-n)
        negative_mode_arr = md.copy()
        negative_mode_arr[1:] *= -1
        self.special_index_map_arr[tuple(negative_mode_arr[:, m_positive_mask])] = self.mode_indices[m_positive_mask]

        # dict form (public API): mode tuple -> index of its m > 0 conjugate
        for i, mode in enumerate(self.mode_arr_no_mask):
            try:
                mode = mode.get() # get the mode values if using cupy
            except AttributeError:
                pass

            self.special_index_map[tuple(mode)] = i
            if mode[1] > 0:
                neg_mode = mode.copy()
                neg_mode[1:] *= -1
                self.special_index_map[tuple(neg_mode)] = i

        # for each m > 0 mode (in mode_arr_no_mask order), the index of its own m > 0 entry;
        # this is what a negative-m mode in the expanded mode_arr should resolve to
        self.negative_mode_indices = self.mode_indices[m_positive_mask]
    
    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    @property
    def num_mode_labels(self) -> int:
        """Returns the number of mode labels for the model."""
        return len(self.mode_labels)

    @property
    def maximum_mode_numbers(self) -> list[int]:
        """Returns a list of the maximum mode numbers for each mode label."""
        return list(self.modemax)
    
    @property
    def modes(self) -> xp_ndarray:
        """Returns a 2D array of the modes available in the model."""
        return self.mode_arr

    def get_mode_indices(
            self,
            specific_modes: Optional[Union[list, xp_ndarray]] = None,
            shift_negative_m: bool = False,
        ) -> xp_ndarray:
        """Returns the mode indices corresponding to the input specific modes. If specific_modes is None, 
        returns all mode indices.
        Args:
            specific_modes: List or array of mode tuples (l, m, ...) or mode indices to be generated. If None,
            all modes are generated. Can either be a 1D array of mode indices (i1, i2, i3, ...) where i1 is the
            index of the first mode (l[i1], m[i1], ...), i2 is the index of the second mode
            (l[i2], m[i2], ...), etc. Or a 2D array of mode tuples [[l1, m1, ...], [l2, m2, ...], ...].
            shift_negative_m: If True, m < 0 modes are mapped to the index they occupy if the mode list is
                expanded to m = 0, m > 0, then m < 0 (i.e. an index into `mode_arr`). If False, m < 0 modes
                are mapped to the index of their m > 0 conjugate mode instead. Defaults to False.

        Returns:
            Array of mode indices corresponding to the input specific modes."""

        if specific_modes is None: # if the user has specified modes
            mode_indices = self.mode_indices.copy()
        else:
            specific_modes_arr = self.xp.asarray(specific_modes)

            if specific_modes_arr.ndim == 1:
                # indices already address mode_arr's m=0, m>0, m<0 ordering directly
                mode_indices = specific_modes_arr.copy()
                if not shift_negative_m:
                    # remap negative-m indices to their m > 0 conjugate index
                    negative_mode_mask = mode_indices >= self.num_stored_modes
                    mode_indices[negative_mode_mask] = self.negative_mode_indices[mode_indices[negative_mode_mask] - self.num_stored_modes]

            elif specific_modes_arr.ndim == 2:
                specific_modes_arr_indices = specific_modes_arr.copy()
                specific_modes_arr_indices[:, 2:] += self.modemax[2:] # adjust values to account for negative modes
                if self.xp.any(specific_modes_arr_indices[:, 2:] < 0):
                    failed_mode = specific_modes_arr[
                        self.xp.where(specific_modes_arr_indices[:, 2:] < 0)[0][0]
                    ]
                    raise ValueError(
                        f"Could not find mode {failed_mode}."
                    )

                # locations of the m > 0 conjugate mode in the special index map array
                mode_indices = self.special_index_map_arr[
                    tuple(specific_modes_arr.T)
                ]
                if self.xp.any(mode_indices == -1):
                    failed_mode = specific_modes_arr[
                        self.xp.where(mode_indices == -1)[0][0]
                    ]
                    raise ValueError(
                        f"Could not find mode {failed_mode}."
                    )

                if shift_negative_m:
                    # shift negative-m modes to their position in the m=0, m>0, m<0 expansion
                    negative_mode_mask = specific_modes_arr[:, 1] < 0
                    mode_indices[negative_mode_mask] = (
                        self.num_stored_modes
                        + mode_indices[negative_mode_mask]
                        - self.num_m0
                    )
            else:
                raise ValueError("specific_modes is greater than 3 dimensions")

        return mode_indices

class AmplitudeBase(ABC, ParallelModuleBase):
    r"""Base class used for amplitude modules.

    This class provides a common flexible interface to various amplitude
    implementations. Specific arguments to each amplitude module can be found
    with each associated module discussed below.
    """
    mode_library: ModeLibrary
    """Mode library object containing the mode indices for the model. This is used to determine which modes to generate based on the input parameters and specific modes."""

    def __init__(self, 
        mode_numbers: xp_ndarray,
        mode_labels: list[str], 
        force_backend: BackendLike = None
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)
        self.mode_library = ModeLibrary(mode_numbers = mode_numbers, mode_labels = mode_labels, force_backend=force_backend)

    def __getattr__(self, name):
        # Only called when normal attribute lookup fails
        if hasattr(self.mode_library, name):
            return getattr(self.mode_library, name)
        raise AttributeError(f"'AmplitudeBase' has no attribute '{name}'")

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    @abstractmethod
    def get_parameters(self, parameters: dict) -> tuple:
        """Returns the parameters in the order specified by parameter_labels."""
        return NotImplementedError

    @abstractmethod
    def get_amplitudes_from_parameters(self, 
            *args, 
            **kwargs
        ):
        """Amplitude Generator

        Method to generate amplitudes from a set of input parameters. This method must be implemented in child classes.

        raises:
            NotImplementedError: The child class does not have this method.

        """
        raise NotImplementedError
    
    def get_amplitudes(
            self,
            parameters: Union[dict, TrajectoryResult],
            specific_modes: Optional[Union[list, xp_ndarray]] = None,
            scale_factor: Optional[float] = None,
            **kwargs
        ) -> AmplitudeResult:
        """
        Generate complex waveform amplitudes for a given set of parameters.

        Args:
            parameters: Dictionary or TrajectoryResult object containing the orbital parameters 'a', 'p', 'e', and 'x'.
            specific_modes: Modes to be generated. If None, all modes are generated. Can either
                be a list of mode tuples or a 2D array of mode values, e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2], ...]. 
                Defualts to None.
            scale_factor: Scaling factor for the amplitudes. Default is None.
            **kwargs: Additional keyword arguments to be passed to the amplitude module.

        Returns:
            An :class:`few.amplitude.AmplitudeResult` object holding the calculated mode amplitudes and metadata.
        """
        args = self.get_parameters(parameters)

        return self.get_amplitudes_from_parameters(*args, parameters = parameters, specific_modes = specific_modes, scale_factor = scale_factor, **kwargs)

    
    def __call__(
            self, 
            parameters: Union[dict, TrajectoryResult], 
            specific_modes: Optional[Union[list, np.ndarray]] = None,
            scale_factor: Optional[float] = None, 
            **kwargs
        ) -> AmplitudeResult:
        """Common call for complex waveform amplitudes

        This function takes a series of orbital parameters stored in a dict or TrajectoryResult object
        and returns the complex amplitude of all modes in the model at
        each step of that trajectory, stored in an :class:`few.amplitude.AmplitudeResult` object

        Args:
            parameters: Dictionary or TrajectoryResult object containing the orbital parameters, e.g., 'a', 'p', 'e', and 'x'.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
                be a list of mode tuples or a 2D array of mode values, e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2], ...]. 
                Defualts to None.
            scale_factor: Scaling factor for the amplitudes. Default is None.
            **kwargs (dict, placeholder): Added to create flexibility when calling different
                amplitude modules.

        Returns:
            An :class:`few.amplitude.AmplitudeResult` object holding the calculated mode amplitudes and metadata.

        """
        return self.get_amplitudes(parameters, specific_modes=specific_modes, scale_factor=scale_factor, **kwargs)

class DefaultParameterBase(ParallelModuleBase):
    r"""Base class for sorting and accessing parameters.
    """

    parameter_labels: list[str]
    """List of parameter labels for the model."""

    default_values: list[Optional[Union[float, int]]]
    """List of default values for the parameters. Must be the same length as parameter_labels. If a parameter does not have a default value, set to None."""

    parameter_labels_and_defaults: dict[str, Optional[Union[float, int]]]
    """Dictionary mapping parameter labels to their default values."""

    default_parameters: dict[str, Union[float, int]]
    """Dictionary of parameters that have default values."""

    default_parameter_labels: list[str]
    """List of parameter labels that have default values."""

    model_parameter_labels: list[str]
    """List of parameter labels that do not have default values and must be provided by the user."""

    num_default_parameters: int
    """Number of parameters that have default values."""

    num_model_parameters: int
    """Number of parameters that do not have default values and must be provided by the user."""

    num_parameters: int
    """Total number of parameters."""

    def __init__(self, 
        parameter_labels: list[str], 
        default_values: Optional[Union[float, int]] = None, 
        force_backend: BackendLike = None
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        if default_values is not None:
            if len(parameter_labels) != len(default_values):
                raise ValueError("Length of parameter_labels must match length of default_values.")
        else:
            default_values = [None for _ in parameter_labels]

        self.parameter_labels = parameter_labels
        self.default_values = default_values
        self.parameter_labels_and_defaults = dict(zip(parameter_labels, default_values))

        self.default_parameters = {
            label: default
            for label, default in self.parameter_labels_and_defaults.items()
            if default is not None
        }

        self.default_parameter_labels = self.default_parameters.keys()

        self.model_parameter_labels = [
            label
            for label, default in self.parameter_labels_and_defaults.items()
            if default is None
        ]

        self.num_parameters = len(self.parameter_labels)
        self.num_default_parameters = len(self.default_parameters)
        self.num_model_parameters = len(self.model_parameter_labels)

    def get_parameters_from_defaults(self, parameters: dict) -> tuple:
        """Returns the parameters in the order specified by parameter_labels, filling in default values where necessary."""
        params_out = ()
        for label in self.parameter_labels:
            try:
                params_out += (parameters[label],)
            except KeyError:
                if label not in self.default_parameters:
                    raise ValueError(f"Parameter {label} is required but not provided and does not have a default value.")
                params_out += (self.default_parameters[label],)
            
        return params_out
    
class AmplitudeLMKNBase(AmplitudeBase):
    """
    Base class used for amplitude modules that use (l, m, k, n) modes.
    """

    def __init__(
        self, 
        mode_numbers: xp_ndarray,  
        force_backend: BackendLike = None
    ):
        AmplitudeBase.__init__(self, mode_numbers = mode_numbers, mode_labels = ["l", "m", "k", "n"], force_backend=force_backend)

class AmplitudeLMKNAPEXBase(AmplitudeLMKNBase, DefaultParameterBase):
    """
    Base class used for amplitude modules that use (a, p, e, x) parameters and (l, m, k, n) modes.

    The loaded amplitudes are assumed to be complex waveform amplitudes that correspond to the given 
    modes provided in the mode_numbers parameter and are functions of the parameters:
    and are functions of the parameters:
        a: Dimensionless spin parameter of MBH.
        p: Dimensionless semi-latus rectum.
        e: Eccentricity.
        x: Cosine of orbital inclination.
    
    By default, this class assumes that the amplitudes are computed for prograde orbits (a * x >= 0). If the user
    provides parameters for retrograde orbits (a * x < 0), the class will transform the parameters and modes to the
    equivalent prograde configuration using the symmetry relations.
    """

    def __init__(
        self, 
        mode_numbers: xp_ndarray,
        default_values: Optional[Union[float, int]] = None,
        force_backend: BackendLike = None
    ):
        AmplitudeLMKNBase.__init__(self, mode_numbers = mode_numbers, force_backend = force_backend)
        DefaultParameterBase.__init__(self, parameter_labels = ["a", "p", "e", "x"], default_values=default_values, force_backend=force_backend)

    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating complex waveform amplitudes for a given set of parameters (a,p,e,x). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        raise NotImplementedError("_evaluate_amplitudes must be implemented in child class.")
    
    def _transform_to_positive_x(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            specific_modes_arr: Optional[xp_ndarray] = None
        ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming modes and parameters to the equivalent set with positive x.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated.
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, x, prefactors, modes, and mode indices.
        """
        assert self.xp.all(a * x <= 0.0) or self.xp.all(
            a * x >= 0.0
        )  # either all prograde or all retrograde

        # symmetry of flipping the sign of the spin to keep x positive
        if self.xp.all(x < 0.0):
            m_mode_sign = -1
        else:
            m_mode_sign = 1

        x_in = self.xp.ones_like(p) * x

        signed_spin = a * x_in
        a_in = self.xp.ones(p.size) * signed_spin
        x_in = self.xp.abs(x_in)
        
        if specific_modes_arr is None:
            # Generate all of the m >= 0 modes
            specific_modes_arr = self.mode_library.mode_arr_no_mask
            
        assert specific_modes_arr.ndim == 2, "specific_modes_arr must be a 2D array."
        assert specific_modes_arr.shape[1] == self.mode_library.num_mode_labels, f"specific_modes_arr must have shape (num_modes, {self.mode_library.num_mode_labels})."
            
        specific_modes_arr_transform = specific_modes_arr.copy()
        specific_modes_arr_transform[:, 1] *= m_mode_sign # flip the sign of m, k, and n for the mode transformation
        
        mode_indices = self.mode_library.get_mode_indices(specific_modes_arr_transform) # get the mode indices for the requested modes
        negative_m_mask = (specific_modes_arr_transform[:, 1] < 0) # pick out negative m modes

        prefactors = self.xp.ones(mode_indices.shape[0], dtype=self.xp.complex128)
        
         # factor of (-1)^l for (m, a, x) -> (-m, -a, -x) when x<0
        sign_mask = (
            specific_modes_arr[:, 0] +
            specific_modes_arr[:, 2]
        ) % 2 == 1
        if m_mode_sign < 0:
            prefactors[sign_mask] *= -1
        
        # (-1)^(l + k) for (m,k,n) -> (-m,-k,-n) when m<0
        prefactors[negative_m_mask & sign_mask] *= -1
        # also need to take the conjugate of these modes

        return a_in, p, e, x_in, prefactors, specific_modes_arr, mode_indices, negative_m_mask
    
    def _adjust_parameters_and_mode_indices(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            specific_modes_arr: Optional[xp_ndarray] = None
        ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive x, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated.
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, x, prefactors, modes, mode indices, and conjugate mask.
        """
        return self._transform_to_positive_x(a, p, e, x, specific_modes_arr)
        
    def get_parameters(
        self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, x) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, x) arrays.
        """
        return self.get_parameters_from_defaults(parameters)
    
    def _evaluate_mode_frequencies(
        self,
        parameters: Union[dict, TrajectoryResult],
        m_arr: xp_ndarray,
        k_arr: xp_ndarray,
        n_arr: xp_ndarray
    ) -> Optional[xp_ndarray]:
        """
        Subfunction for evaluating mode frequencies. This function can be implemented in child classes if the mode frequencies are needed for the amplitude calculation.

        Args:
            parameters: Dictionary or TrajectoryResult object containing the orbital parameters and frequencies.
            m_arr: Array of m values for each mode.
            k_arr: Array of k values for each mode.
            n_arr: Array of n values for each mode.

        Returns:
            Array of mode frequencies or None if not implemented.
        """
        if isinstance(parameters, TrajectoryResult):
            TWOPI = 2 * self.xp.pi
            f_phi = parameters.get("Phi_phi", order = 1) / TWOPI
            
            if self.xp.any(k_arr != 0):
                f_theta = parameters.get("Phi_theta", order = 1) / TWOPI
            else:
                f_theta = parameters.get("Phi_theta", default = 0.0, cast_to_npoint_array=True)

            if self.xp.any(n_arr != 0):
                f_r = parameters.get("Phi_r", order = 1) / TWOPI
            else:
                f_r = parameters.get("Phi_r", default = 0.0, cast_to_npoint_array=True)
        else:
            f_phi = parameters.get("f_phi", None)
            f_r = parameters.get("f_r", None)
            f_theta = parameters.get("f_theta", None)
        
        if f_phi is not None and f_theta is not None and f_r is not None:
            f_phi = self.xp.asarray(f_phi)
            f_theta = self.xp.asarray(f_theta)
            f_r = self.xp.asarray(f_r)
            mode_frequencies = (
                f_phi[:, None] * m_arr[None, :]
                + f_theta[:, None] * k_arr[None, :]
                + f_r[:, None] * n_arr[None, :]
            )
        else:
            mode_frequencies = None

        return mode_frequencies

    def get_amplitudes_from_parameters(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            parameters: Optional[Union[dict, TrajectoryResult]] = None,
            specific_modes: Optional[Union[list, xp_ndarray]] = None,
            scale_factor: Optional[float] = None,
        ) -> xp_ndarray:
        """
        Generate complex waveform amplitudes for a given set of parameters (a,p,e,x).

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            parameters: Dictionary or TrajectoryResult object containing the orbital parameters, time, and frequencies.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defaults to None.
            scale_factor: Scaling factor for the amplitudes. Default is None.
        
        Returns:
            An :class:`few.amplitude.AmplitudeResult` object holding the calculated mode amplitudes and metadata.
        """
        a = self.xp.atleast_1d(a)
        p = self.xp.atleast_1d(p)
        e = self.xp.atleast_1d(e)
        x = self.xp.atleast_1d(x)

        lengths = [len(arr) for arr in (a, p, e, x)]
        non_one_lengths = {
            l for l in lengths if l > 1
        }  # Collect lengths greater than 1

        assert len(non_one_lengths) <= 1, (
            f"Arrays must be length one or, if larger, have the same length. Found lengths: {lengths}"
        )

        if isinstance(specific_modes, list):
            specific_modes = self.xp.asarray(specific_modes)

        a, p, e, x, prefactors, modes, mode_indices, conjugate_mask = self._adjust_parameters_and_mode_indices(
            a, p, e, x, specific_modes_arr=specific_modes
        )

        amps = self._evaluate_amplitudes(a, p, e, x, mode_indices=mode_indices)
        if scale_factor is not None:
            amps *= scale_factor
        amps *= prefactors[self.xp.newaxis, :]
        amps[:, conjugate_mask] = self.xp.conj(amps[:, conjugate_mask])
        modes_dict = {
            key: modes[:, i] for i, key in enumerate(self.mode_library.mode_labels)
        }

        l_arr = modes[:, 0]
        m_arr = modes[:, 1]
        k_arr = modes[:, 2]
        n_arr = modes[:, 3]

        conj_modes_dict = {
            key: (1 if key == "l" else -1) * modes[:, i] for i, key in enumerate(self.mode_library.mode_labels)
        }
        conj_phase = self.xp.ones(mode_indices.shape[0], dtype=self.xp.complex128)
        conj_mask = (l_arr + k_arr) % 2 == 1 # find modes where the factor of (-1)^(l+k) for (m,k,n) -> (-m,-k,-n) when m<0 is -1 instead of 1
        conj_phase[conj_mask] *= -1

        if specific_modes is None:
            which_frequency_modes = 'plus_m'
        else:
            which_frequency_modes = 'all'

        t = parameters.get("t", None)
        mode_frequencies = self._evaluate_mode_frequencies(parameters, m_arr, k_arr, n_arr)

        amps_data = AmplitudeResult(
            modes = modes_dict,
            amplitudes = amps,
            t = t,
            mode_frequencies = mode_frequencies,
            which_frequency_modes = which_frequency_modes,
            minus_frequency_modes = conj_modes_dict,
            minus_frequency_mode_prefactors = conj_phase,
            backend = self.backend
        )

        return amps_data
    
    def _repr_html_(self):
        default_parameters = getattr(self, "default_parameters", {})

        return (
            f"""
            <h3><i>{self.__class__.__name__}</i>: Waveform amplitude generator with {self.mode_library.num_modes} modes labeled by {len(self.mode_library.mode_labels)} mode indices and {len(self.parameter_labels)} parameters.</h3>
            Mode indices:<ol>
            """
            + "".join(
                [
                    f"<li><code>{label}</code> : {COMMON_DEFINITIONS.get(label, 'Not defined')} <strong>(model includes up to |{label}| = {max_num})</strong>"
                    for label, max_num in zip(self.mode_library.mode_labels, self.mode_library.maximum_mode_numbers)
                ]
            )
            + """
            </ol>Parameters:<ol>
            """
            + "".join(
                [
                    f"<li><code>{label}</code> : {COMMON_DEFINITIONS.get(label, 'Not defined')}"
                    + (
                        f" <strong>(Default value in model: {default_parameters[label]})</strong>"
                        if label in default_parameters
                        else ""
                    )
                    for label in self.parameter_labels
                ]
            )
            + """
            </ol>
            """
        )
