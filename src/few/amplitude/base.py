from dataclasses import dataclass
from typing import Optional, Union
from abc import ABC, abstractmethod

import numpy as np

from ..utils.baseclasses import ParallelModuleBase, xp_ndarray, BackendLike
from ..utils.definitions import COMMON_DEFINITIONS
from .result import AmplitudeResult

class AmplitudeBase(ABC, ParallelModuleBase):
    r"""Base class used for amplitude modules.

    This class provides a common flexible interface to various amplitude
    implementations. Specific arguments to each amplitude module can be found
    with each associated module discussed below.
    """
    def __init__(self, force_backend: BackendLike = None):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

    @abstractmethod
    def get_parameters(self, *args, **kwargs):
        """Accessor for parameters

        Method to access parameters relevant to the model. 
        This method must be implemented in child classes.

        raises:
            NotImplementedError: The child class does not have this method.

        """
        raise NotImplementedError

    @abstractmethod
    def get_amplitudes(self, *args, **kwargs):
        """Amplitude Generator

        Method to generate amplitudes. This method must be implemented in child classes.

        raises:
            NotImplementedError: The child class does not have this method.

        """
        raise NotImplementedError
    
    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED
    
class ModeIndicesLMKN(ParallelModuleBase):
    r"""Class for sorting (l,m,k,n) mode indices.
    """

    mode_labels: list[str] = ["l", "m", "k", "n"]
    """Labels for the mode indices. Must be in the order of (l, m, k, n)."""

    lmax: int
    """Maximum l value for the model."""

    kmax: int
    """Maximum k value for the model. Currently always 0 for equatorial orbits."""

    nmax: int
    """Maximum n value for the model."""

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
    k_arr_no_mask: xp_ndarray
    """1D Array of k values for each mode before masking."""
    n_arr_no_mask: xp_ndarray
    """1D Array of n values for each mode before masking."""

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
    k_arr: xp_ndarray
    """1D Array of k values for each mode. Currently always 0 for equatorial orbits."""
    n_arr: xp_ndarray
    """1D Array of n values for each mode."""

    m_zero_up_mask: xp_ndarray
    """1D Mask for m >= 0."""

    unique_l: xp_ndarray
    """1D Array of unique l values."""
    unique_m: xp_ndarray
    """1D Array of unique m values."""
    num_unique_lm: int
    """Number of unique (l,m) values."""

    index_map: dict[tuple[int, int, int, int], int]
    """Maps mode index to mode tuple."""
    special_index_map: dict[tuple[int, int, int, int], int]
    """Maps mode index to mode tuple with m > 0."""
    index_map_arr: xp_ndarray
    """Array mapping mode tuple to mode index - used for fast indexing. Returns -1 if mode does not exist."""
    special_index_map_arr: xp_ndarray
    """Array mapping mode tuple to mode index with m > 0 - used for fast indexing. Returns -1 if mode does not exist."""
    
    def __init__(self, mode_indices: xp_ndarray, force_backend: BackendLike = None):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.lmax = self.xp.max(mode_indices[:,0])
        self.kmax = self.xp.max(mode_indices[:,2])
        self.nmax = self.xp.max(mode_indices[:,3])

        # total number of modes in the model
        self.num_modes = len(mode_indices)
        self.num_stored_modes = self.num_modes

        # mask for m == 0
        m0mask = self.xp.array(
            [
                m == 0
                for l, m, k, n in mode_indices
            ]
        )

        # sorts so that order is m=0, m<0, m>0
        self.m0sort = m0sort = self.xp.concatenate(
            [
                self.xp.arange(self.num_stored_modes)[m0mask],
                self.xp.arange(self.num_stored_modes)[~m0mask],
            ]
        )

        # check that the mode indices are already sorted by m=0, m<0, m>0. If not, raise an error.
        md = self.xp.asarray(mode_indices).T[:, m0sort].astype(self.xp.int32)
        assert self.xp.all(mode_indices == md.T), "Mode indices must be sorted by m=0, m<0, m>0. Currently they are not."

        self.mode_arr_no_mask = md.T

        # store l m and n values
        self.l_arr_no_mask = md[0]
        self.m_arr_no_mask = md[1]
        self.k_arr_no_mask = md[2] # k is always 0 for equatorial orbits
        self.n_arr_no_mask = md[3] # n is always 0 for non-eccentric orbits

        # store the mask as m != 0 is True
        self.m0mask = self.m_arr_no_mask != 0

        # number of m >= 0
        self.num_m_zero_up = len(self.m_arr_no_mask)

        # number of m == 0
        self.num_m0 = len(self.xp.arange(self.num_stored_modes)[m0mask])

        # number of m > 0
        self.num_m_1_up = self.num_m_zero_up - self.num_m0

        # create final arrays to include -m modes
        self.l_arr = self.xp.concatenate(
            [self.l_arr_no_mask, self.l_arr_no_mask[self.m0mask]]
        )
        self.m_arr = self.xp.concatenate(
            [self.m_arr_no_mask, -self.m_arr_no_mask[self.m0mask]]
        )
        self.k_arr = self.xp.concatenate(
            [self.k_arr_no_mask, self.k_arr_no_mask[self.m0mask]]
        )
        self.n_arr = self.xp.concatenate(
            [self.n_arr_no_mask, self.n_arr_no_mask[self.m0mask]]
        )

        self.mode_arr = self.xp.asarray(
            [self.l_arr, self.m_arr, self.k_arr, self.n_arr]
        ).T

        # mask for m >= 0
        self.m_zero_up_mask = self.m_arr >= 0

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

        # creates special maps to the modes
        self.index_map_m_positive = {}
        self.index_map_m_negative = {}
        self.special_index_map = {}  # maps the minus m values to positive m
        self.index_map_m_positive_arr = (
            self.xp.zeros(
                (self.lmax + 1, self.lmax + 1, self.kmax * 2 + 1, self.nmax * 2 + 1),
                dtype=self.xp.int32,
            )
            - 1
        )
        self.index_map_m_negative_arr = (
            self.xp.zeros(
                (self.lmax + 1, self.lmax + 1, self.kmax * 2 + 1, self.nmax * 2 + 1),
                dtype=self.xp.int32,
            )
            - 1
        )
        self.special_index_map_arr = (
            self.xp.zeros(
                (self.lmax + 1, self.lmax * 2 + 1, self.kmax * 2 + 1, self.nmax * 2 + 1),
                dtype=self.xp.int32,
            )
            - 1
        )
        for i, (l, m, k, n) in enumerate(zip(self.l_arr_no_mask, self.m_arr_no_mask, self.k_arr_no_mask, self.n_arr_no_mask)):
            try:
                l = l.item()
                m = m.item()
                k = k.item()
                n = n.item()

            except AttributeError:
                pass

            # regular index to mode tuple
            self.index_map_m_positive[(l, m, k, n)] = i
            self.index_map_m_positive_arr[l, m, k, n] = i

            self.special_index_map[(l, m, k, n)] = i
            self.special_index_map_arr[l, m, k, n] = i
            if m > 0:
                # sp_i = i - self.num_m_1_up
                sp_i = i

                self.index_map_m_negative[(l, -m, -k, -n)] = sp_i
                self.index_map_m_negative_arr[l, -m, -k, -n] = sp_i

                self.special_index_map[(l, -m, -k, -n)] = sp_i
                self.special_index_map_arr[l, -m, -k, -n] = sp_i
            else:
                self.index_map_m_negative[(l, 0, -k, -n)] = i
                self.index_map_m_negative_arr[l, 0, -k, -n] = i

        # TODO make this more efficient
        # mode indices for all positive m-modes
        self.mode_indices = self.xp.linspace(
            0, self.num_stored_modes - 1, self.num_stored_modes, dtype=int
        )
        # mode indices for all negative m-modes
        self.negative_mode_indices = self.special_index_map_arr[
            self.l_arr_no_mask,
            -self.m_arr_no_mask,
            self.k_arr_no_mask,
            self.n_arr_no_mask,
        ]

    @property
    def maximum_mode_numbers(self) -> list[int]:
        """Returns a list of the maximum mode numbers for each mode label."""
        return [self.lmax, self.m_arr_no_mask.max(), self.kmax, self.nmax]

    def get_mode_indices(
            self,
            specific_modes: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """Returns the mode indices corresponding to the input specific modes. If specific_modes is None, 
        returns all mode indices.
        Args:
            specific_modes: List or array of mode tuples (l, m, k, n) or mode indices to be generated. If None, 
            all modes are generated. Can either be a 1D array of mode indices (i1, i2, i3, ...) where i1 is the 
            index of the first mode (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode 
            (l[i2], m[i2], k[i2], n[i2]), etc. Or a 2D array of mode tuples [[l1, m1, k1, n1], [l2, m2, k2, n2], ...]."""
        
        if specific_modes is None: # if the user has specified modes
            mode_indices = self.mode_indices.copy()
        else:
            specific_modes_arr = self.xp.asarray(specific_modes)

            if specific_modes_arr.ndim == 1:
                mode_indices = specific_modes_arr.copy()
                # Identify requested negative mkn modes, the conjugate relation must be applied at the end
                negative_mode_mask = mode_indices >= self.num_stored_modes
                mode_indices[negative_mode_mask] = self.negative_mode_indices[mode_indices[negative_mode_mask] - self.num_m_1_up]

            elif specific_modes_arr.ndim == 2:
                mode_indices = self.special_index_map_arr[
                    specific_modes_arr[:, 0],
                    specific_modes_arr[:, 1], 
                    specific_modes_arr[:, 2],
                    specific_modes_arr[:, 3],
                ] # find locations of the modes in the special index map array
                if self.xp.any(mode_indices == -1):
                    failed_mode = specific_modes_arr[
                        self.xp.where(mode_indices == -1)[0][0]
                    ]
                    raise ValueError(
                        f"Could not find mode index ({failed_mode[0]},{failed_mode[1]},{failed_mode[2]},{failed_mode[3]})."
                    )
            else:
                ValueError("specific_modes is greater than 3 dimensions")

        return mode_indices

class AmplitudeLMKNBase(AmplitudeBase, ModeIndicesLMKN):
    r"""Base class used for amplitude modules that use (l, m, k, n) mode indices.

    The loaded amplitudes are assumed to be complex waveform amplitudes that correspond to the given 
    (l, m, k, n) modes
    """

    def __init__(
            self, mode_indices: xp_ndarray, force_backend: BackendLike = None
        ):
        AmplitudeBase.__init__(self, force_backend=force_backend)
        ModeIndicesLMKN.__init__(self, mode_indices, force_backend=force_backend)

class AmplitudeLMKNAPEXBase(AmplitudeLMKNBase):
    """
    Base class used for amplitude modules that use (l, m, k, n) mode indices and (a, p, e, x) parameters.

    The loaded amplitudes are assumed to be complex waveform amplitudes that correspond to the given 
    (l, m, k, n) modes provided in the mode_indices parameter and are functions of the parameters:
    and are functions of the parameters:
        a: Dimensionless spin parameter of MBH.
        p: Dimensionless semi-latus rectum.
        e: Eccentricity.
        x: Cosine of orbital inclination.
    
    By default, this class assumes that the amplitudes are computed for prograde orbits (a * x >= 0). If the user
    provides parameters for retrograde orbits (a * x < 0), the class will transform the parameters and modes to the
    equivalent prograde configuration using the symmetry relations.
    """

    parameter_labels: list[str] = ["a", "p", "e", "x"]
    """Names of the parameters used in the model. Must be in the order of (a, p, e, x)."""

    def __init__(
        self, 
        mode_indices: xp_ndarray, 
        force_backend: BackendLike = None
    ):
        AmplitudeLMKNBase.__init__(self, mode_indices, force_backend=force_backend)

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
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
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
            specific_modes_arr = self.xp.asarray([self.l_arr_no_mask,
                                  self.m_arr_no_mask,
                                  self.k_arr_no_mask,
                                  self.n_arr_no_mask]).T
            
        assert specific_modes_arr.ndim == 2, "specific_modes_arr must be a 2D array."
        assert specific_modes_arr.shape[1] == 4, "specific_modes_arr must have shape (num_modes, 4)."
            
        mode_indices = self.get_mode_indices(specific_modes_arr) # get the mode indices for the requested modes
        negative_m_mask = (m_mode_sign * specific_modes_arr[:, 1] < 0) # pick out negative m modes

        prefactors = self.xp.ones(mode_indices.shape[0], dtype=self.xp.complex128)
        
         # factor of (-1)^l for (m, a, x) -> (-m, -a, -x) when x<0
        if m_mode_sign < 0:
            prefactors *= (-1) ** (
                specific_modes_arr[:, 0] # l values for negative m modes
            )
        
        # (-1)^(l + k) for (m,k,n) -> (-m,-k,-n) when m<0
        prefactors[negative_m_mask] *= (-1) ** (
            specific_modes_arr[negative_m_mask, 0] +
            specific_modes_arr[negative_m_mask, 2] # this should always be zero for equatorial
        )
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
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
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
        a = parameters.get("a")
        p = parameters.get("p")
        e = parameters.get("e")
        x = parameters.get("x")

        return (a, p, e, x)


    def get_amplitudes_apex(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            specific_modes: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Generate complex waveform amplitudes for a given set of parameters (a,p,e,x).

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.
        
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
        amps *= prefactors[self.xp.newaxis, :]
        amps[:, conjugate_mask] = self.xp.conj(amps[:, conjugate_mask])

        if specific_modes is not None:
            lmodes = modes[:, 0]
            mmodes = modes[:, 1]
            kmodes = modes[:, 2]
            nmodes = modes[:, 3]

            modes = {
                "l": lmodes,
                "m": mmodes,
                "k": kmodes,
                "n": nmodes,
            }

            amps_data = AmplitudeResult(
                modes = modes,
                amplitudes = amps,
                which_frequency_modes = 'all',
                backend = self.backend
            )
        else:
            lmodes = self.l_arr_no_mask
            mmodes = self.m_arr_no_mask
            kmodes = self.k_arr_no_mask
            nmodes = self.n_arr_no_mask
        
            modes = {
                "l": lmodes,
                "m": mmodes,
                "k": kmodes,
                "n": nmodes,
            }
            modes_conj = {
                "l": lmodes,
                "m": -mmodes,
                "k": -kmodes,
                "n": -nmodes,
            }
            phases_conj = (-1) ** (lmodes + kmodes)

            amps_data = AmplitudeResult(
                modes = modes,
                amplitudes = amps,
                which_frequency_modes = 'plus_m',
                minus_frequency_modes = modes_conj,
                minus_frequency_mode_prefactors = phases_conj,
                backend = self.backend
            )

        return amps_data
    
    def get_amplitudes(
            self,
            parameters: dict,
            *args,
            specific_modes: Optional[Union[list, xp_ndarray]] = None,
            **kwargs
        ) -> AmplitudeResult:
        """
        Generate complex waveform amplitudes for a given set of parameters.

        Args:
            parameters: Dictionary containing the orbital parameters 'a', 'p', 'e', and 'x'.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            An :class:`few.amplitude.AmplitudeResult` object holding the calculated mode amplitudes and metadata.
        """
        # Because this is the APEX class, we default to an (a, p, e, x) parametrization
        apex = self.get_parameters(parameters)

        return self.get_amplitudes_apex(*apex, specific_modes=specific_modes)
    
    def _repr_html_(self):
        return (
            f"""
            <h3><i>{self.__class__.__name__}</i>: Waveform amplitude generator with {self.num_modes} modes labeled by {len(self.mode_labels)} mode indices and {len(self.parameter_labels)} parameters.</h3>
            Mode indices:<ol>
            """
            + "".join(
                [
                    f"<li><code>{label}</code> : {COMMON_DEFINITIONS.get(label, 'Not defined')}"
                    for label in self.mode_labels
                ]
            )
            + """
            </ol>Maximum mode numbers:<ol>
            """
            + "".join(
                [
                    f"<li><code>{label}</code> : {max_num}"
                    for label, max_num in zip(self.mode_labels, self.maximum_mode_numbers)
                ]
            )
            + """
            </ol>Parameters:<ol>
            """
            + "".join(
                [
                    f"<li><code>{label}</code> : {COMMON_DEFINITIONS.get(label, 'Not defined')}"
                    for label in self.parameter_labels
                ]
            )
            + """
            </ol>
            """
        )

    def __call__(
            self, 
            parameters: dict,
            *args, 
            specific_modes: Optional[Union[list, np.ndarray]] = None, 
            **kwargs
        ) -> AmplitudeResult:
        """Common call for complex waveform amplitudes

        This function takes a time series of orbital parameters stored in a dict
        and returns the complex amplitude of all modes to adiabatic order at
        each step of that trajectory, stored in an :class:`few.amplitude.AmplitudeResult` object

        Args:
            parameters: Dictionary containing the orbital parameters, e.g., 'a', 'p', 'e', and 'x'.
            *args: Added to create future flexibility when calling different
                amplitude modules. Transfers directly into get_amplitudes function.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.
            **kwargs (dict, placeholder): Added to create flexibility when calling different
                amplitude modules.

        Returns:
            An :class:`few.amplitude.AmplitudeResult` object holding the calculated mode amplitudes and metadata.

        """
        return self.get_amplitudes(parameters, *args, specific_modes=specific_modes, **kwargs)