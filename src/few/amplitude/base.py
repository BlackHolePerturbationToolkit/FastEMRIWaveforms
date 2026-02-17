from dataclasses import dataclass
from typing import Optional, Union
from abc import ABC, abstractmethod

import numpy as np

from ..utils.baseclasses import ParallelModuleBase, ParallelResultBase
from ..utils.globals import get_backend
from ..utils.baseclasses import xp_ndarray, BackendLike

@dataclass
class AmplitudeResultBase:
    modes: dict
    amplitudes: xp_ndarray

@dataclass
class AmplitudeResultOptional:
    which_frequency_modes: Optional[str] = "plus_m"
    minus_frequency_modes: Optional[dict] = None
    minus_frequency_mode_prefactors: Optional[xp_ndarray] = None
    minus_frequency_symmetry_operator: Optional[callable] = None 
    m0_mask: Optional[xp_ndarray] = None

@dataclass
class AmplitudeResult(AmplitudeResultOptional, ParallelResultBase, AmplitudeResultBase):
    """
    Data class to store amplitude data.
    
    Arguments:
        modes: Dictionary of mode indices.
        amplitudes: Array of complex amplitudes.
        backend: Backend used for computations (optional).
        which_frequency_modes: Designates which modes are included in amplitudes:
            - "all": both plus and minus frequency modes are included in amplitudes.
            - "plus_m": only plus m modes are included in amplitudes, i.e., m >= 0. This is the default.
            - "plus_frequency": only plus frequency modes are included in amplitudes. Therefore, when using indices (l,m,k,n), for m=0=k modes, only n >= 0 modes are included.
        minus_frequency_modes: Dictionary of mode indices that correspond to the minus frequency modes of the amplitudes (optional).
        minus_frequency_mode_prefactors: Array of prefactors associated with the minus frequency modes (optional).
        minus_frequency_symmetry_operator: Function that applies the minus frequency symmetry to the amplitudes before multiplying by the prefactors (optional). 
                                            By default, this is the complex conjugation operator.
        m0_mask: Mask for m=0 modes (optional).
    """

    def __post_init__(self):
        if self.backend is None:
            self.backend = get_backend('cpu')
        self.xp = self.backend.xp
        self.modes_arr = self.xp.array(list(self.modes.values())).T
        
        # TODO: double check indexing of amplitudes and modes
        assert self.modes_arr.shape[0] == self.amplitudes.shape[-1], "Conjugate modes and amplitudes must have the same length. Currently {} and {}.".format(self.modes_arr.shape[0], self.amplitudes.shape[-1])
        assert self.which_frequency_modes in ["all", "plus_m", "plus_frequency"], "which_frequency_modes must be 'all', 'plus_m', or 'plus_frequency'."

        # TODO: double check indexing of amplitudes and modes
        if self.minus_frequency_modes is not None:
            self.minus_frequency_modes_arr = self.xp.array(list(self.minus_frequency_modes.values())).T
            if self.minus_frequency_mode_prefactors is None:
                self.minus_frequency_mode_prefactors = self.xp.ones(self.minus_frequency_modes_arr.shape[0], dtype=self.amplitudes.dtype)

            assert self.minus_frequency_mode_prefactors is not None, "Minus frequency mode prefactors must be provided if minus frequency modes are provided."
            assert self.minus_frequency_modes_arr.shape[0] == self.amplitudes.shape[-1], "Minus frequency modes and amplitudes must have the same length. Currently {} and {}.".format(self.minus_frequency_modes_arr.shape[0], self.amplitudes.shape[-1])
        else:
            self.minus_frequency_modes_arr = None

        if self.minus_frequency_symmetry_operator is not None:
            assert callable(self.minus_frequency_symmetry_operator), "Minus frequency symmetry operator must be a callable function."
        else:
            self.minus_frequency_symmetry_operator = self.xp.conj

        if self.m0_mask is not None:
            assert self.m0_mask.shape[0] == self.amplitudes.shape[-1], "m=0 mask and amplitudes must have the same length."
        else:
            self.m0_mask = ( self.modes["m"] == 0 )
    
    @property
    def mode_index_names(self) -> list:
        return list(self.modes.keys())

    @property
    def mode_dict(self) -> dict:
        out = {}
        for mode, amp in zip(self.modes_arr, self.amplitudes.T):
            out[tuple(mode)] = amp

        if self.minus_frequency_modes_arr is not None:
            for mode, amp in zip(
                    self.minus_frequency_modes_arr, 
                    self.get_minus_frequency_amplitudes().T
                ):
                out[tuple(mode)] = amp
        return out
    
    @property
    def all_amplitudes(self) -> xp_ndarray:
        return self.get_all_amplitudes()
    
    @property
    def all_modes(self) -> xp_ndarray:
        return self.get_all_modes()
    
    def get(self, name: str) -> xp_ndarray | float:
        """
        Get a specific parameter.
        """
        if name in self.modes:
            return self.modes[name]
        elif name == "amplitudes":
            return self.amplitudes
        elif name == "all amplitudes":
            return self.get_all_amplitudes()
        elif name == "modes":
            return self.modes_arr
        elif name == "all modes":
            return self.get_all_modes()
        else:
            raise ValueError(f"Parameter {name} not found.")
    
    def _get_mode_mask(self,
            mode: Union[list, xp_ndarray]
        ) -> Union[float, xp_ndarray]:
        """Get mode mask for specific mode.

        Args:
            mode: Mode index array, (e.g.,  [l, m, k, n]).
        Returns:
            Mask for the location of the amplitude in <self.modes_arr>.
        """
        return self.xp.all( self.modes_arr == mode, axis=1 )

    def _get_minus_frequency_mode_mask(
            self,
            mode: Union[list, xp_ndarray]
        ) -> Union[float, xp_ndarray]:
        """Get minus frequency mode mask for specific mode.

        Args:
            mode: Mode index array, (e.g.,  [l, m, k, n]).
        Returns:
            Mask for the location of the amplitude in <self.minus_frequency_modes_arr>.
        """
        if self.minus_frequency_modes_arr is None:
            raise ValueError("No minus frequency modes available.")
        return self.xp.all( self.minus_frequency_modes_arr == mode, axis=1 )

    def _get_amplitude(
            self, 
            mode: Union[list, xp_ndarray]
        ) -> float:
        """Get amplitude for specific mode.
        Args:
            mode: Mode index array, (e.g.,  [l, m, k, n]).
        Returns:
            Amplitude for the specified mode. If the mode does not exist, returns infinity.
        """
        mask = self._get_mode_mask(mode) # mask for the location of the mode amplitude in modes_arr
        if not self.xp.any(mask): # if no true values in the mask
            if self.minus_frequency_modes_arr is not None: # check for minus frequency modes
                conj_mask = self._get_minus_frequency_mode_mask(mode)
                if self.xp.any(conj_mask): # if the minus frequency mode exists
                    store = self.minus_frequency_symmetry_operator(self.amplitudes[:, conj_mask].ravel()) * self.minus_frequency_mode_prefactors[conj_mask][0]
                else: # else this mode does not exist
                    store = self.xp.inf
            else: # else this mode does not exist
                store = self.xp.inf
        else:
            store = self.amplitudes.T[mask].ravel()

        return store

    def get_amplitudes(self, 
            modes: Optional[Union[list, xp_ndarray]] = None
        ) -> Union[float, xp_ndarray]:
        """Get amplitude for specific mode.

        Args:
            modes: Optional. If None, return amplitudes. Otherwise, mode index array, (e.g.,  [l, m, k, n]) or an array of mode indices (e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2]]).
        Returns:
            Amplitude for the specified modes.
        """
        
        if modes is None:
            return self.amplitudes
        
        modes = self.xp.asarray(modes)
        idx_num = modes.shape[-1]
        if idx_num != len(self.mode_index_names):
            raise ValueError(f"Mode indices must have {len(self.mode_index_names)} entries corresponding to {self.mode_index_names}, but has {idx_num} entries.")

        # if only searching for one mode
        if modes.ndim == 1:
            store = self._get_amplitude(modes)
            if self.xp.all(store == 0.0):
                raise ValueError(f"Mode {self.mode_index_names} = {modes} not found.")
        # if searching for multiple modes
        elif modes.ndim == 2:
            store = np.zeros((self.amplitudes.shape[0], len(modes)), dtype=self.amplitudes.dtype)
            for i in range(len(modes)):
                store[:, i] = self._get_amplitude(modes[i])

            missing_modes_mask = (self.xp.abs(store) == self.xp.inf)[0]
            if self.xp.any(missing_modes_mask):
                raise ValueError(f"Mode {self.mode_index_names} = {modes[missing_modes_mask]} not found.")
        else:
            raise ValueError("Modes must be a 1D or 2D list/array.")
        
        return store
    
    def get_minus_frequency_amplitudes(self) -> xp_ndarray:
        """Get minus frequency amplitudes.

        Returns:
            Array of minus frequency amplitudes.
        """
        if self.minus_frequency_modes_arr is None:
            raise ValueError("No minus frequency modes available.")
        return self.minus_frequency_symmetry_operator(self.amplitudes) * self.minus_frequency_mode_prefactors
    
    def get_all_amplitudes(self) -> xp_ndarray:
        """Get all amplitudes.

        Returns:
            Array of all amplitudes.
        """

        if self.which_frequency_modes == "all" or self.minus_frequency_modes_arr is None:
            return self.amplitudes
        elif self.which_frequency_modes == "plus_m":
            return self.xp.concatenate((
                self.amplitudes,
                self.get_minus_frequency_amplitudes()[:, ~self.m0_mask]
            ), axis = -1)
        elif self.which_frequency_modes == "plus_frequency":
            return self.xp.concatenate((
                self.amplitudes,
                self.get_minus_frequency_amplitudes()
            ))
        
    def get_all_modes(self) -> xp_ndarray:
        """Get all modes.

        Returns:
            Array of all modes.
        """
        if self.which_frequency_modes == "all" or self.minus_frequency_modes_arr is None:
            return self.modes_arr
        elif self.which_frequency_modes == "plus_m":
            return self.xp.concatenate((
                self.modes_arr,
                self.minus_frequency_modes_arr[~self.m0_mask]
            ))
        elif self.which_frequency_modes == "plus_frequency":
            return self.xp.concatenate((
                self.modes_arr,
                self.minus_frequency_modes_arr
            ))
            
    
    def __call__(
            self, 
            modes: Union[list, xp_ndarray, str]
        ) -> Union[float, xp_ndarray]:
        if isinstance(modes, str) and modes == "all":
             return self.get_all_amplitudes()
        elif isinstance(modes, str):
            raise ValueError("If modes is a string, it must be 'all'.")
        
        return self.get_amplitudes(modes)

class AmplitudeBase(ABC, ParallelModuleBase):
    r"""Base class used for amplitude modules.

    This class provides a common flexible interface to various amplitude
    implementations. Specific arguments to each amplitude module can be found
    with each associated module discussed below.
    """
    def __init__(self, force_backend: BackendLike = None):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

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
        return cls.GPU_RECOMMENDED()

class AmplitudeLMKNBase(AmplitudeBase):
    r"""Base class used for amplitude modules that use (l, m, k, n) mode indices.

    The loaded amplitudes are assumed to be Teukolsky amplitudes that correspond to the given 
    (l, m, k, n) modes for:
        - l in [2, lmax]
        - m in [0, l]
        - k in [-kmax, kmax]
        - n in [-nmax, nmax]
    """

    lmax: int
    """Maximum l value for the model."""

    kmax: int
    """Maximum k value for the model. Currently always 0 for equatorial orbits."""

    nmax: int
    """Maximum n value for the model."""

    num_modes: int
    """Total number of modes in the model"""

    num_teuk_modes: int
    """Number of Teukolsky modes in the model."""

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

    def __init__(
            self, lmax: int = 10, kmax: int = 0, nmax: int = 0, force_backend: BackendLike = None
        ):
        AmplitudeBase.__init__(self, force_backend=force_backend)

        self.lmax = lmax
        self.kmax = kmax
        self.nmax = nmax

        # fill all lmn mode values
        md = []
        for l in range(2, self.lmax + 1):
            for m in range(0, l + 1):
                for k in range(-self.kmax, self.kmax + 1):
                    for n in range(-self.nmax, self.nmax + 1):
                        md.append([l, m, k, n])

        # total number of modes in the model
        self.num_modes = len(md)
        self.num_teuk_modes = self.num_modes

        # mask for m == 0
        m0mask = self.xp.array(
            [
                m == 0
                for l in range(2, self.lmax + 1)
                for m in range(0, l + 1)
                for k in range(-self.kmax, self.kmax + 1)
                for n in range(-self.nmax, self.nmax + 1)
            ]
        )

        # sorts so that order is m=0, m<0, m>0
        self.m0sort = m0sort = self.xp.concatenate(
            [
                self.xp.arange(self.num_teuk_modes)[m0mask],
                self.xp.arange(self.num_teuk_modes)[~m0mask],
            ]
        )

        # sorts the mode indexes
        md = self.xp.asarray(md).T[:, m0sort].astype(self.xp.int32)

        self.mode_arr_no_mask = md.T

        # store l m and n values
        self.l_arr_no_mask = md[0]
        self.m_arr_no_mask = md[1]
        self.k_arr_no_mask = md[2]  # k is always 0 for equatorial orbits
        self.n_arr_no_mask = md[3]

        # store the mask as m != 0 is True
        self.m0mask = self.m_arr_no_mask != 0

        # number of m >= 0
        self.num_m_zero_up = len(self.m_arr_no_mask)

        # number of m == 0
        self.num_m0 = len(self.xp.arange(self.num_teuk_modes)[m0mask])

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
            0, self.num_teuk_modes - 1, self.num_teuk_modes, dtype=int
        )
        # mode indices for all negative m-modes
        self.negative_mode_indices = self.special_index_map_arr[
            self.l_arr_no_mask,
            -self.m_arr_no_mask,
            self.k_arr_no_mask,
            self.n_arr_no_mask,
        ]

    def get_mode_indices(
            self,
            specific_modes: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        
        if specific_modes is None: # if the user has specified modes
            mode_indices = self.mode_indices.copy()
        else:
            specific_modes_arr = self.xp.asarray(specific_modes)

            if specific_modes_arr.ndim == 1:
                mode_indices = specific_modes_arr.copy()
                # Identify requested negative mkn modes, the conjugate relation must be applied at the end
                negative_mode_mask = mode_indices >= self.num_teuk_modes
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
    
class AmplitudeLMKNAPEXBase(AmplitudeLMKNBase):
    """
    Base class used for amplitude modules that use (l, m, k, n) mode indices and (a, p, e, xI) parameters.

    The loaded amplitudes are assumed to be Teukolsky amplitudes that correspond to the given 
    (l, m, k, n) modes for:
        - l in [2, lmax]
        - m in [0, l]
        - k in [-kmax, kmax]
        - n in [-nmax, nmax]
    and are functions of the parameters:
        a: Dimensionless spin parameter of MBH.
        p: Dimensionless semi-latus rectum.
        e: Eccentricity.
        xI: Cosine of orbital inclination.
    
    By default, this class assumes that the amplitudes are computed for prograde orbits (a * xI >= 0). If the user
    provides parameters for retrograde orbits (a * xI < 0), the class will transform the parameters and modes to the
    equivalent prograde configuration using the symmetry relations.
    """
    def __init__(
        self, 
        lmax: int = 10, 
        kmax: int = 0, 
        nmax: int = 0, 
        force_backend: BackendLike = None
    ):
        AmplitudeLMKNBase.__init__(self, lmax=lmax, kmax=kmax, nmax=nmax, force_backend=force_backend)

    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,xI). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        raise NotImplementedError("_evaluate_amplitudes must be implemented in child class.")
    
    def _transform_to_positive_xI(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            specific_modes_arr: Optional[xp_ndarray] = None
        ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming modes and parameters to the equivalent set with positive xI.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, xI, prefactors, modes, and mode indices.
        """
        assert self.xp.all(a * xI <= 0.0) or self.xp.all(
            a * xI >= 0.0
        )  # either all prograde or all retrograde

        # symmetry of flipping the sign of the spin to keep xI positive
        if self.xp.all(xI < 0.0):
            m_mode_sign = -1
        else:
            m_mode_sign = 1

        xI_in = self.xp.ones_like(p) * xI

        signed_spin = a * xI_in
        a_in = self.xp.ones(p.size) * signed_spin
        xI_in = self.xp.abs(xI_in)
        
        if specific_modes_arr is None:
            # Generate all of the m >= 0 modes
            specific_modes_arr = self.xp.asarray([self.l_arr_no_mask,
                                  self.m_arr_no_mask,
                                  self.k_arr_no_mask,
                                  self.n_arr_no_mask]).T
            
        assert specific_modes_arr.ndim == 2, "specific_modes_arr must be a 2D array."
        assert specific_modes_arr.shape[1] == 4, "specific_modes_arr must have shape (num_modes, 4)."
            
        mode_indices = self.special_index_map_arr[
            specific_modes_arr[:, 0],
            m_mode_sign * specific_modes_arr[:, 1],
            specific_modes_arr[:, 2],
            specific_modes_arr[:, 3],
        ]
        if self.xp.any(mode_indices == -1):
            failed_mode = specific_modes_arr[
                self.xp.where(mode_indices == -1)[0][0]
            ]
            raise ValueError(
                f"Could not find mode index ({failed_mode})."
            )
        negative_m_mask = (m_mode_sign * specific_modes_arr[:, 1] < 0) # pick out negative m modes

        prefactors = self.xp.ones(mode_indices.shape[0], dtype=self.xp.complex128)
        
         # factor of (-1)^l for (m, a, xI) -> (-m, -a, -xI) when xI<0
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

        return a_in, p, e, xI_in, prefactors, specific_modes_arr, mode_indices, negative_m_mask
    
    def _adjust_parameters_and_mode_indices(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            specific_modes_arr: Optional[xp_ndarray] = None
        ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive xI, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, xI, prefactors, modes, mode indices, and conjugate mask.
        """
        return self._transform_to_positive_xI(a, p, e, xI, specific_modes_arr)
        
    def get_parameters(
        self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, xI) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, xI) arrays.
        """
        a = parameters.get("a")
        p = parameters.get("p")
        e = parameters.get("e")
        xI = parameters.get("xI")

        return (a, p, e, xI)


    def get_amplitudes_apex(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            specific_modes: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Generate Teukolsky amplitudes for a given set of parameters (a,p,e,x).

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.
        
        Returns:
            An :class:`few.amplitude.AmplitudeResult` object holding the calculated mode amplitudes and metadata.
        """
        a = self.xp.atleast_1d(a)
        p = self.xp.atleast_1d(p)
        e = self.xp.atleast_1d(e)
        xI = self.xp.atleast_1d(xI)

        lengths = [len(arr) for arr in (a, p, e, xI)]
        non_one_lengths = {
            l for l in lengths if l > 1
        }  # Collect lengths greater than 1

        assert len(non_one_lengths) <= 1, (
            f"Arrays must be length one or, if larger, have the same length. Found lengths: {lengths}"
        )

        if isinstance(specific_modes, list):
            specific_modes = self.xp.asarray(specific_modes)

        a, p, e, xI, prefactors, modes, mode_indices, conjugate_mask = self._adjust_parameters_and_mode_indices(
            a, p, e, xI, specific_modes_arr=specific_modes
        )

        amps = self._evaluate_amplitudes(a, p, e, xI, mode_indices=mode_indices)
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
        Generate Teukolsky amplitudes for a given set of parameters.

        Args:
            parameters: Dictionary containing the orbital parameters 'a', 'p', 'e', and 'xI'.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            An :class:`few.amplitude.AmplitudeResult` object holding the calculated mode amplitudes and metadata.
        """
        # Because this is the APEX class, we default to an (a, p, e, xI) parametrization
        apex = self.get_parameters(parameters)

        return self.get_amplitudes_apex(*apex, specific_modes=specific_modes)

    def __call__(
            self, 
            parameters: dict,
            *args, 
            specific_modes: Optional[Union[list, np.ndarray]] = None, 
            **kwargs
        ) -> AmplitudeResult:
        """Common call for Teukolsky amplitudes

        This function takes a time series of orbital parameters stored in a dict
        and returns the complex amplitude of all modes to adiabatic order at
        each step of that trajectory, stored in an :class:`few.amplitude.AmplitudeResult` object

        Args:
            parameters: Dictionary containing the orbital parameters, e.g., 'a', 'p', 'e', and 'xI'.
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