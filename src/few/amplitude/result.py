from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from ..utils.baseclasses import ParallelResultBase
from ..utils.globals import get_backend
from ..utils.baseclasses import xp_ndarray

@dataclass
class AmplitudeResultBase:
    modes: dict
    amplitudes: xp_ndarray

@dataclass
class AmplitudeResultOptional:
    t: Optional[xp_ndarray] = None
    mode_frequencies: Optional[xp_ndarray] = None
    which_frequency_modes: Optional[str] = "plus_m"
    minus_frequency_modes: Optional[dict] = None
    minus_frequency_mode_prefactors: Optional[xp_ndarray] = None
    minus_frequency_symmetry_operator: Optional[callable] = None 
    m_zero_mask: Optional[xp_ndarray] = None
    l_arr: Optional[xp_ndarray] = None
    m_arr: Optional[xp_ndarray] = None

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
        m_zero_mask: Mask for m=0 modes (optional).
        l_arr: Array of l mode indices (optional).
        m_arr: Array of m mode indices (optional).
    """

    def __post_init__(self):
        if self.backend is None:
            self.backend = get_backend('cpu')
        self.xp = self.backend.xp
        """Array module associated with the backend."""

        self.modes_arr = self.xp.array(list(self.modes.values())).T
        """Array of mode indices. Shape (number of modes, number of mode indices). For example, if mode indices are (l,m,k,n), then shape is (number of modes, 4)."""
        
        if self.l_arr is None:
            self.l_arr = self.modes_arr[:, 0]
    
        if self.m_arr is None:
            self.m_arr = self.modes_arr[:, 1]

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

        if self.m_zero_mask is not None:
            assert self.m_zero_mask.shape[0] == self.amplitudes.shape[-1], "m=0 mask and amplitudes must have the same length."
        else:
            self.m_zero_mask = ( self.modes["m"] == 0 )
    
    @property
    def mode_labels(self) -> list:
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
        if idx_num != len(self.mode_labels):
            raise ValueError(f"Mode indices must have {len(self.mode_labels)} entries corresponding to {self.mode_labels}, but has {idx_num} entries.")

        # if only searching for one mode
        if modes.ndim == 1:
            store = self._get_amplitude(modes)
            if self.xp.all(store == 0.0):
                raise ValueError(f"Mode {self.mode_labels} = {modes} not found.")
        # if searching for multiple modes
        elif modes.ndim == 2:
            store = np.zeros((self.amplitudes.shape[0], len(modes)), dtype=self.amplitudes.dtype)
            for i in range(len(modes)):
                store[:, i] = self._get_amplitude(modes[i])

            missing_modes_mask = (self.xp.abs(store) == self.xp.inf)[0]
            if self.xp.any(missing_modes_mask):
                raise ValueError(f"Mode {self.mode_labels} = {modes[missing_modes_mask]} not found.")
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
                self.get_minus_frequency_amplitudes()[:, ~self.m_zero_mask]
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
                self.minus_frequency_modes_arr[~self.m_zero_mask]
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
    
@dataclass
class SphericalHarmonicResult:
    ylms: xp_ndarray
    l_arr: xp_ndarray
    m_arr: xp_ndarray
    theta: Union[xp_ndarray, float]
    phi: Union[xp_ndarray, float]
    m_positive_mask: Optional[xp_ndarray] = None
    m_zero_mask: Optional[xp_ndarray] = None
    m_negative_mask: Optional[xp_ndarray] = None

    def __post_init__(self):
        if self.m_positive_mask is None:
            self.m_positive_mask = self.m_arr > 0
        if self.m_zero_mask is None:
            self.m_zero_mask = self.m_arr == 0
        if self.m_negative_mask is None:
            self.m_negative_mask = self.m_arr < 0

    def get_harmonics(self) -> xp_ndarray:
        return self.ylms
    
    def get_angles(self) -> tuple:
        return self.theta_arr, self.phi_arr
    
    def get_modes(self) -> tuple:
        return self.l_arr, self.m_arr