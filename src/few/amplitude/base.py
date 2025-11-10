from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from ..utils.baseclasses import ParallelModuleBase
from ..utils.baseclasses import xp_ndarray, BackendLike

class AmplitudeBase(ParallelModuleBase):
    r"""Base class used for amplitude modules.

    This class provides a common flexible interface to various amplitude
    implementations. Specific arguments to each amplitude module can be found
    with each associated module discussed below.
    """
    def __init__(self, force_backend: BackendLike = None):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

    @classmethod
    def get_amplitudes(self, *args, **kwargs):
        """Amplitude Generator

        @classmethod that requires a child class to have a get_amplitudes method.

        raises:
            NotImplementedError: The child class does not have this method.

        """
        raise NotImplementedError
    
    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

class AmplitudeLMKNBase(AmplitudeBase):
    r"""Base class used for amplitude modules that use (l, m, k, n) mode indices.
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

    l_arr_no_mask: xp_ndarray
    """1D Array of l values for each mode before masking."""
    m_arr_no_mask: xp_ndarray
    """1D Array of m values for each mode before masking."""
    k_arr_no_mask: xp_ndarray
    """1D Array of k values for each mode before masking."""
    n_arr_no_mask: xp_ndarray
    """1D Array of n values for each mode before masking."""

    m0mask: xp_ndarray
    """1D Array Mask for m != 0."""

    num_m_zero_up: int
    """Number of modes with m >= 0."""
    num_m0: int
    """Number of modes with m == 0."""
    num_m_1_up: int
    """Number of modes with m > 0."""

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
                sp_i = i - self.num_m_1_up

                self.index_map_m_negative[(l, -m, -k, -n)] = sp_i
                self.index_map_m_negative_arr[l, -m, -k, -n] = sp_i

                self.special_index_map[(l, -m, -k, -n)] = sp_i
                self.special_index_map_arr[l, -m, -k, -n] = sp_i
            else:
                self.index_map_m_negative[(l, 0, -k, -n)] = i
                self.index_map_m_negative_arr[l, 0, -k, -n] = i

        # TODO make this more efficient
        # mode indices for all positive m-modes
        self.mode_indexes = self.xp.linspace(
            0, self.num_teuk_modes - 1, self.num_teuk_modes, dtype=int
        )
        # mode indices for all negative m-modes
        self.negative_mode_indexes = self.xp.linspace(
            0, self.num_teuk_modes - 1, self.num_teuk_modes, dtype=int
        )
        for i, (l, m, k, n) in enumerate(
            zip(self.l_arr_no_mask, self.m_arr_no_mask, self.k_arr_no_mask, self.n_arr_no_mask)
        ):
            self.negative_mode_indexes[i] = self.special_index_map[
                (l.item(), -m.item(), k.item(), n.item())
            ]
        
# TODO: change this to only be named for equatorial orbits?
class AmplitudeLMKNAPEXBase(AmplitudeLMKNBase):
    def __init__(
        self, 
        lmax: int = 10, 
        kmax: int = 0, 
        nmax: int = 0, 
        force_backend: BackendLike = None
    ):
        AmplitudeLMKNBase.__init__(self, lmax=lmax, kmax=kmax, nmax=nmax, force_backend=force_backend)
    
    def transform_parameters(
        self,
        a: Union[float, xp_ndarray],
        p: Union[float, xp_ndarray],
        e: Union[float, xp_ndarray],
        xI: Union[float, xp_ndarray],
        specific_modes: Optional[xp_ndarray] = None
    ):
        if not isinstance(a, float):
            assert self.xp.all(a == a[0]), "All spins must be the same value."
        assert self.xp.all(a * xI <= 0.0) or self.xp.all(
            a * xI >= 0.0
        )  # either all prograde or all retrograde
        assert self.xp.all(self.xp.abs(xI) == 1.0)  # all equatorial

        # symmetry of flipping the sign of the spin to keep xI positive
        if self.xp.all(xI < 0.0):
            m_mode_sign = -1
        else:
            m_mode_sign = 1

        xI_in = self.xp.ones_like(p) * xI

        signed_spin = a * xI_in
        a_in = self.xp.ones(p.size) * signed_spin
        xI_in = self.xp.abs(xI_in)

        if specific_modes is None:
            specific_modes = self.xp.arange(self.num_teuk_modes)
        else:
            self.num_modes_eval = len(specific_modes)
            if isinstance(specific_modes, self.xp.ndarray):
                mode_indexes = specific_modes.copy()
                # Identify requested negative mkn modes, the conjugate relation must be applied at the end
                conj_mode_mask = mode_indexes >= self.num_teuk_modes
                mode_indexes[conj_mode_mask] = self.negative_mode_indexes[mode_indexes[conj_mode_mask] - self.num_m_1_up]

            elif isinstance(specific_modes, list):
                specific_modes_arr = self.xp.asarray(specific_modes)
                mode_indexes = self.special_index_map_arr[
                    specific_modes_arr[:, 0],
                    m_mode_sign * specific_modes_arr[:, 1],  # may need fix for array mode index input?
                    specific_modes_arr[:, 2],
                    specific_modes_arr[:, 3],
                ] # find locations of the modes in the special index map array
                if self.xp.any(mode_indexes == -1):
                    failed_mode = specific_modes_arr[
                        self.xp.where(mode_indexes == -1)[0][0]
                    ]
                    raise ValueError(
                        f"Could not find mode index ({failed_mode[0]},{failed_mode[1]},{failed_mode[2]},{failed_mode[3]})."
                    )
            else:
                mode_indexes = specific_modes

        return a_in, p, e, xI_in, specific_modes

    def __call__(
        self, 
        a: Union[float, np.ndarray],
        p: Union[float, np.ndarray],
        e: Union[float, np.ndarray],
        xI: Union[float, np.ndarray],
        *args, 
        specific_modes: Optional[Union[list, np.ndarray]] = None, 
        **kwargs
    ) -> Union[dict, np.ndarray]:
        """Common call for Teukolsky amplitudes

        This function takes the inputs the trajectory in :math:`(p,e)` as arrays
        and returns the complex amplitude of all modes to adiabatic order at
        each step of the trajectory.

        Args:
            a: Spin parameter of the black hole.
            p: Semilatus rectum of the orbit.
            e: Eccentricity of the orbit.
            xI: Cosine of the inclination angle of the orbit.
            *args: Added to create future flexibility when calling different
                amplitude modules. Transfers directly into get_amplitudes function.
            specific_modes: Either indices or mode index tuples of modes to be generated (optional; defaults to all modes).
            **kwargs (dict, placeholder): Added to create flexibility when calling different
                amplitude modules.

        Returns:
            If specific_modes is a list of tuples, returns a dictionary of complex mode amplitudes.
            Else, returns an array of complex mode amplitudes.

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

        # symmetry of flipping the sign of the spin to keep xI positive
        # CAREFUL for generic - sign flip during the trajectory? Or if the user asks many amplitudes not from trajectory.
        if self.xp.all(xI < 0.0):
            m_mode_sign = -1
        else:
            m_mode_sign = 1

        if specific_modes is not None: # if the user has specified modes
            self.num_modes_eval = len(specific_modes)
            if isinstance(specific_modes, self.xp.ndarray):
                mode_indexes = specific_modes.copy()
                # Identify requested negative mkn modes, the conjugate relation must be applied at the end
                conj_mode_mask = mode_indexes >= self.num_teuk_modes
                mode_indexes[conj_mode_mask] = self.negative_mode_indexes[mode_indexes[conj_mode_mask] - self.num_m_1_up]

            elif isinstance(specific_modes, list):
                specific_modes_arr = self.xp.asarray(specific_modes)
                mode_indexes = self.special_index_map_arr[
                    specific_modes_arr[:, 0],
                    m_mode_sign * specific_modes_arr[:, 1],  # may need fix for array mode index input?
                    specific_modes_arr[:, 2],
                    specific_modes_arr[:, 3],
                ] # find locations of the modes in the special index map array
                if self.xp.any(mode_indexes == -1):
                    failed_mode = specific_modes_arr[
                        self.xp.where(mode_indexes == -1)[0][0]
                    ]
                    raise ValueError(
                        f"Could not find mode index ({failed_mode[0]},{failed_mode[1]},{failed_mode[2]},{failed_mode[3]})."
                    )
            else:
                mode_indexes = specific_modes
        else: # if the user has not specified modes
            if m_mode_sign < 0: # check to see whether xI is negative
                mode_indexes = self.negative_mode_indexes # if so, use negative m-modes. Note this is defined in SphericalHarmonic base class
                conj_mode_mask = self.xp.ones_like(mode_indexes, dtype=bool) # Identify requested negative mkn modes

            else:
                mode_indexes = self.mode_indexes
                conj_mode_mask = self.xp.zeros_like(mode_indexes, dtype=bool) # Identify requested negative mkn modes
            self.num_modes_eval = self.num_teuk_modes

        
        return self.get_amplitudes(a, p, e, xI, *args, specific_modes=mode_indexes, **kwargs)

        # if not isinstance(specific_modes, list):
        #     # apply xI flip symmetry
        #     if m_mode_sign < 0:
        #         # this requires a sign flip of the m mode because the default is to return only m > 0 modes
        #         teuk_modes = self.xp.conj(teuk_modes)
        #     if self.xp.any(conj_mode_mask):
        #         # apply +/- m symmetry
        #         teuk_modes[:, conj_mode_mask] = (
        #             (-1) ** (self.l_arr + self.k_arr)[mode_indexes[conj_mode_mask]]
        #             * self.xp.conj(teuk_modes[:, conj_mode_mask])
        #         )
            
        #     teuk_modes_data.amplitudes = teuk_modes

        #     return teuk_modes_data

        # else:
        #     temp = {}
        #     for i, lmkn in enumerate(specific_modes):
        #         temp[lmkn] = teuk_modes[:, i]
        #         l, m, k, n = lmkn

        #         # apply xI flip symmetry
        #         if m_mode_sign < 0:
        #             temp[lmkn] = (-1) ** l * temp[lmkn]

        #         # apply +/- m symmetry
        #         if m_mode_sign * m < 0:
        #             temp[lmkn] = (-1) ** (l + k) * self.xp.conj(temp[lmkn])

        #     return temp
        
@dataclass
class AmplitudesData:
    parameters: dict
    modes: dict
    amplitudes: xp_ndarray
    which_frequency_modes: Optional[str] = "plus_m"
    minus_frequency_modes: Optional[dict] = None
    minus_frequency_mode_prefactors: Optional[xp_ndarray] = None
    minus_frequency_symmetry_operator: Optional[callable] = None 
    m0_mask: Optional[xp_ndarray] = None
    backend: Optional[BackendLike] = None

    """
    Data class to store amplitude data.
    
    Arguments:
        parameters: Dictionary of parameters used to generate the amplitudes.
        modes: Dictionary of mode indices.
        amplitudes: Array of complex amplitudes.
        which_frequency_modes: Designates which modes are included in amplitudes:
            - "all": both plus and minus frequency modes are included in amplitudes.
            - "plus_m": only plus m modes are included in amplitudes, i.e., m >= 0. This is the default.
            - "plus_frequency": only plus frequency modes are included in amplitudes. Therefore, when using indices (l,m,k,n), for m=0=k modes, only n >= 0 modes are included.
        minus_frequency_modes: Dictionary of mode indices that correspond to the minus frequency modes of the amplitudes (optional).
        minus_frequency_mode_prefactors: Array of prefactors associated with the minus frequency modes (optional).
        minus_frequency_symmetry_operator: Function that applies the minus frequency symmetry to the amplitudes before multiplying by the prefactors (optional). 
                                            By default, this is the complex conjugation operator.
        m0_mask: Mask for m=0 modes (optional).
        backend: Backend used for computations (optional).
    """

    def __post_init__(self):
        self.xp = self.backend.xp
        self.modes_arr = self.xp.array(list(self.modes.values()))
        
        # TODO: double check indexing of amplitudes and modes
        assert self.modes_arr.shape[0] == self.amplitudes.shape[0], "Conjugate modes and amplitudes must have the same length."
        assert self.which_frequency_modes in ["all", "plus_m", "plus_frequency"], "which_frequency_modes must be 'all', 'plus_m', or 'plus_frequency'."

        # TODO: double check indexing of amplitudes and modes
        if self.minus_frequency_modes is not None:
            self.minus_frequency_modes_arr = self.xp.array(list(self.minus_frequency_modes.values()))
            if self.minus_frequency_mode_prefactors is None:
                self.minus_frequency_mode_prefactors = self.xp.ones(self.minus_frequency_modes_arr.shape[0], dtype=self.amplitudes.dtype)

            assert self.minus_frequency_mode_prefactors is not None, "Minus frequency mode prefactors must be provided if minus frequency modes are provided."
            assert self.minus_frequency_modes_arr.shape[0] == self.amplitudes.shape[0], "Minus frequency modes and amplitudes must have the same length."
        else:
            self.minus_frequency_modes_arr = None

        if self.minus_frequency_symmetry_operator is not None:
            assert callable(self.minus_frequency_symmetry_operator), "Minus frequency symmetry operator must be a callable function."
        else:
            self.minus_frequency_symmetry_operator = self.xp.conj

        if self.m0_mask is not None:
            assert self.m0_mask.shape[0] == self.amplitudes.shape[0], "m=0 mask and amplitudes must have the same length."
        else:
            self.m0_mask = ( self.modes["m"] == 0 )

    @property
    def parameter_names(self) -> list:
        return list(self.parameters.keys())
    
    @property
    def mode_index_names(self) -> list:
        return list(self.modes.keys())

    @property
    def mode_dict(self) -> dict:
        out = {}
        for mode, amp in zip(self.modes_arr, self.amplitudes):
            out[mode] = amp
        return out
    
    def get(self, name: str) -> xp_ndarray | float:
        """
        Get a specific parameter.
        """
        if name in self.parameters:
            return self.parameters[name]
        elif name in self.modes:
            return self.modes[name]
        elif name == "amplitudes":
            return self.amplitudes
        elif name == "modes":
            return self.modes_arr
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
        return np.any( self.modes_arr == mode, axis=1 )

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
        return np.any( self.minus_frequency_modes_arr == mode, axis=1 )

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
                    store = self.xp.conj(self.amplitudes[conj_mask][0]) * self.minus_frequency_prefactor[conj_mask][0]
                else: # else this mode does not exist
                    store = self.xp.inf
            else: # else this mode does not exist
                store = self.xp.inf
        else:
            store = self.amplitudes[mask][0]

        return store

    def get_amplitudes(self, 
            modes: Union[list, xp_ndarray]
        ) -> Union[float, xp_ndarray]:
        """Get amplitude for specific mode.

        Args:
            modes: Mode index array, (e.g.,  [l, m, k, n]) or an array of mode indices (e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2]]).
        Returns:
            Amplitude for the specified modes.
        """
        modes = self.xp.asarray(modes)
        idx_num = modes.shape[-1]
        if idx_num != len(self.mode_index_names):
            raise ValueError(f"Mode indices must have {len(self.mode_index_names)} entries corresponding to {self.mode_index_names}, but has {idx_num} entries.")

        # if only searching for one mode
        if modes.ndim == 1:
            store = self._get_amplitude(modes)
            if store == 0.0:
                raise ValueError(f"Mode {self.mode_index_names} = {modes} not found.")
        # if searching for multiple modes
        elif modes.ndim == 2:
            store = np.zeros(len(modes), dtype=complex) + self.xp.inf
            for i in range(len(store)):
                store[i] = self._get_amplitude(modes[i])
            
            missing_modes_mask = self.xp.abs(store) == self.xp.inf
            if not self.xp.any(missing_modes_mask):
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
                self.get_minus_frequency_amplitudes()[~self.m0_mask]
            ))
        elif self.which_frequency_modes == "plus_frequency":
            return self.xp.concatenate((
                self.amplitudes,
                self.get_minus_frequency_amplitudes()
            ))
    
    def __call__(
            self, 
            modes: Union[list, xp_ndarray, str]
        ) -> Union[float, xp_ndarray]:
        if modes == "all":
            return self.get_all_amplitudes()
        elif isinstance(modes, str):
            raise ValueError("If modes is a string, it must be 'all'.")
        
        return self.get_amplitudes(modes)
