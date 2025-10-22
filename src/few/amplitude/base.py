from typing import Optional, Union

import numpy as np

from ..utils.baseclasses import ParallelModuleBase
from ..utils.baseclasses import xp_ndarray, BackendLike

# class AmplitudeBase(ParallelModuleBase):
#     """Base class used for amplitude modules.

#     This class provides a common flexible interface to various amplitude
#     implementations. Specific arguments to each amplitude module can be found
#     with each associated module discussed below.
#     """

#     l_arr: xp_ndarray
#     """1D Array of :math:`l` mode indices."""
#     m_arr: xp_ndarray
#     """1D Array of :math:`m` mode indices."""
#     k_arr: xp_ndarray
#     """1D Array of :math:`k` mode indices."""
#     n_arr: xp_ndarray
#     """1D Array of :math:`n` mode indices."""

#     def __init__(
#         self,
#         l_arr: xp_ndarray,
#         m_arr: xp_ndarray,
#         k_arr: xp_ndarray,
#         n_arr: xp_ndarray,
#     ):
#         assert l_arr.shape == m_arr.shape == k_arr.shape == n_arr.shape, (
#             "Mode index arrays must have the same shape."
#         )
#         self.l_arr = l_arr
#         self.m_arr = m_arr
#         self.k_arr = k_arr
#         self.n_arr = n_arr

#         self.num_teuk_modes = len(l_arr)
class AmplitudeBase(ParallelModuleBase):
    r"""Base class used for amplitude modules.

    This class provides a common flexible interface to various amplitude
    implementations. Specific arguments to each amplitude module can be found
    with each associated module discussed below.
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
        ParallelModuleBase.__init__(self, force_backend=force_backend)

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
        self.index_map = {}
        self.special_index_map = {}  # maps the minus m values to positive m
        self.index_map_arr = (
            self.xp.zeros(
                (self.lmax + 1, self.lmax * 2 + 1, self.kmax * 2 + 1, self.nmax * 2 + 1),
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
        for i, (l, m, k, n) in enumerate(zip(self.l_arr, self.m_arr, self.k_arr, self.n_arr)):
            try:
                l = l.item()
                m = m.item()
                k = k.item()
                n = n.item()

            except AttributeError:
                pass

            # regular index to mode tuple
            self.index_map[(l, m, k, n)] = i
            self.index_map_arr[l, m, k, n] = i
            # special map that gives m < 0 indices as m > 0 indices
            sp_i = i if i < self.num_modes else i - self.num_m_1_up

            if m >= 0:
                self.special_index_map[(l, m, k, n)] = sp_i
                self.special_index_map_arr[l, m, k, n] = sp_i
            else:
                self.special_index_map[(l, m, -k, -n)] = sp_i
                self.special_index_map_arr[l, m, -k, -n] = sp_i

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

        
        teuk_modes = self.get_amplitudes(a, p, e, xI, *args, specific_modes=mode_indexes, **kwargs)

        if not isinstance(specific_modes, list):
            # apply xI flip symmetry
            if m_mode_sign < 0:
                # this requires a sign flip of the m mode because the default is to return only m > 0 modes
                teuk_modes = self.xp.conj(teuk_modes)
            if self.xp.any(conj_mode_mask):
                # apply +/- m symmetry
                teuk_modes[:, conj_mode_mask] = (
                    (-1) ** (self.l_arr + self.k_arr)[mode_indexes[conj_mode_mask]]
                    * self.xp.conj(teuk_modes[:, conj_mode_mask])
                )
            
            return teuk_modes

        else:
            temp = {}
            for i, lmkn in enumerate(specific_modes):
                temp[lmkn] = teuk_modes[:, i]
                l, m, k, n = lmkn

                # apply xI flip symmetry
                if m_mode_sign < 0:
                    temp[lmkn] = (-1) ** l * temp[lmkn]

                # apply +/- m symmetry
                if m_mode_sign * m < 0:
                    temp[lmkn] = (-1) ** (l + k) * self.xp.conj(temp[lmkn])

            return temp