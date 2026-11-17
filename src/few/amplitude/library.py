# Mode-index bookkeeping for FastEMRIWaveforms amplitude models.

from typing import Optional, Union

import numpy as np

from ..core.modules import ParallelModuleBase, xp_ndarray, BackendLike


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
        # All bookkeeping is done on the host with numpy for efficiency
        mode_numbers = mode_numbers.get() if hasattr(mode_numbers, "get") else np.asarray(mode_numbers)
        assert mode_numbers.ndim == 2 and len(mode_labels) == mode_numbers.shape[1], \
            "Number of mode labels must match number of mode numbers."

        self.mode_labels = mode_labels
        modemax = np.abs(mode_numbers).max(axis=0)
        self.modemax = self.xp.asarray(modemax)
        self.lmax = int(modemax[0])
        self.mmax = int(modemax[1])
        self._maximum_mode_numbers = [int(v) for v in modemax]
        self.num_modes = self.num_stored_modes = len(mode_numbers)

        # 1D mask picking out the m == 0 modes (in the input ordering)
        m0mask = mode_numbers[:, 1] == 0
        self.m0mask = self.xp.asarray(m0mask)

        md = self._sort_modes_by_m(mode_numbers, m0mask)
        self._store_mode_counts(m0mask)
        mode_arr = self._expand_negative_m_modes(md, m0mask)
        self._find_unique_lm(mode_arr)

        # index of every stored (m >= 0) mode
        mode_indices = np.arange(self.num_stored_modes, dtype=int)
        self.mode_indices = self.xp.asarray(mode_indices)

        self._build_special_index_maps(md, modemax, mode_indices)

    # -- construction helpers (numpy in, backend arrays stored) ---------------

    def _sort_modes_by_m(self, mode_numbers: np.ndarray, m0mask: np.ndarray) -> np.ndarray:
        """Order modes as (m = 0, then m > 0) and store the un-expanded mode arrays.

        The input is required to already be in this order; the assert guards that.

        Returns:
            ``md``: the sorted mode numbers (numpy) transposed to (num_labels, num_modes).
        """
        idx = np.arange(self.num_stored_modes)
        m0sort = np.concatenate([idx[m0mask], idx[~m0mask]])
        self.m0sort = self.xp.asarray(m0sort)

        md = mode_numbers.T[:, m0sort].astype(np.int32)
        assert np.all(mode_numbers == md.T), \
            "Mode numbers must be sorted by m=0, m<0, m>0. Currently they are not."

        self.mode_arr_no_mask = self.xp.asarray(md.T)
        self.l_arr_no_mask = self.mode_arr_no_mask[:, 0]
        self.m_arr_no_mask = self.mode_arr_no_mask[:, 1]
        return md

    def _store_mode_counts(self, m0mask: np.ndarray):
        """Count modes with m >= 0, m == 0 and m > 0 (before -m expansion)."""
        self.num_m_zero_up = self.num_stored_modes
        self.num_m0 = int(m0mask.sum())
        self.num_m_1_up = self.num_m_zero_up - self.num_m0

    def _expand_negative_m_modes(self, md: np.ndarray, m0mask: np.ndarray) -> np.ndarray:
        """Append the (l, -m, -k, -n) block for every m > 0 mode -> full ``mode_arr``."""
        negative_block = md[:, ~m0mask].copy()
        negative_block[1:] *= -1
        mode_arr = np.concatenate([md, negative_block], axis=1).T

        self.mode_arr = self.xp.asarray(mode_arr)
        self.l_arr = self.mode_arr[:, 0]
        self.m_arr = self.mode_arr[:, 1]
        self.m_zero_up_mask = self.m_arr >= 0
        return mode_arr

    def _find_unique_lm(self, mode_arr: np.ndarray):
        """Unique (l, m) pairs and the inverse map that rebuilds the full mode list."""
        temp, inverse_lm = np.unique(mode_arr[:, :2], axis=0, return_inverse=True)

        self.inverse_lm = self.xp.asarray(inverse_lm.reshape(-1))
        self.unique_l = self.xp.asarray(temp[:, 0])
        self.unique_m = self.xp.asarray(temp[:, 1])
        self.num_unique_lm = len(temp)

    def _build_special_index_maps(self, md: np.ndarray, modemax: np.ndarray, mode_indices: np.ndarray):
        """Map every (l, m, k, n) tuple (incl. negative m) to the index of its m > 0 conjugate.

        Builds both the dense lookup ``special_index_map_arr`` and the dict ``special_index_map``,
        and records ``negative_mode_indices`` (where an expanded negative-m mode resolves to).
        """
        m_positive_mask = md[1] > 0

        # dense array sized for numpy's negative-index wraparound on m, k, n (index 1+);
        # l (index 0) is never negative
        shape = modemax.copy()
        shape[:1] += 1
        shape[1:] = shape[1:] * 2 + 1
        special_index_map_arr = np.full(tuple(int(v) for v in shape), -1, dtype=np.int32)

        # m >= 0 modes map to themselves
        special_index_map_arr[tuple(md)] = mode_indices
        # their negative-m conjugates map back to the same index
        negative_mode_arr = md.copy()
        negative_mode_arr[1:] *= -1
        special_index_map_arr[tuple(negative_mode_arr[:, m_positive_mask])] = \
            mode_indices[m_positive_mask]
        self.special_index_map_arr = self.xp.asarray(special_index_map_arr)

        # dict form (public API): mode tuple -> index of its m > 0 conjugate
        positive_keys = map(tuple, md.T.tolist())
        negative_keys = map(tuple, negative_mode_arr[:, m_positive_mask].T.tolist())
        self.special_index_map = dict(zip(positive_keys, mode_indices.tolist()))
        self.special_index_map.update(
            zip(negative_keys, mode_indices[m_positive_mask].tolist())
        )

        self.negative_mode_indices = self.xp.asarray(mode_indices[m_positive_mask])

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    # -- aliases (kept for backwards compatibility) -------------------------

    @property
    def m0_mask(self) -> xp_ndarray:
        """Alias for :attr:`m0mask`."""
        return self.m0mask

    @property
    def m_zero_mask(self) -> xp_ndarray:
        """Alias for :attr:`m0mask`."""
        return self.m0mask

    @property
    def m_zero_sort(self) -> xp_ndarray:
        """Alias for :attr:`m0sort`."""
        return self.m0sort

    @property
    def num_m_zero(self) -> int:
        """Alias for :attr:`num_m0`."""
        return self.num_m0

    @property
    def num_mode_labels(self) -> int:
        """Returns the number of mode labels for the model."""
        return len(self.mode_labels)

    @property
    def maximum_mode_numbers(self) -> list[int]:
        """Returns a list of the maximum mode numbers for each mode label."""
        return list(self._maximum_mode_numbers)
    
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


class ModeBuilder(ParallelModuleBase):
    """Class for building mode indices arrays and providing related utilities."""
    def __init__(self, force_backend = None):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(self, lmax = 2, kmax = 0, nmax = 0):
        """Builds the box of (l, m, k, n) mode indices for given lmax, kmax, and nmax. 
        The modes are ordered in the same way as the original data files for correct mode sorting."""
        md = np.array(
            [
                (l, m, k, n)
                for l in range(2, lmax + 1)
                for m in range(0, l + 1)
                for k in range(-kmax, kmax + 1)
                for n in range(-nmax, nmax + 1)
            ],
            dtype=np.int32,
        )

        # stable sort so that order is m=0, then m>0 (built on the host, transferred once)
        m0mask = md[:, 1] == 0
        md = np.concatenate([md[m0mask], md[~m0mask]], axis=0)
        return self.xp.asarray(md)
