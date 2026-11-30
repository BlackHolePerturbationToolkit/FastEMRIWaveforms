from dataclasses import dataclass, field
from typing import Optional, Union
from cmath import exp

from ..core.modules import ParallelResultBase
from ..core.globals import get_backend
from ..core.modules import xp_ndarray


class Lazy:
    """A deferred value: ``fn(*args)``, evaluated when the result field holding it is first read.

    Result fields declared with :class:`LazyField` accept either a value or a `Lazy`; the latter
    is evaluated once, on first access, and replaced by its value. `fn` and `args` should be
    picklable (module-level functions and arrays) so that results stay picklable.
    """

    def __init__(self, fn, *args):
        self.fn = fn
        self.args = args

    def __call__(self):
        return self.fn(*self.args)


class LazyModeQuantity(Lazy):
    """A deferred per-mode array, ``fn(*args, modes)`` with `modes` a dict of per-mode index arrays
    (e.g. ``{"m": ..., "k": ..., "n": ...}``). :meth:`select` defers a subset of the modes, so a
    quantity is only ever computed for the modes that are kept."""

    def __init__(self, fn, args: tuple, modes: dict):
        super().__init__(fn, *args)
        self.modes = modes

    def __call__(self):
        return self.fn(*self.args, self.modes)

    def select(self, indices) -> "LazyModeQuantity":
        return LazyModeQuantity(
            self.fn, self.args, {key: value[indices] for key, value in self.modes.items()}
        )


class LazyField:
    """Data descriptor for a dataclass field that may be given as a :class:`Lazy` value."""

    def __set_name__(self, owner, name):
        self.key = "_lazy_" + name

    def __get__(self, obj, objtype=None):
        if obj is None:
            return None  # the field's class-level default
        value = obj.__dict__.get(self.key)
        if isinstance(value, Lazy):
            value = value()
            obj.__dict__[self.key] = value
        return value

    def __set__(self, obj, value):
        obj.__dict__[self.key] = value


def peek_lazy(obj, name: str):
    """The stored value of lazy field `name` of `obj`, without evaluating it if it is deferred."""
    return obj.__dict__.get("_lazy_" + name)


@dataclass
class AmplitudeResultBase:
    modes: dict
    """Dictionary of mode indices."""
    amplitudes: xp_ndarray
    """Array of complex amplitudes. Shape (number of time samples, number of modes)."""
    frame: str
    """Frame of the amplitude data. Must be either 'source' or 'detector'."""

@dataclass
class AmplitudeResultBaseOptional:
    mass_distance_amplitude_scale_factor: Optional[float] = None
    """Scale factor for the mass and distance of the amplitude data."""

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
    modes_arr: Optional[xp_ndarray] = field(default=None, repr=False)
    minus_frequency_modes_arr: Optional[xp_ndarray] = field(default=None, repr=False)

@dataclass
class AmplitudeResult(AmplitudeResultOptional, AmplitudeResultBaseOptional, ParallelResultBase, AmplitudeResultBase):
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
        modes_arr: `modes` as an array of shape (number of modes, number of mode indices)
            (optional; built from `modes` if not given).
        minus_frequency_modes_arr: `minus_frequency_modes` as such an array (optional; built
            from `minus_frequency_modes` if not given).
        mass_distance_amplitude_scale_factor: The scale factor, recorded whenever ``m1``, ``m2`` and
            ``distance`` are available (even if not applied); None if it could not be computed (optional).
        mode_frequencies: Frequencies of each mode at each time sample (optional). May be given as a
            :class:`LazyModeQuantity`, in which case they are computed when first read.
    """

    mode_frequencies = LazyField()

    def __post_init__(self):
        if self.backend is None:
            self.backend = get_backend('cpu')
        self.xp = self.backend.xp
        """Array module associated with the backend."""

        if self.modes_arr is None:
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
            if self.minus_frequency_modes_arr is None:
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
        for mode, amp in zip(self.modes_arr.tolist(), self.amplitudes.T):
            out[tuple(mode)] = amp

        if self.minus_frequency_modes_arr is not None:
            for mode, amp in zip(
                    self.minus_frequency_modes_arr.tolist(), 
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
    
    def get(self, name: str, default: xp_ndarray | float | None = None) -> xp_ndarray | float:
        """
        Get a specific parameter.
        """
        if name == "t":
            return self.t if self.t is not None else default
        elif name in self.modes:
            return self.modes[name]
        elif name == "amplitudes":
            return self.amplitudes
        elif name == "all amplitudes":
            return self.get_all_amplitudes()
        elif name == "modes":
            return self.modes_arr
        elif name == "all modes":
            return self.get_all_modes()
        elif default is not None:
            return default
        else:
            raise ValueError(f"Parameter {name} not found.")
    
    @property
    def _mode_index_map(self) -> dict:
        """Lazily-built map from a mode tuple (e.g. (l, m, k, n)) to (column index, is_minus_frequency).

        column index indexes into both `self.amplitudes`/`self.mode_frequencies` (for directly stored
        modes) and `self.minus_frequency_modes_arr` (for modes only reachable via the minus-frequency
        symmetry) since both are ordered/sized identically to the stored modes.
        """
        if not hasattr(self, "_mode_index_map_cache"):
            index_map = {
                tuple(mode): (i, False)
                for i, mode in enumerate(self.modes_arr.tolist())
            }
            if self.minus_frequency_modes_arr is not None:
                for i, mode in enumerate(self.minus_frequency_modes_arr.tolist()):
                    index_map.setdefault(tuple(mode), (i, True))
            self._mode_index_map_cache = index_map
        return self._mode_index_map_cache

    def _resolve_mode_indices(
            self,
            modes: Union[list, xp_ndarray]
        ) -> tuple[xp_ndarray, xp_ndarray, bool]:
        """Resolve mode tuples to column indices for indexing `self.amplitudes`/`self.mode_frequencies`.

        Args:
            modes: Mode index array, (e.g. [l, m, k, n]), or array of mode index arrays.
        Returns:
            Tuple of (indices, is_minus_frequency, was_1d).
        """
        modes = self.xp.asarray(modes)
        if modes.ndim not in (1, 2):
            raise ValueError("Modes must be a 1D or 2D list/array.")
        if modes.shape[-1] != len(self.mode_labels):
            raise ValueError(f"Mode indices must have {len(self.mode_labels)} entries corresponding to {self.mode_labels}, but has {modes.shape[-1]} entries.")

        was_1d = modes.ndim == 1
        modes_2d = modes[None, :] if was_1d else modes

        index_map = self._mode_index_map
        indices = []
        is_minus_frequency = []
        missing = []
        for key in modes_2d.tolist():
            entry = index_map.get(tuple(key))
            if entry is None:
                missing.append(key)
            else:
                indices.append(entry[0])
                is_minus_frequency.append(entry[1])

        if missing:
            raise ValueError(f"Mode {self.mode_labels} = {self.xp.asarray(missing)} not found.")

        indices = self.xp.asarray(indices)
        is_minus_frequency = self.xp.asarray(is_minus_frequency)
        return indices, is_minus_frequency, was_1d

    def get_amplitudes(self,
            modes: Optional[Union[list, xp_ndarray]] = None,
            apply_mass_distance_amplitude_scaling: Optional[bool] = False
        ) -> Union[float, xp_ndarray]:
        """Get amplitude for specific mode.

        Args:
            modes: Optional. If None, return amplitudes. Otherwise, mode index array, (e.g.,  [l, m, k, n]) or an array of mode indices (e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2]]).
        Returns:
            Amplitude for the specified modes.
        """
        if apply_mass_distance_amplitude_scaling and self.mass_distance_amplitude_scale_factor is None:
            raise ValueError("Mass-distance amplitude scaling requested, but no scale factor is available.")

        if modes is None:
            if apply_mass_distance_amplitude_scaling:
                return self.amplitudes * self.mass_distance_amplitude_scale_factor
            return self.amplitudes 

        indices, is_minus_frequency, was_1d = self._resolve_mode_indices(modes)

        store = self.amplitudes[:, indices].copy()
        if self.xp.any(is_minus_frequency):
            store[:, is_minus_frequency] = (
                self.minus_frequency_symmetry_operator(store[:, is_minus_frequency])
                * self.minus_frequency_mode_prefactors[indices[is_minus_frequency]]
            )
        if apply_mass_distance_amplitude_scaling:
            store *= self.mass_distance_amplitude_scale_factor

        return store[:, 0] if was_1d else store

    def get_mode_frequencies(self,
            modes: Optional[Union[list, xp_ndarray]] = None
        ) -> Union[float, xp_ndarray]:
        """Get mode frequency for specific mode.

        Args:
            modes: Optional. If None, return mode_frequencies. Otherwise, mode index array, (e.g.,  [l, m, k, n]) or an array of mode indices (e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2]]).
        Returns:
            Mode frequency for the specified modes.
        """
        if self.mode_frequencies is None:
            raise ValueError("Mode frequencies were not computed for this result.")
        if modes is None:
            return self.mode_frequencies

        indices, is_minus_frequency, was_1d = self._resolve_mode_indices(modes)

        store = self.mode_frequencies[:, indices].copy()
        store[:, is_minus_frequency] *= -1  # minus-frequency modes have the opposite sign

        return store[:, 0] if was_1d else store
    
    def get_minus_frequency_amplitudes(self, apply_mass_distance_amplitude_scaling: bool = False) -> xp_ndarray:
        """Get minus frequency amplitudes.

        Returns:
            Array of minus frequency amplitudes.
        """
        if self.minus_frequency_modes_arr is None:
            raise ValueError("No minus frequency modes available.")

        out = self.minus_frequency_symmetry_operator(self.amplitudes) * self.minus_frequency_mode_prefactors

        if apply_mass_distance_amplitude_scaling:
            if self.mass_distance_amplitude_scale_factor is None:
                raise ValueError("Mass-distance amplitude scaling requested, but no scale factor is available.")
            out *= self.mass_distance_amplitude_scale_factor
        return out
    
    def get_all_amplitudes(self, **kwargs) -> xp_ndarray:
        """Get all amplitudes.

        Returns:
            Array of all amplitudes.
        """

        if self.which_frequency_modes == "all" or self.minus_frequency_modes_arr is None:
            return self.get_amplitudes(**kwargs)
        elif self.which_frequency_modes == "plus_m":
            return self.xp.concatenate((
                self.get_amplitudes(**kwargs),
                self.get_minus_frequency_amplitudes(**kwargs)[:, ~self.m_zero_mask]
            ), axis = -1)
        elif self.which_frequency_modes == "plus_frequency":
            return self.xp.concatenate((
                self.get_amplitudes(**kwargs),
                self.get_minus_frequency_amplitudes(**kwargs)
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
            modes: Union[list, xp_ndarray, str],
            **kwargs
        ) -> Union[float, xp_ndarray]:
        if isinstance(modes, str) and modes == "all":
             return self.get_all_amplitudes(**kwargs)
        elif isinstance(modes, str):
            raise ValueError("If modes is a string, it must be 'all'.")
        
        return self.get_amplitudes(modes, **kwargs)

@dataclass
class ModeHarmonicResultBase:
    harmonics: xp_ndarray
    """Array of complex angular harmonics. Shape (number of modes, number of angles)."""

@dataclass
class ModeHarmonicResultBaseExtended:
    l_arr: xp_ndarray
    """Array of l mode indices. Shape (number of modes,)."""
    m_arr: xp_ndarray
    """Array of m mode indices. Shape (number of modes,)."""
    theta: Union[xp_ndarray, float]
    """Array of theta angles. Shape (number of angles,) or a single float."""
    phi: Union[xp_ndarray, float]
    """Array of phi angles. Shape (number of angles,) or a single float."""

    def get_angles(self) -> tuple:
        return self.theta, self.phi
        
    def get_modes(self) -> tuple:
        return self.l_arr, self.m_arr
    
@dataclass
class ModeHarmonicResultOptional:
    polarization_angle: Optional[float] = None
    """Polarization angle for a single viewing direction. Scalar float (or None)."""

    m_positive_mask: Optional[xp_ndarray] = None
    m_zero_mask: Optional[xp_ndarray] = None
    m_negative_mask: Optional[xp_ndarray] = None

@dataclass
class ModeHarmonicResultReduced(ModeHarmonicResultOptional, ModeHarmonicResultBase):
    def get_angular_harmonics(self, apply_polarization_angle: bool = False) -> xp_ndarray:
        if apply_polarization_angle and self.polarization_angle is not None:
            # polarization_angle is a scalar (single viewing direction); float() keeps the
            # rotation host-side and rejects a multi-element array with a clear error
            return self.harmonics * exp(-2j * float(self.polarization_angle))
        return self.harmonics

@dataclass
class ModeHarmonicResult(ModeHarmonicResultReduced, ModeHarmonicResultBaseExtended, ModeHarmonicResultBase):
    def __post_init__(self):
        if self.m_positive_mask is None:
            self.m_positive_mask = self.m_arr > 0
        if self.m_zero_mask is None:
            self.m_zero_mask = self.m_arr == 0
        if self.m_negative_mask is None:
            self.m_negative_mask = self.m_arr < 0

@dataclass
class ModeResultOptional:
    estimated_mode_snr: Optional[xp_ndarray] = None
    sort_by_snr_indices: Optional[xp_ndarray] = None
    selection_weights: Optional[xp_ndarray] = None

@dataclass
class ModeResult(ModeResultOptional, ModeHarmonicResultReduced, AmplitudeResult, ParallelResultBase, ModeHarmonicResultBase, AmplitudeResultBase):
    """
    Results from the ModeGenerator class. Contains the amplitudes, spherical harmonics, mode indices, and optionally
    the estimated SNR of each mode, the indices to sort modes by SNR, the selection weights for each mode, the mass-distance amplitude scaling factor,
    and the polarization information.

    Two per-mode complex weight arrays are carried, both laid out as
    ``[plus-m block | minus-m block]``: `harmonics` (harmonics combined with mode
    selection, for polarisations) and `selection_weights` (selection alone, for bare
    amplitudes; None means all-ones). Selection is encoded by zeroing entries, so
    neither array can be recovered from the other.

    `estimated_mode_snr` and `sort_by_snr_indices` may be deferred (:class:`Lazy`): when a fixed
    list of modes is used without a threshold, no selection needs them, so they are only computed
    if read.
    """

    estimated_mode_snr = LazyField()
    sort_by_snr_indices = LazyField()