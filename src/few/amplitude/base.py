from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from ..constants import GPC_SI, MRSUN_SI
from ..core.globals import get_backend
from ..core.modules import (
    BackendLike,
    ParallelModuleBase,
    PicklesByReconstruction,
    xp_ndarray,
)
from ..parameters.base import ModelParameters
from ..parameters.containers import parameter_getter
from ..parameters.definitions import COMMON_DEFINITIONS
from ..parameters.symmetries import RetrogradeSpinFlip
from ..trajectory.result import TrajectoryResult
from .library import ModeBuilder, ModeLibrary
from .result import AmplitudeResult, LazyModeQuantity


@dataclass
class ModeLayout:
    """The mode half of a :class:`ModeTransformResult`: everything that depends only on the
    requested modes and the orbit orientation, not on the parameter values.

    - ``modes``: the requested modes, shape ``(num_modes, num_mode_labels)`` (e.g. l, m, k, n).
    - ``mode_indices``: indices selecting those modes' grids for evaluation.
    - ``prefactors``: per-mode complex factor applied to the evaluated amplitudes.
    - ``conjugate_mask``: per-mode boolean; where True the evaluated amplitude is conjugated.

    It is computed once per mode list and orientation when the caller supplies a cache (see
    ``mode_layout_cache`` in :meth:`AmplitudeBase.get_amplitudes_from_model_parameters`), so the
    host-side analysis below is done once and later calls need no device synchronisation:

    - ``trivial_prefactors``: whether every prefactor is 1 (the multiplication is skipped).
    - ``conjugate_columns``: integer indices of the conjugated modes, or None if there are none.
    - ``extras``: per-family derived data (e.g. the mode dictionaries of the result), filled in
      by the amplitude family on first use.
    """

    modes: xp_ndarray
    mode_indices: xp_ndarray
    prefactors: xp_ndarray
    conjugate_mask: xp_ndarray
    trivial_prefactors: Optional[bool] = None
    conjugate_columns: Optional[xp_ndarray] = None
    extras: Optional[dict] = None

    @property
    def is_finalised(self) -> bool:
        """Whether :meth:`finalise` has been called"""
        return self.trivial_prefactors is not None

    def finalise(self, xp) -> "ModeLayout":
        """Do the host-side analysis of the layout (one device synchronisation). Idempotent."""
        if not self.is_finalised:
            # int32, as the interpolation kernels take them, so no conversion is needed per call
            self.mode_indices = xp.asarray(self.mode_indices, dtype=xp.int32)
            prefactors, conjugate_mask = _to_host(self.prefactors, self.conjugate_mask)
            self.trivial_prefactors = bool(np.all(prefactors == 1))
            columns = np.flatnonzero(conjugate_mask)
            self.conjugate_columns = xp.asarray(columns) if columns.size else None
            self.extras = {}
        return self


@dataclass
class ModeTransformResult:
    """Result of mapping a requested configuration onto the grid's evaluation representation.

    A model may not store every mode/parameter it can produce: it evaluates a canonical set on
    its grid, then recovers the requested modes by symmetry (e.g. mapping retrograde orbits to
    positive ``x``, or negative-``m`` modes to positive ``m``). This bundles the outcome:

    - ``a, p, e, x``: the transformed parameters to actually evaluate on the grid.
    - ``modes``: the requested modes, shape ``(num_modes, num_mode_labels)`` (e.g. l, m, k, n).
    - ``mode_indices``: indices selecting those modes' grids for evaluation.
    - ``prefactors``: per-mode complex factor applied to the evaluated amplitudes.
    - ``conjugate_mask``: per-mode boolean; where True the evaluated amplitude is conjugated.
    - ``layout``: the :class:`ModeLayout` the mode fields come from, if available.
    """

    a: xp_ndarray
    p: xp_ndarray
    e: xp_ndarray
    x: xp_ndarray
    modes: xp_ndarray
    mode_indices: xp_ndarray
    prefactors: xp_ndarray
    conjugate_mask: xp_ndarray
    layout: Optional[ModeLayout] = None

    @classmethod
    def from_parts(cls, a, p, e, x, layout: ModeLayout) -> "ModeTransformResult":
        return cls(
            a=a,
            p=p,
            e=e,
            x=x,
            modes=layout.modes,
            mode_indices=layout.mode_indices,
            prefactors=layout.prefactors,
            conjugate_mask=layout.conjugate_mask,
            layout=layout,
        )


def _to_host(*arrays):
    return tuple(
        arr.get() if hasattr(arr, "get") else np.asarray(arr) for arr in arrays
    )


def _combine_mode_frequencies(xp, frequencies: list, modes: list) -> xp_ndarray:
    """``sum_i frequencies[i][:, None] * modes[i][None, :]``: the frequency of each mode at each
    time sample. The (host) frequencies are moved to the device of `xp`."""
    mode_frequencies = xp.zeros((len(frequencies[0]), len(modes[0])), dtype=xp.float64)
    for f_i, mode_i in zip(frequencies, modes):
        f_i, mode_i = xp.asarray(f_i), xp.asarray(mode_i)
        mode_frequencies += f_i[:, None] * mode_i[None, :]
    return mode_frequencies


def _lmkn_mode_frequencies(
    backend_name, source, phase_labels, mode_frequency_labels, modes
):
    """Mode frequencies of `modes` (dict of mode-number arrays) from `source`: a trajectory (the
    fundamental frequencies are the derivatives of its phases), a list of fundamental frequency
    arrays, or None (frequencies unavailable, returns None). Module-level so that deferred mode
    frequencies (:class:`~few.amplitude.result.LazyModeQuantity`) stay picklable."""
    if source is None:
        return None
    if isinstance(source, TrajectoryResult):
        frequencies = [
            source.get(lbl, order=1, default=0.0, cast_to_npoint_array=True)
            / (2 * np.pi)
            for lbl in phase_labels
        ]
    else:
        frequencies = source
    xp = get_backend(backend_name).xp
    return _combine_mode_frequencies(
        xp, frequencies, [modes[lbl] for lbl in mode_frequency_labels]
    )


class ModeTransform(ABC):
    """Encapsulates a mode/parameter symmetry used to map a requested ``(a, p, e, x)``
    configuration (and the modes requested for it) onto the equivalent configuration the
    model's grid actually stores (e.g. flipping retrograde orbits to positive ``x``, or vice
    versa keeping the signed spin as-is). Declared as a class attribute on the amplitude model
    that uses it.

    It works in two halves, so that the mode half can be computed once and reused:
    :meth:`reduce_parameters` maps the parameters and returns the orientation of the orbit (+1 or
    -1, shared by the whole input), and :meth:`transform_modes` maps the modes for an orientation.
    """

    @abstractmethod
    def reduce_parameters(self, xp, a, p, e, x) -> tuple:
        """Return the transformed ``(a, p, e, x)`` and the orientation (+1 or -1) of the input.
        `xp` is the array module of the parameters (NumPy when they are kept on the host)."""
        raise NotImplementedError

    @abstractmethod
    def transform_modes(
        self,
        xp,
        mode_library: ModeLibrary,
        specific_modes_arr: Optional[xp_ndarray],
        orientation: int,
    ) -> ModeLayout:
        """Return the :class:`ModeLayout` of the requested modes (all modes if None) for an input
        of the given orientation. `xp` is the array module of the model's backend."""
        raise NotImplementedError

    def apply(
        self,
        xp,
        mode_library: ModeLibrary,
        a: xp_ndarray,
        p: xp_ndarray,
        e: xp_ndarray,
        x: xp_ndarray,
        specific_modes_arr: Optional[xp_ndarray] = None,
    ) -> "ModeTransformResult":
        """Apply the symmetry, returning the transformed evaluation parameters plus the
        requested modes, their grid indices, per-mode prefactors and conjugate mask."""
        a, p, e, x, orientation = self.reduce_parameters(xp, a, p, e, x)
        layout = self.transform_modes(
            xp, mode_library, specific_modes_arr, orientation
        ).finalise(xp)
        return ModeTransformResult.from_parts(a, p, e, x, layout)

    @staticmethod
    def _check_modes(mode_library: ModeLibrary, specific_modes_arr):
        if specific_modes_arr is None:
            # all of the m >= 0 modes
            specific_modes_arr = mode_library.mode_arr_no_mask
        assert specific_modes_arr.ndim == 2, "specific_modes_arr must be a 2D array."
        assert specific_modes_arr.shape[1] == mode_library.num_mode_labels, (
            f"specific_modes_arr must have shape (num_modes, {mode_library.num_mode_labels})."
        )
        return specific_modes_arr


class PositiveInclinationModeTransform(ModeTransform):
    """Maps retrograde orbits (``x < 0``) to the equivalent positive-``x`` configuration. The
    parameter half is :class:`~few.parameters.symmetries.RetrogradeSpinFlip` (the same symmetry
    the model's domain declares); this class adds its action on the modes. The default for
    models whose grid assumes ``x > 0``.

    It implements the spin-flip symmetry of the eccentric equatorial family,

        ``A_lmkn(-a, -x) = conj(A_{l,m,-k,-n}(a, x)) = (-1)^(l + k) A_{l,-m,k,n}(a, x)``,

    so that a retrograde mode is ``A_lmkn(a, x) = conj(A_{l,m,-k,-n}(-a, |x|))``. In the code, the
    second form is applied: ``m`` is flipped with the factor ``(-1)^(l + k)``, and the
    negative-``m`` mode is then recovered from the stored ``(l, m, -k, -n)`` by the conjugation
    symmetry, contributing a second ``(-1)^(l + k)`` and the conjugate.

    Other families obey a different symmetry: for spherical orbits it is
    ``A_lmkn(-a, -x) = (-1)^m conj(A_{l,m,-k-2m,-n}(a, x))``, which moves even the ``k = 0``
    modes. This transform therefore refuses retrograde input for a mode library with polar
    modes (``k != 0``). The KerrSpherical model needs no spin flip: it restricts ``a >= 0`` and
    covers retrograde orbits with ``x < 0`` (:class:`SignedInclinationModeTransform`)."""

    symmetry = RetrogradeSpinFlip()

    def reduce_parameters(self, xp, a, p, e, x) -> tuple:
        a_in, p, e, x_in, s = self.symmetry.reduce(a, p, e, xp.ones_like(p) * x, xp=xp)
        a_in = xp.ones(p.size) * a_in

        # the mode relabelling is global, so the whole input must share one orientation
        flipped = s < 0
        num_flipped = int(flipped.sum())
        if num_flipped not in (0, flipped.size):
            raise ValueError(
                "Inputs must be all prograde (x > 0) or all retrograde (x < 0)."
            )
        return a_in, p, e, x_in, (-1 if num_flipped else 1)

    def transform_modes(
        self, xp, mode_library, specific_modes_arr, orientation
    ) -> ModeLayout:
        specific_modes_arr = self._check_modes(mode_library, specific_modes_arr)
        m_mode_sign = orientation

        if m_mode_sign < 0 and int(mode_library.maximum_mode_numbers[2]) != 0:
            raise NotImplementedError(
                "PositiveInclinationModeTransform implements the eccentric equatorial spin-flip "
                "symmetry, which does not hold for a mode library with polar (k != 0) modes."
            )

        # only m is flipped here: looking up a negative-m mode resolves it, by the conjugation
        # symmetry, to the stored (l, |m|, -k, -n)
        specific_modes_arr_transform = specific_modes_arr.copy()
        specific_modes_arr_transform[:, 1] *= m_mode_sign

        mode_indices = mode_library.get_mode_indices(specific_modes_arr_transform)
        negative_m_mask = specific_modes_arr_transform[:, 1] < 0

        prefactors = xp.ones(mode_indices.shape[0], dtype=xp.complex128)

        sign_mask = (specific_modes_arr[:, 0] + specific_modes_arr[:, 2]) % 2 == 1
        # (-1)^(l + k) from the spin flip (a, x) -> (-a, -x), which takes m -> -m
        if m_mode_sign < 0:
            prefactors[sign_mask] *= -1
        # (-1)^(l + k) from the conjugation symmetry (m, k, n) -> (-m, -k, -n), which also
        # conjugates these modes (conjugate_mask)
        prefactors[negative_m_mask & sign_mask] *= -1

        return ModeLayout(
            modes=specific_modes_arr,
            mode_indices=mode_indices,
            prefactors=prefactors,
            conjugate_mask=negative_m_mask,
        )


class SignedInclinationModeTransform(ModeTransform):
    """Keeps ``x`` signed: retrograde orbits are represented by negative ``x`` directly, with the
    spin left as given (these models require ``spin >= 0``), so no prograde flip is applied. Used
    by models whose grid already covers both prograde and retrograde orbits via the sign of
    ``x``."""

    def reduce_parameters(self, xp, a, p, e, x) -> tuple:
        return xp.ones(p.size) * a, p, e, xp.ones_like(p) * x, 1

    def transform_modes(
        self, xp, mode_library, specific_modes_arr, orientation
    ) -> ModeLayout:
        specific_modes_arr = self._check_modes(mode_library, specific_modes_arr)

        mode_indices = mode_library.get_mode_indices(specific_modes_arr)
        negative_m_mask = specific_modes_arr[:, 1] < 0

        prefactors = xp.ones(mode_indices.shape[0], dtype=xp.complex128)
        sign_mask = (specific_modes_arr[:, 0] + specific_modes_arr[:, 2]) % 2 == 1
        prefactors[negative_m_mask & sign_mask] *= -1

        return ModeLayout(
            modes=specific_modes_arr,
            mode_indices=mode_indices,
            prefactors=prefactors,
            conjugate_mask=negative_m_mask,
        )


class AmplitudeBase(PicklesByReconstruction, ABC, ParallelModuleBase):
    r"""Base class used for amplitude modules.

    This class provides a common flexible interface to various amplitude
    implementations. Specific arguments to each amplitude module can be found
    with each associated module discussed below.
    """

    mode_library: ModeLibrary
    """Mode library object containing the mode indices for the model. This is used to determine which modes to generate based on the input parameters and specific modes."""

    model_parameters: ModelParameters
    """The model parameters for this model: the single source of truth for which
    parameters the model declares, their ordering, defaults, implicit assumptions and bounds.
    """

    shareable: bool = False
    """Whether one instance may be shared by several waveform models, and called from several
    host threads at once. Set it to True only for a model that is read-only once constructed:
    computing amplitudes must not modify the instance (e.g. resize work buffers stored on it).
    Waveform models take shareable amplitude models from the process-wide module cache (see
    :mod:`few.core.sharing`), so their (often large) data is held once per process and device."""

    def __init__(
        self,
        mode_numbers: np.ndarray,
        mode_labels: list[str],
        model_parameters: ModelParameters,
        force_backend: BackendLike = None,
        require_mass_distance_amplitude_scaling: Optional[bool] = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)
        self.mode_library = ModeLibrary(
            mode_numbers=mode_numbers,
            mode_labels=mode_labels,
            force_backend=force_backend,
        )
        self.model_parameters = model_parameters
        self.require_mass_distance_amplitude_scaling = (
            require_mass_distance_amplitude_scaling
            if require_mass_distance_amplitude_scaling is not None
            else True
        )

    @property
    def parameter_labels(self) -> list[str]:
        """The labels of the parameters declared by this model, in model order."""
        return self.model_parameters.names

    @property
    def num_parameters(self) -> int:
        """The number of parameters declared by this model."""
        return len(self.parameter_labels)

    @property
    def default_parameters(self) -> dict[str, float]:
        """The declared parameters which have a default value, and those values."""
        return self.model_parameters.defaults

    @property
    def model_parameter_labels(self) -> list[str]:
        """The labels of the parameters which must be supplied by the user."""
        return self.model_parameters.required_names

    def _mass_distance_amplitude_scaling(
        self,
        parameters: Union[dict, TrajectoryResult],
        required: bool = False,
    ) -> Optional[float]:
        """Return the mass/distance amplitude scaling factor ``(m1 m2)/(m1+m2)/distance`` in SI units.

        Args:
            parameters: Dictionary or TrajectoryResult containing ``'m1'``, ``'m2'`` and ``'distance'``.
            required: If True, raise when any of the three keys is missing; otherwise return None.

        Returns:
            The scaling factor, or None if it cannot be computed and ``required`` is False.
        """
        get = parameter_getter(parameters)
        m1 = get("m1", None)
        m2 = get("m2", None)
        distance = get("distance", None)

        if m1 is None or m2 is None or distance is None:
            if required:
                raise ValueError(
                    "Parameters must contain 'm1', 'm2' and 'distance' to apply mass/distance amplitude scaling."
                )
            return None

        return (m1 * m2) / (m1 + m2) / distance * (MRSUN_SI / GPC_SI)  # SI units

    def _set_require_mass_distance_amplitude_scaling(
        self, value: Optional[bool]
    ) -> bool:
        return self.require_mass_distance_amplitude_scaling if value is None else value

    @staticmethod
    def _to_host(*arrays):
        """Bring arrays to the host (CPU) for host-only operations such as the coordinate maps,
        which run in NumPy. Accepts NumPy or CuPy arrays; returns a tuple of NumPy arrays."""
        return tuple(arr.get() if hasattr(arr, "get") else arr for arr in arrays)

    def __getattr__(self, name):
        if not (name.startswith("__") and name.endswith("__")):
            mode_library = self.__dict__.get("mode_library")
            if mode_library is not None and hasattr(mode_library, name):
                return getattr(mode_library, name)
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    @abstractmethod
    def get_model_parameters(self, parameters: dict) -> tuple:
        """Returns the parameters in the order specified by parameter_labels."""
        raise NotImplementedError

    output_frame: str = "source"
    """Frame the amplitudes are produced in ('source' or 'detector'). Most models are
    source-frame; override this class attribute for a detector-frame model."""

    evaluates_parameters_on_host: bool = False
    """Whether the model maps its evaluation parameters on the host (e.g. a NumPy coordinate map
    ahead of a GPU interpolation kernel). If True, the parameters are kept on the host until that
    map (bounds checks and symmetry reductions included) rather than being moved to the device
    and back."""

    @property
    def parameter_xp(self):
        """Array module of the evaluation parameters (see `evaluates_parameters_on_host`)."""
        return np if self.evaluates_parameters_on_host else self.xp

    def get_amplitudes_from_model_parameters(
        self,
        parameters: dict,
        specific_modes: Optional[Union[list, xp_ndarray]] = None,
        require_mass_distance_amplitude_scaling: Optional[bool] = None,
        mode_layout_cache: Optional[dict] = None,
    ) -> AmplitudeResult:
        """Template driving amplitude generation, shared by all amplitude families.

        The flow is fixed; each step is a hook resolved on the concrete model, so the two axes
        vary independently:

        - :meth:`get_model_parameters` / :meth:`_adjust_parameters_and_mode_indices` — the
          *parameter* concern (e.g. the ``(a, p, e, x)`` handling of
          :class:`AmplitudeLMKNPEXBase`).
        - :meth:`_apply_mode_symmetry` / :meth:`_assemble_result` — the *mode* concern (e.g. the
          ``(l, m, k, n)`` sign/conjugate rules of :class:`AmplitudeLMKNBase`).
        - :meth:`_evaluate_amplitudes` — the concrete interpolant.

        Args:
            mode_layout_cache: Optional dict owned by the caller, in which the mode bookkeeping
                (:class:`ModeLayout`) of `specific_modes` is kept between calls. Pass the same
                dict only with the same `specific_modes` (e.g. a mode generator passes one for its
                default modes).
        """
        require_mass_distance_amplitude_scaling = (
            self._set_require_mass_distance_amplitude_scaling(
                require_mass_distance_amplitude_scaling
            )
        )
        # record the factor whenever it can be computed, even if it is not applied
        mass_distance_amplitude_scale_factor = self._mass_distance_amplitude_scaling(
            parameters, required=require_mass_distance_amplitude_scaling
        )

        xp_params = self.parameter_xp
        eval_params = tuple(
            xp_params.atleast_1d(v) for v in self.get_model_parameters(parameters)
        )
        lengths = [len(v) for v in eval_params]
        non_one_lengths = {length for length in lengths if length > 1}
        assert len(non_one_lengths) <= 1, (
            f"Arrays must be length one or, if larger, have the same length. Found lengths: {lengths}"
        )

        if specific_modes is not None:
            # lists and host arrays are moved to the backend here
            specific_modes = self.xp.asarray(specific_modes)

        transform = self._adjust_parameters_and_mode_indices(
            *eval_params,
            specific_modes_arr=specific_modes,
            mode_layout_cache=mode_layout_cache,
        )

        amps = self._evaluate_amplitudes_from_transform(transform)
        amps = self._apply_mode_symmetry(amps, transform)

        return self._assemble_result(
            parameters,
            amps,
            transform,
            mass_distance_amplitude_scale_factor,
            specific_modes,
        )

    def _evaluate_amplitudes_from_transform(
        self, transform: "ModeTransformResult"
    ) -> xp_ndarray:
        """Evaluate the interpolant from a :class:`ModeTransformResult`. Owned by the parameter
        family (it reads the transform's evaluation parameters), keeping this template
        coordinate-agnostic."""
        raise NotImplementedError

    def _apply_mode_symmetry(
        self, amps: xp_ndarray, transform: "ModeTransformResult"
    ) -> xp_ndarray:
        """Apply the per-mode symmetry (prefactors + conjugation) recovered by the transform.
        Overridden per mode family; the default assumes none."""
        raise NotImplementedError

    def _assemble_result(
        self,
        parameters: Union[dict, TrajectoryResult],
        amps: xp_ndarray,
        transform: "ModeTransformResult",
        mass_distance_amplitude_scale_factor: Optional[float],
        specific_modes: Optional[xp_ndarray],
    ) -> AmplitudeResult:
        """Package evaluated amplitudes into an :class:`AmplitudeResult`. Mode-family specific
        (mode labels, minus-frequency bookkeeping, mode frequencies)."""
        raise NotImplementedError

    def get_amplitudes(
        self,
        parameters: Union[dict, TrajectoryResult],
        specific_modes: Optional[Union[list, xp_ndarray]] = None,
        require_mass_distance_amplitude_scaling: Optional[bool] = None,
        **kwargs,
    ) -> AmplitudeResult:
        """
        Generate complex waveform amplitudes for a given set of parameters.

        Args:
            parameters: Dictionary or TrajectoryResult object containing the orbital parameters 'a', 'p', 'e', and 'x'.
            specific_modes: Modes to be generated. If None, all modes are generated. Can either
                be a list of mode tuples or a 2D array of mode values, e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2], ...].
                Defualts to None.
            require_mass_distance_amplitude_scaling: Whether to compute the mass/distance amplitude scaling factor.
                If None, uses the value set on the instance (default True). Requires ``'m1'``, ``'m2'`` and ``'distance'`` in ``parameters``.
            **kwargs: Additional keyword arguments to be passed to the amplitude module.

        Returns:
            An :class:`few.amplitude.result.AmplitudeResult` object holding the calculated mode amplitudes and metadata.
        """
        require_mass_distance_amplitude_scaling = (
            self._set_require_mass_distance_amplitude_scaling(
                require_mass_distance_amplitude_scaling
            )
        )
        return self.get_amplitudes_from_model_parameters(
            parameters,
            specific_modes=specific_modes,
            require_mass_distance_amplitude_scaling=require_mass_distance_amplitude_scaling,
            **kwargs,
        )

    def __call__(
        self,
        parameters: Union[dict, TrajectoryResult],
        specific_modes: Optional[Union[list, np.ndarray]] = None,
        require_mass_distance_amplitude_scaling: Optional[bool] = None,
        **kwargs,
    ) -> AmplitudeResult:
        """Common call for complex waveform amplitudes

        This function takes a series of orbital parameters stored in a dict or TrajectoryResult object
        and returns the complex amplitude of all modes in the model at
        each step of that trajectory, stored in an :class:`few.amplitude.result.AmplitudeResult` object

        Args:
            parameters: Dictionary or TrajectoryResult object containing the orbital parameters, e.g., 'a', 'p', 'e', and 'x'.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either
                be a list of mode tuples or a 2D array of mode values, e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2], ...].
                Defualts to None.
            require_mass_distance_amplitude_scaling: Whether to compute the mass/distance amplitude scaling factor.
                If None, uses the value set on the instance (default True). Requires ``'m1'``, ``'m2'`` and ``'distance'`` in ``parameters``.
            **kwargs (dict, placeholder): Added to create flexibility when calling different
                amplitude modules.

        Returns:
            An :class:`few.amplitude.result.AmplitudeResult` object holding the calculated mode amplitudes and metadata.

        """
        return self.get_amplitudes(
            parameters,
            specific_modes=specific_modes,
            require_mass_distance_amplitude_scaling=require_mass_distance_amplitude_scaling,
            **kwargs,
        )


class AmplitudeLMKNBase(AmplitudeBase):
    """
    Base class used for amplitude modules that use (l, m, k, n) modes.
    """

    phase_labels: list[str] = ["Phi_phi", "Phi_theta", "Phi_r"]
    frequency_labels: list[str] = ["f_phi", "f_theta", "f_r"]
    mode_frequency_labels: list[str] = ["m", "k", "n"]

    def __init__(
        self,
        mode_numbers: np.ndarray,
        model_parameters: ModelParameters,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        AmplitudeBase.__init__(
            self,
            mode_numbers=mode_numbers,
            mode_labels=["l", *self.mode_frequency_labels],
            model_parameters=model_parameters,
            force_backend=force_backend,
            **kwargs,
        )

    def _evaluate_mode_frequencies(
        self,
        frequencies: list,
        modes: list,
    ) -> Optional[xp_ndarray]:
        """
        Subfunction for evaluating mode frequencies. This function can be implemented in child classes if the mode frequencies are needed for the amplitude calculation.

        Args:
            frequencies: The fundamental frequencies, one array (over time samples) per entry
                of `mode_frequency_labels`.
            modes: The mode numbers multiplying them, one array (over modes) per entry of
                `mode_frequency_labels`.

        Returns:
            Array of mode frequencies, shape (number of time samples, number of modes).
        """
        return _combine_mode_frequencies(self.xp, frequencies, modes)

    def _mode_frequency_source(self, parameters: Union[dict, TrajectoryResult]):
        """What the fundamental frequencies are computed from: the trajectory itself (they are
        derived from its phase splines only when needed), or a snapshot of the frequencies
        supplied in a dictionary; None if they are not available."""
        if isinstance(parameters, TrajectoryResult):
            return parameters
        frequencies = [parameters.get(lbl, None) for lbl in self.frequency_labels]
        if any(freq is None for freq in frequencies):
            return None  # frequencies not supplied; mode frequencies are unavailable
        return frequencies

    def get_mode_frequencies(
        self,
        parameters: Union[dict, TrajectoryResult],
        modes: dict,
    ):
        """Frequencies of `modes` (dict of mode-number arrays) at each sample of `parameters`, or
        None if the fundamental frequencies are not available."""
        return _lmkn_mode_frequencies(
            self.backend_name,
            self._mode_frequency_source(parameters),
            self.phase_labels,
            self.mode_frequency_labels,
            modes,
        )

    def _deferred_mode_frequencies(self, parameters, modes: dict) -> LazyModeQuantity:
        """Mode frequencies of `modes`, computed only if they are read; mode selection narrows
        them to the kept modes first (see :meth:`LazyModeQuantity.select`)."""
        return LazyModeQuantity(
            _lmkn_mode_frequencies,
            (
                self.backend_name,
                self._mode_frequency_source(parameters),
                self.phase_labels,
                self.mode_frequency_labels,
            ),
            {lbl: modes[lbl] for lbl in self.mode_frequency_labels},
        )

    def _apply_mode_symmetry(
        self, amps: xp_ndarray, transform: "ModeTransformResult"
    ) -> xp_ndarray:
        """Apply the ``(l, m, k, n)`` per-mode prefactors and conjugate the modes recovered by
        the negative-``m`` symmetry."""
        layout = transform.layout
        if layout is None:
            amps = amps * transform.prefactors[self.xp.newaxis, :]
            amps[:, transform.conjugate_mask] = self.xp.conj(
                amps[:, transform.conjugate_mask]
            )
            return amps

        layout.finalise(self.xp)
        if not layout.trivial_prefactors:
            amps *= layout.prefactors[self.xp.newaxis, :]
        if layout.conjugate_columns is not None:
            columns = layout.conjugate_columns
            amps[:, columns] = self.xp.conj(amps[:, columns])
        return amps

    def _mode_fields(self, transform: "ModeTransformResult") -> dict:
        """The mode fields of the result (keyword arguments of :class:`AmplitudeResult`): the
        mode dictionary, the minus-frequency mode dictionary and prefactors, and the array forms
        and masks derived from them. They depend only on the modes, so they are kept in the
        layout when it is reused between calls."""
        layout = transform.layout
        if layout is not None:
            layout.finalise(self.xp)
            if "lmkn_fields" in layout.extras:
                return layout.extras["lmkn_fields"]
        xp = self.xp
        modes = transform.modes
        modes_out = {
            key: modes[:, i] for i, key in enumerate(self.mode_library.mode_labels)
        }
        conj_modes_dict = {
            key: (1 if key == "l" else -1) * modes[:, i]
            for i, key in enumerate(self.mode_library.mode_labels)
        }
        # modes where the (-1)^(l+k) factor for (m,k,n) -> (-m,-k,-n) at m<0 is -1
        conj_mask = (modes_out["l"] + modes_out["k"]) % 2 == 1
        conj_phase = xp.where(conj_mask, -1.0 + 0.0j, 1.0 + 0.0j).astype(xp.complex128)
        modes_arr = xp.array(list(modes_out.values())).T
        fields = dict(
            modes=modes_out,
            modes_arr=modes_arr,
            l_arr=modes_arr[:, 0],
            m_arr=modes_arr[:, 1],
            m_zero_mask=modes_out["m"] == 0,
            minus_frequency_modes=conj_modes_dict,
            minus_frequency_modes_arr=xp.array(list(conj_modes_dict.values())).T,
            minus_frequency_mode_prefactors=conj_phase,
        )
        if layout is not None:
            layout.extras["lmkn_fields"] = fields
        return fields

    def _assemble_result(
        self,
        parameters: Union[dict, TrajectoryResult],
        amps: xp_ndarray,
        transform: "ModeTransformResult",
        mass_distance_amplitude_scale_factor: Optional[float],
        specific_modes: Optional[xp_ndarray],
    ) -> AmplitudeResult:
        """Package ``(l, m, k, n)`` amplitudes, including the minus-``m`` frequency bookkeeping
        (``(l, m, k, n) -> (l, -m, -k, -n)`` with the ``(-1)^(l+k)`` prefactor) and the mode
        frequencies."""
        mode_fields = self._mode_fields(transform)

        which_frequency_modes = "plus_m" if specific_modes is None else "all"

        t = parameters.get("t", None)
        mode_frequencies = self._deferred_mode_frequencies(
            parameters, mode_fields["modes"]
        )

        return AmplitudeResult(
            amplitudes=amps,
            frame=self.output_frame,
            t=t,
            mode_frequencies=mode_frequencies,
            which_frequency_modes=which_frequency_modes,
            mass_distance_amplitude_scale_factor=mass_distance_amplitude_scale_factor,
            backend=self.backend,
            **mode_fields,
        )


class AmplitudeLMKNPEXBase(AmplitudeLMKNBase):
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

    evaluation_labels: list[str] = ["chi1", "p", "e", "x"]
    """The model-parameter names this class evaluates on, in the order `_evaluate_amplitudes`
    expects them (spin is the canonical ``chi1``, passed as the ``a`` argument). Parameters the
    model does not declare are supplied from the implicit values held by its `model_parameters`."""

    mode_transform: "ModeTransform" = PositiveInclinationModeTransform()
    """The mode/parameter symmetry this model uses to map a requested configuration onto its
    grid's evaluation representation. Defaults to the prograde spin-flip symmetry (the common
    case); models whose grid represents retrograde orbits differently (e.g. KerrSpherical, via
    negative ``x``) override this with a different :class:`ModeTransform`."""

    def __init__(
        self,
        mode_numbers: np.ndarray,
        model_parameters: ModelParameters,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        AmplitudeLMKNBase.__init__(
            self,
            mode_numbers=mode_numbers,
            model_parameters=model_parameters,
            force_backend=force_backend,
            **kwargs,
        )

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
        raise NotImplementedError(
            "_evaluate_amplitudes must be implemented in child class."
        )

    def _evaluate_amplitudes_from_transform(
        self, transform: "ModeTransformResult"
    ) -> xp_ndarray:
        """Unpack the PEX evaluation parameters from the transform and evaluate the interpolant."""
        return self._evaluate_amplitudes(
            transform.a,
            transform.p,
            transform.e,
            transform.x,
            mode_indices=transform.mode_indices,
        )

    def _adjust_parameters_and_mode_indices(
        self,
        a: Union[float, xp_ndarray],
        p: Union[float, xp_ndarray],
        e: Union[float, xp_ndarray],
        x: Union[float, xp_ndarray],
        specific_modes_arr: Optional[xp_ndarray] = None,
        mode_layout_cache: Optional[dict] = None,
    ) -> "ModeTransformResult":
        """
        Transform parameters and mode indices as needed for evaluation (e.g. mapping retrograde
        orbits to the equivalent positive-``x`` configuration). Delegates to :attr:`mode_transform`,
        the mode/parameter symmetry this model declares.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated.
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.
            mode_layout_cache: Optional caller-owned dict keeping the mode layout of
                `specific_modes_arr` per orbit orientation between calls.

        Returns:
            Transformed a, p, e, x, prefactors, modes, mode indices, and conjugate mask.
        """
        a, p, e, x, orientation = self.mode_transform.reduce_parameters(
            self.parameter_xp, a, p, e, x
        )
        layout = (
            None if mode_layout_cache is None else mode_layout_cache.get(orientation)
        )
        if layout is None:
            layout = self.mode_transform.transform_modes(
                self.xp, self.mode_library, specific_modes_arr, orientation
            ).finalise(self.xp)
            if mode_layout_cache is not None:
                mode_layout_cache[orientation] = layout
        return ModeTransformResult.from_parts(a, p, e, x, layout)

    checks_domain_when_evaluating: bool = False
    """Whether the model runs the coupled domain test itself while evaluating, reusing the grid
    coordinates it computes anyway (see :meth:`GridRegionAmplitudeBase._grid_coordinates`). If
    True, :meth:`get_model_parameters` checks only the per-parameter bounds."""

    def get_model_parameters(
        self, parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, x) parameters from the input dictionary. May be useful to override in child classes.

        Defaults are filled in for absent parameters, parameters this model does not declare
        resolve to the value it implicitly assumes for them (raising if the user supplied a
        different value), and the resulting values are bounds-checked.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, x) arrays.
        """
        values = self.model_parameters.values_in_order(
            parameters, names=self.evaluation_labels
        )
        if self.evaluates_parameters_on_host:
            values = self._to_host(*values)
        named = dict(zip(self.evaluation_labels, values))
        self.model_parameters.check_bounds(
            named,
            xp=self.parameter_xp,
            domain=not self.checks_domain_when_evaluating,
        )
        # values tolerated just outside their bounds are moved onto them before evaluation
        named = self.model_parameters.normalise(named, xp=self.parameter_xp)
        return tuple(named[label] for label in self.evaluation_labels)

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
                    for label, max_num in zip(
                        self.mode_library.mode_labels,
                        self.mode_library.maximum_mode_numbers,
                    )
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


class GridRegionAmplitudeBase(AmplitudeLMKNPEXBase):
    """Base for two-region ("close" A / "far" B) grid-spline amplitude models.

    Hoists the shared construction boilerplate so a concrete model only declares its identity
    and how to load its interpolants. A subclass sets three class attributes:

    - ``model_parameters_class``: its :class:`~few.parameters.base.ModelParameters` class (built
      here with ``kind="amplitude"``).
    - ``default_filename``: the coefficients file used when the caller passes no ``filename``.
    - ``mode_builder_kwargs``: keyword arguments for :class:`ModeBuilder` (e.g.
      ``dict(lmax=10, nmax=55)``).

    and implements :meth:`_load_interpolants` (build the interpolants from the file, store any
    grid metadata, assert the mode counts) plus :meth:`_evaluate_amplitudes`.
    """

    model_parameters_class: type
    """The model-parameters class for this family, instantiated with ``kind='amplitude'``."""

    default_filename: str
    """Coefficients file used when no ``filename`` is supplied."""

    mode_builder_kwargs: dict
    """Keyword arguments passed to :class:`ModeBuilder` to enumerate this model's modes."""

    evaluates_parameters_on_host = True  # the coordinate maps run in NumPy
    checks_domain_when_evaluating = True  # see _grid_coordinates

    def __init__(
        self,
        filename: Optional[str] = None,
        downsample_Z: int = 1,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        from ..core.globals import get_file_manager

        mode_numbers = ModeBuilder()(**self.mode_builder_kwargs)
        self.num_modes = len(mode_numbers)

        AmplitudeLMKNPEXBase.__init__(
            self,
            mode_numbers=mode_numbers,
            model_parameters=self.model_parameters_class(kind="amplitude"),
            force_backend=force_backend,
            **kwargs,
        )

        self.filename = self.default_filename if filename is None else filename
        self.downsample_Z = downsample_Z
        self._load_interpolants(get_file_manager().get_file(self.filename))

    def _grid_coordinates(self, a, p, e, x) -> tuple:
        """The unit-cube grid coordinates ``(u, w, y, z)`` and the region-A mask of the points
        (all on the host), raising :class:`ValueError` if any point lies outside the domain.

        The forward map is the costly part of the domain test, so the test is run here on the
        coordinates the interpolants need anyway, rather than in :meth:`get_model_parameters`
        (see `checks_domain_when_evaluating`)."""
        return self.model_parameters.domain.checked_forward_map(
            *self._to_host(a, p, e, x)
        )

    def _evaluate_regions(
        self,
        region_mask: np.ndarray,
        coordinates: tuple,
        interpolants: tuple,
        mode_indices: Optional[xp_ndarray],
    ) -> xp_ndarray:
        """Evaluate each grid region's interpolant at the points in that region.

        Args:
            region_mask: Host boolean array, True for the points in region A.
            coordinates: Host arrays (one value per point) passed to the interpolants, in order.
            interpolants: The region A and region B interpolants.
            mode_indices: Grid indices of the modes to evaluate (all if None).

        Everything about the split is decided on the host, so on a GPU there is no
        synchronisation: the points are copied to the device in one transfer, and each region's
        results are written back by slice when its points are contiguous (the usual case: along
        an inspiral the close region A is the tail of the trajectory). Otherwise the points are
        ordered region by region and the results scattered back with integer indices (one more
        transfer, for the order), rather than with boolean masks, whose device-side indexing
        synchronises."""
        groups = [
            (interpolant, np.flatnonzero(select))
            for interpolant, select in zip(interpolants, (region_mask, ~region_mask))
        ]
        groups = [(interpolant, index) for interpolant, index in groups if index.size]
        xp = self.xp
        num_modes = self.num_modes if mode_indices is None else len(mode_indices)

        if not groups:
            return xp.zeros((0, num_modes), dtype=xp.complex128)
        if len(groups) == 1:
            # a single region: evaluate every point in place, nothing to scatter
            points = xp.asarray(np.stack(coordinates).astype(np.float64, copy=False))
            return groups[0][0](*points, grid_indices=mode_indices)

        amps = xp.empty(
            (region_mask.size, num_modes), dtype=xp.complex128
        )  # every row is set

        if all(index[-1] - index[0] + 1 == index.size for _, index in groups):
            # each region is a contiguous block of points: write the results back by slice
            points = xp.asarray(np.stack(coordinates).astype(np.float64, copy=False))
            for interpolant, index in groups:
                block = slice(int(index[0]), int(index[-1]) + 1)
                amps[block] = interpolant(*points[:, block], grid_indices=mode_indices)
            return amps

        order = np.concatenate([index for _, index in groups])
        points = xp.asarray(
            np.stack([c[order] for c in coordinates]).astype(np.float64, copy=False)
        )
        order = xp.asarray(order)
        start = 0
        for interpolant, index in groups:
            stop = start + index.size
            amps[order[start:stop]] = interpolant(
                *points[:, start:stop], grid_indices=mode_indices
            )
            start = stop
        return amps

    def _load_interpolants(self, file_path: str) -> None:
        """Build this model's interpolants from ``file_path``, store any grid metadata, and
        assert the loaded mode counts match ``self.num_modes``. Implemented per model."""
        raise NotImplementedError
