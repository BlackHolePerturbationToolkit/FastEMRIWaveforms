# Function for ylm generation for FastEMRIWaveforms Packages

from typing import Optional, Union
from dataclasses import dataclass
from enum import Enum

import numpy as np

from few.amplitude.library import ModeLibrary
from ..utils.harmonic import Wigner
from ..utils.utility import parameter_getter

# base classes
from ..utils.baseclasses import ParallelModuleBase, xp_ndarray
from ..utils.numba import jit
from .result import ModeHarmonicResult
from ..utils.globals import get_logger
from ..utils.frame import (
    _observer_angles_to_source_angles_kernel,
    _polarization_angle_between_source_and_observer_frames_kernel
)

I = 1j

_MISSING = object()
"""Sentinel for absent parameter keys (distinguishes missing from a real None / 0.0)."""

class Frame(Enum):
    SOURCE = "source"
    OBSERVER = "observer"


class AngleParameters:
    def __init__(
        self,
        source_angles=("theta", "phi"),
        observer_angles=("alpha", "delta", "thetazS", "phizS"),
        defaults=None,          # {key: value} used when key absent
        locked=None,            # {key: convention_value} error if user supplies
    ):
        self.source_angles = tuple(source_angles)
        self.observer_angles = tuple(observer_angles)
        self.defaults = dict(defaults or {})
        self.locked = dict(locked or {})
        # locked keys imply a default too
        self.defaults.update({k: v for k, v in self.locked.items() if k not in self.defaults})

    def extract(self, params, override_angle_conventions=False):
        get = parameter_getter(params)

        present = lambda names: {n for n in names if get(n, _MISSING) is not _MISSING}
        src = present(self.source_angles)
        obs = present(self.observer_angles)

        supplied_locked = (src | obs) & self.locked.keys()
        # a supplied locked key that already equals the convention value is harmless;
        # only a *differing* value conflicts with the fixed convention.
        conflicting_locked = {k for k in supplied_locked if get(k, _MISSING) != self.locked[k]}

        # locked keys carry no frame signal (they would just be filled from the default)
        # unless a differing value was explicitly supplied, which still counts toward its
        # frame so a cross-frame conflict is caught.
        ignore = self.locked.keys() - conflicting_locked
        src_real = src - ignore
        obs_real = obs - ignore
        if src_real and obs_real:
            raise ValueError(f"Both frames: source={sorted(src_real)}, observer={sorted(obs_real)}")
        if not src_real and not obs_real:
            raise ValueError("No angle keys given")

        frame, names = (Frame.SOURCE, self.source_angles) if src_real else (Frame.OBSERVER, self.observer_angles)

        # enforce locked convention
        if conflicting_locked and not override_angle_conventions:
            raise ValueError(
                f"{sorted(conflicting_locked)} are convention-fixed "
                f"(={ {k: self.locked[k] for k in conflicting_locked} }); "
                "pass override_angle_conventions=True to set them."
            )
        if conflicting_locked:
            get_logger().warning(f"Overriding fixed angle convention for {sorted(conflicting_locked)}.")

        out = {}
        missing = []
        for n in names:
            v = get(n, _MISSING)
            if v is _MISSING:
                if n in self.defaults:
                    v = self.defaults[n]
                else:
                    missing.append(n)
                    continue
            out[n] = v
        if missing:
            raise ValueError(f"{frame.value} frame missing key(s): {missing}")
        return frame, out
    
class SpinWeightedSphericalHarmonics(ParallelModuleBase):
    r"""Spin-weighted Spherical Harmonics

    The class generates spin-weighted spherical harmonics,
    :math:`Y_{lm}(\Theta,\phi)`.

    args:
        spin_weight: The spin weight of the spherical harmonics. Default is -2.
        include_minus_m: Set True if only providing :math:`m\geq0`,
            it will return twice the number of requested modes with the second
            half as modes with :math:`m<0` for array inputs of :math:`l,m`. **Warning**: It will also duplicate
            the :math:`m=0` modes. Default is False.
        lmax: The maximum :math:`l` value to support. Default is 30. Note that the number of modes scales as :math:`\ell_\mathrm{max}^2`, so setting this too high may lead to long runtimes and large memory usage.
        **kwargs: Optional keyword arguments for the base class:
            :class:`few.utils.baseclasses.ParallelModuleBase`.
    """

    def __init__(self, 
        spin_weight: int = -2, 
        include_minus_m: bool = False, 
        lmax: int = 10, 
        force_backend: Optional[str] = None,
        **kwargs: Optional[dict]
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend, **kwargs)
        self.spin_weight = spin_weight
        self.include_minus_m = include_minus_m
        self.lmax = lmax
        self.lmin = max(abs(spin_weight), 0)
        self.wigner = Wigner(lmax, self.lmin)

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(
        self,
        l_in: Union[int, np.ndarray],
        m_in: Union[int, np.ndarray],
        theta: Union[float, np.ndarray],
        phi: Union[float, np.ndarray],
        include_minus_m: Optional[bool] = None,
    ) -> np.ndarray:
        """Call method for Ylms.

        This returns ylms based on requested :math:`(l,m)` values and viewing
        angles.

        args:
            l_in: :math:`l` values requested.
            m_in: :math:`m` values requested.
            theta: Polar viewing angle.
            phi: Azimuthal viewing angle.

        Returns:
            Complex array of Ylm values. If theta and phi are arrays, the returned array will have shape `theta.shape + l_in.shape` (or `theta.shape + 2*l_in.shape` if `include_minus_m=True`).
        """
        if include_minus_m is None:
            include_minus_m = self.include_minus_m

        if isinstance(l_in, int) or isinstance(m_in, int):
            assert isinstance(l_in, int) and isinstance(m_in, int)
            ylm_pos = self.wigner.sYlms_from_spherical_coordinates(self.spin_weight, np.array([l_in]), np.array([m_in]), theta, phi)[0]
            if include_minus_m:
                return ylm_pos, self.wigner.sYlms_from_spherical_coordinates(self.spin_weight, np.array([l_in]), np.array([-m_in]), theta, phi)[0]
            else:
                return ylm_pos

        # if assuming positive m, repeat entries for negative m
        # this will duplicate m = 0
        if include_minus_m:
            l = self.xp.zeros(2 * l_in.shape[0], dtype=int)
            m = self.xp.zeros(2 * l_in.shape[0], dtype=int)

            l[: l_in.shape[0]] = l_in
            l[l_in.shape[0] :] = l_in

            m[: l_in.shape[0]] = m_in
            m[l_in.shape[0] :] = -m_in

        # if not, just l_in, m_in
        else:
            l = l_in
            m = m_in

        # the function only works with CPU allocated arrays
        # if l and m are cupy arrays, turn into numpy arrays
        try:
            l = l.get()
            m = m.get()

        except AttributeError:
            pass

        # out = np.zeros(len(l), dtype=np.complex128)
        # get ylm arrays and cast back to cupy if using cupy/GPUs
        return self.xp.asarray(
            self.wigner.sYlms_from_spherical_coordinates(self.spin_weight, l, m, theta, phi)
        )
class ModeHarmonicGenerator(ParallelModuleBase):
    r"""Class for generating spherical harmonics for the waveform modes.

    This class generates the spherical harmonics based on a given set of mode values and viewing angles."""

    def __init__(self,
            mode_library: ModeLibrary,
            s: int = -2,
            generator: Optional[SpinWeightedSphericalHarmonics] = None,
            apply_polarization_angle: bool = False,
            force_backend: Optional[str] = None,
            **kwargs):

        ParallelModuleBase.__init__(self, force_backend=force_backend, **kwargs)

        self.mode_library = mode_library
        """ModeLibrary object containing the mode indices."""

        self.angle_params = AngleParameters(locked={"phi": -np.pi / 2})
        """AngleParameters object for extracting the source frame and observer frame angle parameters from the given parameters."""

        self.apply_polarization_angle = apply_polarization_angle
        """bool: Default for whether to rotate the harmonics by ``exp(-2j * psi)`` when observer-frame
        angles are supplied. Overridable per call."""

        if generator is not None:
            self.generator = generator
        else:
            self.generator = self.build_with_same_backend(
                SpinWeightedSphericalHarmonics,
                kwargs=dict(spin_weight=s, lmax=self.mode_library.lmax, **kwargs),
            )
        """SpinWeightedSphericalHarmonics object for generating the spherical harmonics based on the l and m values of the modes in the mode library."""

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __getattr__(self, name):
        # Only called when normal attribute lookup fails
        if hasattr(self.mode_library, name):
            return getattr(self.mode_library, name)
        raise AttributeError(f"'ModeHarmonicGenerator' has no attribute '{name}'")

    def _extract_source_angles(
            self, 
            parameters: Union[dict, dataclass],
            override_angle_conventions: Optional[bool] = False
        ) -> tuple:
        """Extract the source frame angle parameters from the given parameters.

        Args:
            parameters: A dictionary or dataclass containing the parameters for the spherical harmonics generation.

        Returns:
            A tuple containing the theta, phi, and polarization angle values.
        """
        frame, angles = self.angle_params.extract(parameters, override_angle_conventions=override_angle_conventions)
        if frame is Frame.SOURCE:
            return angles["theta"], angles["phi"], 0.0
        else:  # Frame.OBSERVER
            polarization_angle = _polarization_angle_between_source_and_observer_frames_kernel(
                angles["alpha"], angles["delta"], angles["thetazS"], angles["phizS"]
            )
            return (*_observer_angles_to_source_angles_kernel(angles["alpha"], angles["delta"], angles["thetazS"], angles["phizS"]), polarization_angle)

    def __call__(self,
            parameters: Union[dict, dataclass],
            specific_modes: Optional[xp_ndarray] = None,
            override_angle_conventions: Optional[bool] = False,
            apply_polarization_angle: Optional[bool] = None,
        ) -> ModeHarmonicResult:
        """
        Call method for generating the spherical harmonics for the waveform modes.

        Args:
            parameters: A dictionary or dataclass containing the parameters for the spherical harmonics generation.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either be a list of mode tuples
                or a 2D array of mode values, e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2], ...]. Defaults to None.
            override_angle_conventions: Optional bool to override the default source frame angle conventions. Defaults to False.
            apply_polarization_angle: Optional bool to rotate the harmonics by ``exp(-2j * psi)`` where ``psi`` is the
                polarization angle between the observer and source frames. If None, uses the instance default (False).
                Has no effect when source-frame angles are supplied (``psi = 0``).
        """
        if apply_polarization_angle is None:
            apply_polarization_angle = self.apply_polarization_angle

        theta, phi, polarization_angle = self._extract_source_angles(parameters, override_angle_conventions=override_angle_conventions)
        ylms = self.generator(self.mode_library.unique_l, self.mode_library.unique_m, theta, phi)[
                self.mode_library.inverse_lm
            ]

        # TODO: this is a bit inefficient since it generates all the ylms and then filters, but it is simpler to implement and 
        # the number of modes is not huge, so should be fine for now. Can optimize later if needed.
        if specific_modes is not None:
            specific_negative_m_modes = self.xp.asarray(specific_modes.copy())

            # remove m == 0 modes
            m0_mode_mask = specific_negative_m_modes[:, 1] == 0
            specific_negative_m_modes = specific_negative_m_modes[~m0_mode_mask]

            # flip the sign of the m, k, n values for the negative m modes (note k and n are not used in the ylm generation, but we flip them for consistency)
            specific_negative_m_modes[:, 1:] *= -1
            specific_modes_full = self.xp.concatenate([specific_modes, specific_negative_m_modes], axis=0)
            specific_mode_indices = self.mode_library.get_mode_indices(specific_modes_full, shift_negative_m=True)
            ylms = ylms[specific_mode_indices]
            l_arr = self.mode_library.l_arr[specific_mode_indices]
            m_arr = self.mode_library.m_arr[specific_mode_indices]
        else:
            l_arr = self.mode_library.l_arr
            m_arr = self.mode_library.m_arr

        applied_polarization_angle = bool(apply_polarization_angle) and polarization_angle is not None
        if applied_polarization_angle:
            ylms = ylms * self.xp.exp(-2j * polarization_angle)

        ylm_result = ModeHarmonicResult(
            harmonics = ylms,
            l_arr = l_arr,
            m_arr = m_arr,
            theta = theta,
            phi = phi,
            polarization = polarization_angle,
            applied_polarization_angle = applied_polarization_angle,
        )

        return ylm_result
class _UniformModes(ParallelModuleBase):
    """
    Dummy class to produce ones for all requested modes.
    """
    def __init__(self, **kwargs):
        ParallelModuleBase.__init__(self, **kwargs)

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(self, l_arr, m_arr, *args):
        assert l_arr.shape == m_arr.shape, "l_arr and m_arr must have the same shape."
        return self.xp.ones((l_arr.shape[0],), dtype=self.xp.complex128)
class UniformModeHarmonicGenerator(ModeHarmonicGenerator):
    r"""Uniform mode harmonic generator. Returns ones for all requested modes.

    It is useful for generating waveforms for multiple multipoles with the same parameters, as it avoids recalculating
    the harmonics for each multipole.
    """
    def __init__(self, mode_library: ModeLibrary, force_backend: Optional[str] = None, **kwargs):
        super().__init__(mode_library=mode_library, generator = _UniformModes(force_backend=force_backend, **kwargs), force_backend=force_backend, **kwargs)

    def _extract_source_angles(
            self,
            *args,
            **kwargs
        ) -> tuple:
        """Extract the source frame angle parameters from the given parameters.

        Dummy implementation for uniform mode harmonic generator, as it does not depend on angles.
        Returns ``(theta, phi, polarization_angle)`` all as ``None``.
        """
        return None, None, None

    def __getattr__(self, name):
        # Only called when normal attribute lookup fails
        if hasattr(self.mode_library, name):
            return getattr(self.mode_library, name)
        raise AttributeError(f"'UniformModeHarmonicGenerator' has no attribute '{name}'")
