# Function for ylm generation for FastEMRIWaveforms Packages

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from few.amplitude.library import ModeLibrary

# base classes
from ..core.modules import ParallelModuleBase, xp_ndarray
from ..numerics.harmonics import Wigner
from ..parameters.angles import AngleParameters, Frame
from ..parameters.frame import (
    _observer_angles_to_source_angles_kernel,
    _polarization_angle_between_source_and_observer_frames_kernel,
)
from .result import ModeHarmonicResult

I = 1j


def _host(arr) -> np.ndarray:
    return arr.get() if hasattr(arr, "get") else np.asarray(arr)


@dataclass
class SpecificModeHarmonics:
    """Bookkeeping of the harmonics of a fixed list of modes, laid out as
    ``[given modes | their m != 0 partners with (m, k, n) negated]``: the unique (l, m) pairs to
    evaluate and the map from them to that layout (host, as the harmonics are evaluated on the
    host and laid out there before a single copy to the device), and its l and m values
    (device)."""

    unique_l: np.ndarray
    unique_m: np.ndarray
    inverse: np.ndarray
    l_arr: xp_ndarray
    m_arr: xp_ndarray
    unit_harmonics: xp_ndarray
    """All-ones harmonics in the same layout, returned when sky averaging."""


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
            :class:`few.core.modules.ParallelModuleBase`.
    """

    def __init__(
        self,
        spin_weight: int = -2,
        include_minus_m: bool = False,
        lmax: int = 10,
        force_backend: Optional[str] = None,
        **kwargs: Optional[dict],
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
        to_device: bool = True,
    ) -> np.ndarray:
        """Call method for Ylms.

        This returns ylms based on requested :math:`(l,m)` values and viewing
        angles.

        args:
            l_in: :math:`l` values requested.
            m_in: :math:`m` values requested.
            theta: Polar viewing angle.
            phi: Azimuthal viewing angle.
            include_minus_m: If True, also return the m -> -m harmonics. Defaults to the value set
                at construction.
            to_device: If False, return the (host-evaluated) harmonics as a NumPy array rather
                than copying them to the backend's device.

        Returns:
            Complex array of Ylm values. If theta and phi are arrays, the returned array will have shape `theta.shape + l_in.shape` (or `theta.shape + 2*l_in.shape` if `include_minus_m=True`).
        """
        if include_minus_m is None:
            include_minus_m = self.include_minus_m

        if isinstance(l_in, int) or isinstance(m_in, int):
            assert isinstance(l_in, int) and isinstance(m_in, int)
            ylm_pos = self.wigner.sYlms_from_spherical_coordinates(
                self.spin_weight, np.array([l_in]), np.array([m_in]), theta, phi
            )[0]
            if include_minus_m:
                return ylm_pos, self.wigner.sYlms_from_spherical_coordinates(
                    self.spin_weight, np.array([l_in]), np.array([-m_in]), theta, phi
                )[0]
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
        ylms = self.wigner.sYlms_from_spherical_coordinates(
            self.spin_weight, l, m, theta, phi
        )
        return self.xp.asarray(ylms) if to_device else ylms


class ModeHarmonicGenerator(ParallelModuleBase):
    r"""Class for generating spherical harmonics for the waveform modes.

    This class generates the spherical harmonics based on a given set of mode values and viewing angles."""

    def __init__(
        self,
        mode_library: ModeLibrary,
        s: int = -2,
        generator: Optional[SpinWeightedSphericalHarmonics] = None,
        apply_polarization_angle: bool = False,
        force_backend: Optional[str] = None,
        **kwargs,
    ):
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

        # the harmonics are evaluated on the host, so keep host copies of the unique (l, m) of
        # the library rather than copying them from the device on every call
        self._unique_l_host = _host(self.mode_library.unique_l)
        self._unique_m_host = _host(self.mode_library.unique_m)
        self._inverse_lm_host = _host(self.mode_library.inverse_lm)
        # the harmonics of every mode when sky averaging (all ones)
        self._unit_harmonics = self.xp.ones(
            self._inverse_lm_host.size, dtype=self.xp.complex128
        )

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __getattr__(self, name):
        if not (name.startswith("__") and name.endswith("__")):
            mode_library = self.__dict__.get("mode_library")
            if mode_library is not None and hasattr(mode_library, name):
                return getattr(mode_library, name)
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    def _extract_source_angles(
        self,
        parameters: Union[dict, dataclass],
        override_angle_conventions: Optional[bool] = False,
    ) -> tuple:
        """Extract the source frame angle parameters from the given parameters.

        Args:
            parameters: A dictionary or dataclass containing the parameters for the spherical harmonics generation.

        Returns:
            A tuple containing the theta, phi, and polarization angle values.
        """
        frame, angles = self.angle_params.extract(
            parameters, override_angle_conventions=override_angle_conventions
        )
        if frame is Frame.SOURCE:
            return angles["theta"], angles["phi"], 0.0
        else:  # Frame.OBSERVER
            polarization_angle = (
                _polarization_angle_between_source_and_observer_frames_kernel(
                    angles["alpha"], angles["delta"], angles["thetazS"], angles["phizS"]
                )
            )
            return (
                *_observer_angles_to_source_angles_kernel(
                    angles["alpha"], angles["delta"], angles["thetazS"], angles["phizS"]
                ),
                polarization_angle,
            )

    def prepare_specific_modes(self, specific_modes) -> "SpecificModeHarmonics":
        """Do the per-call bookkeeping of a fixed list of modes (m >= 0) once: the result can be
        passed to :meth:`__call__` as `prepared` (with the same `specific_modes`)."""
        modes = _host(specific_modes).astype(np.int64)
        negative = modes[modes[:, 1] != 0].copy()
        # flip the sign of the m, k, n values for the negative m modes
        negative[:, 1:] *= -1
        full = np.concatenate([modes, negative], axis=0)
        indices = _host(
            self.mode_library.get_mode_indices(
                self.xp.asarray(full), shift_negative_m=True
            )
        )
        l_arr = _host(self.mode_library.l_arr)[indices]
        m_arr = _host(self.mode_library.m_arr)[indices]
        unique_lm, inverse = np.unique(
            np.stack([l_arr, m_arr], axis=1), axis=0, return_inverse=True
        )
        return SpecificModeHarmonics(
            unique_l=unique_lm[:, 0],
            unique_m=unique_lm[:, 1],
            inverse=inverse.reshape(-1),
            l_arr=self.xp.asarray(l_arr),
            m_arr=self.xp.asarray(m_arr),
            unit_harmonics=self.xp.ones(inverse.size, dtype=self.xp.complex128),
        )

    def __call__(
        self,
        parameters: Union[dict, dataclass],
        specific_modes: Optional[xp_ndarray] = None,
        override_angle_conventions: Optional[bool] = False,
        prepared: Optional["SpecificModeHarmonics"] = None,
        sky_average: bool = False,
    ) -> ModeHarmonicResult:
        """
        Call method for generating the spherical harmonics for the waveform modes.

        Args:
            parameters: A dictionary or dataclass containing the parameters for the spherical harmonics generation.
            specific_modes: Indices of modes to be generated. If None, all modes are generated. Can either be a list of mode tuples
                or a 2D array of mode values, e.g., [[l1, m1, k1, n1], [l2, m2, k2, n2], ...]. Defaults to None.
            override_angle_conventions: Optional bool to override the default source frame angle conventions. Defaults to False.
                Has no effect when source-frame angles are supplied (``psi = 0``).
            prepared: Bookkeeping of `specific_modes` from :meth:`prepare_specific_modes`. Only
                the harmonics of those modes are then evaluated, with no per-call index lookups.
            sky_average: If True, skip evaluating the harmonics and return all ones in their place
                (as the mode selector uses when sky averaging); the angles and polarization angle
                are still returned. Defaults to False.
        """
        theta, phi, polarization_angle = self._extract_source_angles(
            parameters, override_angle_conventions=override_angle_conventions
        )
        if prepared is not None:
            if sky_average:
                harmonics = prepared.unit_harmonics
            else:
                harmonics = self.xp.asarray(
                    self.generator(
                        prepared.unique_l,
                        prepared.unique_m,
                        theta,
                        phi,
                        to_device=False,
                    )[prepared.inverse]
                )
            return ModeHarmonicResult(
                harmonics=harmonics,
                l_arr=prepared.l_arr,
                m_arr=prepared.m_arr,
                theta=theta,
                phi=phi,
                polarization_angle=polarization_angle,
            )
        if sky_average:
            ylms = self._unit_harmonics
        else:
            # laid out on the host, then copied to the device once
            ylms = self.xp.asarray(
                self.generator(
                    self._unique_l_host,
                    self._unique_m_host,
                    theta,
                    phi,
                    to_device=False,
                )[self._inverse_lm_host]
            )

        # TODO: this is a bit inefficient since it generates all the ylms and then filters, but it is simpler to implement and
        # the number of modes is not huge, so should be fine for now. Can optimize later if needed.
        if specific_modes is not None:
            # accept lists / host arrays on any backend
            specific_modes = self.xp.asarray(specific_modes)
            specific_negative_m_modes = specific_modes.copy()

            # remove m == 0 modes
            m0_mode_mask = specific_negative_m_modes[:, 1] == 0
            specific_negative_m_modes = specific_negative_m_modes[~m0_mode_mask]

            # flip the sign of the m, k, n values for the negative m modes (note k and n are not used in the ylm generation, but we flip them for consistency)
            specific_negative_m_modes[:, 1:] *= -1
            specific_modes_full = self.xp.concatenate(
                [specific_modes, specific_negative_m_modes], axis=0
            )
            specific_mode_indices = self.mode_library.get_mode_indices(
                specific_modes_full, shift_negative_m=True
            )
            ylms = ylms[specific_mode_indices]
            l_arr = self.mode_library.l_arr[specific_mode_indices]
            m_arr = self.mode_library.m_arr[specific_mode_indices]
        else:
            l_arr = self.mode_library.l_arr
            m_arr = self.mode_library.m_arr

        ylm_result = ModeHarmonicResult(
            harmonics=ylms,
            l_arr=l_arr,
            m_arr=m_arr,
            theta=theta,
            phi=phi,
            polarization_angle=polarization_angle,
        )

        return ylm_result
