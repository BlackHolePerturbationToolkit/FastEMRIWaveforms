from cmath import exp
from math import cos, sin
from typing import Union

import numpy as np

from ..core.jit import jit
from ..core.modules import xp_ndarray

I = 1j


def check_shape(*arrays: np.ndarray) -> None:
    """Check if all input arrays have the same shape.

    Args:
        *arrays: A variable number of numpy arrays to check.
    """
    if not all(arr.shape == arrays[0].shape for arr in arrays):
        raise ValueError("All input arrays must have the same shape.")


def check_array_flag(*arrays: np.ndarray) -> bool:
    """Check if all input arrays are numpy arrays.

    Args:
        *arrays: A variable number of inputs to check.
    """
    all_flag = all(isinstance(arr, np.ndarray) for arr in arrays)
    any_flag = any(isinstance(arr, np.ndarray) for arr in arrays)
    if not all_flag and any_flag:
        raise TypeError("All inputs must be numpy arrays or none.")
    return all_flag


def flatten_arrays(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Flatten all input arrays.

    Args:
        *arrays: A variable number of numpy arrays to flatten.

    Returns:
        A tuple of flattened numpy arrays.
    """
    return tuple(arr.flatten() for arr in arrays)


def shape_input_output(*arrays: np.ndarray, func: callable) -> tuple[np.ndarray, ...]:
    """Reshape output arrays to match the shape of the first input array.

    Args:
        *arrays: A variable number of numpy arrays to reshape.
        func: The function to apply to the arrays.
    """
    check_shape(*arrays)
    if arrays[0].ndim > 1:
        args_in = flatten_arrays(*arrays)
        psi_out = func(*args_in)
        return psi_out.reshape(arrays[0].shape)
    else:
        return func(*arrays)


@jit
def _observer_angles_to_source_angles_kernel(
    alpha: float, delta: float, thetazS: float, phizS: float
) -> tuple[float, float]:
    # sky location vector
    sdelta = np.sin(delta)
    cdelta = np.cos(delta)

    calpha = np.cos(alpha)
    salpha = np.sin(alpha)

    # spin vector
    cthzS = np.cos(thetazS)
    sthzS = np.sin(thetazS)

    cphizS = np.cos(phizS)
    sphizS = np.sin(phizS)

    # sky location vector
    R = np.array([cdelta * calpha, cdelta * salpha, sdelta])

    # spin vector
    S = np.array([sthzS * cphizS, sthzS * sphizS, cthzS])

    # get viewing angles
    phi = -np.pi / 2.0  # by definition of source frame

    theta = np.arccos(-np.dot(R, S))  # normalized vector

    return (theta, phi)


@jit
def _observer_angles_to_source_angles(
    alpha: np.ndarray, delta: np.ndarray, thetazS: np.ndarray, phizS: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    theta_phi_out = np.empty((len(alpha), 2))
    for i in range(len(alpha)):
        theta_phi_out[i] = _observer_angles_to_source_angles_kernel(
            alpha[i], delta[i], thetazS[i], phizS[i]
        )
    return theta_phi_out[:, 0], theta_phi_out[:, 1]


def observer_angles_to_source_angles(
    alpha: np.ndarray, delta: np.ndarray, thetazS: np.ndarray, phizS: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert observer frame angles to source frame angles.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (theta, phi) in the source frame.
    """
    array_flag = check_array_flag(alpha, delta, thetazS, phizS)
    if array_flag:
        check_shape(alpha, delta, thetazS, phizS)
        if alpha.ndim > 1:
            raise ValueError("Input arrays must be 1D or scalars.")
        return _observer_angles_to_source_angles(alpha, delta, thetazS, phizS)
    else:
        return _observer_angles_to_source_angles_kernel(alpha, delta, thetazS, phizS)


@jit
def _source_frame_wave_vectors_in_source_frame_basis_kernel(
    theta: float, phi: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the source frame.

    Args:
        theta: Polar angle.
        phi: Azimuthal angle.

    Returns:
        A tuple of (p, q, k) wave vectors in the source frame.
    """
    costh = cos(theta)
    sinth = sin(theta)
    cosphi = cos(phi)
    sinphi = sin(phi)

    k = np.array([sinth * cosphi, sinth * sinphi, costh])
    q = np.array([-sinphi, cosphi, 0])
    p = np.array(
        [costh * cosphi, costh * sinphi, -sinth]
    )  # np.cross(q, k) but simplified

    return p, q, k


@jit
def _source_frame_wave_vectors_in_source_frame_basis(
    theta: np.ndarray, phi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the source frame.

    Args:
        theta: Polar angle.
        phi: Azimuthal angle.
    Returns:
        A tuple of (p, q, k) wave vectors in the source frame.
    """
    vectors_out = np.empty((len(theta), 3, 3))
    for i in range(len(theta)):
        vectors_out[i] = _source_frame_wave_vectors_in_source_frame_basis_kernel(
            theta[i], phi[i]
        )
    return vectors_out[:, 0], vectors_out[:, 1], vectors_out[:, 2]


def source_frame_wave_vectors_in_source_frame_basis(
    theta: Union[np.ndarray, float], phi: Union[np.ndarray, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the source frame.

    Args:
        theta: Polar angle.
        phi: Azimuthal angle.
    Returns:
        A tuple of (p, q, k) wave vectors in the source frame.
    """
    array_flag = check_array_flag(theta, phi)
    if array_flag:
        check_shape(theta, phi)
        if theta.ndim > 1:
            raise ValueError("Input arrays must be 1D or scalars.")
        return _source_frame_wave_vectors_in_source_frame_basis(theta, phi)
    else:
        return _source_frame_wave_vectors_in_source_frame_basis_kernel(theta, phi)


@jit
def _observer_frame_wave_vectors_in_observer_frame_basis_kernel(
    alpha: float, delta: float, thetazS: float, phizS: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the observer frame.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (u, v, k) wave vectors in the observer frame.
    """

    cosd = cos(delta)
    sind = sin(delta)
    cosa = cos(alpha)
    sina = sin(alpha)

    k = np.array([-cosd * cosa, -cosd * sina, -sind])
    u = np.array([sina, -cosa, 0])
    v = np.array([-cosa * sind, -sina * sind, cosd])  # np.cross(k, u)

    return u, v, k


@jit
def _observer_frame_wave_vectors_in_observer_frame_basis(
    alpha: np.ndarray, delta: np.ndarray, thetazS: np.ndarray, phizS: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the observer frame.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (u, v, k) wave vectors in the observer frame.
    """
    vectors_out = np.empty((len(alpha), 3, 3))
    for i in range(len(alpha)):
        vectors_out[i] = _observer_frame_wave_vectors_in_observer_frame_basis_kernel(
            alpha[i], delta[i], thetazS[i], phizS[i]
        )
    return vectors_out[:, 0], vectors_out[:, 1], vectors_out[:, 2]


def observer_frame_wave_vectors_in_observer_frame_basis(
    alpha: Union[np.ndarray, float],
    delta: Union[np.ndarray, float],
    thetazS: Union[np.ndarray, float],
    phizS: Union[np.ndarray, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the observer frame.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (u, v, k) wave vectors in the observer frame.
    """
    array_flag = check_array_flag(alpha, delta, thetazS, phizS)
    if array_flag:
        check_shape(alpha, delta, thetazS, phizS)
        if alpha.ndim > 1:
            raise ValueError("Input arrays must be 1D or scalars.")
        return _observer_frame_wave_vectors_in_observer_frame_basis(
            alpha, delta, thetazS, phizS
        )
    else:
        return _observer_frame_wave_vectors_in_observer_frame_basis_kernel(
            alpha, delta, thetazS, phizS
        )


@jit
def _source_frame_wave_vectors_in_observer_frame_basis_kernel(
    alpha: float, delta: float, thetazS: float, phizS: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the observer frame.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (p, q, k) wave vectors in the observer frame.
    """
    u, v, k = _observer_frame_wave_vectors_in_observer_frame_basis_kernel(
        alpha, delta, thetazS, phizS
    )
    costh = cos(thetazS)
    sinth = sin(thetazS)
    cosphi = cos(phizS)
    sinphi = sin(phizS)

    zS = np.array([cosphi * sinth, sinphi * sinth, costh])

    q = np.cross(zS, k)
    q = q / np.linalg.norm(q)
    p = np.cross(q, k)

    return p, q, k


@jit
def _source_frame_wave_vectors_in_observer_frame_basis(
    alpha: np.ndarray, delta: np.ndarray, thetazS: np.ndarray, phizS: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the observer frame.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (p, q, k) wave vectors in the observer frame.
    """
    vectors_out = np.empty((len(alpha), 3, 3))
    for i in range(len(alpha)):
        vectors_out[i] = _source_frame_wave_vectors_in_observer_frame_basis_kernel(
            alpha[i], delta[i], thetazS[i], phizS[i]
        )
    return vectors_out[:, 0], vectors_out[:, 1], vectors_out[:, 2]


def source_frame_wave_vectors_in_observer_frame_basis(
    alpha: Union[np.ndarray, float],
    delta: Union[np.ndarray, float],
    thetazS: Union[np.ndarray, float],
    phizS: Union[np.ndarray, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the observer frame.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (p, q, k) wave vectors in the observer frame.
    """
    array_flag = check_array_flag(alpha, delta, thetazS, phizS)
    if array_flag:
        check_shape(alpha, delta, thetazS, phizS)
        if alpha.ndim > 1:
            raise ValueError("Input arrays must be 1D or scalars.")
        return _source_frame_wave_vectors_in_observer_frame_basis(
            alpha, delta, thetazS, phizS
        )
    else:
        return _source_frame_wave_vectors_in_observer_frame_basis_kernel(
            alpha, delta, thetazS, phizS
        )


@jit
def _source_and_observer_frame_wave_vectors_in_observer_frame_basis_kernel(
    alpha: float, delta: float, thetazS: float, phizS: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the observer frame.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (p, q, k, u, v) wave vectors in the observer frame.
    """
    u, v, k = _observer_frame_wave_vectors_in_observer_frame_basis_kernel(
        alpha, delta, thetazS, phizS
    )
    costh = cos(thetazS)
    sinth = sin(thetazS)
    cosphi = cos(phizS)
    sinphi = sin(phizS)

    zS = np.array([cosphi * sinth, sinphi * sinth, costh])

    q = np.cross(zS, k)
    q = q / np.linalg.norm(q)
    p = np.cross(q, k)

    return p, q, k, u, v


@jit
def _source_and_observer_frame_wave_vectors_in_observer_frame_basis(
    alpha: np.ndarray, delta: np.ndarray, thetazS: np.ndarray, phizS: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the observer frame.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (p, q, k, u, v) wave vectors in the observer frame.
    """
    vectors_out = np.empty((len(alpha), 5, 3))
    for i in range(len(alpha)):
        vectors_out[i] = (
            _source_and_observer_frame_wave_vectors_in_observer_frame_basis_kernel(
                alpha[i], delta[i], thetazS[i], phizS[i]
            )
        )
    return (
        vectors_out[:, 0],
        vectors_out[:, 1],
        vectors_out[:, 2],
        vectors_out[:, 3],
        vectors_out[:, 4],
    )


def source_and_observer_frame_wave_vectors_in_observer_frame_basis(
    alpha: Union[np.ndarray, float],
    delta: Union[np.ndarray, float],
    thetazS: Union[np.ndarray, float],
    phizS: Union[np.ndarray, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the wave vectors in the observer frame.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (p, q, k, u, v) wave vectors in the observer frame.
    """
    array_flag = check_array_flag(alpha, delta, thetazS, phizS)
    if array_flag:
        check_shape(alpha, delta, thetazS, phizS)
        if alpha.ndim > 1:
            raise ValueError("Input arrays must be 1D or scalars.")
        return _source_and_observer_frame_wave_vectors_in_observer_frame_basis(
            alpha, delta, thetazS, phizS
        )
    else:
        return _source_and_observer_frame_wave_vectors_in_observer_frame_basis_kernel(
            alpha, delta, thetazS, phizS
        )


@jit
def _polarization_angle_between_source_and_observer_frames_kernel(
    alpha: float, delta: float, thetazS: float, phizS: float
) -> tuple[float, float]:
    """Calculate the polarization angle between the source and observer frames.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        A tuple of (polarization_angle, phase_angle) in the observer frame.
    """

    p, q, k, u, v = (
        _source_and_observer_frame_wave_vectors_in_observer_frame_basis_kernel(
            alpha, delta, thetazS, phizS
        )
    )

    psi = np.arctan2(np.dot(p, v), np.dot(p, u))
    return psi


@jit
def _polarization_angle_between_source_and_observer_frames(
    alpha: np.ndarray, delta: np.ndarray, thetazS: np.ndarray, phizS: np.ndarray
) -> np.ndarray:
    """Calculate the polarization angle between the source and observer frames.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        Polarization angle in the observer frame.
    """
    psi = np.empty_like(alpha)
    for i in range(len(alpha)):
        psi[i] = _polarization_angle_between_source_and_observer_frames_kernel(
            alpha[i], delta[i], thetazS[i], phizS[i]
        )
    return psi


def polarization_angle_between_source_and_observer_frames(
    alpha: Union[np.ndarray, float],
    delta: Union[np.ndarray, float],
    thetazS: Union[np.ndarray, float],
    phizS: Union[np.ndarray, float],
) -> Union[np.ndarray, float]:
    """Calculate the polarization angle between the source and observer frames.

    Args:
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.
    Returns:
        Polarization angle in the observer frame.
    """

    array_flag = check_array_flag(alpha, delta, thetazS, phizS)
    if array_flag:
        return shape_input_output(
            alpha,
            delta,
            thetazS,
            phizS,
            func=_polarization_angle_between_source_and_observer_frames,
        )
    else:
        return _polarization_angle_between_source_and_observer_frames_kernel(
            alpha, delta, thetazS, phizS
        )


@jit
def _source_frame_to_observer_frame_strain_kernel(
    h: xp_ndarray, alpha: float, delta: float, thetazS: float, phizS: float
) -> xp_ndarray:
    """Transform strain from source frame to observer frame.

    Args:
        h: Strain in the source frame.
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        Strain in the observer frame.
    """
    psi = _polarization_angle_between_source_and_observer_frames_kernel(
        alpha, delta, thetazS, phizS
    )
    h_observer = h * exp(-2 * I * psi)
    return h_observer


def source_frame_to_observer_frame_strain(
    h: xp_ndarray, alpha: float, delta: float, thetazS: float, phizS: float
) -> xp_ndarray:
    """Transform strain from source frame to observer frame.

    Args:
        h: Strain in the source frame.
        alpha: Right ascension angle.
        delta: Declination angle.
        thetazS: Polar angle of the source frame z-axis.
        phizS: Azimuthal angle of the source frame z-axis.

    Returns:
        Strain in the observer frame.
    """
    return _source_frame_to_observer_frame_strain_kernel(
        h, alpha, delta, thetazS, phizS
    )
