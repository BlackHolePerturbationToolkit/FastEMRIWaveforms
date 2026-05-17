from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..utils.baseclasses import xp_ndarray


def polarisation_angle(
    qS: float,
    phiS: float,
    qK: float,
    phiK: float,
) -> float:
    """Calculate the polarisation angle for a source given its position and the black hole spin orientation.

    For the FEW conventions, the polarisation angle is defined as `-atan2(up, down)`, where
    `up = cos(qS) * sin(qK) * cos(phiS - phiK) - cos(qK) * sin(qS)` and `down = sin(qK) * sin(phiS - phiK)`.


    Parameters
    ----------
    qS: float
        The polar angle of the source in the SSB frame.
    phiS: float
        The azimuthal angle of the source in the SSB frame.
    qK: float
        The polar angle of the black hole spin in the SSB frame.
    phiK: float
        The azimuthal angle of the black hole spin in the SSB frame.

    Returns
    -------
    float
        The polarisation angle in radians.
    """
    cqS = np.cos(qS)
    sqS = np.sin(qS)

    cqK = np.cos(qK)
    sqK = np.sin(qK)

    up_ldc = cqS * sqK * np.cos(phiS - phiK) - cqK * sqS
    dw_ldc = sqK * np.sin(phiS - phiK)
    return -np.arctan2(up_ldc, dw_ldc)


def to_SSB_frame(
    complex_strain: "xp_ndarray",
    qS: float,
    phiS: float,
    qK: float,
    phiK: float,
) -> "xp_ndarray":
    """Transform strain information from the source frame to the SSB frame.

       The strain information is assumed to be complex, of form `h = h_plus + i * h_cross`,
       and can be in either time or frequency domain. It can be in the form of mode amplitudes,
       modes / multipoles or the full (i.e., mode-summed) strain.
       Returns `h_SSB = h * exp(-2j * psi)`, where `psi` is the polarisation angle calculated
       from the source location and black hole spin orientation as in the `polarisation_angle` utility.

    Parameters:

    complex_strain: xp_ndarray
        The complex strain information in the source frame, of the form `h = h_plus + i * h_cross`.
        This can be in either time or frequency domain, and can be in the form of mode amplitudes,
        modes / multipoles or the full (i.e., mode-summed) strain.
    qS: float
        The polar angle of the source in the SSB frame.
    phiS: float
        The azimuthal angle of the source in the SSB frame.
    qK: float
        The polar angle of the black hole spin in the SSB frame.
    phiK: float
        The azimuthal angle of the black hole spin in the SSB frame.

    Returns
    -------
    xp_ndarray
        The complex strain in the SSB frame, of the same shape as the input `complex_strain`.
    """
    psi = polarisation_angle(qS, phiS, qK, phiK)
    return complex_strain * np.exp(-2j * psi)


def get_source_frame_viewing_angles(
    qS: float,
    phiS: float,
    qK: float,
    phiK: float,
) -> tuple[float, float]:
    """
    Calculate the viewing angles (theta, phi) in the source frame given the sky location and black hole spin orientation.

    Parameters
    ----------
    qS: float
        The polar angle of the source in the SSB frame.
    phiS: float
        The azimuthal angle of the source in the SSB frame.
    qK: float
        The polar angle of the black hole spin in the SSB frame.
    phiK: float
        The azimuthal angle of the black hole spin in the SSB frame.

    Returns
    -------
    tuple[float, float]
        The viewing angles (theta, phi) in the source frame, where theta is the polar angle and phi is the azimuthal angle.
        Note that by convention, the source frame is defined such that the azimuthal angle phi is `-pi/2`.
    """

    cqS = np.cos(qS)
    sqS = np.sin(qS)

    cphiS = np.cos(phiS)
    sphiS = np.sin(phiS)

    cqK = np.cos(qK)
    sqK = np.sin(qK)

    cphiK = np.cos(phiK)
    sphiK = np.sin(phiK)

    # sky location vector
    R = np.array([sqS * cphiS, sqS * sphiS, cqS])

    # spin vector
    S = np.array([sqK * cphiK, sqK * sphiK, cqK])

    # get viewing angles
    phi = -np.pi / 2.0  # by definition of source frame

    theta = np.arccos(-np.dot(R, S))  # normalized vector

    return (theta, phi)
