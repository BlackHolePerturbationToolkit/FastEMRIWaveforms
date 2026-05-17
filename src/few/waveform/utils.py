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
    h_plus: "xp_ndarray",
    hc: "xp_ndarray",
    qS: float,
    phiS: float,
    qK: float,
    phiK: float,
) -> tuple["xp_ndarray", "xp_ndarray"]:
    """Transform plus and cross polarisations from the source frame to the SSB frame.

    Parameters
    ----------
    h_plus: xp_ndarray
        The plus polarisation in the source frame.
    hc: xp_ndarray
        The cross polarisation in the source frame.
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
    tuple[xp_ndarray, xp_ndarray]
        The plus and cross polarisations in the SSB frame.
    """
    psi = polarisation_angle(qS, phiS, qK, phiK)

    c2psi = np.cos(2.0 * psi)
    s2psi = np.sin(2.0 * psi)

    # rotate
    FplusI = c2psi
    FcrosI = -s2psi
    FplusII = s2psi
    FcrosII = c2psi

    hp_new = FplusI * h_plus + FcrosI * hc
    hc_new = FplusII * h_plus + FcrosII * hc
    return hp_new, hc_new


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
