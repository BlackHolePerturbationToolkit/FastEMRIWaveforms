from typing import Union

import numpy as np


def m1m2_to_muM(
    m1: Union[float, np.ndarray], m2: Union[float, np.ndarray]
) -> tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Convert the individual masses of a binary system to the reduced mass and total mass.
    Args:
        m1: Mass of the first body.
        m2: Mass of the second body.

    Returns:
        mu: Reduced mass.
        M: Total mass.
    """

    mu = m1 * m2 / (m1 + m2)
    M = m1 + m2
    return mu, M


def muM_to_m1m2(
    mu: Union[float, np.ndarray], M: Union[float, np.ndarray]
) -> tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Convert the reduced mass and total mass of a binary system to the individual masses, assuming m1 >= m2.
    Args:
        mu: Reduced mass.
        M: Total mass.

    Returns:
        m1: Mass of the first body.
        m2: Mass of the second body.
    """

    sqrdet = np.sqrt(1 - 4 * mu / M)
    m1 = M / 2 * (1 + sqrdet)
    m2 = M / 2 * (1 - sqrdet)
    return m1, m2


def chi_to_chit(
    chi1: Union[float, np.ndarray],
    chi2: Union[float, np.ndarray],
    nu: Union[float, np.ndarray],
) -> tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Convert the dimensionless spins ``chi_i = S_i / m_i^2`` to the reduced spins
    ``chit_i = S_i / (m_i M)``, with ``M = m1 + m2``.
    Args:
        chi1: Dimensionless spin of the primary.
        chi2: Dimensionless spin of the secondary.
        nu: Symmetric mass ratio.

    Returns:
        chit1: ``(m1 / M) * chi1``.
        chit2: ``(m2 / M) * chi2``.
    """

    sqrdet = np.sqrt(1.0 - 4.0 * nu)
    chit1 = chi1 / 2.0 * (1.0 + sqrdet)
    chit2 = chi2 / 2.0 * (1.0 - sqrdet)
    return chit1, chit2


def chit_to_chi(
    chit1: Union[float, np.ndarray],
    chit2: Union[float, np.ndarray],
    nu: Union[float, np.ndarray],
) -> tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Convert the reduced spins ``chit_i = S_i / (m_i M)`` back to the dimensionless spins
    ``chi_i = S_i / m_i^2``. The inverse of :func:`chi_to_chit`.
    Args:
        chit1: Reduced spin of the primary, ``(m1 / M) * chi1``.
        chit2: Reduced spin of the secondary, ``(m2 / M) * chi2``.
        nu: Symmetric mass ratio.

    Returns:
        chi1: Dimensionless spin of the primary.
        chi2: Dimensionless spin of the secondary.
    """

    sqrdet = np.sqrt(1.0 - 4.0 * nu)
    chi1 = 2.0 * chit1 / (1.0 + sqrdet)
    chi2 = 2.0 * chit2 / (1.0 - sqrdet)
    return chi1, chi2
