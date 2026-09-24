"""
Tools for converting between different parameterisations for orbital phases in Kerr spacetime.

Derived from the work of P. Lynch and O. Burke: https://github.com/Philip-Lynch/KerrOrbitalAngleConversion
Based upon their work presented in https://iopscience.iop.org/article/10.1088/1361-6382/adf02b
"""

from math import acos, asin, cos, floor, pi, sin, sqrt
from typing import TypeAlias

import numpy as np
from scipy.optimize import root

from ..utils.elliptic import (
    EllipE,
    EllipEinc,
    EllipF,
    EllipK,
    EllipPi,
    EllipPiinc,
    EllipPiincSqrt1MinusN,
    EllipPiSqrt1MinusN,
    Jacobi_am,
    Jacobi_sn,
)
from ..utils.numba import jit
from .geodesic import (
    _KerrGeoConstantsOfMotion_kernel_inner,
    _KerrGeoCoordinateFrequencies_kernel_inner,
    _KerrGeoPolarRoots,
    _KerrGeoRadialRoots,
)

Float64Arr: TypeAlias = np.ndarray[tuple[int], np.dtype[np.float64]]
"""Type alias for a 1D array of float64 values, used for type hinting in function signatures."""

@jit
def unsignedfmod(x, y):
    if x >= 0:
        return x % y
    else:
        return 2 * np.pi + x % y


@jit
def RadialMinoTimeSol(
    a: float, p: float, e: float, En: float, Q: float, qr: float
) -> float:
    """
    Radial coordinate as a function of Mino-time phase, qr.
    Equation (16) of Van de Meent (2020)
    """
    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)

    kr = ((r1 - r2) * (r3 - r4)) / ((r1 - r3) * (r2 - r4))
    u = qr * EllipK(kr**0.5) / np.pi

    JacobiSN = Jacobi_sn(u, kr)
    return (-(r2 * (r1 - r3)) + (r1 - r2) * r3 * JacobiSN**2) / (
        -r1 + r3 + (r1 - r2) * JacobiSN**2
    )


@jit
def RadialQuasiKeplerianSol(p: float, e: float, psi: float) -> float:
    """
    Radial coordinate as a function of Darwin phase, psi, by definition.
    """
    return p / (1 + e * np.cos(psi))


@jit
def PolarMinoTimeSol(
    a: float, x: float, En: float, Lz: float, Q: float, qz: float
) -> float:
    """
    Polar coordinate as a function of Mino-time phase, qz.
    Equation (17) of Van de Meent (2020)
    """
    zm, zp = _KerrGeoPolarRoots(a, x, En, Lz, Q)
    kz = (a**2 * (1 - En**2) * zm**2) / zp**2
    u = (2 * (qz + np.pi / 2) * EllipK(kz**0.5)) / np.pi
    return zm * Jacobi_sn(u, kz)


@jit
def PolarQuasiKeplerianSol(x: float, chi: float) -> float:
    """
    Polar coordinate as a function of Darwin phase, chi, by definition.
    """
    return (1 - x**2) ** 0.5 * np.cos(chi)


@jit
def DeltaT(
    a: float,
    p: float,
    e: float,
    x: float,
    En: float,
    L: float,
    Q: float,
    qr: float,
    qz: float,
) -> float:
    """
    Corrections to the Mino-time phase qt to obtain the Boyer-Lindquist coordinate time t,
    as a function of the Mino-time phases qr and qz.

    Equations (24,25,26,30,31) of Van de Meent (2020)
    """
    rp, rm = 1 + (1 - a**2) ** 0.5, 1 - (1 - a**2) ** 0.5
    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)
    zm, zp = _KerrGeoPolarRoots(a, x, En, L, Q)

    kr = ((r1 - r2) * (r3 - r4)) / ((r1 - r3) * (r2 - r4))

    kz = (a**2 * (1.0 - En**2) * zm**2) / zp**2

    hr = (r1 - r2) / (r1 - r3)
    hp = hr * (r3 - rp) / (r2 - rp)
    hm = hr * (r3 - rm) / (r2 - rm)

    ur = EllipK(kr**0.5) / np.pi * qr
    uz = (2 * (qz + np.pi / 2) * EllipK(kz**0.5)) / np.pi

    psiR = Jacobi_am(ur, kr)
    psiZ = Jacobi_am(uz, kz)

    tr_qr = -(
        (
            En
            * (
                (
                    -4
                    * (r2 - r3)
                    * (
                        -(
                            (
                                (-2 * a**2 + (4 - (a * L) / En) * rm)
                                * (
                                    (qr * EllipPi(hm, kr**0.5)) / np.pi
                                    - EllipPiinc(hm, psiR, kr**0.5)
                                )
                            )
                            / ((r2 - rm) * (r3 - rm))
                        )
                        + (
                            (-2 * a**2 + (4 - (a * L) / En) * rp)
                            * (
                                (qr * EllipPi(hp, kr**0.5)) / np.pi
                                - EllipPiinc(hp, psiR, kr**0.5)
                            )
                        )
                        / ((r2 - rp) * (r3 - rp))
                    )
                )
                / (-rm + rp)
                + 4
                * (r2 - r3)
                * ((qr * EllipPi(hr, kr**0.5)) / np.pi - EllipPiinc(hr, psiR, kr**0.5))
                + (r2 - r3)
                * (r1 + r2 + r3 + r4)
                * ((qr * EllipPi(hr, kr**0.5)) / np.pi - EllipPiinc(hr, psiR, kr**0.5))
                + (r1 - r3)
                * (r2 - r4)
                * (
                    (qr * EllipE(kr**0.5)) / np.pi
                    - EllipEinc(psiR, kr**0.5)
                    + (hr * cos(psiR) * sin(psiR) * sqrt(1 - kr * sin(psiR) ** 2))
                    / (1 - hr * sin(psiR) ** 2)
                )
            )
        )
        / sqrt((1 - En**2) * (r1 - r3) * (r2 - r4))
    )

    tz_qz = (
        En
        * zp
        * ((2 * (qz + np.pi / 2) * EllipE(kz**0.5)) / np.pi - EllipEinc(psiZ, kz**0.5))
    ) / (1 - En**2)

    return tr_qr + tz_qz


@jit
def DeltaPhi(
    a: float,
    p: float,
    e: float,
    x: float,
    En: float,
    L: float,
    Q: float,
    qr: float,
    qz: float,
) -> float:
    """
    Corrections to the Mino-time phase qphi to obtain the Boyer-Lindquist coordinate time phi,
    as a function of the Mino-time phases qr and qz.

    Equations (27,28,29,32,33) of Van de Meent (2020)
    """
    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)
    kr = (r1 - r2) * (r3 - r4) / (r1 - r3) / (r2 - r4)

    z1, z2 = _KerrGeoPolarRoots(a, x, En, L, Q)
    z1sq = 1 - x * x
    kz = a**2 * (1 - En**2) * z1sq / z2**2

    xi_r = Jacobi_am(EllipK(kr**0.5) * qr / np.pi, kr)
    xi_z = Jacobi_am(EllipK(kz**0.5) * 2 * (qz + np.pi / 2) / np.pi, kz)

    rp, rm = 1 + (1 - a**2) ** 0.5, 1 - (1 - a**2) ** 0.5
    hr = (r1 - r2) / (r1 - r3)
    hplus = hr * (r3 - rp) / (r2 - rp)
    hminus = hr * (r3 - rm) / (r2 - rm)

    factor = (
        2 * a * En * (r2 - r3) / ((rp - rm) * sqrt((1 - En**2) * (r1 - r3) * (r2 - r4)))
    )

    terms = -(
        (-((a * L) / En) + 2 * rm)
        * ((qr * EllipPi(hminus, kr**0.5)) / np.pi - EllipPiinc(hminus, xi_r, kr**0.5))
    ) / ((r2 - rm) * (r3 - rm)) + (
        (-((a * L) / En) + 2 * rp)
        * ((qr * EllipPi(hplus, kr**0.5)) / np.pi - EllipPiinc(hplus, xi_r, kr**0.5))
    ) / ((r2 - rp) * (r3 - rp))

    phir_qr = factor * terms

    if x * x == 0.0:
        sgnx = 1.0 if x >= 0 else -1.0
        L_Pi = sgnx * pi * z2 / 2
        turns = (xi_z + pi / 2) / pi
        bulk = floor(turns)
        if turns == bulk:
            L_Piinc = (2 * bulk - 1) * L_Pi
        else:
            L_Piinc = 2 * bulk * L_Pi
    else:
        L_Pi = L * EllipPiSqrt1MinusN(abs(x), kz**0.5)
        L_Piinc = L * EllipPiincSqrt1MinusN(abs(x), xi_z, kz**0.5)

    phiz_qz = -(2 / np.pi * (qz + np.pi / 2) * L_Pi - L_Piinc) / z2

    return phir_qr + phiz_qz


@jit
def RadialMinoPhaseToDarwinPhase(
    a: float, p: float, e: float, En: float, Q: float, qr: float
) -> float:
    """
    Analytically convert radial Mino-time phase to Darwin phase.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    # Radial phases are equivalent in circular orbit limit
    if e == 0:
        return qr

    mod = unsignedfmod(qr, 2 * np.pi)
    bulk = qr - mod

    r = RadialMinoTimeSol(a, p, e, En, Q, qr)

    psi = acos((p / r - 1) / e)

    if mod - np.pi <= 0:
        remainder = psi
    else:
        remainder = 2 * np.pi - psi

    return bulk + remainder


@jit
def RadialDarwinPhaseToMinoPhase(
    a: float, p: float, e: float, x: float, En: float, Q: float, psi: float
) -> float:
    """
    Analytically convert radial Darwin phase to Mino-time phase.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    # Radial phases are equivilent in circular orbit limit
    if e == 0:
        return psi

    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)

    kr = ((r1 - r2) * (r3 - r4)) / ((r1 - r3) * (r2 - r4))

    r = RadialQuasiKeplerianSol(p, e, psi)

    kpsi = sqrt(((r - r2) * (r1 - r3)) / ((r - r3) * (r1 - r2)))

    qr = (np.pi / EllipK(kr**0.5)) * EllipF(asin(kpsi), kr**0.5)

    mod = unsignedfmod(psi, 2 * np.pi)
    bulk = psi - mod

    if mod - np.pi <= 0:
        remainder = qr
    else:
        remainder = 2 * np.pi - qr

    return bulk + remainder


@jit
def PolarMinoPhaseToDarwinPhase(
    a: float, x: float, En: float, L: float, Q: float, qz: float
) -> float:
    """
    Analytically convert polar Mino-time phase to Darwin phase.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    # Polar phases are equivalent in equatorial plane
    if x == 1:
        return qz

    mod = unsignedfmod(qz, 2 * np.pi)
    bulk = qz - mod
    zm = (1 - x**2) ** 0.5

    z = PolarMinoTimeSol(a, x, En, L, Q, qz)

    chi = acos(z / zm)

    if mod - np.pi <= 0:
        remainder = chi
    else:
        remainder = 2 * np.pi - chi

    return bulk + remainder


@jit
def PolarDarwinPhaseToMinoPhase(
    a: float, x: float, En: float, L: float, Q: float, chi: float
) -> float:
    """
    Analytically convert polar Darwin phase to Mino-time phase.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    # Polar phases are equivalent in equatorial plane
    if x == 1:  # TODO: retrograde?
        return chi

    zm, zp = _KerrGeoPolarRoots(a, x, En, L, Q)

    kz = (a**2 * (1 - En**2) * zm**2) / zp**2

    qz = -(
        (np.pi * EllipF(asin(cos(chi)), kz**0.5)) / (2 * EllipK(kz**0.5)) - np.pi / 2
    )

    mod = unsignedfmod(chi, 2 * np.pi)
    bulk = chi - mod

    if mod - np.pi <= 0:
        remainder = qz
    else:
        remainder = 2 * np.pi - qz

    return bulk + remainder


@jit
def AzimuthalMinoPhaseToCoordinate(
    a: float,
    p: float,
    e: float,
    x: float,
    En: float,
    L: float,
    Q: float,
    qr: float,
    qz: float,
    qphi: float,
) -> float:
    """
    Compute the Boyer-Lindquist azimuthal coordinate phi as a function of the Mino-time phases qr, qz, and qphi.
    """
    # Return phi coordinate
    return qphi + DeltaPhi(a, p, e, x, En, L, Q, qr, qz)


@jit
def AzimuthalCoordinateToMinoPhase(
    a: float, p: float, e: float, x: float, psi: float, chi: float, phi: float
) -> float:
    """
    Analytically convert azimuthal Boyer-Lindquist coordinate to Mino-time phase.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    En, L, Q = _KerrGeoConstantsOfMotion_kernel_inner(a, p, e, x)
    qr = RadialDarwinPhaseToMinoPhase(a, p, e, x, En, Q, psi)
    qz = PolarDarwinPhaseToMinoPhase(a, x, En, L, Q, chi)
    qphi = phi - DeltaPhi(a, p, e, x, En, L, Q, qr, qz)
    return qphi


@jit
def MinoPhasestoBoyerLindquistPhases(
    a: float,
    p: float,
    e: float,
    x: float,
    En: float,
    L: float,
    Q: float,
    qr: float,
    qz: float,
    qphi: float,
) -> tuple:
    """
    Compute the Boyer-Lindquist coordinate phases (Phi_phi, Phi_theta, Phi_r) as a function of the Mino-time phases qr, qz, and qphi,
    by change of variable from Mino time to Boyer-Lindquist coordinate time.
    """
    Dt = DeltaT(a, p, e, x, En, L, Q, qr, qz)

    Omega_phi, Omega_theta, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(
        a, p, e, x
    )

    Phi_r = qr + Omega_r * Dt
    Phi_theta = qz + Omega_theta * Dt
    Phi_phi = qphi + Omega_phi * Dt
    return Phi_phi, Phi_theta, Phi_r


@jit
def darwin_phases_to_boyer_lindquist_phases(
    a: float, p: float, e: float, x: float, psi: float, chi: float, phi: float
) -> tuple[float, float, float]:
    """
    Compute the Boyer-Lindquist coordinate phases (Phi_phi, Phi_theta, Phi_r) as a function of the Darwin phases psi, chi, and phi,
    by change of variable from Darwin phase to Mino time, and then from Mino time to Boyer-Lindquist coordinate time.
    """
    En, L, Q = _KerrGeoConstantsOfMotion_kernel_inner(a, p, e, x)

    qr = RadialDarwinPhaseToMinoPhase(a, p, e, x, En, Q, psi)
    qz = PolarDarwinPhaseToMinoPhase(a, x, En, L, Q, chi)
    qphi = phi - DeltaPhi(a, p, e, x, En, L, Q, qr, qz)

    Phi_phi, Phi_theta, Phi_r = MinoPhasestoBoyerLindquistPhases(
        a, p, e, x, En, L, Q, qr, qz, qphi
    )
    return Phi_phi, Phi_theta, Phi_r


@jit
def _qrqz_root_func(
    q,
    Phi_theta: float,
    Phi_r: float,
    a: float,
    p: float,
    e: float,
    x: float,
    En: float,
    L: float,
    Q: float,
    Omega_theta: float,
    Omega_r: float,
):
    qr, qz = q
    dT = DeltaT(a, p, e, x, En, L, Q, qr, qz)

    f0 = qr + Omega_r * dT - Phi_r
    f1 = qz + Omega_theta * dT - Phi_theta
    return (f0, f1)


def boyer_lindquist_phases_to_mino_phases(
    a: float,
    p: float,
    e: float,
    x: float,
    En: float,
    L: float,
    Q: float,
    Phi_phi: float,
    Phi_theta: float,
    Phi_r: float,
) -> tuple[float, float, float]:
    """
    Convert Boyer-Lindquist coordinate phases to Mino-time phases by root finding.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    Omega_phi, Omega_theta, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(
        a, p, e, x
    )

    qr, qz = root(
        _qrqz_root_func,
        (Phi_r, Phi_theta),
        args=(Phi_theta, Phi_r, a, p, e, x, En, L, Q, Omega_theta, Omega_r),
    ).x

    Dt = DeltaT(a, p, e, x, En, L, Q, qr, qz)

    qphi = Phi_phi - Omega_phi * Dt
    return qr, qz, qphi


def _boyer_lindquist_phases_to_darwin_phases_inner(
    a: float,
    p: float,
    e: float,
    x: float,
    Phi_phi: float,
    Phi_theta: float,
    Phi_r: float,
) -> tuple[float, float, float]:
    En, L, Q = _KerrGeoConstantsOfMotion_kernel_inner(a, p, e, x)

    # First convert to Mino Phases
    qr, qz, qphi = boyer_lindquist_phases_to_mino_phases(
        a, p, e, x, En, L, Q, Phi_phi, Phi_theta, Phi_r
    )

    psi = RadialMinoPhaseToDarwinPhase(a, p, e, En, Q, qr)
    chi = PolarMinoPhaseToDarwinPhase(a, x, En, L, Q, qz)
    phi = AzimuthalMinoPhaseToCoordinate(a, p, e, x, En, L, Q, qr, qz, qphi)
    return psi, chi, phi

def boyer_lindquist_phases_to_darwin_phases(
    a: Float64Arr,
    p: Float64Arr,
    e: Float64Arr,
    x: Float64Arr,
    Phi_phi: Float64Arr,
    Phi_theta: Float64Arr,
    Phi_r: Float64Arr,
) -> tuple[Float64Arr, Float64Arr, Float64Arr]:
    """
    Convert Boyer-Lindquist coordinate phases to Darwin phases by root finding.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    psi_out = np.zeros_like(Phi_phi)
    chi_out = np.zeros_like(Phi_phi)
    phi_out = np.zeros_like(Phi_phi)

    for i in range(len(Phi_phi)):
        psi_out[i], chi_out[i], phi_out[i] = (
            _boyer_lindquist_phases_to_darwin_phases_inner(
                a[i], p[i], e[i], x[i], Phi_phi[i], Phi_theta[i], Phi_r[i]
            )
        )

    return psi_out, chi_out, phi_out
