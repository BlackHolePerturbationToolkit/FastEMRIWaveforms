"""
Tools for converting between different parameterisations for orbital phases in Kerr spacetime.

Derived from the work of P. Lynch and O. Burke: https://github.com/Philip-Lynch/KerrOrbitalAngleConversion
Based upon their work presented in https://iopscience.iop.org/article/10.1088/1361-6382/adf02b
"""

from math import acos, asin, cos, sin, sqrt

import numpy as np
from scipy.optimize import root

from ..utils.elliptic import (
    EllipE,
    EllipEinc,
    EllipF,
    EllipK,
    EllipPi,
    EllipPiinc,
    Jacobi_am,
    Jacobi_sn,
)
from ..utils.numba import jit
from .geodesic import (
    _KerrGeoCoordinateFrequencies_kernel_inner,
    _KerrGeoPolarRoots,
    _KerrGeoRadialRoots,
)


@jit
def unsignedfmod(x, y):
    if x >= 0:
        return x % y
    else:
        return 2 * np.pi + x % y


@jit
def RadialMinoTimeSol(a, p, e, En, Q, qr):
    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)

    kr = ((r1 - r2) * (r3 - r4)) / ((r1 - r3) * (r2 - r4))
    u = qr * EllipK(kr**0.5) / np.pi

    JacobiSN = Jacobi_sn(u, kr)
    return (-(r2 * (r1 - r3)) + (r1 - r2) * r3 * JacobiSN**2) / (
        -r1 + r3 + (r1 - r2) * JacobiSN**2
    )


@jit
def RadialQuasiKeplerianSol(p, e, psi):
    return p / (1 + e * cos(psi))


@jit
def PolarMinoTimeSol(a, x, En, Lz, qz):
    zm, zp = _KerrGeoPolarRoots(a, x, En, Lz)
    kz = (a**2 * (1 - En**2) * zm**2) / zp**2
    u = (2 * (qz + np.pi / 2) * EllipK(kz**0.5)) / np.pi
    return zm * Jacobi_sn(u, kz)


@jit
def PolarQuasiKeplerianSol(x, chi):
    return (1 - x**2) ** 0.5 * cos(chi)


@jit
def DeltaT(a, p, e, x, En, L, Q, qr, qz):
    rp, rm = 1 + (1 - a**2) ** 0.5, 1 - (1 - a**2) ** 0.5
    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)
    zm, zp = _KerrGeoPolarRoots(a, x, En, L)

    kr = ((r1 - r2) * (r3 - r4)) / ((r1 - r3) * (r2 - r4))

    kz = (a**2 * (1.0 - En**2) * zm**2) / zp**2

    hr = (r1 - r2) / (r1 - r3)
    hp = hr * (r3 - rp) / (r2 - rp)
    hm = hr * (r3 - rm) / (r2 - rm)

    ur = EllipK(kr**0.5) / np.pi * qr
    uz = (2 * (qz + np.pi / 2) * EllipK(kz**0.5)) / np.pi

    psiR = Jacobi_am(ur, "m", kr)
    psiZ = Jacobi_am(uz, "m", kz)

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
def DeltaPhi(a, p, e, x, En, L, Q, qr, qz):
    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)
    kr = (r1 - r2) * (r3 - r4) / (r1 - r3) / (r2 - r4)

    z1, z2 = _KerrGeoPolarRoots(a, x, En, L)
    kz = a**2 * (1 - En**2) * z1**2 / z2**2
    if e > 1:
        kz *= -1
    xi_r = Jacobi_am(EllipK(kr**0.5) * qr / np.pi, kr)
    xi_z = Jacobi_am(EllipK(kz**0.5) * 2 * (qz + np.pi / 2) / np.pi, kz)

    rplus, rminus = 1 + (1 - a**2) ** 0.5, 1 - (1 - a**2) ** 0.5
    hr = (r1 - r2) / (r1 - r3)
    hplus = hr * (r3 - rplus) / (r2 - rplus)
    hminus = (r3 - rminus) / (r2 - rminus)
    factor = (
        2 * a * En / ((rplus - rminus) * np.sqrt((1 - En**2) * (r1 - r3) * (r2 - r4)))
    )
    term1 = (
        (r2 - r3)
        * (2 * rplus - a * L / En)
        / ((r2 - rplus) * (r3 - rplus))
        * (EllipPi(hplus, kr**0.5) * qr / np.pi - EllipPiinc(hplus, xi_r, kr**0.5))
    )
    term2 = (r2 - r3) * (2 * rminus - a * L / En) / (
        (r2 - rminus) * (r3 - rminus)
    ) * EllipPi(hminus, kr**0.5) * qr / np.pi - EllipPiinc(hminus, xi_r, kr**0.5)
    phir_qr = factor * (term1 - term2)

    phiz_qz = (
        -L
        / z2
        * (
            2 / np.pi * (qz + np.pi / 2) * EllipPi(z1**2, kz**0.5)
            - EllipPiinc(z1**2, xi_z, kz**0.5)
        )
    )

    return phir_qr + phiz_qz


@jit
def RadialMinoPhaseToDarwinPhase(a, p, e, x, qr):
    # Radial phases are equivilent in circular orbit limit
    if e == 0:
        return qr

    mod = unsignedfmod(qr, 2 * np.pi)
    bulk = qr - mod

    r = RadialMinoTimeSol(a, p, e, x, qr)

    psi = acos((p / r - 1) / e)

    if mod - np.pi <= 0:
        remainder = psi
    else:
        remainder = 2 * np.pi - psi

    return bulk + remainder


@jit
def RadialDarwinPhaseToMinoPhase(a, p, e, x, En, Q, psi):
    # Radial phases are equivilent in circular orbit limit
    if e == 0:
        return psi

    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)

    kr = ((r1 - r2) * (r3 - r4)) / ((r1 - r3) * (r2 - r4))

    r = RadialQuasiKeplerianSol(a, p, e, x, psi)

    kpsi = sqrt(((r - r2) * (r1 - r3)) / ((r - r3) * (r1 - r2)))

    qr = (np.pi / EllipK(kr**0.5)) * EllipF(asin(kpsi), kr)

    mod = unsignedfmod(psi, 2 * np.pi)
    bulk = psi - mod

    if mod - np.pi <= 0:
        remainder = qr
    else:
        remainder = 2 * np.pi - qr

    return bulk + remainder


@jit
def PolarMinoPhaseToDarwinPhase(a, x, En, L, qz):
    # Polar phases are equivilent in equatorial plane
    if x == 1:
        return qz

    mod = unsignedfmod(qz, 2 * np.pi)
    bulk = qz - mod
    zm = (1 - x**2) ** 0.5

    z = PolarMinoTimeSol(a, x, En, L, qz)

    chi = acos(z / zm)

    if mod - np.pi <= 0:
        remainder = chi
    else:
        remainder = 2 * np.pi - chi

    return bulk + remainder


@jit
def PolarDarwinPhaseToMinoPhase(a, p, e, x, En, L, chi):
    # Polar phases are equivilent in equatorial plane
    if x == 1:
        return chi

    zm, zp = _KerrGeoPolarRoots(a, x, En, L)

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
def AzimuthalMinoPhaseToCoordinate(a, p, e, x, qr, qz, qphi):
    # Return phi coordinate
    return qphi + DeltaPhi(a, p, e, x, qr, qz)


@jit
def AzimuthalCoordinateToMinoPhase(a, p, e, x, psi, chi, phi):
    qr = RadialDarwinPhaseToMinoPhase(a, p, e, x, psi)
    qz = PolarDarwinPhaseToMinoPhase(a, p, e, x, chi)

    qphi = phi - DeltaPhi(a, p, e, x, qr, qz)

    return qphi


@jit
def MinoPhasestoBoyerLindquistPhases(a, p, e, x, qr, qz, qphi):
    Dt = DeltaT(a, p, e, x, qr, qz)

    Omega_phi, Omega_theta, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(
        a, p, e, x
    )

    Phi_r = qr + Omega_r * Dt
    Phi_theta = qz + Omega_theta * Dt
    Phi_phi = qphi + Omega_phi * Dt
    return Phi_phi, Phi_theta, Phi_r


@jit
def darwin_phases_to_boyer_lindquist_phases(a, p, e, x, psi, chi, phi):
    qr = RadialDarwinPhaseToMinoPhase(a, p, e, x, psi)
    qz = PolarDarwinPhaseToMinoPhase(a, p, e, x, chi)
    qphi = phi - DeltaPhi(a, p, e, x, qr, qz)

    Phi_phi, Phi_theta, Phi_r = MinoPhasestoBoyerLindquistPhases(
        a, p, e, x, qr, qz, qphi
    )
    return Phi_phi, Phi_theta, Phi_r


@jit
def _qrqz_root_func(q, Phi_theta, Phi_r, a, p, e, x, Omega_theta, Omega_r):
    qr, qz = q
    dT = DeltaT(a, p, e, x, qr, qz)

    f0 = qr + Omega_r * dT - Phi_r
    f1 = qz + Omega_theta * dT - Phi_theta
    return (f0, f1)


def boyer_lindquist_phases_to_mino_phases(a, p, e, x, Phi_phi, Phi_theta, Phi_r):
    Omega_phi, Omega_theta, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(
        a, p, e, x
    )

    qr, qz = root(
        _qrqz_root_func,
        (Phi_r, Phi_theta),
        args=(Phi_theta, Phi_r, a, p, e, x, Omega_theta, Omega_r),
    )

    Dt = DeltaT(a, p, e, x, qr, qz)
    qphi = Phi_phi - Omega_phi * Dt
    return qr, qz, qphi


def boyer_lindquist_phases_to_darwin_phases(a, p, e, x, Phi_phi, Phi_theta, Phi_r):
    # First convert to Mino Phases
    qr, qz, qphi = boyer_lindquist_phases_to_mino_phases(
        a, p, e, x, Phi_phi, Phi_theta, Phi_r
    )

    psi = RadialMinoPhaseToDarwinPhase(a, p, e, x, qr)
    chi = PolarMinoPhaseToDarwinPhase(a, p, e, x, qz)
    phi = AzimuthalMinoPhaseToCoordinate(a, p, e, x, qr, qz, qphi)
    return psi, chi, phi
