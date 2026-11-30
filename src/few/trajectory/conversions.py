"""
Tools for converting between different parameterisations for orbital phases in Kerr spacetime.

Derived from the work of P. Lynch and O. Burke: https://github.com/Philip-Lynch/KerrOrbitalAngleConversion
Based upon their work presented in https://iopscience.iop.org/article/10.1088/1361-6382/adf02b
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, floor, pi, sin, sqrt
from typing import TYPE_CHECKING, Any, Optional, TypeAlias

import numpy as np

from ..core.jit import jit, jit_no_cache
from ..numerics.elliptic import (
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
from ..numerics.roots import _brentq_jit
from .geodesic import (
    _KerrGeoConstantsOfMotion_kernel_inner,
    _KerrGeoCoordinateFrequencies_kernel_inner,
    _KerrGeoPolarRoots,
    _KerrGeoRadialRoots,
)

if TYPE_CHECKING:
    from .models.base import InspiralPEXBase
    from .result import TrajectoryResult

Float64Arr: TypeAlias = np.ndarray[tuple[int], np.dtype[np.float64]]
"""Type alias for a 1D array of float64 values, used for type hinting in function signatures."""


@jit
def unsignedfmod(x, y):
    """Floating-point modulus with the result in [0, y) for y > 0 (Python semantics)."""
    return x % y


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
def _radial_darwin_ratio(e: float, r1: float, r2: float, r3: float) -> float:
    """
    Ratio K such that tan(psi / 2) = K tan(am(u_r | k_r)), with u_r = K(k_r) qr / pi

    Follows from r(qr) (Eq. 16 of Van de Meent 2020) and r = p / (1 + e cos psi):
    1 - cos psi and 1 + cos psi are proportional to sn^2 and cn^2 respectively.
    """
    return sqrt((1 + e) * (r2 - r3) / ((1 - e) * (r1 - r3)))


@jit
def _rescale_half_angle(theta: float, K: float) -> float:
    """
    Return the angle Theta with tan(Theta) = K tan(theta)
    """
    s = sin(theta)
    c = cos(theta)
    return theta + atan2((K - 1) * s * c, c * c + K * s * s)


@jit
def RadialMinoPhaseToDarwinPhase(
    a: float, p: float, e: float, En: float, Q: float, qr: float
) -> float:
    """
    Analytically convert radial Mino-time phase to Darwin phase.

    Based on the method of P. Lynch and O. Burke (2025), written in terms of the Jacobi
    amplitude so that it is exact (to round-off) at periapsis and apoapsis.
    """
    # Radial phases are equivalent in circular orbit limit
    if e == 0:
        return qr

    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)
    kr = ((r1 - r2) * (r3 - r4)) / ((r1 - r3) * (r2 - r4))

    am_r = Jacobi_am(EllipK(kr**0.5) * qr / np.pi, kr)
    return 2 * _rescale_half_angle(am_r, _radial_darwin_ratio(e, r1, r2, r3))


@jit
def RadialDarwinPhaseToMinoPhase(
    a: float, p: float, e: float, x: float, En: float, Q: float, psi: float
) -> float:
    """
    Analytically convert radial Darwin phase to Mino-time phase.

    Based on the method of P. Lynch and O. Burke (2025), written in terms of the Jacobi
    amplitude so that it is exact (to round-off) at periapsis and apoapsis.
    """
    # Radial phases are equivalent in circular orbit limit
    if e == 0:
        return psi

    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)
    kr = ((r1 - r2) * (r3 - r4)) / ((r1 - r3) * (r2 - r4))

    am_r = _rescale_half_angle(psi / 2, 1 / _radial_darwin_ratio(e, r1, r2, r3))
    return np.pi * EllipF(am_r, kr**0.5) / EllipK(kr**0.5)


@jit
def PolarMinoPhaseToDarwinPhase(
    a: float, x: float, En: float, L: float, Q: float, qz: float
) -> float:
    """
    Analytically convert polar Mino-time phase to Darwin phase.

    Since z = zm sn(u_z | k_z) = zm cos(chi) (Eq. 17 of Van de Meent 2020), chi is the
    Jacobi amplitude shifted by pi/2; evaluating it directly avoids acos at the turning points.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    # Polar phases are equivalent in equatorial plane (prograde or retrograde)
    if x * x == 1:
        return qz

    zm, zp = _KerrGeoPolarRoots(a, x, En, L, Q)
    kz = (a**2 * (1 - En**2) * zm**2) / zp**2

    return Jacobi_am(2 * (qz + np.pi / 2) * EllipK(kz**0.5) / np.pi, kz) - np.pi / 2


@jit
def PolarDarwinPhaseToMinoPhase(
    a: float, x: float, En: float, L: float, Q: float, chi: float
) -> float:
    """
    Analytically convert polar Darwin phase to Mino-time phase.
    Inverse of :func:`PolarMinoPhaseToDarwinPhase`.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    # Polar phases are equivalent in equatorial plane (prograde or retrograde)
    if x * x == 1:
        return chi

    zm, zp = _KerrGeoPolarRoots(a, x, En, L, Q)
    kz = (a**2 * (1 - En**2) * zm**2) / zp**2

    return np.pi * EllipF(chi + np.pi / 2, kz**0.5) / (2 * EllipK(kz**0.5)) - np.pi / 2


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


@jit(signature_or_function="(float64, UniTuple(float64, 11))")
def _dT_root_func(dT: float, args: tuple) -> float:
    """
    Residual dT - DeltaT(qr(dT), qz(dT)) for the bounded coordinate-time correction dT.

    From Phi_r = qr + Omega_r dT and Phi_theta = qz + Omega_theta dT, the Mino-time phases
    are reconstructed as qr = Phi_r - Omega_r dT and qz = Phi_theta - Omega_theta dT, so
    they never depend on differences of (possibly large, unwrapped) radial phases.

    Varying dT moves (qr, qz) along a Mino-time geodesic, since Omega_theta / Omega_r =
    Upsilon_theta / Upsilon_r. The derivative of the residual is (dt/dlambda) / Gamma > 0,
    so it is strictly increasing in dT with a single root.
    """
    Phi_theta, Phi_r, a, p, e, x, En, L, Q, Omega_theta, Omega_r = args
    qr = Phi_r - Omega_r * dT
    qz = Phi_theta - Omega_theta * dT
    return dT - DeltaT(a, p, e, x, En, L, Q, qr, qz)


_ROOT_TOL = 1e-14
_BRACKET_MAXITER = 64


@jit_no_cache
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

    The two-dimensional inversion for (qr, qz) is reduced to a one-dimensional, monotonic
    problem for the bounded coordinate-time correction dT (see :func:`_dT_root_func`),
    which is solved with the bracketed Brent method
    :func:`few.numerics.roots._brentq_jit` to near machine precision. All three Mino-time
    phases are then reconstructed from dT directly.

    Based on the method of P. Lynch and O. Burke (2025)
    """
    Omega_phi, Omega_theta, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(
        a, p, e, x
    )

    # cast so the tuple matches the fixed float64 signature of the residual
    args = (
        float(Phi_theta), float(Phi_r), float(a), float(p), float(e), float(x),
        float(En), float(L), float(Q), float(Omega_theta), float(Omega_r),
    )  # fmt: skip

    # g(0) = -DeltaT(Phi_r, Phi_theta), and DeltaT is bounded, so the root lies within
    # |g(0)|-ish of zero. Expand a bracket around zero until the sign changes.
    g0 = _dT_root_func(0.0, args)
    if g0 == 0.0:
        dT = 0.0
    else:
        width = 1.5 * abs(g0) + 1e-3
        bracketed = False
        for _ in range(_BRACKET_MAXITER):
            lo = -width
            hi = width
            glo = _dT_root_func(lo, args)
            ghi = _dT_root_func(hi, args)
            if glo <= 0.0 <= ghi:
                bracketed = True
                break
            width *= 2
        if not bracketed:
            raise RuntimeError("Failed to bracket the coordinate-time correction")
        dT = _brentq_jit(_dT_root_func, lo, hi, args, _ROOT_TOL)

    qr = Phi_r - Omega_r * dT
    qz = Phi_theta - Omega_theta * dT
    qphi = Phi_phi - Omega_phi * dT
    return qr, qz, qphi


@jit_no_cache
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


@jit_no_cache
def _boyer_lindquist_phases_to_darwin_phases_kernel(
    a, p, e, x, Phi_phi, Phi_theta, Phi_r, psi_out, chi_out, phi_out
):
    for i in range(len(Phi_phi)):
        psi_out[i], chi_out[i], phi_out[i] = (
            _boyer_lindquist_phases_to_darwin_phases_inner(
                a[i], p[i], e[i], x[i], Phi_phi[i], Phi_theta[i], Phi_r[i]
            )
        )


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
    names = ("a", "p", "e", "x", "Phi_phi", "Phi_theta", "Phi_r")
    arrays = [
        np.asarray(v, dtype=np.float64) for v in (a, p, e, x, Phi_phi, Phi_theta, Phi_r)
    ]
    # The JIT kernel indexes every input up to len(Phi_phi) without bounds checking
    for name, arr in zip(names, arrays):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be a 1-D array, got shape {arr.shape}")
    lengths = {name: len(arr) for name, arr in zip(names, arrays)}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"All inputs must have the same length, got {lengths}")
    a, p, e, x, Phi_phi, Phi_theta, Phi_r = (np.ascontiguousarray(v) for v in arrays)

    psi_out = np.zeros_like(Phi_phi)
    chi_out = np.zeros_like(Phi_phi)
    phi_out = np.zeros_like(Phi_phi)

    _boyer_lindquist_phases_to_darwin_phases_kernel(
        a, p, e, x, Phi_phi, Phi_theta, Phi_r, psi_out, chi_out, phi_out
    )

    return psi_out, chi_out, phi_out


@dataclass
class BoyerLindquistOrbit:
    """
    Trajectory in Boyer-Lindquist coordinates (and the associated Cartesian
    coordinates), sampled on a requested time grid.

    Construct this from a trajectory with :meth:`from_trajectory_result`. The Cartesian coordinates
    are the flat-space embedding of the Boyer-Lindquist coordinates
    ``(X, Y, Z) = r (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))``, which is suitable
    for visualisation.
    """

    a: float
    """Dimensionless spin of the primary."""
    t: Float64Arr
    """Time points at which the orbit is sampled, in the time units of the trajectory."""
    p: Float64Arr
    """Semi-latus rectum at each time point."""
    e: Float64Arr
    """Eccentricity at each time point."""
    x: Float64Arr
    """Inclination (cosine of the orbital inclination) at each time point."""
    psi: Float64Arr
    """Radial Darwin phase at each time point."""
    chi: Float64Arr
    """Polar Darwin phase at each time point."""
    phi: Float64Arr
    """Boyer-Lindquist azimuthal coordinate at each time point."""
    r: Float64Arr
    """Boyer-Lindquist radial coordinate at each time point."""
    theta: Float64Arr
    """Boyer-Lindquist polar coordinate at each time point."""

    @classmethod
    def from_trajectory_result(
        cls,
        result: TrajectoryResult,
        model: InspiralPEXBase,
        t: Float64Arr,
    ) -> BoyerLindquistOrbit:
        """
        Construct the trajectory in Boyer-Lindquist (and Cartesian) coordinates,
        at the requested time points.

        The trajectory is interpolated onto ``t``; the model then supplies the orbital elements
        ``(p, e, x)`` (:meth:`~few.trajectory.models.base.InspiralPEXBase.get_pex`) and the
        Boyer-Lindquist action angles
        (:meth:`~few.trajectory.models.base.InspiralPEXBase.boyer_lindquist_angles`), so this works
        for any state vector parameterisation. The action angles are then converted to Darwin
        phases, from which the Boyer-Lindquist coordinates follow.

        Arguments:
            result: The trajectory to convert.
            model: The ODE model that produced ``result`` (for an
                :class:`~few.trajectory.EvolveTrajectory` instance ``traj``, this is
                ``traj.model``). Its parameters are temporarily set from
                ``result.initial_conditions``, and its state is restored before returning.
            t: Time points at which to sample the orbit. These must lie within the time span of
                ``result``.

        Returns:
            The orbit sampled at ``t``.
        """
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        t_lo, t_hi = np.min(result.t), np.max(result.t)
        if np.any((t < t_lo) | (t > t_hi)):
            raise ValueError(
                f"Requested times must lie within the span of the trajectory, [{t_lo}, {t_hi}]."
            )

        state_vector = result.interpolate_solution(t).state_vector

        # set_parameters replaces the model parameters and resets its caches. Snapshot the
        # instance state so the model is returned to the caller unchanged, even on error.
        saved_state = model.__dict__.copy()
        try:
            model.set_parameters(dict(result.initial_conditions))
            a = float(model.parameters.get("chi1", 0.0))

            p, e, x = (
                np.broadcast_to(np.asarray(v, dtype=np.float64), t.shape).copy()
                for v in model.get_pex(state_vector)
            )
            Phi_phi, Phi_theta, Phi_r = model.boyer_lindquist_angles(state_vector)
        finally:
            model.__dict__.clear()
            model.__dict__.update(saved_state)

        psi, chi, phi = boyer_lindquist_phases_to_darwin_phases(
            np.full_like(t, a), p, e, x, Phi_phi, Phi_theta, Phi_r
        )

        r = RadialQuasiKeplerianSol(p, e, psi)
        theta = np.arccos(PolarQuasiKeplerianSol(x, chi))

        return cls(
            a=a,
            t=t,
            p=p,
            e=e,
            x=x,
            psi=psi,
            chi=chi,
            phi=phi,
            r=r,
            theta=theta,
        )

    def __len__(self) -> int:
        return self.t.size

    @property
    def darwin_angles(self) -> np.ndarray:
        """The Darwin angles ``(psi, chi, phi)``, with shape ``(3, n_points)``."""
        return np.array([self.psi, self.chi, self.phi])

    @property
    def bl_coordinates(self) -> np.ndarray:
        """The Boyer-Lindquist coordinates ``(t, r, theta, phi)``, with shape ``(4, n_points)``."""
        return np.array([self.t, self.r, self.theta, self.phi])

    @property
    def cartesian_coordinates(self) -> np.ndarray:
        """The Cartesian coordinates ``(t, X, Y, Z)``, with shape ``(4, n_points)``."""
        sin_theta = np.sin(self.theta)
        return np.array(
            [
                self.t,
                self.r * sin_theta * np.cos(self.phi),
                self.r * sin_theta * np.sin(self.phi),
                self.r * np.cos(self.theta),
            ]
        )

    @property
    def horizon_radius(self) -> float:
        """Boyer-Lindquist radius of the outer event horizon of the primary."""
        return 1 + sqrt(1 - self.a**2)

    def plot(
        self,
        ax: Optional[Any] = None,
        projection: str = "xy",
        cmap: str = "Reds",
        linewidth: float = 0.5,
        extent: Optional[float] = None,
        show_horizon: bool = True,
    ) -> Any:
        """
        Plot the orbit in Cartesian coordinates, coloured by time.

        Requires matplotlib.

        Arguments:
            ax: Axes on which to draw. If None, a new figure is created. For ``projection="3d"``
                this must be a 3D axes.
            projection: The Cartesian plane to plot in (``"xy"``, ``"xz"`` or ``"yz"``), or
                ``"3d"`` for a three-dimensional plot.
            cmap: Name of the colormap used to colour the orbit by time.
            linewidth: Width of the orbit line.
            extent: Half-width of the plotted region in each direction. If None, this is set
                from the largest radius reached by the orbit.
            show_horizon: Whether to draw the outer event horizon of the primary.

        Returns:
            The axes on which the orbit was drawn.
        """
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        _, X, Y, Z = self.cartesian_coordinates
        coords = {"x": X, "y": Y, "z": Z}

        if extent is None:
            extent = 1.05 * np.nanmax(self.r)

        if projection == "3d":
            from mpl_toolkits.mplot3d.art3d import Line3DCollection

            if ax is None:
                fig = plt.figure(figsize=(6, 6))
                ax = fig.add_subplot(projection="3d")

            points = np.array([X, Y, Z]).T.reshape(-1, 1, 3)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            lc = Line3DCollection(segments, cmap=cmap, linewidth=linewidth)
            lc.set_array(self.t[:-1])
            ax.add_collection(lc)

            if show_horizon:
                u, v = np.mgrid[0 : 2 * np.pi : 30j, 0 : np.pi : 15j]
                rh = self.horizon_radius
                ax.plot_surface(
                    rh * np.cos(u) * np.sin(v),
                    rh * np.sin(u) * np.sin(v),
                    rh * np.cos(v),
                    color="black",
                )

            ax.set_xlim(-extent, extent)
            ax.set_ylim(-extent, extent)
            ax.set_zlim(-extent, extent)
            ax.set_xlabel("x [M]")
            ax.set_ylabel("y [M]")
            ax.set_zlabel("z [M]")
            return ax

        if len(projection) != 2 or any(c not in coords for c in projection):
            raise ValueError(
                f"Unknown projection '{projection}'; expected 'xy', 'xz', 'yz' or '3d'."
            )

        from matplotlib.patches import Circle

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))

        h, v = coords[projection[0]], coords[projection[1]]
        points = np.array([h, v]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = LineCollection(segments, cmap=cmap, linewidth=linewidth)
        lc.set_array(self.t[:-1])
        ax.add_collection(lc)

        if show_horizon:
            ax.add_patch(Circle((0, 0), self.horizon_radius, color="black"))

        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{projection[0]} [M]")
        ax.set_ylabel(f"{projection[1]} [M]")
        return ax
