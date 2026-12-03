from math import acos, cos, pow, sqrt
from typing import Union

import numpy as np
from numba import cuda

from ..constants import PI
from ..core.jit import cuda_jit, cuda_jit_no_cache, jit, jit_no_cache
from ..numerics.elliptic import EllipE, EllipK, EllipPi, EllipPiSqrt1MinusN
from ..numerics.roots import _brentq_jit, _solveCubic
from ..numerics.tolerance import edge_tol_jit, is_close


@jit
def _KerrGeoRadialRoots(a, p, e, En, Q):
    r1 = p / (1 - e)
    r2 = p / (1 + e)
    AplusB = (2) / (1 - (En * En)) - (r1 + r2)
    AB = ((a * a) * Q) / ((1 - (En * En)) * r1 * r2)
    r3 = (AplusB + sqrt((AplusB * AplusB) - 4 * AB)) / 2
    r4 = AB / r3

    return r1, r2, r3, r4


@jit
def _KerrGeoPolarRoots(a, x, En, Lz, Q):
    xsq = x * x
    if xsq == 0.0 or Lz == 0.0:
        zpsq = Q
    else:
        zpsq = a**2 * (1 - En**2) + Lz**2 / xsq
    return ((1 - xsq) ** 0.5, zpsq**0.5)


#############################
# ------ FREQUENCIES ------ #
#############################


@jit
def _KerrGeoMinoFrequencies_kernel(a, p, e, x):
    # Following Van de Meent 2019

    En = _KerrGeoEnergy(a, p, e, x)
    L = _KerrGeoAngularMomentum(a, p, e, x, En)
    Q = _KerrGeoCarterConstant(a, p, e, x, En, L)

    En2 = En * En
    a2 = a * a

    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)
    z1sq = 1 - x * x
    z1 = sqrt(z1sq)

    if abs(x * x) == 0.0 or abs(L) == 0.0:
        z2sq = Q
    else:
        z2sq = a2 * (1 - En2) + L**2 / (x * x)
    z2 = sqrt(z2sq)

    kr = sqrt((r1 - r2) / (r1 - r3) * (r3 - r4) / (r2 - r4))

    rp = 1 + sqrt(1 - a2)
    rm = 1 - sqrt(1 - a2)

    hr = (r1 - r2) / (r1 - r3)
    hp = hr * (r3 - rp) / (r2 - rp)
    hm = hr * (r3 - rm) / (r2 - rm)

    K_kr = EllipK(kr)
    E_kr = EllipE(kr)
    Pi_hr_kr = EllipPi(hr, kr)
    Pi_hp_kr = EllipPi(hp, kr)
    Pi_hm_kr = EllipPi(hm, kr)

    Upsilon_r = PI / (2 * K_kr) * sqrt((1 - En2) * (r1 - r3) * (r2 - r4))

    Upsilon_tr = (4 + a2) * En + En * (
        0.5
        * (
            (4 + r1 + r2 + r3) * r3
            - r1 * r2
            + (r1 - r3) * (r2 - r4) * E_kr / K_kr
            + (4 + r1 + r2 + r3 + r4) * (r2 - r3) * Pi_hr_kr / K_kr
        )
        + 2
        / (rp - rm)
        * (
            ((4 - a * L / En) * rp - 2 * a2)
            / (r3 - rp)
            * (1 - (r2 - r3) / (r2 - rp) * Pi_hp_kr / K_kr)
            - ((4 - a * L / En) * rm - 2 * a2)
            / (r3 - rm)
            * (1 - (r2 - r3) / (r2 - rm) * Pi_hm_kr / K_kr)
        )
    )

    Upsilon_phir = (
        a
        / (rp - rm)
        * (
            (2 * En * rp - a * L)
            / (r3 - rp)
            * (1 - (r2 - r3) / (r2 - rp) * Pi_hp_kr / K_kr)
            - (2 * En * rm - a * L)
            / (r3 - rm)
            * (1 - (r2 - r3) / (r2 - rm) * Pi_hm_kr / K_kr)
        )
    )

    if z1 == 0.0:
        Upsilon_z = z2
        Upsilon_tz = -a2 * En
        Upsilon_phiz = L
    else:
        kz = sqrt(a2 * (1 - En2) * z1sq / z2sq)
        K_kz = EllipK(kz)

        Upsilon_z = PI * z2 / (2 * K_kz)
        Upsilon_tz = -a2 * En + (En * Q / (1 - En2) / z1sq) * (1 - EllipE(kz) / K_kz)

        z1sq_err = abs(1 - sqrt(1 - z1sq) / abs(x)) if abs(x) > 0 else 0.0

        if abs(x) == 0.0:
            sgnx = 1.0 if x >= 0 else -1.0
            Upsilon_phiz = sgnx * Upsilon_z
        elif z1sq_err < 1e-7:
            Upsilon_phiz = L / K_kz * EllipPi(z1sq, kz)
        else:
            Upsilon_phiz = L / K_kz * EllipPiSqrt1MinusN(abs(x), kz)

    Upsilon_t = Upsilon_tr + Upsilon_tz
    Upsilon_phi = Upsilon_phir + Upsilon_phiz

    return Upsilon_t, Upsilon_phi, Upsilon_z, Upsilon_r


@jit
def _KerrCircularMinoFrequencies_kernel(a, p):
    CapitalUpsilonR = sqrt(
        (
            p
            * (
                -2 * (a * a)
                + 6 * a * sqrt(p)
                + (-5 + p) * p
                + (pow(a - sqrt(p), 2) * ((a * a) - 4 * a * sqrt(p) - (-4 + p) * p))
                / abs((a * a) - 4 * a * sqrt(p) - (-4 + p) * p)
            )
        )
        / (2 * a * sqrt(p) + (-3 + p) * p)
    )
    CapitalUpsilonTheta = abs(
        (pow(p, 0.25) * sqrt(3 * (a * a) - 4 * a * sqrt(p) + (p * p)))
        / sqrt(2 * a + (-3 + p) * sqrt(p))
    )
    CapitalUpsilonPhi = pow(p, 1.25) / sqrt(2 * a + (-3 + p) * sqrt(p))
    CapitalGamma = (pow(p, 1.25) * (a + pow(p, 1.5))) / sqrt(2 * a + (-3 + p) * sqrt(p))
    return CapitalGamma, CapitalUpsilonPhi, CapitalUpsilonTheta, CapitalUpsilonR


@jit
def _SchwarzschildGeoCoordinateFrequencies_kernel(p, e):
    qty = sqrt(4 * e / (p - 6.0 + 2 * e))
    EllipE_eval = EllipE(qty)
    EllipK_eval = EllipK(qty)

    EllipPi1 = EllipPi(16 * e / (12.0 + 8 * e - 4 * e * e - 8 * p + p * p), qty)
    EllipPi2 = EllipPi(2 * e * (p - 4) / ((1.0 + e) * (p - 6.0 + 2 * e)), qty)

    OmegaPhi = (2 * pow(p, 1.5)) / (
        sqrt(-4 * (e * e) + pow(-2 + p, 2))
        * (
            8
            + (
                (-2 * EllipPi2 * (6 + 2 * e - p) * (3 + (e * e) - p) * (p * p))
                / ((-1 + e) * ((1.0 + e) * (1.0 + e)))
                - (EllipE_eval * (-4 + p) * (p * p) * (-6 + 2 * e + p)) / (-1 + (e * e))
                + (EllipK_eval * (p * p) * (28 + 4 * (e * e) - 12 * p + (p * p)))
                / (-1 + (e * e))
                + (
                    4
                    * (-4 + p)
                    * p
                    * (2 * (1 + e) * EllipK_eval + EllipPi2 * (-6 - 2 * e + p))
                )
                / (1 + e)
                + 2
                * pow(-4 + p, 2)
                * (
                    EllipK_eval * (-4 + p)
                    + (EllipPi1 * p * (-6 - 2 * e + p)) / (2 + 2 * e - p)
                )
            )
            / (EllipK_eval * pow(-4 + p, 2))
        )
    )

    OmegaR = (p * sqrt((-6 + 2 * e + p) / (-4 * (e * e) + pow(-2 + p, 2))) * PI) / (
        8 * EllipK_eval
        + (
            (-2 * EllipPi2 * (6 + 2 * e - p) * (3 + (e * e) - p) * (p * p))
            / ((-1 + e) * ((1.0 + e) * (1.0 + e)))
            - (EllipE_eval * (-4 + p) * (p * p) * (-6 + 2 * e + p)) / (-1 + (e * e))
            + (EllipK_eval * (p * p) * (28 + 4 * (e * e) - 12 * p + (p * p)))
            / (-1 + (e * e))
            + (
                4
                * (-4 + p)
                * p
                * (2 * (1 + e) * EllipK_eval + EllipPi2 * (-6 - 2 * e + p))
            )
            / (1 + e)
            + 2
            * pow(-4 + p, 2)
            * (
                EllipK_eval * (-4 + p)
                + (EllipPi1 * p * (-6 - 2 * e + p)) / (2 + 2 * e - p)
            )
        )
        / pow(-4 + p, 2)
    )

    return OmegaPhi, OmegaPhi, OmegaR


@jit
def _KerrGeoCoordinateFrequencies_kernel_inner(a, p, e, x):
    if a != 0:
        if e > 0 or abs(x) != 1:
            Gamma, UpsilonPhi, UpsilonTheta, UpsilonR = _KerrGeoMinoFrequencies_kernel(
                a, p, e, x
            )
        else:
            Gamma, UpsilonPhi, UpsilonTheta, UpsilonR = (
                _KerrCircularMinoFrequencies_kernel(a * x, p)
            )
            UpsilonPhi = x * UpsilonPhi
        return UpsilonPhi / Gamma, UpsilonTheta / Gamma, UpsilonR / Gamma
    else:
        sgnx = 1 if x >= 0 else -1
        OmegaPhi, OmegaTheta, OmegaR = _SchwarzschildGeoCoordinateFrequencies_kernel(
            p, e
        )
        return sgnx * OmegaPhi, OmegaTheta, OmegaR


@jit
def _KerrGeoCoordinateFrequencies_kernel_cpu(OmegaPhi, OmegaTheta, OmegaR, a, p, e, x):
    for i in range(len(OmegaPhi)):
        OmegaPhi[i], OmegaTheta[i], OmegaR[i] = (
            _KerrGeoCoordinateFrequencies_kernel_inner(a[i], p[i], e[i], x[i])
        )


@cuda_jit
def _KerrGeoCoordinateFrequencies_kernel_gpu(OmegaPhi, OmegaTheta, OmegaR, a, p, e, x):
    i = cuda.grid(1)
    if i < OmegaPhi.size:
        OmegaPhi[i], OmegaTheta[i], OmegaR[i] = (
            _KerrGeoCoordinateFrequencies_kernel_inner(a[i], p[i], e[i], x[i])
        )


def get_fundamental_frequencies(
    a: Union[float, np.ndarray],
    p: Union[float, np.ndarray],
    e: Union[float, np.ndarray],
    x: Union[float, np.ndarray],
    use_gpu: bool = False,
) -> tuple[Union[float, np.ndarray]]:
    r"""Get dimensionless fundamental frequencies.

    Determines fundamental frequencies in generic Kerr from
    `Schmidt 2002 <https://arxiv.org/abs/gr-qc/0202090>`_, using
    expressions given in `Van de Meent 2019 <https://arxiv.org/abs/1906.05090>`_.

    arguments:
        a: Dimensionless spin of massive
            black hole. If other parameters are arrays and the spin is scalar,
            it will be cast to a 1D array.
        p: Values of separation,
            :math:`p`.
        e: Values of eccentricity,
            :math:`e`.
        x: Values of cosine of the
            inclination, :math:`x=\cos{I}`. Please note this is different from
            :math:`Y=\cos{\iota}`.

    returns:
        Tuple of (OmegaPhi, OmegaTheta, OmegaR). These are 1D arrays or scalar values depending on inputs.

    """
    if use_gpu:
        import cupy as xp
    else:
        import numpy as xp

    # check if inputs are scalar or array
    if not hasattr(p, "__len__"):
        OmegaPhi, OmegaTheta, OmegaR = _KerrGeoCoordinateFrequencies_kernel_inner(
            a, p, e, x
        )
    else:
        p_in = xp.atleast_1d(p)
        e_in = xp.atleast_1d(e)
        x_in = xp.atleast_1d(x)

        # cast the spin to the same size array as p
        if not hasattr(a, "__len__"):
            a_in = xp.full_like(p_in, a)
        else:
            a_in = xp.atleast_1d(a)

        assert len(a_in) == len(p_in)

        OmegaPhi = xp.empty_like(p_in)
        OmegaTheta = xp.empty_like(p_in)
        OmegaR = xp.empty_like(p_in)
        if use_gpu:
            threadsperblock = 256
            blockspergrid = (p_in.size + (threadsperblock - 1)) // threadsperblock
            _KerrGeoCoordinateFrequencies_kernel_gpu[blockspergrid, threadsperblock](
                OmegaPhi, OmegaTheta, OmegaR, a_in, p_in, e_in, x_in
            )
        else:
            _KerrGeoCoordinateFrequencies_kernel_cpu(
                OmegaPhi, OmegaTheta, OmegaR, a_in, p_in, e_in, x_in
            )

    return (OmegaPhi, OmegaTheta, OmegaR)


@jit
def _P(r, a, En, x):
    return En * r * r - a * x


@jit
def _deltaP(r, a, En, x, deltaEn, deltax):
    return deltaEn * r * r - x / r - a * deltax


@jit
def _deltaRt(r, am1, a0, a1, a2):
    return am1 / r + a0 + r * (a1 + r * a2)


@jit
def _KerrEqSpinFrequenciesCorrections_kernel_inner(a, p, e, x):
    M = 1.0
    En = _KerrGeoEnergy(a, p, e, x)
    x = _KerrGeoAngularMomentum(a, p, e, x, En) - a * En

    # get radial roots
    r1, r2, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, 0.0)

    deltaEn = (
        x
        * (
            -(a * (En * En) * (r1 * r1) * (r2 * r2))
            - En * (r1 * r1) * (r2 * r2) * x
            + (a * a) * En * ((r1 * r1) + r1 * r2 + (r2 * r2)) * x
            + a * ((r1 * r1) + r1 * (-2 + r2) + (-2 + r2) * r2) * (x * x)
        )
    ) / (
        (r1 * r1)
        * (r2 * r2)
        * (
            a * (En * En) * r1 * r2 * (r1 + r2)
            + En * ((r1 * r1) * (-2 + r2) + r1 * (-2 + r2) * r2 - 2 * (r2 * r2)) * x
            + 2 * a * (x * x)
        )
    )

    deltax = (
        ((r1 * r1) + r1 * r2 + (r2 * r2))
        * x
        * (En * (r2 * r2) - a * x)
        * (-(En * (r1 * r1)) + a * x)
    ) / (
        (r1 * r1)
        * (r2 * r2)
        * (
            a * (En * En) * r1 * r2 * (r1 + r2)
            + En * ((r1 * r1) * (-2 + r2) + r1 * (-2 + r2) * r2 - 2 * (r2 * r2)) * x
            + 2 * a * (x * x)
        )
    )

    am1 = (-2 * a * (x * x)) / (r1 * r2)
    a0 = (
        -2
        * En
        * (
            -(a * deltax)
            + deltaEn * (r1 * r1)
            + deltaEn * r1 * r2
            + deltaEn * (r2 * r2)
        )
        + 2 * (a * deltaEn + deltax) * x
    )
    a1 = -2 * deltaEn * En * (r1 + r2)
    a2 = -2 * deltaEn * En

    kr = sqrt((r1 - r2) / (r1 - r3) * (r3 - r4) / (r2 - r4))
    hr = (r1 - r2) / (r1 - r3)

    rp = M + sqrt(1.0 - (a * a))
    rm = M - sqrt(1.0 - (a * a))

    hp = ((r1 - r2) * (r3 - rp)) / ((r1 - r3) * (r2 - rp))
    hm = ((r1 - r2) * (r3 - rm)) / ((r1 - r3) * (r2 - rm))

    Kkr = EllipK(kr)  # (* Elliptic integral of the first kind *)
    Ekr = EllipE(kr)  # (* Elliptic integral of the second kind *)
    Pihrkr = EllipPi(hr, kr)  # (* Elliptic integral of the third kind *)
    Pihmkr = EllipPi(hm, kr)
    Pihpkr = EllipPi(hp, kr)

    Vtr3 = a * x + (((a * a) + (r3 * r3)) * _P(r3, a, En, x)) / _CapitalDelta(r3, a)
    deltaVtr3 = a * deltax + (r3 * r3 + a * a) / _CapitalDelta(r3, a) * _deltaP(
        r3, a, En, x, deltaEn, deltax
    )

    deltaIt1 = (
        2
        * (
            (deltaEn * Pihrkr * (r2 - r3) * (4 + r1 + r2 + r3)) / 2.0
            + (Ekr * (r1 - r3) * (deltaEn * r1 * r2 * r3 + 2 * x)) / (2.0 * r1 * r3)
            + (
                (r2 - r3)
                * (
                    (
                        Pihmkr
                        * ((a * a) + (rm * rm))
                        * _deltaP(rm, a, En, x, deltaEn, deltax)
                    )
                    / ((r2 - rm) * (r3 - rm))
                    - (
                        Pihpkr
                        * ((a * a) + (rp * rp))
                        * _deltaP(rp, a, En, x, deltaEn, deltax)
                    )
                    / ((r2 - rp) * (r3 - rp))
                )
            )
            / (-rm + rp)
            + Kkr * (-0.5 * (deltaEn * (r1 - r3) * (r2 - r3)) + deltaVtr3)
        )
    ) / sqrt((1 - (En * En)) * (r1 - r3) * (r2 - r4))

    cK = Kkr * (
        -0.5 * (a2 * En * (r1 - r3) * (r2 - r3))
        + (
            pow(a, 4) * En * r3 * (-am1 + (r3 * r3) * (a1 + 2 * a2 * r3))
            + 2
            * (a * a)
            * En
            * (r3 * r3)
            * (-(am1 * (-2 + r3)) + a0 * r3 + pow(r3, 3) * (a1 - a2 + 2 * a2 * r3))
            + En
            * pow(r3, 5)
            * (-2 * a0 - am1 + r3 * (a1 * (-4 + r3) + 2 * a2 * (-3 + r3) * r3))
            + 2 * pow(a, 3) * (2 * am1 + a0 * r3 - a2 * pow(r3, 3)) * x
            + 2
            * a
            * r3
            * (
                am1 * (-6 + 4 * r3)
                + r3 * (2 * a1 * (-1 + r3) * r3 + a2 * pow(r3, 3) + a0 * (-4 + 3 * r3))
            )
            * x
        )
        / ((r3 * r3) * pow(r3 - rm, 2) * pow(r3 - rp, 2))
    )
    cEPi = (
        En
        * (
            a2 * Ekr * r2 * (r1 - r3)
            + Pihrkr * (r2 - r3) * (2 * a1 + a2 * (4 + r1 + r2 + 3 * r3))
        )
    ) / 2.0
    cPi = (
        (-r2 + r3)
        * (
            (
                Pihmkr
                * ((a * a) + (rm * rm))
                * _P(rm, a, En, x)
                * _deltaRt(rm, am1, a0, a1, a2)
            )
            / ((r2 - rm) * pow(r3 - rm, 2) * rm)
            - (
                Pihpkr
                * ((a * a) + (rp * rp))
                * _P(rp, a, En, x)
                * _deltaRt(rp, am1, a0, a1, a2)
            )
            / ((r2 - rp) * pow(r3 - rp, 2) * rp)
        )
    ) / (-rm + rp)

    cE = (
        Ekr
        * (
            (2 * am1 * (-r1 + r3) * x) / (a * r1)
            + (r2 * Vtr3 * _deltaRt(r3, am1, a0, a1, a2)) / (r2 - r3)
        )
    ) / (r3 * r3)

    deltaIt2 = -(
        (cE + cEPi + cK + cPi) / (pow(1 - (En * En), 1.5) * sqrt((r1 - r3) * (r2 - r4)))
    )
    deltaIt = deltaIt1 + deltaIt2

    It = (
        2
        * (
            (En * (Ekr * r2 * (r1 - r3) + Pihrkr * (r2 - r3) * (4 + r1 + r2 + r3)))
            / 2.0
            + (
                (r2 - r3)
                * (
                    (Pihmkr * ((a * a) + (rm * rm)) * _P(rm, a, En, x))
                    / ((r2 - rm) * (r3 - rm))
                    - (Pihpkr * ((a * a) + (rp * rp)) * _P(rp, a, En, x))
                    / ((r2 - rp) * (r3 - rp))
                )
            )
            / (-rm + rp)
            + Kkr * (-0.5 * (En * (r1 - r3) * (r2 - r3)) + Vtr3)
        )
    ) / sqrt((1 - (En * En)) * (r1 - r3) * (r2 - r4))

    VPhir3 = x + a / _CapitalDelta(r3, a) * _P(r3, a, En, x)
    deltaVPhir3 = deltax + a / _CapitalDelta(r3, a) * _deltaP(
        r3, a, En, x, deltaEn, deltax
    )

    deltaIPhi1 = (
        2
        * (
            (Ekr * (r1 - r3) * x) / (a * r1 * r3)
            + (
                a
                * (r2 - r3)
                * (
                    (Pihmkr * _deltaP(rm, a, En, x, deltaEn, deltax))
                    / ((r2 - rm) * (r3 - rm))
                    - (Pihpkr * _deltaP(rp, a, En, x, deltaEn, deltax))
                    / ((r2 - rp) * (r3 - rp))
                )
            )
            / (-rm + rp)
            + Kkr * deltaVPhir3
        )
    ) / sqrt((1 - (En * En)) * (r1 - r3) * (r2 - r4))

    dK = (
        Kkr
        * (
            -(
                a
                * En
                * (r3 * r3)
                * (
                    2 * a0 * (-1 + r3) * r3
                    + (a1 + 2 * a2) * pow(r3, 3)
                    + am1 * (-4 + 3 * r3)
                )
            )
            - pow(a, 3) * En * r3 * (am1 - (r3 * r3) * (a1 + 2 * a2 * r3))
            - (a * a)
            * (am1 * (-4 + r3) - 2 * a0 * r3 - (a1 + 2 * a2 * (-1 + r3)) * pow(r3, 3))
            * x
            - pow(-2 + r3, 2) * r3 * (3 * am1 + r3 * (2 * a0 + a1 * r3)) * x
        )
    ) / ((r3 * r3) * pow(r3 - rm, 2) * pow(r3 - rp, 2))

    dPi = -(
        (
            a
            * (r2 - r3)
            * (
                (Pihmkr * _P(rm, a, En, x) * _deltaRt(rm, am1, a0, a1, a2))
                / ((r2 - rm) * pow(r3 - rm, 2) * rm)
                - (Pihpkr * _P(rp, a, En, x) * _deltaRt(rp, am1, a0, a1, a2))
                / ((r2 - rp) * pow(r3 - rp, 2) * rp)
            )
        )
        / (-rm + rp)
    )
    dE = (
        Ekr
        * (
            (-2 * am1 * (r1 - r3) * x) / ((a * a) * r1)
            + (r2 * VPhir3 * _deltaRt(r3, am1, a0, a1, a2)) / (r2 - r3)
        )
    ) / (r3 * r3)

    deltaIPhi2 = -(
        (dE + dK + dPi) / (pow(1 - (En * En), 1.5) * sqrt((r1 - r3) * (r2 - r4)))
    )
    deltaIPhi = deltaIPhi1 + deltaIPhi2

    IPhi = (
        2
        * (
            (
                a
                * (r2 - r3)
                * (
                    (Pihmkr * _P(rm, a, En, x)) / ((r2 - rm) * (r3 - rm))
                    - (Pihpkr * _P(rp, a, En, x)) / ((r2 - rp) * (r3 - rp))
                )
            )
            / (-rm + rp)
            + Kkr * VPhir3
        )
    ) / sqrt((1 - (En * En)) * (r1 - r3) * (r2 - r4))

    deltaOmegaR = -PI / (It * It) * deltaIt
    deltaOmegaPhi = deltaIPhi / It - IPhi / (It * It) * deltaIt

    return deltaOmegaPhi, 0.0, deltaOmegaR


@jit
def _KerrEqSpinFrequenciesCorrections_kernel(OmegaPhi, OmegaTheta, OmegaR, a, p, e, x):
    for i in range(len(OmegaPhi)):
        OmegaPhi[i], OmegaTheta[i], OmegaR[i] = (
            _KerrEqSpinFrequenciesCorrections_kernel_inner(a[i], p[i], e[i], x[i])
        )


def get_fundamental_frequencies_spin_corrections(
    a: Union[float, np.ndarray],
    p: Union[float, np.ndarray],
    e: Union[float, np.ndarray],
    x: Union[float, np.ndarray],
) -> tuple[Union[float, np.ndarray]]:
    r"""Get the leading-order correction term to the fundamental frequencies due to the spin of the secondary compact object.

    Currently only supported for equatorial orbits.

    arguments:
        a: Dimensionless spin of massive
            black hole. If other parameters are arrays and the spin is scalar,
            it will be cast to a 1D array.
        p: Values of separation,
            :math:`p`.
        e: Values of eccentricity,
            :math:`e`.
        x: Values of cosine of the
            inclination, :math:`x=\cos{I}`. Please note this is different from
            :math:`Y=\cos{\iota}`.

    returns:
        Tuple of (OmegaPhi, OmegaTheta, OmegaR). These are 1D arrays or scalar values depending on inputs.

    """

    assert np.all(is_close(np.abs(x), 1.0)), "Currently only supported for equatorial orbits."

    # check if inputs are scalar or array
    if not hasattr(p, "__len__"):
        # the kernel returns only the phi and r corrections; the polar correction
        # vanishes identically for the equatorial orbits supported here
        OmegaPhi, OmegaTheta, OmegaR = _KerrEqSpinFrequenciesCorrections_kernel_inner(
            a, p, e, x
        )
    else:
        p_in = np.atleast_1d(p)
        e_in = np.atleast_1d(e)
        x_in = np.atleast_1d(x)

        # cast the spin to the same size array as p
        if not hasattr(a, "__len__"):
            a_in = np.full_like(p_in, a)
        else:
            a_in = np.atleast_1d(a)

        assert len(a_in) == len(p_in)

        OmegaPhi = np.empty_like(p_in)
        OmegaTheta = np.zeros_like(p_in)
        OmegaR = np.empty_like(p_in)
        # get frequencies
        _KerrEqSpinFrequenciesCorrections_kernel(
            OmegaPhi, OmegaTheta, OmegaR, a_in, p_in, e_in, x_in
        )

    return (OmegaPhi, OmegaTheta, OmegaR)


#####################################
# ------ CONSTANTS OF MOTION ------ #
#####################################


# The constants of motion follow Schmidt (2002) and 2102.02713 (A13-A17). At each
# radial turning point r1 = p / (1 - e) and r2 = p / (1 + e), the radial potential
# vanishes, which gives two equations
#     f(r) E^2 - 2 g(r) E L - h(r) L^2 - d(r) = 0.
# The unscaled h contains (1 - x^2) / x^2, which loses precision near polar orbits
# and diverges at x = 0. Writing L = x * ell, the equations become
#     f(r) E^2 - 2 g~(r) E ell - h~(r) ell^2 - d(r) = 0,
# with g~ = x g and h~ = x^2 h. This is the same system with (g, h, L) replaced by
# (g~, h~, ell), so the closed-form solution of Schmidt applies unchanged, and every
# rescaled quantity stays finite as x -> 0.
#
# In the code, _g returns the unscaled g = 2 a r, and the factor of x in g~ is
# applied by the callers. _h_scaled returns h~ directly. The functions take
# x2 = x^2 instead of zm = sqrt(1 - x^2), because recovering x^2 as 1 - zm^2 also
# loses precision for small x.


@jit
def _CapitalDelta(r, a):
    # See e.g. Schmidt (2002) Eq. (3)
    return (r * r) - 2.0 * r + (a * a)


@jit
def _f(r, a, x2):
    # Schmidt (2002) Eq. (B.6)
    return (r * r * r * r) + (a * a) * (
        r * (r + 2.0) + (1.0 - x2) * _CapitalDelta(r, a)
    )


@jit
def _g(r, a):
    # Schmidt (2002) Eq. (B.7)
    # unscaled g; the rescaled g~ = x * _g is formed by the callers
    return 2.0 * a * r


@jit
def _h_scaled(r, a, x2):
    # Schmidt (2002) Eq. (B.8) scaled by x^2
    # h~ = x^2 h(r) = x^2 r (r - 2) + (1 - x^2) Delta(r)
    #    = r (r - 2) + (1 - x^2) a^2
    return r * (r - 2.0) + (1.0 - x2) * (a * a)


@jit
def _d(r, a, x2):
    # Schmidt (2002) Eq. (B.9)
    return ((r * r) + (a * a) * (1.0 - x2)) * _CapitalDelta(r, a)


# Divided differences [F] = (F(r1) - F(r2)) / (r1 - r2). Each F is a polynomial in
# r, so [F] is written in closed form with the factor (r1 - r2) divided out
# analytically, e.g. [r^2] = r1 + r2. This avoids subtracting nearly equal values
# when r1 ~ r2 (small e). They reduce to dF/dr when r1 = r2 (e = 0).
# All take the same arguments as their parent function, even when some are unused.


@jit
def _f_divdiff(r1, r2, a, x2):
    s = r1 + r2
    return s * (r1 * r1 + r2 * r2) + (a * a) * (s + 2.0 + (1.0 - x2) * (s - 2.0))


@jit
def _g_divdiff(r1, r2, a):
    return 2.0 * a


@jit
def _h_scaled_divdiff(r1, r2, a, x2):
    return r1 + r2 - 2.0


@jit
def _d_divdiff(r1, r2, a, x2):
    # d = u(r) Delta(r) with u(r) = r^2 + a^2 (1 - x^2), so by the product rule
    # [d] = [u] Delta(r1) + u(r2) [Delta], with [u] = r1 + r2, [Delta] = r1 + r2 - 2
    return (r1 + r2) * _CapitalDelta(r1, a) + ((r2 * r2) + (a * a) * (1.0 - x2)) * (
        r1 + r2 - 2.0
    )


@jit
def _KerrGeoEnergy(a, p, e, x):
    x2 = x * x

    if abs(x) == 1.0:
        sgnax = 1 if a * x > 0 else -1
        denom = (
            -4.0 * (a * a) * ((-1 + (e * e)) * (-1 + (e * e)))
            + ((3 + (e * e) - p) * (3 + (e * e) - p)) * p
        )
        numer = (-1 + (e * e)) * (
            (a * a) * (1 + 3 * (e * e) + p)
            + p
            * (
                -3
                - (e * e)
                + p
                - sgnax
                * 2
                * sqrt(
                    (
                        (a * a * a * a * a * a) * ((-1 + (e * e)) * (-1 + (e * e)))
                        + (a * a) * (-4 * (e * e) + ((-2 + p) * (-2 + p))) * (p * p)
                        + 2 * (a * a * a * a) * p * (-2 + p + (e * e) * (2 + p))
                    )
                    / (p * p * p)
                )
            )
        )

        if abs(denom) < 1e-14 or abs(numer) < 1e-14:
            ratio = 0.0
        else:
            ratio = numer / denom

        return sqrt(1.0 - ((1.0 - (e * e)) * (1.0 + ratio)) / p)

    # Each combination F(r1) G(r2) - G(r1) F(r2) equals
    # (r1 - r2) * ([F] G(r2) - F(r2) [G]) where
    # [F] and [G] are divided differences
    #
    # The common factor (r1 - r2) cancels in the expression for E below,
    # so it is dropped. This avoids the cancellation that the
    # direct differences suffer for small e
    #
    # At e = 0 the divided differences become derivatives and the
    # result is Scott's spherical formulas in A13-A17 of 2102.02713
    #
    # g2 and dg use the unscaled g; the factors of x from g~ = x g are
    # inserted explicitly in the formula for E below
    r1 = p / (1.0 - e)
    r2 = p / (1.0 + e)
    d2 = _d(r2, a, x2)
    f2 = _f(r2, a, x2)
    g2 = _g(r2, a)
    h2 = _h_scaled(r2, a, x2)
    dd = _d_divdiff(r1, r2, a, x2)
    df = _f_divdiff(r1, r2, a, x2)
    dg = _g_divdiff(r1, r2, a)
    dh = _h_scaled_divdiff(r1, r2, a, x2)

    Kappa = dd * h2 - d2 * dh
    Epsilon = dd * g2 - d2 * dg
    Rho = df * h2 - f2 * dh
    Eta = df * g2 - f2 * dg
    Sigma = dg * h2 - g2 * dh

    # Kappa and Rho involve only f, h~ and d, so they are already the values
    # of the rescaled system. Epsilon, Eta and Sigma are each linear in g, so
    # their rescaled values are x times those above. Substituting into Schmidt's
    # formula gives the factors of x2 below, and the square root picks up a
    # factor |x|. Combined with Schmidt's sign sgn(a x), this leaves sgn(a) * x.
    sgna = 1 if a > 0 else -1
    return sqrt(
        (
            Kappa * Rho
            + 2.0 * x2 * Epsilon * Sigma
            - sgna
            * 2.0
            * x
            * sqrt(
                Sigma
                * (
                    x2 * Sigma * Epsilon * Epsilon
                    + Rho * Epsilon * Kappa
                    - Eta * Kappa * Kappa
                )
            )
        )
        / (Rho * Rho + 4.0 * x2 * Eta * Sigma)
    )


@jit
def _KerrGeoScaledAngularMomentum(a, p, e, x, En):
    # ell = L / x, finite at x = 0. Solves the rescaled equation at r1 for ell,
    # with g~ = x g and h~. The sign of L comes from the factor of x in
    # _KerrGeoAngularMomentum, so the root here always takes +sqrt
    r1 = p / (1 - e)
    x2 = x * x

    g = x * _g(r1, a)
    h = _h_scaled(r1, a, x2)

    return (
        -En * g + sqrt(-_d(r1, a, x2) * h + (En * En) * (g * g + _f(r1, a, x2) * h))
    ) / h


@jit
def _KerrGeoAngularMomentum(a, p, e, x, En):
    return x * _KerrGeoScaledAngularMomentum(a, p, e, x, En)


@jit
def _KerrGeoCarterConstant(a, p, e, x, En, L):
    # Q = (1 - x^2) * (a^2 (1 - E^2) + ell^2), with ell = L / x
    # At x = 0, L = 0 carries no information, so ell is recomputed directly
    if x == 0.0:
        ell = _KerrGeoScaledAngularMomentum(a, p, e, x, En)
    else:
        ell = L / x
    return (1 - x * x) * ((a * a) * (1 - (En * En)) + ell * ell)


@jit
def _KerrGeoConstantsOfMotion_kernel_inner(a, p, e, x):
    E_out = _KerrGeoEnergy(a, p, e, x)
    L_out = _KerrGeoAngularMomentum(a, p, e, x, E_out)
    Q_out = _KerrGeoCarterConstant(a, p, e, x, E_out, L_out)
    return E_out, L_out, Q_out


@jit
def _KerrGeoConstantsOfMotion_kernel(E_out, L_out, Q_out, a, p, e, x):
    for i in range(len(p)):
        E_out[i], L_out[i], Q_out[i] = _KerrGeoConstantsOfMotion_kernel_inner(
            a[i], p[i], e[i], x[i]
        )


def get_kerr_geo_constants_of_motion(
    a: Union[float, np.ndarray],
    p: Union[float, np.ndarray],
    e: Union[float, np.ndarray],
    x: Union[float, np.ndarray],
) -> tuple[Union[float, np.ndarray]]:
    r"""Get Kerr constants of motion.

    Determines the constants of motion: :math:`(E, L, Q)` associated with a
    geodesic orbit in the generic Kerr spacetime.

    arguments:
        a: Dimensionless spin of massive
            black hole. If other parameters are arrays and the spin is scalar,
            it will be cast to a 1D array.
        p: Values of separation,
            :math:`p`.
        e: Values of eccentricity,
            :math:`e`.
        x: Values of cosine of the
            inclination, :math:`x=\cos{I}`. Please note this is different from
            :math:`Y=\cos{\iota}`.

    returns:
        tuple: Tuple of (E, L, Q). These are 1D arrays or scalar values depending on inputs.
    """

    # check if inputs are scalar or array
    if not hasattr(p, "__len__"):
        E, L, Q = _KerrGeoConstantsOfMotion_kernel_inner(a, p, e, x)
    else:
        p_in = np.atleast_1d(p)
        e_in = np.atleast_1d(e)
        x_in = np.atleast_1d(x)

        # cast the spin to the same size array as p
        if not hasattr(a, "__len__"):
            a_in = np.full_like(p_in, a)
        else:
            a_in = np.atleast_1d(a)

        assert len(a_in) == len(p_in)

        E = np.empty_like(p_in)
        L = np.empty_like(p_in)
        Q = np.empty_like(p_in)

        # get constants of motion
        _KerrGeoConstantsOfMotion_kernel(E, L, Q, a_in, p_in, e_in, x_in)

    return (E, L, Q)


@jit
def _ELQ_to_pex_kernel_inner(a, E, Lz, Q):
    # implements the mapping from orbit integrals
    # (E, Lz, Q) to orbit geometry (p, e, x).  Also provides the
    # roots r3 and r4 of the Kerr radial geodesic function.

    # Scott A. Hughes (sahughes@mit.edu) code extracted from Gremlin
    # and converted to standalone form 13 Jan 2024.

    if Q < 1.0e-14:  #  equatorial
        E2m1 = E * E - 1.0
        A2 = 2.0 / E2m1
        A1 = a * a - Lz * Lz / E2m1
        A0 = 2.0 * (a * E - Lz) * (a * E - Lz) / E2m1

        rp, ra, r3 = _solveCubic(A2, A1, A0)

        p = 2.0 * ra * rp / (ra + rp)
        e = (ra - rp) / (ra + rp)

        if Lz > 0.0:
            x = 1.0
        else:
            x = -1.0

    else:  # non-equatorial
        a2 = a * a
        E2m1 = (E - 1) * (E + 1.0)
        aEmLz = a * E - Lz
        #
        # The quartic: r^4 + A3 r^3 + A2 r^2 + A1 r + A0 == 0.
        # Kerr radial function divided by E^2 - 1.
        #
        A0 = -a2 * Q / E2m1
        A1 = 2.0 * (Q + aEmLz * aEmLz) / E2m1
        A2 = (a2 * E2m1 - Lz * Lz - Q) / E2m1
        A3 = 2.0 / E2m1
        #
        # Definitions following Wolters (https:#quarticequations.com)
        #
        B0 = A0 + A3 * (-0.25 * A1 + A3 * (0.0625 * A2 - 0.01171875 * A3 * A3))
        B1 = A1 + A3 * (-0.5 * A2 + 0.125 * A3 * A3)
        B2 = A2 - 0.375 * A3 * A3
        #
        # Definitions needed for the resolvent cubic: z^3 + C2 z^2 + C1 z + C0 == 0
        #
        C0 = -0.015625 * B1 * B1
        C1 = 0.0625 * B2 * B2 - 0.25 * B0
        C2 = 0.5 * B2
        #
        rtQnr = sqrt(C2 * C2 / 9.0 - C1 / 3.0)
        Rnr = C2 * (C2 * C2 / 27.0 - C1 / 6.0) + C0 / 2.0

        qty = Rnr / (rtQnr * rtQnr * rtQnr)
        # qty -> -1 for near-spherical orbits (qty + 1 ~ e^2), but carries rounding of up to
        # ~1e-12 here (it can land that far below -1), which swamps the signal from e below
        # ~1e-6. Those orbits are therefore returned as circular (e = 0), which also keeps an
        # exactly circular orbit exactly circular. A conditioning limit, not an edge tolerance:
        # resolving smaller e needs a reformulation of the root-finding near e = 0.
        if qty + 1 < 1e-13:
            theta = PI
        else:
            theta = acos(qty)
        #
        # zN = cubic zero N
        #
        rtz1 = sqrt(-2.0 * rtQnr * cos((theta + 2.0 * PI) / 3.0) - C2 / 3.0)
        z2 = -2.0 * rtQnr * cos((theta - 2.0 * PI) / 3.0) - C2 / 3.0
        z3 = -2.0 * rtQnr * cos(theta / 3.0) - C2 / 3.0
        rtz2z3 = sqrt(z2 * z3)
        #
        # Now assemble the roots of the quartic.  Note that M/(2(1 - E^2)) = -0.25*A3.
        #
        if B1 > 0:
            sgnB1 = 1.0
        else:
            sgnB1 = -1.0

        rttermmin = sqrt(z2 + z3 - 2.0 * sgnB1 * rtz2z3)
        rttermplus = sqrt(z2 + z3 + 2.0 * sgnB1 * rtz2z3)
        r1 = -0.25 * A3 + rtz1 + rttermmin
        r2 = -0.25 * A3 + rtz1 - rttermmin
        # r3 = -0.25 * A3 - rtz1 + rttermplus
        r4 = -0.25 * A3 - rtz1 - rttermplus

        # check for hyperbolic orbits switching the order of the roots
        if r2 > r1:
            ra = r4
            rp = r1
        else:
            ra = r1
            rp = r2

        p = 2.0 * ra * rp / (ra + rp)
        e = (ra - rp) / (ra + rp)
        #
        # Note that omE2 = 1 - E^2 = -E2m1 = -(E^2 - 1)
        #
        QpLz2ma2omE2 = Q + Lz * Lz + a2 * E2m1
        denomsqr = QpLz2ma2omE2 + sqrt(
            QpLz2ma2omE2 * QpLz2ma2omE2 - 4.0 * Lz * Lz * a2 * E2m1
        )
        x = sqrt(2.0) * Lz / sqrt(denomsqr)

    return p, e, x


@jit
def _ELQ_to_pex_kernel(p, e, x, a, E, Lz, Q):
    for i in range(len(p)):
        p[i], e[i], x[i] = _ELQ_to_pex_kernel_inner(a[i], E[i], Lz[i], Q[i])


def ELQ_to_pex(
    a: Union[float, np.ndarray],
    E: Union[float, np.ndarray],
    Lz: Union[float, np.ndarray],
    Q: Union[float, np.ndarray],
) -> tuple[Union[float, np.ndarray]]:
    """Convert from Kerr constants of motion to orbital elements.

    arguments:
        a: Dimensionless spin of massive
            black hole. If other parameters are arrays and the spin is scalar,
            it will be cast to a 1D array.
        E: Values of energy,
            :math:`E`.
        Lz: Values of angular momentum,
            :math:`L_z`.
        Q: Values of the Carter constant,
            :math:`Q`.

    returns:
        Tuple of (OmegaPhi, OmegaTheta, OmegaR). These are 1D arrays or scalar values depending on inputs.
    """
    # check if inputs are scalar or array
    if not hasattr(E, "__len__"):
        # get frequencies
        p, e, x = _ELQ_to_pex_kernel_inner(a, E, Lz, Q)

    else:
        # broadcast all inputs (including scalars, e.g. Q = 0 for equatorial orbits) to a
        # common 1D shape, as the kernel indexes each of them elementwise
        a_in, E_in, Lz_in, Q_in = (
            np.ascontiguousarray(v, dtype=np.float64)
            for v in np.broadcast_arrays(
                *(np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (a, E, Lz, Q))
            )
        )

        p = np.empty_like(E_in)
        e = np.empty_like(E_in)
        x = np.empty_like(E_in)

        # get frequencies
        _ELQ_to_pex_kernel(p, e, x, a_in, E_in, Lz_in, Q_in)

    return (p, e, x)


############################
# ------ SEPARATRIX ------ #
############################


@jit(signature_or_function="(float64, UniTuple(float64, 3))")
def _separatrix_polynomial_full(p, args):
    a = args[0]
    e = args[1]
    x = args[2]
    return (
        -4 * (3 + e) * pow(p, 11)
        + pow(p, 12)
        + pow(a, 12) * pow(-1 + e, 4) * pow(1 + e, 8) * pow(-1 + x, 4) * pow(1 + x, 4)
        - 4
        * pow(a, 10)
        * (-3 + e)
        * pow(-1 + e, 3)
        * pow(1 + e, 7)
        * p
        * pow(-1 + pow(x, 2), 4)
        - 4
        * pow(a, 8)
        * (-1 + e)
        * pow(1 + e, 5)
        * pow(p, 3)
        * pow(-1 + x, 3)
        * pow(1 + x, 3)
        * (
            7
            - 7 * pow(x, 2)
            - pow(e, 2) * (-13 + pow(x, 2))
            + pow(e, 3) * (-5 + pow(x, 2))
            + 7 * e * (-1 + pow(x, 2))
        )
        + 8
        * pow(a, 6)
        * (-1 + e)
        * pow(1 + e, 3)
        * pow(p, 5)
        * pow(-1 + pow(x, 2), 2)
        * (
            3
            + e
            + 12 * pow(x, 2)
            + 4 * e * pow(x, 2)
            + pow(e, 3) * (-5 + 2 * pow(x, 2))
            + pow(e, 2) * (1 + 2 * pow(x, 2))
        )
        - 8
        * pow(a, 4)
        * pow(1 + e, 2)
        * pow(p, 7)
        * (-1 + x)
        * (1 + x)
        * (
            -3
            + e
            + 15 * pow(x, 2)
            - 5 * e * pow(x, 2)
            + pow(e, 3) * (-5 + 3 * pow(x, 2))
            + pow(e, 2) * (-1 + 3 * pow(x, 2))
        )
        + 4
        * pow(a, 2)
        * pow(p, 9)
        * (
            -7
            - 7 * e
            + pow(e, 3) * (-5 + 4 * pow(x, 2))
            + pow(e, 2) * (-13 + 12 * pow(x, 2))
        )
        + 2
        * pow(a, 8)
        * pow(-1 + e, 2)
        * pow(1 + e, 6)
        * pow(p, 2)
        * pow(-1 + pow(x, 2), 3)
        * (
            2 * pow(-3 + e, 2) * (-1 + pow(x, 2))
            + pow(a, 2)
            * (
                pow(e, 2) * (-3 + pow(x, 2))
                - 3 * (1 + pow(x, 2))
                + 2 * e * (1 + pow(x, 2))
            )
        )
        - 2
        * pow(p, 10)
        * (
            -2 * pow(3 + e, 2)
            + pow(a, 2)
            * (
                -3
                + 6 * pow(x, 2)
                + pow(e, 2) * (-3 + 2 * pow(x, 2))
                + e * (-2 + 4 * pow(x, 2))
            )
        )
        + pow(a, 6)
        * pow(1 + e, 4)
        * pow(p, 4)
        * pow(-1 + pow(x, 2), 2)
        * (
            -16 * pow(-1 + e, 2) * (-3 - 2 * e + pow(e, 2)) * (-1 + pow(x, 2))
            + pow(a, 2)
            * (
                15
                + 6 * pow(x, 2)
                + 9 * pow(x, 4)
                + pow(e, 2) * (26 + 20 * pow(x, 2) - 2 * pow(x, 4))
                + pow(e, 4) * (15 - 10 * pow(x, 2) + pow(x, 4))
                + 4 * pow(e, 3) * (-5 - 2 * pow(x, 2) + pow(x, 4))
                - 4 * e * (5 + 2 * pow(x, 2) + 3 * pow(x, 4))
            )
        )
        - 4
        * pow(a, 4)
        * pow(1 + e, 2)
        * pow(p, 6)
        * (-1 + x)
        * (1 + x)
        * (
            -2 * (11 - 14 * pow(e, 2) + 3 * pow(e, 4)) * (-1 + pow(x, 2))
            + pow(a, 2)
            * (
                5
                - 5 * pow(x, 2)
                - 9 * pow(x, 4)
                + 4 * pow(e, 3) * pow(x, 2) * (-2 + pow(x, 2))
                + pow(e, 4) * (5 - 5 * pow(x, 2) + pow(x, 4))
                + pow(e, 2) * (6 - 6 * pow(x, 2) + 4 * pow(x, 4))
            )
        )
        + pow(a, 2)
        * pow(p, 8)
        * (
            -16 * pow(1 + e, 2) * (-3 + 2 * e + pow(e, 2)) * (-1 + pow(x, 2))
            + pow(a, 2)
            * (
                15
                - 36 * pow(x, 2)
                + 30 * pow(x, 4)
                + pow(e, 4) * (15 - 20 * pow(x, 2) + 6 * pow(x, 4))
                + 4 * pow(e, 3) * (5 - 12 * pow(x, 2) + 6 * pow(x, 4))
                + 4 * e * (5 - 12 * pow(x, 2) + 10 * pow(x, 4))
                + pow(e, 2) * (26 - 72 * pow(x, 2) + 44 * pow(x, 4))
            )
        )
    )


@jit(signature_or_function="(float64, UniTuple(float64, 2))")
def _separatrix_polynomial_polar(p, args):
    a = args[0]
    e = args[1]
    return (
        pow(a, 6) * pow(-1 + e, 2) * pow(1 + e, 4)
        + pow(p, 5) * (-6 - 2 * e + p)
        + pow(a, 2)
        * pow(p, 3)
        * (-4 * (-1 + e) * pow(1 + e, 2) + (3 + e * (2 + 3 * e)) * p)
        - pow(a, 4)
        * pow(1 + e, 2)
        * p
        * (6 + 2 * pow(e, 3) + 2 * e * (-1 + p) - 3 * p - 3 * pow(e, 2) * (2 + p))
    )


@jit(signature_or_function="(float64, UniTuple(float64, 2))")
def _separatrix_polynomial_equat(p, args):
    a = args[0]
    e = args[1]
    return (
        pow(a, 4) * pow(-3 - 2 * e + pow(e, 2), 2)
        + pow(p, 2) * pow(-6 - 2 * e + p, 2)
        - 2 * pow(a, 2) * (1 + e) * p * (14 + 2 * pow(e, 2) + 3 * p - e * p)
    )


@jit(signature_or_function="(float64, float64)")
def _separatrix_polar_linear_correction(a, p0):
    return -(
        pow(0.6666666666666666, 0.5)
        * pow(
            (6 + p0 * (-14 + 15 * p0)) * pow(a, 8)
            + pow(a, 10)
            + 2 * (-24 + 5 * p0 * (-4 + 5 * p0)) * pow(a, 6) * pow(p0, 2)
            + 2 * (110 + 7 * p0 * (-6 + 5 * p0)) * pow(a, 4) * pow(p0, 4)
            + (-224 + 3 * p0 * (-56 + 15 * p0)) * pow(a, 2) * pow(p0, 6)
            + (270 + 11 * (-10 + p0) * p0) * pow(p0, 8),
            -0.5,
        )
        * pow(
            pow(a, 2)
            * (
                3 * (-4 + p0) * p0 * pow(a, 8)
                + pow(a, 10)
                + 2 * (18 + p0 * (-14 + 3 * p0)) * pow(a, 6) * pow(p0, 2)
                + 2 * (-18 + p0 * (6 + 5 * p0)) * pow(a, 4) * pow(p0, 4)
                + (44 + 9 * (-4 + p0) * p0) * pow(a, 2) * pow(p0, 6)
                + 3 * (-4 + pow(p0, 2)) * pow(p0, 8)
            ),
            0.5,
        )
    )


@jit(signature_or_function="(float64, float64, float64)")
def _separatrix_polar_quadratic_correction(a, p0, p1):
    return (
        (
            6
            * pow(a, 2)
            * (
                2 * (-2 + p0) * p0 * (-3 + 2 * p0) * pow(a, 6)
                + (-2 + p0) * pow(a, 8)
                + 2 * (-12 + 5 * p0 * (1 + p0)) * pow(a, 4) * pow(p0, 3)
                + 2 * (22 + 3 * p0 * (-7 + 2 * p0)) * pow(a, 2) * pow(p0, 5)
                + (-16 + 5 * pow(p0, 2)) * pow(p0, 7)
            )
            + (
                4 * p0 * (12 + 5 * (3 - 5 * p0) * p0) * pow(a, 6)
                + (7 - 15 * p0) * pow(a, 8)
                - 10 * (44 + 21 * (-1 + p0) * p0) * pow(a, 4) * pow(p0, 3)
                + 12 * (56 + (49 - 15 * p0) * p0) * pow(a, 2) * pow(p0, 5)
                - 5 * (216 + 11 * (-9 + p0) * p0) * pow(p0, 7)
            )
            * pow(p1, 2)
        )
        * pow(
            (6 + p0 * (-14 + 15 * p0)) * pow(a, 8)
            + pow(a, 10)
            + 2 * (-24 + 5 * p0 * (-4 + 5 * p0)) * pow(a, 6) * pow(p0, 2)
            + 2 * (110 + 7 * p0 * (-6 + 5 * p0)) * pow(a, 4) * pow(p0, 4)
            + (-224 + 3 * p0 * (-56 + 15 * p0)) * pow(a, 2) * pow(p0, 6)
            + (270 + 11 * (-10 + p0) * p0) * pow(p0, 8),
            -1,
        )
    ) / 3.0


@jit(signature_or_function="(float64, float64, float64, float64)")
def _separatrix_polar_cubic_correction(a, p0, p1, p2):
    return (
        pow(p1, -1)
        * (
            -6 * pow(a, 12)
            - 60 * (216 + 11 * (-9 + p0) * p0) * p2 * pow(p0, 7) * pow(p1, 2)
            + 6 * pow(a, 10) * (4 * p0 * (3 + p2) - p2 * (8 + p2) + 2 * pow(p1, 2))
            - 45 * (168 + 11 * (-8 + p0) * p0) * pow(p0, 6) * pow(p1, 4)
            + 3
            * pow(a, 8)
            * (
                8 * (7 + 4 * p2) * pow(p0, 3)
                - 4 * pow(p0, 4)
                + 4 * (12 + 7 * p2) * pow(p1, 2)
                + 2 * pow(p0, 2) * (-36 - p2 * (56 + 15 * p2) + 24 * pow(p1, 2))
                + 4 * p0 * (p2 * (24 + 7 * p2) - (28 + 15 * p2) * pow(p1, 2))
                - 5 * pow(p1, 4)
                - 12 * pow(p2, 2)
            )
            - 6 * (270 + 11 * (-10 + p0) * p0) * pow(p0, 8) * pow(p2, 2)
            + 6
            * pow(a, 2)
            * pow(p0, 4)
            * (
                2 * pow(p0, 2) * (-112 + 45 * pow(p0, 2)) * pow(p1, 2)
                + 4
                * p0
                * p2
                * (
                    pow(p0, 2) * (-16 + 5 * pow(p0, 2))
                    + 6 * (56 + (49 - 15 * p0) * p0) * pow(p1, 2)
                )
                + 14 * (40 + 3 * (14 - 5 * p0) * p0) * pow(p1, 4)
                + (224 + 3 * (56 - 15 * p0) * p0) * pow(p0, 2) * pow(p2, 2)
            )
            + 4
            * pow(a, 6)
            * (
                6 * (-7 + 10 * p2) * pow(p0, 5)
                + 4 * pow(p0, 6)
                + 12
                * pow(p0, 3)
                * (p2 * (-12 + 5 * p2) + 5 * (2 - 5 * p2) * pow(p1, 2))
                + 12 * pow(p1, 4)
                + 6 * p0 * (24 * p2 * pow(p1, 2) + 5 * pow(p1, 4))
                + 3 * pow(p0, 4) * (12 + 20 * p2 + 50 * pow(p1, 2) - 25 * pow(p2, 2))
                + 3
                * pow(p0, 2)
                * (12 * (-6 + 5 * p2) * pow(p1, 2) - 25 * pow(p1, 4) + 24 * pow(p2, 2))
            )
            + 2
            * pow(a, 4)
            * pow(p0, 2)
            * (
                12 * (5 + 12 * p2) * pow(p0, 5)
                - 15 * pow(p0, 6)
                + pow(p0, 4) * (-44 - 42 * p2 * (12 + 5 * p2) + 504 * pow(p1, 2))
                + 12
                * pow(p0, 3)
                * (p2 * (44 + 21 * p2) - 21 * (6 + 5 * p2) * pow(p1, 2))
                - 660 * pow(p1, 4)
                + 60 * p0 * (-44 * p2 * pow(p1, 2) + 7 * pow(p1, 4))
                - 15
                * pow(p0, 2)
                * (-4 * (22 + 21 * p2) * pow(p1, 2) + 35 * pow(p1, 4) + 44 * pow(p2, 2))
            )
        )
        * pow(
            (6 + p0 * (-14 + 15 * p0)) * pow(a, 8)
            + pow(a, 10)
            + 2 * (-24 + 5 * p0 * (-4 + 5 * p0)) * pow(a, 6) * pow(p0, 2)
            + 2 * (110 + 7 * p0 * (-6 + 5 * p0)) * pow(a, 4) * pow(p0, 4)
            + (-224 + 3 * p0 * (-56 + 15 * p0)) * pow(a, 2) * pow(p0, 6)
            + (270 + 11 * (-10 + p0) * p0) * pow(p0, 8),
            -1,
        )
    ) / 12.0


@jit(signature_or_function="(float64, float64, float64)")
def _separatrix_near_polar_expansion(a, p0, x):
    p1 = _separatrix_polar_linear_correction(a, p0)
    p2 = _separatrix_polar_quadratic_correction(a, p0, p1)
    p3 = _separatrix_polar_cubic_correction(a, p0, p1, p2)
    return p0 + p1 * x + p2 * x**2 + p3 * x**3


@jit_no_cache(signature_or_function="(float64, float64, float64, float64)")
def _get_separatrix_kernel_inner(a: float, e: float, x: float, tol: float):
    if a < 0:
        a = -a
        x = -x

    if a == 0:
        # Schwarzschild
        return 6 + 2 * e

    # equatorial within tolerance: just off x = +-1 the full polynomial's bracket degenerates
    if abs(abs(x) - 1.0) <= edge_tol_jit(1.0):
        x = 1.0 if x > 0 else -1.0

    if abs(x) == 1.0 and a * x > 0:  # Eccentric Prograde Equatorial
        x_lo = 1.0 + e
        x_hi = 6.0 + 2.0 * e

        p_sep = _brentq_jit(_separatrix_polynomial_equat, x_lo, x_hi, (a, e), tol)
        return p_sep

    elif abs(x) == 1.0 and a * x < 0:  # Eccentric Retrograde Equatorial
        x_lo = 6 + 2.0 * e
        x_hi = 5 + e + 4 * sqrt(1 + e)

        p_sep = _brentq_jit(_separatrix_polynomial_equat, x_lo, x_hi, (a, e), tol)
        return p_sep

    else:
        # solve for polar p_sep
        x_lo = 1.0 + sqrt(3.0) + sqrt(3.0 + 2.0 * sqrt(3.0))
        x_hi = 8.0

        polar_p_sep = _brentq_jit(_separatrix_polynomial_polar, x_lo, x_hi, (a, e), tol)

        if x == 0.0:
            return polar_p_sep

        elif abs(x) <= 1e-2:
            return _separatrix_near_polar_expansion(a, polar_p_sep, x)

        elif x > 0.0:
            x_lo = 1.0 + e
            x_hi = 6 + 2.0 * e

            equat_p_sep = _brentq_jit(
                _separatrix_polynomial_equat, x_lo, x_hi, (a, e), tol
            )

            x_lo = equat_p_sep
            x_hi = polar_p_sep

        else:
            x_lo = polar_p_sep
            x_hi = 12.0

        p_sep = _brentq_jit(_separatrix_polynomial_full, x_lo, x_hi, (a, e, x), tol)
        return p_sep


@jit_no_cache(
    signature_or_function="(float64[:], float64[:], float64[:], float64[:], float64)"
)
def _get_separatrix_kernel_cpu(
    p_sep: np.ndarray, a: np.ndarray, e: np.ndarray, x: np.ndarray, tol: float
):
    for i in range(len(a)):
        p_sep[i] = _get_separatrix_kernel_inner(a[i], e[i], x[i], tol)


@cuda_jit_no_cache
def _get_separatrix_kernel_gpu(
    p_sep: np.ndarray, a: np.ndarray, e: np.ndarray, x: np.ndarray, tol: float
):
    i = cuda.grid(1)
    if i < len(a):
        p_sep[i] = _get_separatrix_kernel_inner(a[i], e[i], x[i], tol)


def get_separatrix(
    a: Union[float, np.ndarray],
    e: Union[float, np.ndarray],
    x: Union[float, np.ndarray],
    tol: float = 1e-13,
    use_gpu: bool = False,
) -> Union[float, np.ndarray]:
    r"""Get separatrix in generic Kerr.

    Determines separatrix in generic Kerr from
    `Stein & Warburton 2020 <https://arxiv.org/abs/1912.07609>`_.

    arguments:
        a: Dimensionless spin of massive
            black hole. If other parameters are arrays and the spin is scalar,
            it will be cast to a 1D array.
        e: Values of eccentricity,
            :math:`e`.
        x: Values of cosine of the
            inclination, :math:`x=\cos{I}`. Please note this is different from
            :math:`Y=\cos{\iota}`.
        tol: Tolerance for root-finding. Default is 1e-13.

    returns:
        Separatrix value with shape based on input shapes.

    """
    # determines shape of input
    if not hasattr(e, "__len__"):
        return _get_separatrix_kernel_inner(a, e, x, tol)

    if use_gpu:
        import cupy as xp
    else:
        import numpy as xp

    e_in = xp.atleast_1d(e)

    if not hasattr(x, "__len__"):
        x_in = xp.full_like(e_in, x)
    else:
        x_in = xp.atleast_1d(x)

    # cast spin values if necessary
    if not hasattr(a, "__len__"):
        a_in = xp.full_like(e_in, a)
    else:
        a_in = xp.atleast_1d(a)

    assert len(a_in) == len(e_in) == len(x_in)

    separatrix = xp.empty_like(e_in, dtype=float)
    if use_gpu:
        threadsperblock = 256
        blockspergrid = (len(a_in) + (threadsperblock - 1)) // threadsperblock
        _get_separatrix_kernel_gpu[blockspergrid, threadsperblock](
            separatrix, a_in, e_in, x_in, tol
        )
    else:
        _get_separatrix_kernel_cpu(separatrix, a_in, e_in, x_in, tol)

    return separatrix


####################################
# ------ DARWIN FREQUENCIES ------ #
####################################


@jit
def RadialDarwinFrequency(a, p, e, x, En, L, Q, psi, chi):
    _, _, r3, r4 = _KerrGeoRadialRoots(a, p, e, En, Q)

    r = p / (1 + e * cos(psi))
    zm = sqrt(1 - x * x)
    z = zm * cos(chi)

    Delta = r * r + a * a - 2 * r
    varpi = sqrt(r * r + a * a)

    F = En * varpi * varpi - a * L

    dtdlambda = (F * pow(varpi, 2) / Delta - En * pow(a, 2) * (1 - pow(z, 2))) + a * L

    p3 = r3 * (1 - e)
    p4 = r4 * (1 + e)

    dpsidlambda = (1 / (1 - e * e)) * sqrt(
        (1 - En * En)
        * ((p - p3) - e * (p + p3 * cos(psi)))
        * ((p - p4) + e * (p - p4 * cos(psi)))
    )
    return dpsidlambda / dtdlambda


@jit
def PolarDarwinFrequency(a, p, e, x, En, L, psi, chi):
    r = p / (1 + e * cos(psi))
    Q = _KerrGeoCarterConstant(a, p, e, x, En, L)
    zm, zp = _KerrGeoPolarRoots(a, x, En, L, Q)
    z = zm * cos(chi)
    beta = a * a * (1 - En * En)

    Delta = r * r + a * a - 2 * r
    varpi = sqrt(r * r + a * a)

    F = En * varpi * varpi - a * L

    dtdlambda = (F * pow(varpi, 2) / Delta - En * pow(a, 2) * (1 - pow(z, 2))) + a * L
    dchidlambda = sqrt(zp * zp - beta * z * z)

    return dchidlambda / dtdlambda


@jit
def AzimuthalDarwinFrequency(a, p, e, x, En, L, psi, chi):
    r = p / (1 + e * cos(psi))
    zm = sqrt(1 - x * x)
    z = zm * cos(chi)

    Delta = r * r + a * a - 2 * r
    varpi = sqrt(r * r + a * a)
    F = En * varpi * varpi - a * L

    dtdlambda = (F * pow(varpi, 2) / Delta - En * pow(a, 2) * (1 - pow(z, 2))) + a * L
    dphidlambda = F * a / Delta + L / (1 - z * z) - a * En

    return dphidlambda / dtdlambda


##########################################
# ------ Y_TO_X MAPPING FUNCTIONS ------ #
##########################################

CIRCULAR_E_SWITCH = 1e-6
"""Below this eccentricity the Y -> x helpers use their circular (``e = 0``) formulas.

The eccentric formulas impose the turning-point conditions at ``r1`` and ``r2``, which coincide
as ``e -> 0``; the system degenerates and loses accuracy like ``eps / e`` (``~1e-4`` in ``x`` at
``e = 1e-14``, ``nan`` at ``1e-16``). The circular formulas replace the second condition with
its derivative and differ from the truth by ``O(e^2)``. The two errors balance near ``1e-6``
(both ``~1e-12``); this is a conditioning crossover, not an edge tolerance."""


@jit
def _d1(q, p, e, Y):
    p2 = p * p
    q2 = q * q
    inv_ep4 = 1.0 / ((1.0 + e) ** 4)

    if abs(q) >= 1.0 or abs(e) >= 1.0 or p <= 1.0 or abs(Y) > 1.0:
        raise ValueError("Parameter errors: _d1")
    elif e < CIRCULAR_E_SWITCH:
        return (p2 + q2 - 2.0 * p) * p2
    else:
        return (
            p2 * ((q2 * e * e) + (2.0 * q2 - 2.0 * p) * e + p2 + q2 - 2.0 * p) * inv_ep4
        )


@jit
def _f1(q, p, e, Y):
    p2 = p * p
    q2 = q * q
    inv_ep4 = 1.0 / ((1.0 + e) ** 4)

    if abs(q) >= 1.0 or abs(e) >= 1.0 or p <= 1.0 or abs(Y) > 1.0:
        raise ValueError("Parameter errors: _f1")
    elif e < CIRCULAR_E_SWITCH:
        return p2 * p2 + p2 * q2 + 2.0 * p * q2
    else:
        return (
            2.0
            * p
            * ((1.0 + e) ** 2 * (e + p / 2.0 + 1.0) * q2 + (p2 * p) / 2.0)
            * inv_ep4
        )


@jit
def _g1(q, p, e, Y):
    if abs(q) >= 1.0 or abs(e) >= 1.0 or p <= 1.0 or abs(Y) > 1.0:
        raise ValueError("Parameter errors: _g1")
    elif e < CIRCULAR_E_SWITCH:
        return 2.0 * q * p
    else:
        return 2.0 * q * p / (1.0 + e)


@jit
def _h1(q, p, e, Y):
    q2 = q * q
    p2 = p * p
    Y2 = Y * Y
    y2 = 1.0 - Y2
    inv_ep2 = 1.0 / ((1.0 + e) ** 2)

    if abs(q) >= 1.0 or abs(e) >= 1.0 or p <= 1.0 or abs(Y) > 1.0:
        raise ValueError("Parameter errors: _h1")
    elif e < CIRCULAR_E_SWITCH and Y == 1.0:
        return 2.0 * q * p
    elif e < CIRCULAR_E_SWITCH:
        return (p2 - 2.0 * p + y2 * q2) / Y2
    elif Y == 1.0:
        return (-2.0 * p * e + p2 - 2.0 * p) * inv_ep2
    else:
        return (
            (y2 * q2 * e * e + (2.0 * y2 * q2 - 2.0 * p) * e + y2 * q2 + p2 - 2.0 * p)
            * inv_ep2
            / Y2
        )


@jit
def _d2(q, p, e, Y):
    q2 = q * q
    p2 = p * p
    inv_em4 = 1.0 / ((-1.0 + e) ** 4)

    if abs(q) >= 1.0 or abs(e) >= 1.0 or p <= 1.0 or abs(Y) > 1.0:
        raise ValueError("Parameter errors: _d2")
    elif e < CIRCULAR_E_SWITCH:
        return 4.0 * p2 * p + 2.0 * p * q2 - 6.0 * p2
    else:
        return (
            p2
            * ((q2 * e * e) + (-2.0 * q2 + 2.0 * p) * e + p2 + q2 - 2.0 * p)
            * inv_em4
        )


@jit
def _f2(q, p, e, Y):
    q2 = q * q
    p2 = p * p
    inv_em4 = 1.0 / ((-1.0 + e) ** 4)

    if abs(q) >= 1.0 or abs(e) >= 1.0 or p <= 1.0 or abs(Y) > 1.0:
        raise ValueError("Parameter errors: _f2")
    elif e < CIRCULAR_E_SWITCH:
        return (2.0 * p + 2.0) * q2 + 4.0 * p2 * p
    else:
        return (
            -2.0
            * ((e - p / 2.0 - 1.0) * (-1.0 + e) ** 2 * q2 - (p2 * p) / 2.0)
            * p
            * inv_em4
        )


@jit
def _g2(q, p, e, Y):
    if abs(q) >= 1.0 or abs(e) >= 1.0 or p <= 1.0 or abs(Y) > 1.0:
        raise ValueError("Parameter errors: _g2")
    elif e < CIRCULAR_E_SWITCH:
        return 2.0 * q
    else:
        return -2.0 * q * p / (-1.0 + e)


@jit
def _h2(q, p, e, Y):
    q2 = q * q
    p2 = p * p
    Y2 = Y * Y
    y2 = 1.0 - Y2
    inv_em2 = 1.0 / ((-1.0 + e) ** 2)

    if abs(q) >= 1.0 or abs(e) >= 1.0 or p <= 1.0 or abs(Y) > 1.0:
        raise ValueError("Parameter errors: _h2")
    elif e < CIRCULAR_E_SWITCH and Y == 1.0:
        return 2.0 * p - 2.0
    elif e < CIRCULAR_E_SWITCH:
        return (2.0 * p - 2.0) / Y2
    elif Y == 1.0:
        return (2.0 * p * e + p2 - 2.0 * p) * inv_em2
    else:
        return (
            (y2 * q2 * e * e + (-2.0 * y2 * q2 + 2.0 * p) * e + y2 * q2 + p2 - 2.0 * p)
            * inv_em2
            / Y2
        )


@jit
def _PN_E(q, p, e, Y):
    d1, f1, g1, h1 = _d1(q, p, e, Y), _f1(q, p, e, Y), _g1(q, p, e, Y), _h1(q, p, e, Y)
    d2, f2, g2, h2 = _d2(q, p, e, Y), _f2(q, p, e, Y), _g2(q, p, e, Y), _h2(q, p, e, Y)

    kappa = d1 * h2 - d2 * h1
    epsilon = d1 * g2 - d2 * g1
    rho = f1 * h2 - f2 * h1
    eta = f1 * g2 - f2 * g1
    sigma = g1 * h2 - g2 * h1

    rhs_sqrt = sigma * (
        sigma * epsilon * epsilon + rho * epsilon * kappa - eta * kappa * kappa
    )
    rhs_numer = kappa * rho + 2.0 * epsilon * sigma
    rhs_denom = rho * rho + 4.0 * eta * sigma

    E_square = (rhs_numer - 2.0 * sqrt(rhs_sqrt)) / rhs_denom
    return sqrt(E_square)


@jit
def _PN_L(q, p, e, Y):
    E = _PN_E(q, p, e, Y)
    h2 = _h2(q, p, e, Y)
    rhs_first_term = -_g2(q, p, e, Y) * E / h2
    rhs_sqrt = rhs_first_term**2 + (_f2(q, p, e, Y) * E * E - _d2(q, p, e, Y)) / h2

    sgnY = 1 if Y > 0 else -1
    return rhs_first_term + sgnY * sqrt(rhs_sqrt)


@jit
def _PN_C(q, p, e, Y):
    L = _PN_L(q, p, e, Y)
    if Y == 1.0:
        return 0.0
    else:
        return L * L * ((1.0 / (Y * Y)) - 1.0)


@jit
def _Y_to_x_kernel_inner(a, p, e, Y):
    if abs(Y) == 1 or Y == 0.0:
        return Y

    E = _PN_E(a, p, e, Y)
    Lz = _PN_L(a, p, e, Y)
    Q = _PN_C(a, p, e, Y)

    a2 = a * a
    Lz2 = Lz * Lz
    E2m1 = (E - 1) * (E + 1.0)
    QpLz2ma2omE2 = Q + Lz2 + a2 * E2m1
    denomsqr = QpLz2ma2omE2 + sqrt(QpLz2ma2omE2 * QpLz2ma2omE2 - 4.0 * Lz2 * a2 * E2m1)
    x = sqrt(2.0) * Lz / sqrt(denomsqr)
    return x


@jit
def _Y_to_x_kernel(x, a, p, e, Y):
    for i in range(len(x)):
        Y_h = Y[i]
        if Y_h != 0.0:
            x[i] = _Y_to_x_kernel_inner(a[i], p[i], e[i], Y_h)
        else:
            x[i] = 0.0


def Y_to_x(
    a: Union[float, np.ndarray],
    p: Union[float, np.ndarray],
    e: Union[float, np.ndarray],
    Y: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    r"""Convert from :math:`Y=\cos{\iota}` to :math:`x_I=\cos{I}`.

    Converts between the two different inclination parameters. :math:`\cos{I}\equiv x_I`,
    where :math:`I` describes the orbit's inclination from the equatorial plane.
    :math:`\cos{\iota}\equiv Y`, where :math:`\cos{\iota}=L/\sqrt{L^2 + Q}`.

    arguments:
        a: Dimensionless spin of massive
            black hole. If other parameters are arrays and the spin is scalar,
            it will be cast to a 1D array.
        p: Values of separation,
            :math:`p`.
        e: Values of eccentricity,
            :math:`e`.
        Y: Values of PN cosine of inclination :math:`Y`.

    returns:
    :math:`x=\cos{I}` values with shape based on input shapes.

    TODO: inaccurate for retrograde orbits (:math:`Y < 0`). Against the exact inverse
    :func:`x_to_Y`, prograde inputs round-trip to machine precision, but ~98% of retrograde
    inputs do not (median error in :math:`x` of ~1.5e-6, up to ~2e-4), independently of
    :math:`e` and of the near-circular branch (``CIRCULAR_E_SWITCH``). Schwarzschild
    (:math:`a = 0`) is unaffected. Likely a sign or root-selection issue for
    :math:`Y < 0` in ``_PN_E`` / ``_PN_L``; not yet diagnosed.
    """

    # determines shape of input
    if not hasattr(p, "__len__"):
        x = _Y_to_x_kernel_inner(a, p, e, Y)
    else:
        p_in = np.atleast_1d(p)
        e_in = np.atleast_1d(e)
        Y_in = np.atleast_1d(Y)

        # cast spin values if necessary
        if not hasattr(a, "__len__"):
            a_in = np.full_like(e_in, a)
        else:
            a_in = np.atleast_1d(a)

        assert len(a_in) == len(e_in)

        x = np.empty_like(e_in)
        _Y_to_x_kernel(x, a_in, p_in, e_in, Y_in)

    return x


def x_to_Y(
    a: Union[float, np.ndarray],
    p: Union[float, np.ndarray],
    e: Union[float, np.ndarray],
    x: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    r"""Convert from :math:`x_I=\cos{I}` to :math:`Y=\cos{\iota}`.

    Converts between the two different inclination parameters. :math:`\cos{I}\equiv x_I`,
    where :math:`I` describes the orbit's inclination from the equatorial plane.
    :math:`\cos{\iota}\equiv Y`, where :math:`\cos{\iota}=L/\sqrt{L^2 + Q}`.

    arguments:
        a: Dimensionless spin of massive
            black hole. If other parameters are arrays and the spin is scalar,
            it will be cast to a 1D array.
        p: Values of separation,
            :math:`p`.
        e: Values of eccentricity,
            :math:`e`.
        x: Values of cosine of the
            inclination, :math:`x=\cos{I}`.

    returns:
        :math:`Y` values with shape based on input shapes.

    """

    # get constants of motion
    E, L, Q = get_kerr_geo_constants_of_motion(a, p, e, x)

    Y = L / np.sqrt(L**2 + Q)
    return Y
