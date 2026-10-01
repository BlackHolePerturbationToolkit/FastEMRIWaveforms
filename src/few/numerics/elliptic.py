r"""
Efficient implementations of elliptic integrals.

The complete integrals :math:`K`, :math:`E` and :math:`\Pi` are all special cases of
Bulirsch's `cel`, and are evaluated with its quadratically-convergent AGM iteration.

The incomplete integrals are obtained by applying the duplication theorem to compute
Carlson's symmetric forms, largely derived from Carlson's algorithms in the SLATEC
library. The RJ algorithm is based upon that of the scipy special function `elliprj`.
"""

from math import acos, acosh, asin, atan, atanh, cos, exp, floor, pi, sin, sqrt

import numpy as np

from ..core.jit import jit


@jit
def RF(x: float, y: float, z: float, tol: float = 5e-4, max_iter: int = 100) -> float:
    r"""
    Computes the Carlson symmetric form of the
    elliptic integral of the first kind, :math:`R_F`.

    Args:
        x: First argument, :math:`x >= 0`.
        y: Second argument, :math:`y >= 0`.
        z: Third argument, :math:`z >= 0`.
        tol: Numerical tolerance parameter (defaults to 5e-4)
        max_iter: Maximum number of iterations (defaults to 100)

    Returns:
        The Carlson symmetric form :math:`R_F`.
    """
    # Taylor expansion coefficients
    c1 = 1.0 / 24.0
    c2 = 3.0 / 44.0
    c3 = 1.0 / 14.0

    maxval = 1000
    iternum = 0
    while maxval > tol:
        if iternum > max_iter:
            raise RuntimeError(f"RF did not converge after {max_iter} iterations")

        xroot = sqrt(x)
        yroot = sqrt(y)
        zroot = sqrt(z)
        lamda = xroot * (yroot + zroot) + yroot * zroot

        x = (x + lamda) * 0.25
        y = (y + lamda) * 0.25
        z = (z + lamda) * 0.25

        mu = (x + y + z) / 3.0
        xdev = 2.0 - (mu + x) / mu
        ydev = 2.0 - (mu + y) / mu
        zdev = 2.0 - (mu + z) / mu
        maxval = max(abs(xdev), abs(ydev), abs(zdev))

        iternum += 1

    # Taylor expansion
    e2 = xdev * ydev - zdev * zdev
    e3 = xdev * ydev * zdev
    s = 1.0 + (c1 * e2 - 0.1 - c2 * e3) * e2 + c3 * e3
    drf = s / sqrt(mu)

    return drf


@jit
def RC(x: float, y: float, difftol: float = 1e-8) -> float:
    r"""
    Computes the reduced Carlson symmetric form of the
    elliptic integral of the first kind, :math:`R_C`.

    Unlike the other Carlson symmetric forms provided, this one
    can be computed analytically in terms of transcendental functions.

    Args:
        x: First argument, :math:`x >= 0`.
        y: Second argument, :math:`y >= 0`.
        difftol: Numerical tolerance parameter for determining whether to use an expansion around zero (defaults to 1e-8)

    Returns:
        The Carlson symmetric form :math:`R_J`.
    """

    diff = x - y
    # These bounds may need adjustment depending on the precision
    if diff < -difftol:
        return acos(sqrt(x / y)) / sqrt(-diff)
    elif diff > difftol:
        return acosh(sqrt(x / y)) / sqrt(diff)
    else:
        return 1 / sqrt(y)


@jit
def RJ(
    x: float, y: float, z: float, p: float, tol: float = 1e-5, max_iter: int = 100
) -> float:
    r"""
    Computes the Carlson symetric form of the
    elliptic integral of the second kind, :math:`R_J`.

    No more than one of :math:`(x, y, z)` may be equal to zero.

    Args:
        x: First argument, :math:`x >= 0`.
        y: Second argument, :math:`y >= 0`.
        z: Third argument, :math:`z >= 0`.
        p: Fourth argument, :math:`p > 0`.
        tol: Numerical tolerance parameter (defaults to 1e-8)
        max_iter: Maximum number of iterations (defaults to 100)

    Returns:
        The Carlson symetric form :math:`R_J`.
    """

    Am = (x + y + z + p + p) / 5.0
    delta = (p - x) * (p - y) * (p - z)

    xx = Am - x
    yy = Am - y
    zz = Am - z

    fterm = max(abs(xx), abs(yy), abs(zz), abs(Am - p)) / (tol / 5.0) ** 0.25

    d4m = 1.0

    # seed sm
    prm = sqrt(p)
    sx, sy, sz = sqrt(x), sqrt(y), sqrt(z)
    lam = sx * sz + sy * sx + sz * sy
    dm = (prm + sx) * (prm + sy) * (prm + sz)
    sm = dm * 0.5

    q = 0.25

    Am = (Am + lam) * q
    x = (x + lam) * q
    y = (y + lam) * q
    z = (z + lam) * q
    p = (p + lam) * q
    xx = xx * q
    yy = yy * q
    zz = zz * q
    d4m = d4m * q
    fterm = fterm * q

    aAm = abs(Am)

    iternum = 0
    errtmp = max(abs(xx), abs(yy), abs(zz), abs(Am - p))
    # while not (aAm > fterm and aAm > max(abs(xx), abs(yy), abs(zz), abs(Am - p))):
    while aAm <= fterm or aAm <= errtmp:
        if iternum > max_iter:
            raise RuntimeError(f"RJ did not converge after {max_iter} iterations")

        rm = sm * (sqrt(delta * d4m / (sm * sm) + 1.0) + 1.0)

        prm = sqrt(p)
        sx, sy, sz = sqrt(x), sqrt(y), sqrt(z)
        lam = sx * sz + sy * sx + sz * sy
        dm = (prm + sx) * (prm + sy) * (prm + sz)

        sm = (rm * dm - delta * (d4m * d4m)) * 0.5 / (dm + rm * d4m)

        Am = (Am + lam) * q
        x = (x + lam) * q
        y = (y + lam) * q
        z = (z + lam) * q
        p = (p + lam) * q
        xx = xx * q
        yy = yy * q
        zz = zz * q
        d4m = d4m * q
        fterm = fterm * q

        aAm = abs(Am)
        errtmp = max(abs(xx), abs(yy), abs(zz), abs(Am - p))

        iternum += 1

    # Recompute centroid
    Am = (x + y + z + p + p) / 5.0

    xx /= Am
    yy /= Am
    zz /= Am

    pp = -0.5 * (xx + yy + zz)
    pp2 = pp * pp
    xyz = xx * yy * zz

    # Elementary symmetric polynomials E_n
    e2 = xx * yy + zz * xx + yy * zz - 3.0 * pp2
    e3 = xyz + 2.0 * pp * (e2 + 2.0 * pp2)
    e4 = (2.0 * xyz + (e2 + 3.0 * pp2) * pp) * pp
    e5 = xyz * pp2

    # 7th-degree series coefficients (from DLMF 19.36.2)
    series = (
        1.0
        - 3.0 / 14.0 * e2
        + 1.0 / 6.0 * e3
        + 9.0 / 88.0 * e2 * e2
        - 3.0 / 22.0 * e4
        - 9.0 / 52.0 * e2 * e3
        + 3.0 / 26.0 * e5
        - 1.0 / 16.0 * e2 * e2 * e2
        + 3.0 / 40.0 * e3 * e3
        + 3.0 / 20.0 * e2 * e4
        + 45.0 / 272.0 * e2 * e2 * e3
        - 9.0 / 68.0 * (e3 * e4 + e2 * e5)
    )

    t2 = delta * d4m / (sm * sm)
    if abs(t2) < 1e-15:
        atan_term = 1.0
    elif t2 < 0.0:
        s = sqrt(-t2)
        atan_term = atanh(s) / s
    else:
        s = sqrt(t2)
        atan_term = atan(s) / s

    return d4m / Am ** (3 / 2) * series + 3.0 * atan_term / sm


@jit
def RD(x: float, y: float, z: float, tol: float = 5e-4, max_iter: int = 100) -> float:
    r"""
    Computes the reduced Carlson symmetric form of the
    elliptic integral of the second kind, :math:`R_D`.

    It is a requirement that :math:`x+y > 0`.

    Args:
        x: First argument, :math:`x >= 0`.
        y: Second argument, :math:`y >= 0`.
        z: Third argument, :math:`z > 0`.
        tol: Numerical tolerance parameter (defaults to 5e-4)
        max_iter: Maximum number of iterations (defaults to 100)

    Returns:
        The Carlson symmetric form :math:`R_D`.
    """

    # Taylor expansion coefficients
    c1 = 3.0 / 14.0
    c2 = 1.0 / 6.0
    c3 = 9.0 / 22.0
    c4 = 3.0 / 26.0

    sigma = 0.0
    power4 = 1.0

    maxval = 1000
    iternum = 0
    while maxval > tol:
        if iternum > max_iter:
            raise RuntimeError(f"RD did not converge after {max_iter} iterations")

        xroot = sqrt(x)
        yroot = sqrt(y)
        zroot = sqrt(z)
        lamda = xroot * (yroot + zroot) + yroot * zroot

        sigma += power4 / (zroot * (z + lamda))
        power4 *= 0.25

        x = (x + lamda) * 0.25
        y = (y + lamda) * 0.25
        z = (z + lamda) * 0.25

        mu = (x + y + 3.0 * z) * 0.2
        xdev = (mu - x) / mu
        ydev = (mu - y) / mu
        zdev = (mu - z) / mu
        maxval = max(abs(xdev), abs(ydev), abs(zdev))

        iternum += 1

    # Taylor expansion
    ea = xdev * ydev
    eb = zdev**2
    ec = ea - eb
    ed = ea - 6.0 * eb
    ef = ed + 2 * ec

    s1 = ed * (-c1 + 0.25 * c3 * ed - 1.5 * c4 * zdev * ef)
    s2 = zdev * (c2 * ef + zdev * (-c3 * ec + zdev * c4 * ea))

    drd = 3.0 * sigma + power4 * (1.0 + s1 + s2) / (mu * sqrt(mu))

    return drd


@jit
def cel(kc: float, p: float, a: float, b: float, ca: float = 1e-9) -> float:
    r"""
    Computes Bulirsch's general complete elliptic integral,

    .. math::
        \mathrm{cel}(k_c, p, a, b) = \int_0^{\pi/2}
            \frac{a \cos^2\theta + b \sin^2\theta}
                 {(\cos^2\theta + p \sin^2\theta)\sqrt{\cos^2\theta + k_c^2 \sin^2\theta}}
            \, \mathrm{d}\theta.

    All three complete integrals :math:`K`, :math:`E` and :math:`\Pi` are special cases,
    so this single arithmetic-geometric-mean iteration serves all of them. It converges
    quadratically, needing only three to five iterations of a handful of flops each --
    substantially cheaper, and more accurate for :math:`\Pi`, than assembling the same
    integrals from the Carlson forms.

    For :math:`p < 0` the (divergent) integral is returned as its Cauchy principal value.

    Args:
        kc: The complementary modulus, :math:`k_c = \sqrt{1-k^2}`; must be nonzero.
        p: The characteristic parameter; must be nonzero.
        a: Coefficient of :math:`\cos^2\theta` in the numerator.
        b: Coefficient of :math:`\sin^2\theta` in the numerator.
        ca: Convergence parameter; the achieved accuracy is roughly its square
            (defaults to 1e-9, i.e. full double precision).

    Returns:
        The complete elliptic integral :math:`\mathrm{cel}(k_c, p, a, b)`.
    """
    if kc == 0.0:
        raise ValueError("cel is singular for kc = 0.")
    if p == 0.0:
        raise ValueError("cel is singular for p = 0.")

    kc = abs(kc)
    e = kc
    m = 1.0

    if p > 0.0:
        p = sqrt(p)
        b = b / p
    else:
        # Cauchy principal value branch (Bulirsch 1969)
        f = kc * kc
        q = 1.0 - f
        g = 1.0 - p
        f = f - p
        q = q * (b - a * p)
        p = sqrt(f / g)
        a = (a - b) / g
        b = -q / (g * g * p) + a * p

    while True:
        f = a
        a = a + b / p
        g = e / p
        b = b + f * g
        b = b + b
        p = g + p
        g = m
        m = kc + m
        if abs(g - kc) > g * ca:
            kc = sqrt(e)
            kc = kc + kc
            e = kc * m
        else:
            break

    return (pi / 2) * (b + a * m) / (m * (m + p))


@jit
def EllipK(k: float, tol: float = 5e-4, max_iter: int = 100) -> float:
    r"""
    Computes the complete elliptic integral of the first kind, :math:`K(k)`.

    Args:
        k: The elliptic modulus, where `k \in [0, 1]`.
        tol: Unused; retained for backwards compatibility. The underlying
            :func:`cel` iteration always converges to full double precision.
        max_iter: Unused; retained for backwards compatibility.

    Returns:
        The complete elliptic integral :math:`K(k)`.
    """
    if k < 0 or k > 1:
        raise ValueError("Elliptic integral K(k) valid only for k in [0, 1].")
    kc2 = 1 - k * k
    if kc2 <= 0.0:
        return np.inf
    return cel(sqrt(kc2), 1.0, 1.0, 1.0)


@jit
def EllipE(k: float, tol: float = 5e-4, max_iter: int = 100) -> float:
    r"""
    Computes the complete elliptic integral of the second kind, :math:`E(k)`.

    Args:
        k: The elliptic modulus, where `k \in [0, 1]`.
        tol: Unused; retained for backwards compatibility. The underlying
            :func:`cel` iteration always converges to full double precision.
        max_iter: Unused; retained for backwards compatibility.

    Returns:
        The complete elliptic integral :math:`E(k)`.
    """
    if k < 0 or k > 1:
        raise ValueError("Elliptic integral E(k) valid only for k in [0, 1].")
    kc2 = 1 - k * k
    if kc2 <= 0.0:
        return 1.0
    return cel(sqrt(kc2), 1.0, 1.0, kc2)


@jit
def EllipPi(n: float, k: float, tol: float = 5e-4, max_iter: int = 100) -> float:
    r"""
    Computes the complete elliptic integral of the third kind, :math:`\Pi(n, k)`.

    Args:
        n: The characteristic. Values :math:`n > 1` give the Cauchy principal value.
        k: The elliptic modulus, where `k \in [0, 1]`.
        tol: Unused; retained for backwards compatibility. The underlying
            :func:`cel` iteration always converges to full double precision.
        max_iter: Unused; retained for backwards compatibility.

    Returns:
        The complete elliptic integral :math:`\Pi(n, k)`.
    """
    if k < 0 or k > 1:
        raise ValueError("Elliptic integral Pi(n, k) valid only for k in [0, 1].")
    kc2 = 1 - k * k
    if kc2 <= 0.0:
        return np.inf
    if n == 1.0:
        return np.inf
    return cel(sqrt(kc2), 1 - n, 1.0, 1.0)


@jit
def EllipPiSqrt1MinusN(
    sqrt_delta: float, k: float, tol: float = 5e-4, max_iter: int = 100
) -> float:
    r"""
    Computes the reparametrized complete elliptic integral of the third kind,
    :math:`\Pi(\delta = \sqrt{1-n}, k)`.

    This method is used when :math:`n` is close to 1 to avoid numerical issues with the
    standard implementation of :math:`\Pi(n, k)`. Passing :math:`\sqrt{1-n}` rather than
    :math:`n` itself preserves the precision of the small quantity :math:`1-n`, which is
    otherwise destroyed by cancellation when :math:`n` is stored as a double.

    Args:
        sqrt_delta: The square root of (1 - n).
        k: The elliptic modulus, where `k \in [0, 1]`.
        tol: Unused; retained for signature compatibility with :func:`EllipPi`.
        max_iter: Unused; retained for signature compatibility with :func:`EllipPi`.

    Returns:
        The complete elliptic integral :math:`\Pi(\delta = \sqrt{1-n}, k)`.

    Note:
        Only the ``sqrt_delta < 1e-2`` series branch is reached from the callers in
        this package, which switch to this function precisely when :math:`n` is too
        close to 1 for :func:`EllipPi`. The ``cel`` branch is kept so the function is
        correct over its whole declared domain if called directly, and so that it
        agrees with :func:`EllipPi` rather than with the older RF/RJ formulation.
        Note that the series is an expansion in :math:`\delta/(1-k^2)` and loses
        accuracy for :math:`k` within ~1e-3 of 1 at the top of its band.

    """
    buffer = 1e-10
    if k < 0 and k > -buffer:
        k = 0.0
    elif k > 1 and k < 1 + buffer:
        k = 1.0
    if k < 0.0 or k > 1.0:
        raise ValueError("Elliptic integral Pi(n, k) valid only for k in [0, 1]")
    elif sqrt_delta < 1e-2:
        x = k * k
        y = 1 - x
        sqy = sqrt(y)
        delta = sqrt_delta * sqrt_delta
        EE = EllipE(k)
        EK = EllipK(k)
        return (
            0.5 * pi / sqy / sqrt_delta
            - EE / y
            + EK
            + 0.25 * pi * x * sqrt_delta / sqy**3
            - ((1.0 + x) * EE - (1.0 - x) * EK) / (3.0 * y * y) * delta
            - 0.0625 * pi * x * (x - 4.0) * sqrt_delta**3 / sqy**5
            - (
                (2.0 * x * x - 7.0 * x - 3.0) * EE
                - (x * x + 2.0 * x - 3.0) * EK
            )
            / (15.0 * y * y * y)
            * delta**2
        )
    else:
        kc2 = 1 - k * k
        if kc2 <= 0.0:
            return np.inf
        delta = sqrt_delta * sqrt_delta
        if delta == 0.0:
            return np.inf
        return cel(sqrt(kc2), delta, 1.0, 1.0)


@jit
def EllipPiincSqrt1MinusN(
    sqrt_delta: float, phi: float, k: float, tol: float = 5e-4, max_iter: int = 100
) -> float:
    r"""
    Reparametrised incomplete elliptic integral of the third kind,
    :math:`\Pi(\delta = \sqrt{1-n}, \phi, k)`.

    The incomplete counterpart of :func:`EllipPiSqrt1MinusN`, for use alongside it so
    that a complete/incomplete pair is evaluated with the same characteristic. Two
    places would otherwise lose the precision of :math:`1-n`: the complete integral
    carrying the whole-period part, and the factor :math:`1 - n\sin^2\phi` in the
    remainder, which is written here as :math:`\cos^2\phi + \delta\sin^2\phi`.

    At :math:`\phi \equiv \pi/2 \pmod \pi` the remainder is exactly :math:`-\pi/2` and
    the identity :math:`\Pi(n, \phi, k) = (2m-1)\Pi(n, k)` is used directly. Evaluating
    the remainder there instead would go through :math:`\cos(-\pi/2)`, which is
    :math:`6.1\times10^{-17}` rather than zero in double precision, and that offset is
    amplified by :math:`1/\sqrt{\delta}` -- an absolute error of
    :math:`6.1\times10^{-8}` at :math:`\sqrt{\delta} = 10^{-9}`.

    Args:
        sqrt_delta: The square root of (1 - n).
        phi: The amplitude.
        k: The elliptic modulus, where `k \in [0, 1]`.
        tol: Numerical tolerance parameter (defaults to 5e-4)
        max_iter: Unused; retained for signature compatibility with :func:`EllipPiinc`.

    Returns:
        The incomplete elliptic integral :math:`\Pi(\delta = \sqrt{1-n}, \phi, k)`.
    """
    if k < 0 or k > 1:
        raise ValueError("Elliptic integral Pi(n, phi, k) valid only for k in [0, 1].")

    delta = sqrt_delta * sqrt_delta
    n = 1.0 - delta

    turns = (phi + pi / 2) / pi
    bulk = floor(turns)

    if turns == bulk:
        return (2 * bulk - 1) * EllipPiSqrt1MinusN(sqrt_delta, k, tol=tol)

    remainder = (phi + pi / 2) % pi - pi / 2

    if bulk != 0:
        compl = 2 * bulk * EllipPiSqrt1MinusN(sqrt_delta, k, tol=tol)
    else:
        compl = 0.0

    sr = sin(remainder)
    cr2 = cos(remainder) ** 2
    y = 1 - k * k * sr * sr
    incompl = sr * RF(cr2, y, 1, tol=tol) + 1 / 3 * n * sr**3 * RJ(
        cr2, y, 1, cr2 + delta * sr * sr, tol=tol
    )
    return compl + incompl


@jit
def EllipF(phi: float, k: float, tol: float = 5e-4, max_iter: int = 100) -> float:
    r"""
    Computes the incomplete elliptic integral of the first kind, :math:`F(\phi, k)`.

    Args:
        phi: The amplitude.
        k: The elliptic modulus, where `k \in [0, 1]`.
        tol: Numerical tolerance parameter (defaults to 5e-4)
        max_iter: Maximum number of iterations (defaults to 100)

    Returns:
        The incomplete elliptic integral :math:`F(\phi, k)`.
    """

    if k < 0 or k > 1:
        raise ValueError("Elliptic integral F(phi, k) valid only for k in [0, 1].")

    # identify bulk and remainder of the phase
    turns = (phi + pi / 2) / pi
    bulk = floor(turns)

    if turns == bulk:
        return (2 * bulk - 1) * EllipK(k, tol=tol)

    remainder = (phi + pi / 2) % pi - pi / 2

    if bulk != 0:
        compl = 2 * bulk * EllipK(k, tol=tol)
    else:
        compl = 0

    incompl = sin(remainder) * RF(
        cos(remainder) ** 2, 1 - k * k * sin(remainder) ** 2, 1, tol=tol
    )
    return compl + incompl


@jit
def EllipEinc(phi: float, k: float, tol: float = 5e-4, max_iter: int = 100) -> float:
    r"""
    Computes the incomplete elliptic integral of the second kind, :math:`E(\phi, k)`.

    Args:
        phi: The amplitude.
        k: The elliptic modulus, where `k \in [0, 1]`.
        tol: Numerical tolerance parameter (defaults to 5e-4)
        max_iter: Maximum number of iterations (defaults to 100)

    Returns:
        The incomplete elliptic integral :math:`E(\phi, k)`.
    """
    if k < 0 or k > 1:
        raise ValueError("Elliptic integral E(phi, k) valid only for k in [0, 1].")

    turns = (phi + pi / 2) / pi
    bulk = floor(turns)

    if turns == bulk:
        return (2 * bulk - 1) * EllipE(k, tol=tol)

    remainder = (phi + pi / 2) % pi - pi / 2

    if bulk != 0:
        compl = 2 * bulk * EllipE(k, tol=tol)
    else:
        compl = 0

    y = 1 - k * k * sin(remainder) ** 2
    incompl = sin(remainder) * RF(
        cos(remainder) ** 2, y, 1, tol=tol
    ) - 1 / 3 * k**2 * sin(remainder) ** 3 * RD(cos(remainder) ** 2, y, 1, tol=tol)
    return compl + incompl


@jit
def EllipPiinc(
    n: float, phi: float, k: float, tol: float = 5e-4, max_iter: int = 100
) -> float:
    r"""
    Computes the incomplete elliptic integral of the third kind, :math:`\Pi(n, \phi, k)`.

    Args:
        n: The characteristic.
        phi: The amplitude.
        k: The elliptic modulus, where `k \in [0, 1]`.
        tol: Numerical tolerance parameter (defaults to 5e-4)
        max_iter: Maximum number of iterations (defaults to 100)

    Returns:
        The incomplete elliptic integral :math:`\Pi(n, \phi, k)`.
    """

    if k < 0 or k > 1:
        raise ValueError("Elliptic integral Pi(n, phi, k) valid only for k in [0, 1].")

    turns = (phi + pi / 2) / pi
    bulk = floor(turns)

    if turns == bulk:
        return (2 * bulk - 1) * EllipPi(n, k, tol=tol)

    remainder = (phi + pi / 2) % pi - pi / 2

    if bulk != 0:
        compl = 2 * bulk * EllipPi(n, k, tol=tol)
    else:
        compl = 0

    y = 1 - k * k * sin(remainder) ** 2
    incompl = sin(remainder) * RF(cos(remainder) ** 2, y, 1, tol=tol) + 1 / 3 * n * sin(
        remainder
    ) ** 3 * RJ(cos(remainder) ** 2, y, 1, 1 - n * sin(remainder) ** 2, tol=tol)
    return compl + incompl


@jit
def Jacobi_am(u, x, tol: float = 1e-14, max_iter: int = 30):
    r"""
    Computes the Jacobi amplitude function, :math:`\text{am}(u, x)`.

    Args:
        u: The argument of the Jacobi amplitude function.
        x: The parameter, where `x \in [0, 1]`.
        tol: Numerical tolerance parameter for convergence of the AGM (defaults to 1e-14)
        max_iter: Maximum number of iterations for the AGM (defaults to 30)

    Returns:
        The Jacobi amplitude function :math:`\text{am}(u, x)`.
    """
    if x < 0 or x > 1:
        raise ValueError(
            "Jacobi amplitude function am(u, x) valid only for x in [0, 1]."
        )

    a = np.zeros(max_iter + 1)
    g = np.zeros(max_iter + 1)
    c = np.zeros(max_iter + 1)

    if x == 0.0:
        return u

    k = sqrt(abs(x))

    if k == 1.0:
        return 2.0 * atan(exp(u)) - pi / 2

    a[0] = 1.0
    g[0] = sqrt(1 - k * k)
    c[0] = k

    two_n = 1.0
    for n in range(max_iter):
        if abs(a[n] - g[n]) < (a[n] * tol):
            break
        two_n += two_n
        a[n + 1] = 0.5 * (a[n] + g[n])
        g[n + 1] = sqrt(a[n] * g[n])
        c[n + 1] = 0.5 * (a[n] - g[n])

    phi = two_n * a[n] * u

    for n in range(n, 0, -1):
        phi = 0.5 * (phi + asin(c[n] * sin(phi) / a[n]))

    return phi


@jit
def Jacobi_sn(u, x, tol: float = 1e-14, max_iter: int = 30):
    r"""
    Computes the Jacobi elliptic sine function, :math:`\text{sn}(u, x)`.

    Args:
        u: The argument of the Jacobi elliptic function.
        x: The parameter, where `x \in [0, 1]`.
        tol: Numerical tolerance parameter for convergence of the AGM (defaults to 1e-14)
        max_iter: Maximum number of iterations for the AGM (defaults to 30)

    Returns:
        The Jacobi elliptic sine function :math:`\text{sn}(u, x)`.
    """
    return sin(Jacobi_am(u, x, tol, max_iter))
