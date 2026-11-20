"""The JIT elliptic integrals and functions (`few.numerics.elliptic`) against SciPy.

FEW takes the modulus k where SciPy takes the parameter m = k^2."""

import numpy as np
import pytest
import scipy.special as sp

from few.numerics import elliptic as el

rng = np.random.default_rng(1)
K = rng.uniform(0, 0.99, 20)
PHI = rng.uniform(0, 1.5, 20)
N = rng.uniform(-2, 0.9, 20)
X, Y, Z, W = rng.uniform(0.1, 3, (4, 20))


def _check(values, expected, rtol=1e-13):
    np.testing.assert_allclose(np.array(values), expected, rtol=rtol, atol=0)


def test_complete_integrals():
    _check([el.EllipK(k) for k in K], sp.ellipk(K**2))
    _check([el.EllipE(k) for k in K], sp.ellipe(K**2))
    _check(
        [el.EllipPi(n, k) for n, k in zip(N, K)],
        sp.ellipk(K**2) + N / 3 * sp.elliprj(0, 1 - K**2, 1, 1 - N),
    )


def test_incomplete_integrals():
    s, c = np.sin(PHI), np.cos(PHI)
    _check([el.EllipF(p, k) for p, k in zip(PHI, K)], sp.ellipkinc(PHI, K**2))
    _check([el.EllipEinc(p, k) for p, k in zip(PHI, K)], sp.ellipeinc(PHI, K**2))
    delta = 1 - K**2 * s**2
    expected = s * sp.elliprf(c**2, delta, 1) + N / 3 * s**3 * sp.elliprj(
        c**2, delta, 1, 1 - N * s**2
    )
    _check([el.EllipPiinc(n, p, k) for n, p, k in zip(N, PHI, K)], expected, rtol=1e-10)


def test_carlson_symmetric_forms():
    _check([el.RF(*a) for a in zip(X, Y, Z)], sp.elliprf(X, Y, Z))
    _check([el.RD(*a) for a in zip(X, Y, Z)], sp.elliprd(X, Y, Z))
    _check([el.RJ(*a) for a in zip(X, Y, Z, W)], sp.elliprj(X, Y, Z, W), rtol=1e-12)
    _check([el.RC(*a) for a in zip(X, Y)], sp.elliprc(X, Y), rtol=1e-12)


def test_jacobi_functions():
    u, m = rng.uniform(0, 3, 20), rng.uniform(0, 0.99, 20)
    sn, _, _, am = sp.ellipj(u, m)
    np.testing.assert_allclose(
        [el.Jacobi_sn(a, b) for a, b in zip(u, m)], sn, atol=1e-14
    )
    np.testing.assert_allclose(
        [el.Jacobi_am(a, b) for a, b in zip(u, m)], am, atol=1e-14
    )


@pytest.mark.parametrize("func", [el.EllipK, el.EllipE])
def test_modulus_outside_unit_interval_is_rejected(func):
    with pytest.raises(ValueError):
        func(1.5)
