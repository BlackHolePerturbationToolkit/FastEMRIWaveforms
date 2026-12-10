"""Wigner H recursion for spin-weighted spherical harmonics, vendored from ``spherical``.

This module contains the subset of the `spherical <https://github.com/moble/spherical>`_
package (v1.0.18) and its dependency `quaternionic <https://github.com/moble/quaternionic>`_
(v1.0.17), both by Michael Boyle, that FEW needs to evaluate spin-weighted spherical harmonics.
It is vendored so that FEW does not depend on ``spherical``, which pulls in ``spinsfast``: that
has no wheels for some platforms (e.g. Linux aarch64) and needs FFTW to build from source.

The code is copied with only these changes:

- FEW's :func:`few.core.jit.jit` replaces the `spherical` numba decorators;
- :class:`WignerBase` keeps only the parts of ``spherical.Wigner`` needed to compute the H
  matrix (construction, workspace handling and :meth:`WignerBase.H`);
- :func:`from_spherical_coordinates` returns a plain ``(..., 4)`` NumPy array rather than a
  ``quaternionic.array``, and :func:`_to_euler_phases` is the function built by
  ``quaternionic.converters.ToEulerPhases``.

The H recursion is the algorithm of Gumerov and Duraiswami, arXiv:1403.7698, with the
associated Legendre functions computed as in Holmes and Featherstone (2002),
doi:10.1007/s00190-002-0216-2.

Both packages are distributed under the MIT License, reproduced here:

    The MIT License (MIT)

    Copyright (c) 2023 Mike Boyle (spherical)
    Copyright (c) 2024 Michael Boyle (quaternionic)

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

import numpy as np

from ..core.jit import jit

inverse_4pi = 1.0 / (4 * np.pi)
sqrt3 = np.sqrt(3)
inverse_sqrt2 = 1.0 / np.sqrt(2)


# quaternionic.converters


def from_spherical_coordinates(theta, phi):
    """Return the quaternions ``R = exp(phi*z/2) * exp(theta*y/2)`` for these spherical
    coordinates, as an array of shape ``broadcast(theta, phi).shape + (4,)``.

    This quaternion rotates ``z`` onto the point with the given spherical coordinates, and
    rotates ``x`` and ``y`` onto the usual basis vectors (theta and phi) at that point.
    """
    theta = np.asarray(theta)
    phi = np.asarray(phi)
    cp = np.cos(phi / 2)
    ct = np.cos(theta / 2)
    sp = np.sin(phi / 2)
    st = np.sin(theta / 2)
    R = np.empty(np.broadcast(theta, phi).shape + (4,), dtype=cp.dtype)
    R[..., 0] = cp * ct
    R[..., 1] = -sp * st
    R[..., 2] = cp * st
    R[..., 3] = sp * ct
    return R


@jit
def _to_euler_phases(R, z):
    """Write the Euler phases ``(exp[iα], exp[iβ], exp[iγ])`` of the quaternion ``R`` into ``z``."""
    a = R[0] ** 2 + R[3] ** 2
    b = R[1] ** 2 + R[2] ** 2
    sqrta = np.sqrt(a)
    sqrtb = np.sqrt(b)
    z[1] = ((a - b) + 2j * sqrta * sqrtb) / (a + b)  # exp[iβ]
    if sqrta > 0.0:
        zp = (R[0] + 1j * R[3]) / sqrta  # exp[i(α+γ)/2]
    else:
        zp = 1.0 + 0.0j
    if abs(sqrtb) > 0.0:
        zm = (R[2] - 1j * R[1]) / sqrtb  # exp[i(α-γ)/2]
    else:
        zm = 1.0 + 0.0j
    z[0] = zp * zm
    z[2] = zp * zm.conjugate()


# spherical.utilities.indexing


@jit
def WignerHsize(mp_max, ell_max=-2):
    """Total size of array of wedges of width mp_max up to ell_max

    The wedge array is ordered as

        [
            H(ell, mp, m) for ell in range(ell_max+1)
            for mp in range(-min(ell, mp_max), min(ell, mp_max)+1)
            for m in range(abs(mp), ell+1)
        ]
    """
    if ell_max == -2:
        ell_max = mp_max
    elif ell_max < 0:
        return 0
    if mp_max is None or mp_max >= ell_max:
        return (ell_max + 1) * (ell_max + 2) * (2 * ell_max + 3) // 6
    else:
        return (
            (ell_max + 1) * (ell_max + 2) * (2 * ell_max + 3)
            - 2 * (ell_max - mp_max) * (ell_max - mp_max + 1) * (ell_max - mp_max + 2)
        ) // 6


@jit
def _WignerHindex(ell, mp, m, mp_max):
    """Helper function for `WignerHindex`"""
    mp_max = min(mp_max, ell)
    i = WignerHsize(mp_max, ell - 1)  # total size of everything with smaller ell
    if mp < 1:
        i += (
            (mp_max + mp) * (2 * ell - mp_max + mp + 1) // 2
        )  # size of wedge left of m'
    else:
        i += (
            (mp_max + 1) * (2 * ell - mp_max + 2) // 2
        )  # size of entire left half of wedge
        i += (
            (mp - 1) * (2 * ell - mp + 2) // 2
        )  # size of right half of wedge left of m'
    i += m - abs(mp)  # size of column in wedge between m and |m'|
    return i


@jit
def WignerHindex(ell, mp, m, mp_max=None):
    """Index into the "wedge" arrays laid out as described in :func:`WignerHsize`.

    Only data with m≥|m'| are stored; the symmetries of H map any (ℓ, m', m) onto the wedge.
    """
    if ell == 0:
        return 0
    mpmax = ell
    if mp_max is not None:
        mpmax = min(mp_max, mpmax)
    if m < -mp:
        if m < mp:
            return _WignerHindex(ell, -mp, -m, mpmax)
        else:
            return _WignerHindex(ell, -m, -mp, mpmax)
    else:
        if m < mp:
            return _WignerHindex(ell, m, mp, mpmax)
        else:
            return _WignerHindex(ell, mp, m, mpmax)


# spherical.recursions.complex_powers


@jit
def _complex_powers(zravel, M, zpowers):
    """Compute the powers z⁰, z¹, ..., zᴹ of each z=exp(iθ) in ``zravel`` into the rows of
    ``zpowers`` recursively (Stoer and Bulirsch, "Introduction to Numerical Analysis", p. 24)."""
    for i in range(zravel.size):
        zpowers[i, 0] = 1.0 + 0.0j
        if M > 0:
            z = zravel[i]
            θ = 1
            while z.real < 0 or z.imag < 0:
                θ *= 1j
                z /= 1j
            zpowers[i, 1] = z
            clock = θ
            dc = -2 * np.sqrt(z).imag ** 2
            t = 2 * dc
            dz = dc * (1 + 2 * zpowers[i, 1]) + 1j * np.sqrt(-dc * (2 + dc))
            for m in range(2, M + 1):
                zpowers[i, m] = zpowers[i, m - 1] + dz
                dz += t * zpowers[i, m]
                zpowers[i, m - 1] *= clock
                clock *= θ
            zpowers[i, M] *= clock


# spherical.recursions.wignerH


@jit
def ϵ(m):
    if m <= 0:
        return 1
    elif m % 2:
        return -1
    else:
        return 1


@jit
def nm_index(n, m):
    """Flat index into an array of [n, m] for n in range(n_max+1) for m in range(-n, n+1)."""
    return m + n * (n + 1)


@jit
def nabsm_index(n, absm):
    """Flat index into an array of [n, m] for n in range(n_max+1) for m in range(n+1)."""
    return absm + (n * (n + 1)) // 2


@jit
def _step_1(Hwedge):
    """If n=0 set H_{0}^{0,0}=1."""
    Hwedge[0] = 1.0


@jit
def _step_2(g, h, n_max, mp_max, Hwedge, Hextra, Hv, expiβ):
    """Compute values H^{0,m}_{n}(β)for m=0,...,n and H^{0,m}_{n+1}(β) for m=0,...,n+1 using Eq. (32):

        H^{0,m}_{n}(β) = (-1)^m √((n-|m|)! / (n+|m|)!) P^{|m|}_{n}(cos β)
                       = (-1)^m (sin β)^m P̂^{|m|}_{n}(cos β) / √(k (2n+1))

    This function computes the associated Legendre functions directly by recursion
    as explained by Holmes and Featherstone (2002), doi:10.1007/s00190-002-0216-2.
    Note that certain steps are adjusted for consistency with the notation
    assumed by arxiv:1403.7698 -- mostly involving factors of (-1)**m.

    NOTE: Though not specified in arxiv:1403.7698, there is not enough information
    for step 4 unless we also use symmetry to set H^{1,0}_{n} here.  Similarly,
    step 5 needs additional information, which depends on setting H^{0, -1}_{n}
    from its symmetric equivalent H^{0, 1}_{n} in this step.

    """
    cosβ = expiβ.real
    sinβ = expiβ.imag
    if n_max > 0:
        # n = 1
        n0n_index = WignerHindex(1, 0, 1, mp_max)
        nn_index = nm_index(1, 1)
        Hwedge[n0n_index] = sqrt3  # Un-normalized
        Hwedge[n0n_index - 1] = (g[nn_index - 1] * cosβ) * inverse_sqrt2  # Normalized
        # n = 2, ..., n_max+1
        for n in range(2, n_max + 2):
            if n <= n_max:
                n0n_index = WignerHindex(n, 0, n, mp_max)
                H = Hwedge
            else:
                n0n_index = n
                H = Hextra
            nm10nm1_index = WignerHindex(n - 1, 0, n - 1, mp_max)
            nn_index = nm_index(n, n)
            const = np.sqrt(1.0 + 0.5 / n)
            gi = g[nn_index - 1]
            # m = n
            H[n0n_index] = const * Hwedge[nm10nm1_index]
            # m = n-1
            H[n0n_index - 1] = gi * cosβ * H[n0n_index]
            # m = n-2, ..., 1
            for i in range(2, n):
                gi = g[nn_index - i]
                hi = h[nn_index - i]
                H[n0n_index - i] = (
                    gi * cosβ * H[n0n_index - i + 1]
                    - hi * sinβ**2 * H[n0n_index - i + 2]
                )
            # m = 0, with normalization
            const = 1.0 / np.sqrt(4 * n + 2)
            gi = g[nn_index - n]
            hi = h[nn_index - n]
            H[n0n_index - n] = (
                gi * cosβ * H[n0n_index - n + 1] - hi * sinβ**2 * H[n0n_index - n + 2]
            ) * const
            # Now, loop back through, correcting the normalization for this row, except for n=n element
            prefactor = const
            for i in range(1, n):
                prefactor *= sinβ
                H[n0n_index - n + i] *= prefactor
            # Supply extra edge cases as noted in docstring
            if n <= n_max:
                Hv[nm_index(n, 1)] = Hwedge[WignerHindex(n, 0, 1, mp_max)]
                Hv[nm_index(n, 0)] = Hwedge[WignerHindex(n, 0, 1, mp_max)]
        # Correct normalization of m=n elements
        prefactor = 1.0
        for n in range(1, n_max + 1):
            prefactor *= sinβ
            Hwedge[WignerHindex(n, 0, n, mp_max)] *= prefactor / np.sqrt(4 * n + 2)
        for n in [n_max + 1]:
            prefactor *= sinβ
            Hextra[n] *= prefactor / np.sqrt(4 * n + 2)
        # Supply extra edge cases as noted in docstring
        Hv[nm_index(1, 1)] = Hwedge[WignerHindex(1, 0, 1, mp_max)]
        Hv[nm_index(1, 0)] = Hwedge[WignerHindex(1, 0, 1, mp_max)]


@jit
def _step_3(a, b, n_max, mp_max, Hwedge, Hextra, expiβ):
    """Use relation (41) to compute H^{1,m}_{n}(β) for m=1,...,n.  Using symmetry and shift
    of the indices this relation can be written as

        b^{0}_{n+1} H^{1, m}_{n} =   (b^{−m−1}_{n+1} (1−cosβ))/2 H^{0, m+1}_{n+1}
                                   − (b^{ m−1}_{n+1} (1+cosβ))/2 H^{0, m−1}_{n+1}
                                   − a^{m}_{n} sinβ H^{0, m}_{n+1}

    """
    cosβ = expiβ.real
    sinβ = expiβ.imag
    if n_max > 0 and mp_max > 0:
        for n in range(1, n_max + 1):
            # m = 1, ..., n
            i1 = WignerHindex(n, 1, 1, mp_max)
            if n + 1 <= n_max:
                i2 = WignerHindex(n + 1, 0, 0, mp_max)
                H2 = Hwedge
            else:
                i2 = 0
                H2 = Hextra
            i3 = nm_index(n + 1, 0)
            i4 = nabsm_index(n, 1)
            inverse_b5 = 1.0 / b[i3]
            for i in range(n):
                b6 = b[-i + i3 - 2]
                b7 = b[i + i3]
                a8 = a[i + i4]
                Hwedge[i + i1] = inverse_b5 * (
                    0.5
                    * (b6 * (1 - cosβ) * H2[i + i2 + 2] - b7 * (1 + cosβ) * H2[i + i2])
                    - a8 * sinβ * H2[i + i2 + 1]
                )


@jit
def _step_4(d, n_max, mp_max, Hwedge, Hv):
    """Recursively compute H^{m'+1, m}_{n}(β) for m'=1,...,n−1, m=m',...,n using relation (50) resolved
    with respect to H^{m'+1, m}_{n}:

      d^{m'}_{n} H^{m'+1, m}_{n} =   d^{m'−1}_{n} H^{m'−1, m}_{n}
                                   − d^{m−1}_{n} H^{m', m−1}_{n}
                                   + d^{m}_{n} H^{m', m+1}_{n}

    (where the last term drops out for m=n).

    """
    if n_max > 0 and mp_max > 0:
        for n in range(2, n_max + 1):
            for mp in range(1, min(n, mp_max)):
                # m = m', ..., n-1
                i1 = WignerHindex(n, mp + 1, mp + 1, mp_max) - 1
                i2 = WignerHindex(n, mp - 1, mp, mp_max)
                i3 = WignerHindex(n, mp, mp, mp_max) - 1
                i4 = WignerHindex(n, mp, mp + 1, mp_max)
                i5 = nm_index(n, mp)
                i6 = nm_index(n, mp - 1)
                inverse_d5 = 1.0 / d[i5]
                d6 = d[i6]
                for i in [0]:
                    d7 = d[i + i6]
                    d8 = d[i + i5]
                    Hv[i + nm_index(n, mp + 1)] = inverse_d5 * (
                        d6 * Hwedge[i + i2]
                        - d7 * Hv[i + nm_index(n, mp)]
                        + d8 * Hwedge[i + i4]
                    )
                for i in range(1, n - mp):
                    d7 = d[i + i6]
                    d8 = d[i + i5]
                    Hwedge[i + i1] = inverse_d5 * (
                        d6 * Hwedge[i + i2] - d7 * Hwedge[i + i3] + d8 * Hwedge[i + i4]
                    )
                # m = n
                for i in [n - mp]:
                    Hwedge[i + i1] = inverse_d5 * (
                        d6 * Hwedge[i + i2] - d[i + i6] * Hwedge[i + i3]
                    )


@jit
def _step_5(d, n_max, mp_max, Hwedge, Hv):
    """Recursively compute H^{m'−1, m}_{n}(β) for m'=−1,...,−n+1, m=−m',...,n using relation (50)
    resolved with respect to H^{m'−1, m}_{n}:

      d^{m'−1}_{n} H^{m'−1, m}_{n} = d^{m'}_{n} H^{m'+1, m}_{n}
                                     + d^{m−1}_{n} H^{m', m−1}_{n}
                                     − d^{m}_{n} H^{m', m+1}_{n}

    (where the last term drops out for m=n).

    NOTE: Although arxiv:1403.7698 specifies the loop over mp to start at -1, it is
    necessary to start at 0, or there will be missing information.  This also
    requires setting the (m',m)=(0,-1) components before beginning this loop.

    """
    if n_max > 0 and mp_max > 0:
        for n in range(0, n_max + 1):
            for mp in range(0, -min(n, mp_max), -1):
                # m = -m', ..., n-1
                i1 = WignerHindex(n, mp - 1, -mp + 1, mp_max) - 1
                i2 = WignerHindex(n, mp + 1, -mp + 1, mp_max) - 1
                i3 = WignerHindex(n, mp, -mp, mp_max) - 1
                i4 = WignerHindex(n, mp, -mp + 1, mp_max)
                i5 = nm_index(n, mp - 1)
                i6 = nm_index(n, mp)
                i7 = nm_index(n, -mp - 1)
                i8 = nm_index(n, -mp)
                inverse_d5 = 1.0 / d[i5]
                d6 = d[i6]
                for i in [0]:
                    d7 = d[i + i7]
                    d8 = d[i + i8]
                    if mp == 0:
                        Hv[i + nm_index(n, mp - 1)] = inverse_d5 * (
                            d6 * Hv[i + nm_index(n, mp + 1)]
                            + d7 * Hv[i + nm_index(n, mp)]
                            - d8 * Hwedge[i + i4]
                        )
                    else:
                        Hv[i + nm_index(n, mp - 1)] = inverse_d5 * (
                            d6 * Hwedge[i + i2]
                            + d7 * Hv[i + nm_index(n, mp)]
                            - d8 * Hwedge[i + i4]
                        )
                for i in range(1, n + mp):
                    d7 = d[i + i7]
                    d8 = d[i + i8]
                    Hwedge[i + i1] = inverse_d5 * (
                        d6 * Hwedge[i + i2] + d7 * Hwedge[i + i3] - d8 * Hwedge[i + i4]
                    )
                # m = n
                i = n + mp
                Hwedge[i + i1] = inverse_d5 * (
                    d6 * Hwedge[i + i2] + d[i + i7] * Hwedge[i + i3]
                )


# spherical.wigner


class WignerBase:
    """Workspace and recursion coefficients for computing the Wigner H matrix up to ``ell_max``
    (for |m'| ≤ ``mp_max``), from which the Wigner d and 𝔇 matrices and the spin-weighted
    spherical harmonics follow. Trimmed from ``spherical.Wigner``."""

    def __init__(self, ell_max, ell_min=0, mp_max=np.iinfo(np.int64).max):
        self.ell_min = int(ell_min)
        self.ell_max = int(ell_max)
        self.mp_max = min(abs(int(mp_max)), self.ell_max)

        if ell_min < 0 or ell_min > ell_max:
            raise ValueError(
                f"ell_min={ell_min} must be non-negative and no greater than ell_max={ell_max}"
            )
        if ell_max < 0:
            raise ValueError(f"ell_max={ell_max} must be non-negative")

        self._Hsize = WignerHsize(self.mp_max, self.ell_max)

        workspace = self.new_workspace()
        (
            self.Hwedge,
            self.Hv,
            self.Hextra,
            self.zₐpowers,
            self.zᵧpowers,
            self.z,
        ) = self._split_workspace(workspace)

        n = np.array([n for n in range(self.ell_max + 2) for m in range(-n, n + 1)])
        m = np.array([m for n in range(self.ell_max + 2) for m in range(-n, n + 1)])
        absn = np.array([n for n in range(self.ell_max + 2) for m in range(n + 1)])
        absm = np.array([m for n in range(self.ell_max + 2) for m in range(n + 1)])
        self._a = np.sqrt(
            (absn + 1 + absm) * (absn + 1 - absm) / ((2 * absn + 1) * (2 * absn + 3))
        )
        self._b = np.sqrt((n - m - 1) * (n - m) / ((2 * n - 1) * (2 * n + 1)))
        self._b[m < 0] *= -1
        self._d = 0.5 * np.sqrt((n - m) * (n + m + 1))
        self._d[m < 0] *= -1
        with np.errstate(divide="ignore", invalid="ignore"):
            self._g = 2 * (m + 1) / np.sqrt((n - m) * (n + m + 1))
            self._h = np.sqrt((n + m + 2) * (n - m - 1) / ((n - m) * (n + m + 1)))
        if not (
            np.all(np.isfinite(self._a))
            and np.all(np.isfinite(self._b))
            and np.all(np.isfinite(self._d))
        ):
            raise ValueError("Found a non-finite value inside this object")

    @property
    def Hsize(self):
        """Total size of the (quarter) Wigner H array for this ``mp_max`` and ``ell_max``."""
        return self._Hsize

    def new_workspace(self):
        """Return a new empty array providing workspace for calculating H"""
        return np.zeros(
            self.Hsize
            + (self.ell_max + 1) ** 2
            + self.ell_max
            + 2
            + 2 * (self.ell_max + 1)
            + 2 * (self.ell_max + 1)
            + 2 * 3,
            dtype=float,
        )

    def _split_workspace(self, workspace):
        size1 = self.Hsize
        size2 = (self.ell_max + 1) ** 2
        size3 = self.ell_max + 2
        size4 = 2 * (self.ell_max + 1)
        size5 = 2 * (self.ell_max + 1)
        size6 = 2 * 3
        i1 = size1
        i2 = i1 + size2
        i3 = i2 + size3
        i4 = i3 + size4
        i5 = i4 + size5
        i6 = i5 + size6
        if workspace.size < i6:
            raise ValueError(
                f"Input workspace has size {workspace.size}, but {i6} is needed"
            )
        Hwedge = workspace[:i1]
        Hv = workspace[i1:i2]
        Hextra = workspace[i2:i3]
        zₐpowers = workspace[i3:i4].view(complex)[np.newaxis]
        zᵧpowers = workspace[i4:i5].view(complex)[np.newaxis]
        z = workspace[i5:i6].view(complex)
        return Hwedge, Hv, Hextra, zₐpowers, zᵧpowers, z

    def H(self, expiβ, Hwedge, Hv, Hextra):
        """Compute a quarter of the H matrix at exp(iβ) into ``Hwedge`` (and return it).

        The returned array is a view into the workspace, so copy it before reusing the
        workspace if its values are still needed.
        """
        _step_1(Hwedge)
        _step_2(self._g, self._h, self.ell_max, self.mp_max, Hwedge, Hextra, Hv, expiβ)
        _step_3(self._a, self._b, self.ell_max, self.mp_max, Hwedge, Hextra, expiβ)
        _step_4(self._d, self.ell_max, self.mp_max, Hwedge, Hv)
        _step_5(self._d, self.ell_max, self.mp_max, Hwedge, Hv)
        return Hwedge
