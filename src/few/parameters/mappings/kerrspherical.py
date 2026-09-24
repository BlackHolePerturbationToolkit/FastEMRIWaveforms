from math import log
from typing import Optional, Union

import numpy as np
from numba import njit
from numpy import acos, cos, pi

from ...trajectory.geodesic import get_separatrix

XMIN = -1
AMAX = 0.999
AMIN = 0
A_MIN_NONZERO = 1e-9
U_EDGE_BUFFER = (-5e-7, -1e-10)
DELTAPMIN = 1e-5
DELTAPMAX = 9 + DELTAPMIN
EMAX = 0.9
ESEP = 0.25

ALPHA_FLUX = 1.0 / 2.0
BETA_FLUX = 2.0
ALPHA_AMP = 1.0 / 2.0
BETA_AMP = 2.0
# unit-cube edges of the amplitude grid, where they differ from [0, 1] (read by the domain)
GRID_EDGES_AMP = {"u": (U_EDGE_BUFFER[0], 1.0 - U_EDGE_BUFFER[1])}

PMAX_REGIONB = 200
AMAX_REGIONB = 0.999
AMIN_REGIONB = AMIN
EMAX_REGIONB = 0.9
DELTAPMIN_REGIONB = 9

PI = pi


def kerrecceq_legacy_p_to_u(a, p, e, xI, use_gpu=False):
    """Convert from separation :math:`p` to :math:`y` coordinate

    Conversion from the semilatus rectum or separation :math:`p` to :math:`y`.

    arguments:
        p (double scalar or 1D xp.ndarray): Values of separation,
            :math:`p`, to convert.
        e (double scalar or 1D xp.ndarray): Associated eccentricity values
            of :math:`p` necessary for conversion.
        use_gpu (bool, optional): If True, use Cupy/GPUs. Default is False.

    """
    if use_gpu:
        import cupy as xp
    else:
        import numpy as xp

    scalar = False
    if not hasattr(p, "__len__"):
        scalar = True

    delta_p = 0.05
    alpha = 4.0

    pLSO = get_separatrix(a, e, xI)
    beta = alpha - delta_p
    u = xp.log((p + beta - pLSO) / alpha)

    if xp.any(u < -1e9):
        raise ValueError("u values are too far below zero.")

    # numerical errors
    if scalar:
        u = max(u, 0)
    else:
        u[u < 0.0] = 0.0

    return u


@njit
def _kerrspherical_flux_forward_map(
    a: float,
    p: float,
    e: float,
    xI: float,
    pLSO: float,
):
    """
    A jit-compiled forward mapping for the flux grids, optimised for fast ODE evaluations.
    """
    if p <= pLSO + DELTAPMAX:
        return *_uwyz_of_apex_kernel(a, p, e, xI, pLSO, ALPHA_FLUX, BETA_FLUX), True
    else:
        return *_UWYZ_of_apex_kernel(
            a,
            p,
            e,
            xI,
            pLSO,
        ), False


def kerrspherical_forward_map(
    a: Union[float, np.ndarray],
    p: Union[float, np.ndarray],
    e: Union[float, np.ndarray],
    xI: Union[float, np.ndarray],
    pLSO: Optional[Union[float, np.ndarray]] = None,
    return_mask: bool = False,
    kind: str = "flux",
):
    """
    Map from apex coordinates to interpolation coordinates for the KerrSpherical model.
    This mapping returns the interpolation coordinates (u, w, y, z) corresponding to the apex coordinates (p, e, xI, a).

    The interpolation coordinates are defined on the range [0, 1] and refer to either a "close" region A or a "far" region B.
    To also output an array indicating whether each point is in region A or B, set return_mask=True.

    kind selects between the flux and amplitude tunable parameters (alpha, beta); for this model the two kinds are
    deliberately identical (ALPHA_AMP == ALPHA_FLUX, BETA_AMP == BETA_FLUX), and region B ignores kind entirely. The
    default is flux interpolation, but amplitude interpolation can be selected by setting kind="amplitude".

    Arguments:
        a (float or np.ndarray): Spin parameter of the massive black hole.
        p (float or np.ndarray): Semi-latus rectum of inspiral.
        e (float or np.ndarray): Eccentricity of inspiral.
        xI (float or np.ndarray): Cosine of inclination of inspiral. Ranges over [-1, 1]; retrograde is xI < 0.
        pLSO (float or np.ndarray, optional): Separatrix value for the given parameters. If not provided, it will be computed.
        return_mask (bool, optional): If True, return a mask indicating whether the point is in region A or B.
            A value of True corresponds to region A. For kind="flux", a mask is always returned for efficiency.
            Default is False.
        kind (str, optional): Type of mapping to perform. Default is "flux".
    """
    xp = np  # TODO: gpu

    if kind == "flux":
        alpha = ALPHA_FLUX
        beta = BETA_FLUX
    elif kind == "amplitude":
        alpha = ALPHA_AMP
        beta = BETA_AMP
    else:
        raise ValueError(f"kind must be 'flux' or 'amplitude', got {kind!r}")

    a = xp.atleast_1d(xp.asarray(a))
    p = xp.atleast_1d(xp.asarray(p))
    e = xp.atleast_1d(xp.asarray(e))
    xI = xp.atleast_1d(xp.asarray(xI))

    u = xp.zeros_like(a)
    w = xp.zeros_like(a)
    y = xp.zeros_like(a)
    z = xp.zeros_like(a)

    if xp.any(a < 0):
        raise ValueError(
            "The KerrSpherical model uses a >= 0 with x over [-1, 1]; "
            f"got a = {a}. Pass (|a|, -x) for a retrograde configuration."
        )

    # compute separatrix at all points
    e_in = np.zeros(len(xI))
    if pLSO is None:
        pLSO = get_separatrix(a, e_in, xI)
    else:
        pLSO = xp.atleast_1d(xp.asarray(pLSO))

    # handle regions A and B
    near = p <= pLSO + DELTAPMAX
    if xp.any(near):
        out = _uwyz_of_apex_kernel(
            a[near], p[near], e_in[near], xI[near], pLSO[near], alpha, beta
        )
        u[near] = out[0]
        w[near] = out[1]
        y[near] = out[2]
        z[near] = out[3]

    far = np.bitwise_not(near)
    if xp.any(far):
        out = _UWYZ_of_apex_kernel(a[far], p[far], e_in[far], xI[far], pLSO[far])
        u[far] = out[0]
        w[far] = out[1]
        y[far] = out[2]
        z[far] = out[3]

    if return_mask:
        return u, w, y, z, near
    else:
        return u, w, y, z


def kerrspherical_backward_map(
    u: Union[float, np.ndarray],
    w: Union[float, np.ndarray],
    y: Union[float, np.ndarray],
    z: Union[float, np.ndarray],
    regionA: bool = True,
    kind: str = "flux",
):
    """
    Map from interpolation coordinates to apex coordinates for the KerrSpherical model.
    This mapping returns the apex coordinates (a, p, e, xI) corresponding to the interpolation coordinates (u, w, y, z).

    There are two sets of interpolation coordinates. Both are defined on the range [0, 1], with one valid in a "close" region A
    and the other in a "far" region B.

    kind selects between the flux and amplitude tunable parameters (alpha, beta); for this model the two kinds are
    deliberately identical (ALPHA_AMP == ALPHA_FLUX, BETA_AMP == BETA_FLUX), and region B ignores kind entirely. The
    default is flux interpolation, but amplitude interpolation can be selected by setting kind="amplitude".

    Arguments:
        a (float or np.ndarray): Spin parameter of the massive black hole.
        p (float or np.ndarray): Semi-latus rectum of inspiral.
        e (float or np.ndarray): Eccentricity of inspiral.
        xI (float or np.ndarray): Cosine of inclination of inspiral. Ranges over [-1, 1]; retrograde is xI < 0.
        pLSO (float or np.ndarray, optional): Separatrix value for the given parameters. If not provided, it will be computed.
        regionA (bool, optional): If True, perform the transformation in RegionA. If False, perform transformation in RegionB.
            Default is True.
        kind (str, optional): Type of mapping to perform. Default is "flux".
    """
    xp = np  # TODO: gpu

    if kind == "flux":
        alpha = ALPHA_FLUX
        beta = BETA_FLUX
    elif kind == "amplitude":
        alpha = ALPHA_AMP
        beta = BETA_AMP
    else:
        raise ValueError(f"kind must be 'flux' or 'amplitude', got {kind!r}")

    # if scalar directly evaluate the kernel for speed
    if not hasattr(u, "__len__"):
        if regionA:
            return apex_of_uwyz(u, w, y, z, alpha=alpha, beta=beta)
        else:
            return apex_of_UWYZ(u, w, y, z)

    # else, we have multiple points
    u = xp.atleast_1d(xp.asarray(u))
    w = xp.atleast_1d(xp.asarray(w))
    y = xp.atleast_1d(xp.asarray(y))
    z = xp.atleast_1d(xp.asarray(z))

    if regionA:
        return apex_of_uwyz(u, w, y, z, alpha=alpha, beta=beta)
    else:
        return apex_of_UWYZ(u, w, y, z)


@njit
def u_of_p(p, pLSO, alpha):
    check_term = (
        np.log(p - pLSO + DELTAPMAX - 2 * DELTAPMIN) - log(DELTAPMAX - DELTAPMIN)
    ) / log(2)
    sgn = np.sign(check_term)
    return sgn * (sgn * check_term) ** alpha


@njit
def u_of_p_flux(p, pLSO):
    check_term = (
        np.log(p - pLSO + DELTAPMAX - 2 * DELTAPMIN) - log(DELTAPMAX - DELTAPMIN)
    ) / log(2)
    if check_term < 0:
        return -((-check_term) ** ALPHA_FLUX)
    else:
        return check_term**ALPHA_FLUX

@njit
def psi_of_y(y):
    return (1 - cos(PI * y)) ** (2 / 3)

@njit
def y_of_psi(psi):
    return acos(1 - psi**(3 / 2)) / PI

@njit
def y_of_x(x):
    psimin = 0.
    psimax = (2.0) ** (2 / 3)
    return y_of_psi((1 + x) * (psimax - psimin) / 2)

@njit
def chi_power_of_x(x):
    return (1.5 + x * x + 0.5 * x)

@njit
def chi_of_a(a, x = 1):
    return (1 - a) ** (1 / chi_power_of_x(x))

@njit
def z_of_a(a, x = 1):
    chimax = chi_of_a(AMIN, x)
    chimin = chi_of_a(AMAX, x)
    return (chi_of_a(a, x) - chimin) / (chimax - chimin)


@njit
def Secc_of_uz(
    u,
    z,
    beta,
):
    check_part = z + u**beta * (1 - z)
    sgn = np.sign(check_part)
    return ESEP + (EMAX - ESEP) * sgn * np.sqrt(sgn * check_part)


@njit
def w_of_euz(e, u, z, beta):
    return e / Secc_of_uz(u, z, beta)


@njit
def w_of_euz_flux(e, u, z):
    return e / Secc_of_uz(u, z, BETA_FLUX)


@njit
def p_of_u(u, pLSO, alpha):
    return (pLSO + DELTAPMIN) + (DELTAPMAX - DELTAPMIN) * (
        np.exp(u ** (1 / alpha) * log(2)) - 1
    )


@njit
def p_of_u_flux(u, pLSO):
    return (pLSO + DELTAPMIN) + (DELTAPMAX - DELTAPMIN) * (
        np.exp(u ** (1 / ALPHA_FLUX) * log(2)) - 1
    )

@njit
def x_of_y(y):
    psimin = 0.
    psimax = (2.0) ** (2 / 3)
    return 2.0 * psi_of_y(y) / (psimax - psimin) - 1

@njit
def a_of_chi(chi, x = 1):
    return 1 - chi**chi_power_of_x(x)


@njit
def a_of_z(z, x = 1):
    chimax = chi_of_a(AMIN, x)
    chimin = chi_of_a(AMAX, x)
    return a_of_chi(chimin + z * (chimax - chimin), x)


@njit
def e_of_uwz(u, w, z, beta):
    return Secc_of_uz(u, z, beta) * w


@njit
def e_of_uwz_flux(u, w, z):
    return Secc_of_uz(u, z, BETA_FLUX) * w


@njit
def u_where_w_is_unity(e, z, kind="flux"):
    if kind == "flux":
        beta = BETA_FLUX
    elif kind == "amplitude":
        beta = BETA_AMP

    if z == 1:
        return 0.0

    if e < ESEP:
        return np.nan

    part = ((e - ESEP) / (EMAX - ESEP)) ** 2
    inside_root = (part - z) / (1 - z)
    return inside_root ** (1 / beta)


@njit
def _uwyz_of_apex_kernel(
    a,
    p,
    e,
    x,
    pLSO,
    alpha,
    beta,
):
    u = u_of_p(p, pLSO, alpha)
    y = y_of_x(x)
    z = z_of_a(a, x)
    w = w_of_euz(e, u, z, beta)
    return u, w, y, z


def apex_of_uwyz(
    u,
    w,
    y,
    z,
    alpha=ALPHA_FLUX,
    beta=BETA_FLUX,
):
    x = x_of_y(y)
    a = a_of_z(z, x)
    e = e_of_uwz(
        u,
        w,
        z,
        beta,
    )
    a = np.asarray(a)
    x = np.asarray(x)

    x_in = np.asarray(x).copy()
    x_in[np.abs(1 - x_in) < 1e-14] = 1.
    x_in[np.abs(1 + x_in) < 1e-14] = -1.

    pLSO = get_separatrix(a, e, x_in)
    p = p_of_u(u, pLSO, alpha)
    return a, p, e, x


# # Region B


@njit
def U_of_p_flux(p, pLSO):
    return ((DELTAPMIN_REGIONB) ** (-0.5) - (p - pLSO) ** (-0.5)) / (
        (DELTAPMIN_REGIONB) ** (-0.5) - (PMAX_REGIONB - pLSO) ** (-0.5)
    )


@njit
def p_of_U_flux(U, pLSO):
    return (
        (DELTAPMIN_REGIONB) ** (-0.5)
        - U * ((DELTAPMIN_REGIONB) ** (-0.5) - (PMAX_REGIONB - pLSO) ** (-0.5))
    ) ** (-2) + pLSO


@njit
def W_of_e(e):
    return e / EMAX_REGIONB


@njit
def e_of_W(w):
    return w * EMAX_REGIONB


@njit
def Y_of_x(x):
    return y_of_x(x)


@njit
def x_of_Y(y):
    return x_of_y(y)


@njit
def Z_of_a(a):
    chimax = chi_of_a(AMIN_REGIONB)
    chimin = chi_of_a(AMAX_REGIONB)
    return (chi_of_a(a) - chimin) / (chimax - chimin)


@njit
def a_of_Z(z):
    chimax = chi_of_a(AMIN_REGIONB)
    chimin = chi_of_a(AMAX_REGIONB)
    return a_of_chi(chimin + z * (chimax - chimin))


@njit
def _UWYZ_of_apex_kernel(
    a,
    p,
    e,
    x,
    pLSO,
):
    u = U_of_p_flux(p, pLSO)
    y = Y_of_x(x)
    z = Z_of_a(a)
    w = W_of_e(e)
    return u, w, y, z


def apex_of_UWYZ(
    u,
    w,
    y,
    z,
):
    a = a_of_Z(z)
    x = x_of_Y(y)
    e = e_of_W(w)

    a = np.asarray(a)
    x = np.asarray(x)

    x_in = np.asarray(x).copy()
    x_in[np.abs(1 - x_in) < 1e-14] = 1.
    x_in[np.abs(1 + x_in) < 1e-14] = -1.

    pLSO = get_separatrix(a, e, x_in)
    p = p_of_U_flux(u, pLSO)
    return a, p, e, x

forward_map = kerrspherical_forward_map
"""
Uniform name for this family's forward map, so that a
:class:`~few.parameters.base.ModelParameters` can reach it without knowing which
family it belongs to. See :func:`kerrspherical_forward_map`.
"""
backward_map = kerrspherical_backward_map
"""Uniform name for this family's backward map. See :func:`kerrspherical_backward_map`."""
