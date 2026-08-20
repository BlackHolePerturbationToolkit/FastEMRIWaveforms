"""
JIT-compiled right-hand sides for the in-built trajectory models.

The kernels here mirror the `evaluate_rhs` implementations of the models in
:mod:`few.trajectory.models` exactly, but are compiled with numba so that the integrator can
evaluate them without returning to the Python interpreter. They are wired up to their models
through :meth:`few.odeint.base.ODEBase.get_rhs_kernel`.

Every kernel takes the arguments ``(t, y, ydot, args)`` and returns ``RHS_KERNEL_SUCCESS`` (one)
for a successful step or ``RHS_KERNEL_FAILURE`` (zero) for a failed step; see that method's
documentation for the full contract. The ``args`` tuples are built by the corresponding models and are documented
alongside each kernel below. Interpolated fluxes enter those tuples as the packed spline data
built by :mod:`few.utils.multispline_wrappers`, and are evaluated with that module's wrappers around
:mod:`multispline`'s numba kernels.
"""

import numpy as np

from ...odeint.base import RHS_KERNEL_FAILURE, RHS_KERNEL_SUCCESS
from ...utils.mappings.jacobian import ELdot_to_PEdot_Jacobian
from ...utils.mappings.kerrecceq import _kerrecceq_flux_forward_map
from ...utils.mappings.pn import _Y_to_x_kernel_inner
from ...utils.multispline_wrappers import bicubic_eval, tricubic_eval
from ...utils.numba import jit, jit_no_cache
from ..geodesic import (
    _ELQ_to_pex_kernel_inner,
    _get_separatrix_kernel_inner,
    _KerrGeoCoordinateFrequencies_kernel_inner,
)
from .interpolant import EMAX_SCHW, PMAX_SCHW, _edot_PN, _ELdot_PN, _pdot_PN, _PN_alt
from .pn5 import (
    dEdt8H_5PNe10,
    dedt8H_5PNe10,
    dLdt8H_5PNe10,
    dpdt8H_5PNe10,
    dYdt8H_5PNe10,
)

SEPARATRIX_TOL = 1e-13
"""Root-finding tolerance used for separatrix evaluations, matching `get_separatrix`."""


@jit
def _fill_nan(ydot):
    """Invalidate the derivative array so that a caller ignoring the status rejects the step."""
    for i in range(ydot.shape[0]):
        ydot[i] = np.nan


@jit
def _kerr_flux_bounds_status(u, w, z):
    """JIT equivalent of `KerrEccEqFluxInterpolant.in_interpolant_bounds`."""
    edge_buffer = -1e-8
    if not (edge_buffer < u < 1 - edge_buffer):
        return RHS_KERNEL_FAILURE
    if not (edge_buffer < w < 1 - edge_buffer):
        return RHS_KERNEL_FAILURE
    if not (edge_buffer < z < 1 - edge_buffer):
        return RHS_KERNEL_FAILURE
    return RHS_KERNEL_SUCCESS


@jit
def _schwarz_flux_bounds_status(p, e):
    """JIT equivalent of `SchwarzEccFluxInterpolant.in_interpolant_bounds`."""
    if e < 0.0 or e > EMAX_SCHW:
        return RHS_KERNEL_FAILURE
    if p < 6 + 2 * e + 0.05 or p > PMAX_SCHW + 2.0 * e:
        return RHS_KERNEL_FAILURE
    return RHS_KERNEL_SUCCESS


# The Kerr kernels call `_get_separatrix_kernel_inner`, whose Brent root-finder numba cannot
# cache (it passes the separatrix polynomials as first-class functions, which materialise as
# dynamic globals). Requesting caching here would only emit a NumbaWarning on every compile, so
# these kernels are compiled without it.
@jit_no_cache
def kerr_ecc_eq_flux_pex_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.KerrEccEqFluxPEX`.

    State vector: ``(p, e, Phi_phi, Phi_r)``.

    Args tuple:
    ``(a, nu, risco, pdot_splA, edot_splA, pdot_splB, edot_splB)``.

    `risco` is the separatrix at zero eccentricity, which depends only on the spin and is
    therefore constant over a trajectory; it is precomputed in `get_rhs_kernel_args` rather
    than root-found at every evaluation.
    """
    a, nu, risco, pdot_splA, edot_splA, pdot_splB, edot_splB = args

    p = y[0]
    e = y[1]
    x = 1.0

    p_sep = _get_separatrix_kernel_inner(a, e, x, SEPARATRIX_TOL)
    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(a, p, e, x)

    u, w, _, z, in_region_A = _kerrecceq_flux_forward_map(a * x, p, e, 1.0, p_sep)

    if _kerr_flux_bounds_status(u, w, z) == RHS_KERNEL_FAILURE:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    pdotPN = _pdot_PN(p, e, risco, p_sep)
    edotPN = _edot_PN(p, e, risco, p_sep)
    if in_region_A:
        y1dot = -tricubic_eval(pdot_splA, u, w, z) * pdotPN
        y2dot = -tricubic_eval(edot_splA, u, w, z) * edotPN
    else:
        y1dot = -tricubic_eval(pdot_splB, u, w, z) * pdotPN
        y2dot = -tricubic_eval(edot_splB, u, w, z) * edotPN

    ydot[0] = y1dot * nu
    ydot[1] = y2dot * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS


# The Kerr kernels call `_get_separatrix_kernel_inner`, whose Brent root-finder numba cannot
# cache (it passes the separatrix polynomials as first-class functions, which materialise as
# dynamic globals). Requesting caching here would only emit a NumbaWarning on every compile, so
# these kernels are compiled without it.
@jit_no_cache
def kerr_ecc_eq_flux_elq_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.KerrEccEqFluxELQ`.

    State vector: ``(E, L, Phi_phi, Phi_r)``.

    Args tuple:
    ``(a, nu, risco, Edot_splA, Ldot_splA, Edot_splB, Ldot_splB)``, shared with
    `kerr_ecc_eq_flux_pex_rhs` so that both models can use one argument builder. `risco` is
    unused here: the `EL` convention scales by `_PN_alt`, which does not involve it.
    """
    a, nu, _, Edot_splA, Ldot_splA, Edot_splB, Ldot_splB = args

    p, e, x = _ELQ_to_pex_kernel_inner(a, y[0], y[1], 0.0)

    p_sep = _get_separatrix_kernel_inner(a, e, x, SEPARATRIX_TOL)
    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(a, p, e, x)

    u, w, _, z, in_region_A = _kerrecceq_flux_forward_map(a * x, p, e, 1.0, p_sep)

    if _kerr_flux_bounds_status(u, w, z) == RHS_KERNEL_FAILURE:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    EdotPN, LdotPN = _PN_alt(p, e)
    if in_region_A:
        y1dot = -tricubic_eval(Edot_splA, u, w, z) * EdotPN
        y2dot = -tricubic_eval(Ldot_splA, u, w, z) * LdotPN
    else:
        y1dot = -tricubic_eval(Edot_splB, u, w, z) * EdotPN
        y2dot = -tricubic_eval(Ldot_splB, u, w, z) * LdotPN

    ydot[0] = y1dot * nu
    ydot[1] = y2dot * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS


@jit
def _schwarz_flux_interpolate(p, e, Omega_phi, Edot_spl, Ldot_spl):
    """JIT equivalent of the interpolation performed by `SchwarzEccFluxInterpolant`."""
    y1 = np.log((p - 2.0 * e - 2.1))
    yPN = Omega_phi ** (2 / 3)

    Edot_PN, Ldot_PN = _ELdot_PN(e, yPN)

    Edot = -(bicubic_eval(Edot_spl, y1, e) * yPN**6 + Edot_PN)
    Ldot = -(bicubic_eval(Ldot_spl, y1, e) * yPN ** (9 / 2) + Ldot_PN)
    return Edot, Ldot


@jit
def schwarz_ecc_flux_pex_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.SchwarzEccFluxPEX`.

    State vector: ``(p, e, Phi_phi, Phi_r)``.

    Args tuple: ``(nu, Edot_spl, Ldot_spl)``.
    """
    nu, Edot_spl, Ldot_spl = args

    p = y[0]
    e = y[1]

    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(0.0, p, e, 1.0)

    if _schwarz_flux_bounds_status(p, e) == RHS_KERNEL_FAILURE:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    Edot, Ldot = _schwarz_flux_interpolate(p, e, Omega_phi, Edot_spl, Ldot_spl)
    y1dot, y2dot = ELdot_to_PEdot_Jacobian(0.0, p, e, 1.0, Edot, Ldot)

    ydot[0] = y1dot * nu
    ydot[1] = y2dot * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS


@jit
def schwarz_ecc_flux_elq_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.SchwarzEccFluxELQ`.

    State vector: ``(E, L, Phi_phi, Phi_r)``.

    Args tuple: ``(nu, Edot_spl, Ldot_spl)``.
    """
    nu, Edot_spl, Ldot_spl = args

    p, e, _ = _ELQ_to_pex_kernel_inner(0.0, y[0], y[1], 0.0)

    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(0.0, p, e, 1.0)

    if _schwarz_flux_bounds_status(p, e) == RHS_KERNEL_FAILURE:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    y1dot, y2dot = _schwarz_flux_interpolate(p, e, Omega_phi, Edot_spl, Ldot_spl)

    ydot[0] = y1dot * nu
    ydot[1] = y2dot * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS


@jit
def pn5_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.PN5`.

    State vector: ``(p, e, Y, Phi_phi, Phi_theta, Phi_r)``.

    Args tuple: ``(a, nu)``.
    """
    a, nu = args

    p = y[0]
    e = y[1]
    Y = y[2]

    x = _Y_to_x_kernel_inner(a, p, e, Y)

    if Y == 1:
        Edot = dEdt8H_5PNe10(a, p, e, Y, 10, 10)
        Lzdot = dLdt8H_5PNe10(a, p, e, Y, 10, 10)

        sign_a = 1.0 if a > 0 else -1.0
        pdot, edot = ELdot_to_PEdot_Jacobian(abs(a), p, e, sign_a, Edot, Lzdot)
        Ydot = 0.0
    else:
        pdot = dpdt8H_5PNe10(a, p, e, Y, 10, 10)
        edot = dedt8H_5PNe10(a, p, e, Y, 10, 8)
        Ydot = dYdt8H_5PNe10(a, p, e, Y, 7, 10)

    ydot[0] = pdot * nu
    ydot[1] = edot * nu
    ydot[2] = Ydot * nu

    Omega_phi, Omega_theta, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(
        a, p, e, x
    )
    ydot[3] = Omega_phi
    ydot[4] = Omega_theta
    ydot[5] = Omega_r
    return RHS_KERNEL_SUCCESS
