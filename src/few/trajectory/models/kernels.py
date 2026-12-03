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
built by :mod:`few.numerics.splines`, and are evaluated with that module's wrappers around
:mod:`multispline`'s numba kernels.
"""

import numpy as np

from ...core.jit import jit

# re-exported for the model kernels (kerreccentric, schwarzeccentric), which import them from here
from ...odeint.base import RHS_KERNEL_FAILURE, RHS_KERNEL_SUCCESS  # noqa: F401

SEPARATRIX_TOL = 1e-13
"""Root-finding tolerance used for separatrix evaluations, matching `get_separatrix`."""

# Directional grid-bounds status, shared by a family's numba flux core and its Python
# interpolate wrapper so both agree on one bounds definition. The core reports which edge was
# crossed; the jit RHS kernel treats any non-OK as a failed step, while the Python wrapper maps
# the direction onto the fallback exceptions (outer edge -> PN fallback allowed; inner edge ->
# no fallback).
BOUNDS_OK = 0
"""Inside the grid."""
BOUNDS_OUT_FALLBACK = 1
"""Beyond an outer grid edge; the out-of-grid fallback (e.g. Post-Newtonian) may take over."""
BOUNDS_OUT_NO_FALLBACK = 2
"""Below an inner grid edge (e.g. the separatrix); no fallback is permitted."""


@jit
def _clamp_to_outer_edge(value, edge, margin):
    """Clamp ``value`` onto the outer (upper) ``edge`` if it lies beyond it by at most ``margin``;
    otherwise return it unchanged, so the bounds test still reports it as beyond the edge."""
    if edge < value <= edge + margin:
        return edge
    return value


@jit
def _fill_nan(ydot):
    """Invalidate the derivative array so that a caller ignoring the status rejects the step."""
    for i in range(ydot.shape[0]):
        ydot[i] = np.nan


def _flux_kernel_supported(model) -> bool:
    """Whether the flux model `model` can be evaluated by a JIT-compiled kernel.

    The kernels evaluate the interpolants alone: they implement neither the optional
    out-of-bounds fallback nor the optional per-evaluation hard-edge checks, so either of
    those disables the jitted path. Nor do they know of a subclass replacing the Python
    right-hand side (see `few.odeint.base.ODEBase.rhs_kernel_matches_python_rhs`).
    """
    if model.flux_interpolant.fallback is not None:
        return False
    if model.check_bounds_every_step:
        return False
    return model.rhs_kernel_matches_python_rhs
