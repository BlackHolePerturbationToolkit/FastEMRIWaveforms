from math import log

import numpy as np

from ...core.jit import jit

PMAX_SCHW = 47.6
"""Maximum semi-latus rectum of the Schwarzschild eccentric flux grid, at zero eccentricity."""

EMAX_SCHW = 0.755
"""Maximum eccentricity of the Schwarzschild eccentric flux grid."""

DPMIN_SCHW = 0.05
"""Buffer distance to the separatrix for the Schwarzschild eccentric flux grid."""


@jit
def _p_to_y(p, e):
    """Convert from separation :math:`p` to :math:`y` coordinate

    Conversion from the semilatus rectum or separation :math:`p` to :math:`y`.

    arguments:
        p (double scalar or 1D xp.ndarray): Values of separation,
            :math:`p`, to convert.
        e (double scalar or 1D xp.ndarray): Associated eccentricity values
            of :math:`p` necessary for conversion.
    """
    return log((p - 2.0 * e - 2.1))


@jit
def _ymin_of_e(e):
    """The minimum :math:`y` value for a given eccentricity, corresponding to the
    separatrix.

    arguments:
        e (double scalar or 1D xp.ndarray): Eccentricity values to convert.
    """
    return _p_to_y(6.0 + 2.0 * e, e) + DPMIN_SCHW


@jit
def _pmin_of_e(e):
    """The minimum :math:`p` value for a given eccentricity, corresponding to the
    separatrix.

    arguments:
        e (double scalar or 1D xp.ndarray): Eccentricity values to convert.
    """
    return 6.0 + 2.0 * e + DPMIN_SCHW


@jit
def _pmin_of_p_sep(p_sep):
    """The minimum :math:`p` value for a given eccentricity, corresponding to the
    separatrix.

    arguments:
        p_sep (double scalar or 1D xp.ndarray): Separatrix values to convert.
    """
    return p_sep + DPMIN_SCHW


def schwarzecc_p_to_y(p, e, use_gpu=False):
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
        import cupy as cp

        e_cp = cp.asarray(e)
        p_cp = cp.asarray(p)
        return cp.log(-(21 / 10) - 2 * e_cp + p_cp)

    else:
        return np.log(-(21 / 10) - 2 * e + p)
