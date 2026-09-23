"""Shared trajectory-model helpers: the Post-Newtonian out-of-grid fallback."""

from typing import Optional

from ...parameters.mappings.jacobian import ELdot_to_PEdot_Jacobian_inner
from ...parameters.symmetries import RetrogradeSpinFlip
from ..geodesic import get_separatrix
from ...utils.numba import jit
from ._pn5_e10_series import (
    dCdt8H_5PNe10,
    dEdt8H_5PNe10,
    dedt8H_5PNe10,
    dLdt8H_5PNe10,
    dpdt8H_5PNe10,
    dYdt8H_5PNe10,
)

@jit
def _ELdot_PN(e, yPN):
    Edot_PN = (
        (96 + 292 * pow(e, 2) + 37 * pow(e, 4))
        / (15.0 * pow(1 - pow(e, 2), 3.5))
        * pow(yPN, 5)
    )
    Ldot_PN = (
        (4 * (8 + 7 * pow(e, 2))) / (5.0 * pow(-1 + pow(e, 2), 2)) * pow(yPN, 7.0 / 2.0)
    )
    return Edot_PN, Ldot_PN

@jit
def _PN_alt(p, e):
    """
    https://arxiv.org/pdf/2201.07044.pdf
    eq 91
    """
    oneme2 = (1 - e**2) ** 1.5
    Edot = 32.0 / 5.0 * p ** (-5) * oneme2 * (1 + 73 / 24 * e**2 + 37 / 96 * e**4)
    Ldot = 32.0 / 5.0 * p ** (-7 / 2) * oneme2 * (1 + 7.0 / 8.0 * e**2)
    return Edot, Ldot


@jit
def _pdot_PN(p, e, risco, p_sep):
    return (8.0 * (1.0 - (e * e)) ** 1.5 * (8.0 + 7.0 * (e * e))) / (
        5.0 * p * (((p - risco) * (p - risco)) - ((-risco + p_sep) * (-risco + p_sep)))
    )


@jit
def _edot_PN(p, e, risco, p_sep):
    return (((1.0 - (e * e)) ** 1.5) * (304.0 + 121.0 * (e * e))) / (
        15.0
        * (p * p)
        * (((p - risco) * (p - risco)) - ((-risco + p_sep) * (-risco + p_sep)))
    )


_SPIN_FLIP = RetrogradeSpinFlip()


class PN5Fallback:
    """
    A fallback class for the PN5 fluxes, which can be used when numerical interpolants are out of bounds.
    """

    conventions = ("peY", "ELQ")
    """The flux conventions this fallback can return."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(
        self,
        a: float,
        p: float,
        e: float,
        Y: float,
        convention: str = "peY",
        p_sep: Optional[float] = None,
    ) -> tuple[float, ...]:
        if abs(a) < 1e-6:
            a = 1e-6

        if p_sep is None:
            p_sep = get_separatrix(a, e, Y)

        if abs(Y) == 1:  # equatorial
            Edot = dEdt8H_5PNe10(a, p, e, Y, 10, 10)
            Lzdot = dLdt8H_5PNe10(a, p, e, Y, 10, 10)

            if convention == "peY":
                # the Jacobian takes the equivalent orbit of non-negative spin: flip (a, Y) by
                # the sign of the spin, and Lzdot with them (it is odd under the flip)
                s = -1.0 if a < 0 else 1.0
                a_f, p_f, e_f, x_f = _SPIN_FLIP.apply(a, p, e, Y, s)
                y1dot, y2dot = ELdot_to_PEdot_Jacobian_inner(
                    a_f, p_f, e_f, x_f, Edot, _SPIN_FLIP.restore("Ldot", Lzdot, s)
                )
            elif convention == "ELQ":
                y1dot, y2dot = Edot, Lzdot
            else:
                raise ValueError(
                    f"Unknown fallback convention {convention}. Supported conventions are 'peY' and 'ELQ'."
                )

            return y1dot, y2dot

        else:
            if convention == "peY":
                y1dot = dpdt8H_5PNe10(a, p, e, Y, 10, 10)
                y2dot = dedt8H_5PNe10(a, p, e, Y, 10, 8)
                y3dot = dYdt8H_5PNe10(a, p, e, Y, 7, 10)
            elif convention == "ELQ":
                y1dot = dEdt8H_5PNe10(a, p, e, Y, 10, 10)
                y2dot = dLdt8H_5PNe10(a, p, e, Y, 10, 10)
                y3dot = dCdt8H_5PNe10(a, p, e, Y, 10, 10)
            else:
                raise ValueError(
                    f"Unknown fallback convention {convention}. Supported conventions are 'peY' and 'ELQ'."
                )

            return y1dot, y2dot, y3dot
