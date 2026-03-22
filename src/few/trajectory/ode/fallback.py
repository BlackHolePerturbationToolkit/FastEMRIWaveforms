import numpy as np

from ...utils.mappings.jacobian import ELdot_to_PEdot_Jacobian
from ..geodesic import get_separatrix
from .pn5 import (
    dCdt8H_5PNe10,
    dEdt8H_5PNe10,
    dedt8H_5PNe10,
    dLdt8H_5PNe10,
    dpdt8H_5PNe10,
    dYdt8H_5PNe10,
)


class PN5Fallback:
    """
    A fallback class for the PN5 fluxes, which can be used when numerical interpolants are out of bounds.
    """

    def __init__(self, separatrix_buffer_dist=None):
        """
        Initialize the PN5Fallback class.

        Parameters:
            separatrix_buffer_dist: A buffer distance from the separatrix in which the fallback is valid.
            If None, no buffer is applied (fallback is valid for all bound orbits).
        """
        if separatrix_buffer_dist is None:
            separatrix_buffer_dist = 0.0
        self.separatrix_buffer_dist = separatrix_buffer_dist

    def __call__(self, a, p, e, Y, convention="peY", p_sep=None):
        if abs(a) < 1e-6:
            a = 1e-6

        if p_sep is None:
            p_sep = get_separatrix(a, e, Y)

        if p < p_sep + self.separatrix_buffer_dist:
            raise ValueError(
                "p too close to separatrix for PN5 fallback to be applied."
            )

        if abs(Y) == 1:  # TODO: examine this, I'm pretty sure it doesn't work properly.
            Edot = dEdt8H_5PNe10(a, p, e, Y, 10, 10)
            Lzdot = dLdt8H_5PNe10(a, p, e, Y, 10, 10)

            if convention == "peY":
                y1dot, y2dot = ELdot_to_PEdot_Jacobian(
                    abs(a), p, e, np.sign(a), Edot, Lzdot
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
