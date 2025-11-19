"""
The ode module of the trajectory package implements the stock trajectory models supported in FEW and provides
the tools necessary for users to implement their own trajectory models.
"""

from .flux import (
    KerrEccEqFluxELQ,
    KerrEccEqFluxPEX,
    SchwarzEccFluxELQ,
    SchwarzEccFluxPEX,
)
from .pn5 import PN5

_STOCK_TRAJECTORY_OPTIONS = {
    "SchwarzEccFluxPEX": SchwarzEccFluxPEX,
    "SchwarzEccFluxELQ": SchwarzEccFluxELQ,
    "KerrEccEqFluxPEX": KerrEccEqFluxPEX,
    "KerrEccEqFluxELQ": KerrEccEqFluxELQ,
    "PN5": PN5,
}
