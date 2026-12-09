"""
In-built trajectory models.

Each family lives in its own module, holding that family's flux interpolant, its JIT kernels,
its ODE base class, and the concrete coordinate variants. Shared machinery lives in
:mod:`~few.trajectory.models.base` (the ODE and interpolant base classes) and
:mod:`~few.trajectory.models.common` (the Post-Newtonian flux scalings).
"""

from typing import TYPE_CHECKING, Type

from ...core.deprecation import RenamedKeyDict, renamed_attributes
from .base import (
    FluxInterpolantBase,
    InspiralPEXBase,
    MultiscaleBinaryODEBase,
)
from .circular1pat1r import Circular1PAT1R, Circular1PAT1RFluxInterpolant
from .kerreccentric import KerrEccentric0PAFluxELQ, KerrEccentric0PAFluxPEX
from .kerrspherical import KerrSpherical0PAFluxPEX
from .pn5 import PN5
from .schwarzeccentric import SchwarzEccentric0PAFluxELQ, SchwarzEccentric0PAFluxPEX

if TYPE_CHECKING:
    from ...odeint.base import ODEBase

_RENAMED = {
    "SchwarzEccFluxPEX": "SchwarzEccentric0PAFluxPEX",
    "SchwarzEccFluxELQ": "SchwarzEccentric0PAFluxELQ",
    "KerrEccEqFluxPEX": "KerrEccentric0PAFluxPEX",
    "KerrEccEqFluxELQ": "KerrEccentric0PAFluxELQ",
    "KerrSphericalFluxPEX": "KerrSpherical0PAFluxPEX",
    "TrajectoryCirc1PAT1R": "Circular1PAT1R",
}
__getattr__ = renamed_attributes(__name__, globals(), _RENAMED)

STOCK_TRAJECTORY_OPTIONS: dict[str, Type["ODEBase"]] = RenamedKeyDict(
    {
        "SchwarzEccentric0PAFluxPEX": SchwarzEccentric0PAFluxPEX,
        "SchwarzEccentric0PAFluxELQ": SchwarzEccentric0PAFluxELQ,
        "KerrEccentric0PAFluxPEX": KerrEccentric0PAFluxPEX,
        "KerrEccentric0PAFluxELQ": KerrEccentric0PAFluxELQ,
        "KerrSpherical0PAFluxPEX": KerrSpherical0PAFluxPEX,
        # "KerrSpherical0PAFluxELQ": KerrSpherical0PAFluxELQ,
        "Circular1PAT1R": Circular1PAT1R,
        "PN5": PN5,
    },
    _RENAMED,
)

__all__ = [
    "STOCK_TRAJECTORY_OPTIONS",
    "FluxInterpolantBase",
    "InspiralPEXBase",
    "MultiscaleBinaryODEBase",
    "PN5",
    "SchwarzEccentric0PAFluxPEX",
    "SchwarzEccentric0PAFluxELQ",
    "KerrEccentric0PAFluxPEX",
    "KerrEccentric0PAFluxELQ",
    "KerrSpherical0PAFluxPEX",
    "Circular1PAT1R",
    "Circular1PAT1RFluxInterpolant",
]
