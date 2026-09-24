"""
In-built trajectory models.

Each family lives in its own module, holding that family's flux interpolant, its JIT kernels,
its ODE base class, and the concrete coordinate variants. Shared machinery lives in
:mod:`~few.trajectory.models.base` (the ODE and interpolant base classes) and
:mod:`~few.trajectory.models.common` (the Post-Newtonian fallback).
"""

from typing import TYPE_CHECKING, Type

from .base import (
    InspiralPEXBase,
    InterpolantWithOptionalFallback,
    MultiscaleBinaryODEBase,
)
from .common import PN5Fallback
from .kerrecceq import KerrEccEqFluxELQ, KerrEccEqFluxPEX
from .kerrspherical import KerrSphericalFluxPEX
from .pn5 import PN5
from .schwarzecc import SchwarzEccFluxELQ, SchwarzEccFluxPEX

if TYPE_CHECKING:
    from ...odeint.base import ODEBase

STOCK_TRAJECTORY_OPTIONS: dict[str, Type["ODEBase"]] = {
    "SchwarzEccFluxPEX": SchwarzEccFluxPEX,
    "SchwarzEccFluxELQ": SchwarzEccFluxELQ,
    "KerrEccEqFluxPEX": KerrEccEqFluxPEX,
    "KerrEccEqFluxELQ": KerrEccEqFluxELQ,
    "KerrSphericalFluxPEX": KerrSphericalFluxPEX,
    # "KerrSphericalFluxELQ": KerrSphericalFluxELQ,
    "PN5": PN5,
}

__all__ = [
    "STOCK_TRAJECTORY_OPTIONS",
    "InspiralPEXBase",
    "InterpolantWithOptionalFallback",
    "MultiscaleBinaryODEBase",
    "PN5",
    "PN5Fallback",
    "SchwarzEccFluxPEX",
    "SchwarzEccFluxELQ",
    "KerrEccEqFluxPEX",
    "KerrEccEqFluxELQ",
    "KerrSphericalFluxPEX",
]
