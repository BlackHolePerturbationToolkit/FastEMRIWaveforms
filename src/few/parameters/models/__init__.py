

from ..base import ModelParameters
from .schwarzecc import SchwarzEccModelParameters
from .kerrecceq import KerrEccEqModelParameters
from .kerrspherical import KerrSphericalModelParameters
from .pn5 import PN5ModelParameters

STOCK_MODEL_PARAMETERS: dict[str, type[ModelParameters]] = {
    "SchwarzEcc": SchwarzEccModelParameters,
    "KerrEccEq": KerrEccEqModelParameters,
    "KerrSpherical": KerrSphericalModelParameters,
    "PN5": PN5ModelParameters,
}