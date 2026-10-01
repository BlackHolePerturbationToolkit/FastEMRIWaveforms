

from ..base import ModelParameters
from .schwarzeccentric import SchwarzEccentricModelParameters
from .kerreccentric import KerrEccentricModelParameters
from .kerrspherical import KerrSphericalModelParameters
from .pn5 import PN5ModelParameters
from ...core.deprecation import RenamedKeyDict, renamed_attributes

_RENAMED = {
    "SchwarzEccModelParameters": "SchwarzEccentricModelParameters",
    "KerrEccEqModelParameters": "KerrEccentricModelParameters",
}
__getattr__ = renamed_attributes(__name__, globals(), _RENAMED)

STOCK_MODEL_PARAMETERS: dict[str, type[ModelParameters]] = RenamedKeyDict({
    "SchwarzEccentric": SchwarzEccentricModelParameters,
    "KerrEccentric": KerrEccentricModelParameters,
    "KerrSpherical": KerrSphericalModelParameters,
    "PN5": PN5ModelParameters,
}, {"SchwarzEcc": "SchwarzEccentric", "KerrEccEq": "KerrEccentric"})