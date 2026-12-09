from ...core.deprecation import RenamedKeyDict, renamed_attributes
from ..base import ModelParameters
from .circular1pat1r import Circular1PAT1RModelParameters
from .kerreccentric import KerrEccentricModelParameters
from .kerrspherical import KerrSphericalModelParameters
from .pn5 import PN5ModelParameters
from .schwarzeccentric import SchwarzEccentricModelParameters

_RENAMED = {
    "SchwarzEccModelParameters": "SchwarzEccentricModelParameters",
    "KerrEccEqModelParameters": "KerrEccentricModelParameters",
}
__getattr__ = renamed_attributes(__name__, globals(), _RENAMED)

STOCK_MODEL_PARAMETERS: dict[str, type[ModelParameters]] = RenamedKeyDict(
    {
        "SchwarzEccentric": SchwarzEccentricModelParameters,
        "KerrEccentric": KerrEccentricModelParameters,
        "KerrSpherical": KerrSphericalModelParameters,
        "PN5": PN5ModelParameters,
        "Circular1PAT1R": Circular1PAT1RModelParameters,
    },
    {"SchwarzEcc": "SchwarzEccentric", "KerrEccEq": "KerrEccentric"},
)
