"""
The models subpackage contains the amplitude models for calculating waveform amplitudes from orbital parameter trajectories.
"""

from ...core.deprecation import RenamedKeyDict, renamed_attributes
from .circular1pat1r import Circular1PAT1RInterpAmplitude
from .kerreccentric import KerrEccentricInterpAmplitude
from .kerrspherical import KerrSphericalInterpAmplitude
from .romannet import SchwarzEccentricRomanAmplitude
from .schwarzeccentric import SchwarzEccentricInterpAmplitude

_RENAMED = {
    "AmpInterpKerrEccEq": "KerrEccentricInterpAmplitude",
    "AmpInterpKerrSpherical": "KerrSphericalInterpAmplitude",
    "AmpInterpSchwarzEcc": "SchwarzEccentricInterpAmplitude",
    "RomanAmplitude": "SchwarzEccentricRomanAmplitude",
    "AmplitudeCirc1PAT1R": "Circular1PAT1RInterpAmplitude",
}
__getattr__ = renamed_attributes(__name__, globals(), _RENAMED)

STOCK_AMPLITUDE_OPTIONS = RenamedKeyDict(
    {
        "KerrEccentricInterpAmplitude": KerrEccentricInterpAmplitude,
        "KerrSphericalInterpAmplitude": KerrSphericalInterpAmplitude,
        "SchwarzEccentricInterpAmplitude": SchwarzEccentricInterpAmplitude,
        "SchwarzEccentricRomanAmplitude": SchwarzEccentricRomanAmplitude,
        "Circular1PAT1RInterpAmplitude": Circular1PAT1RInterpAmplitude,
    },
    _RENAMED,
)

__all__ = [
    "STOCK_AMPLITUDE_OPTIONS",
    "Circular1PAT1RInterpAmplitude",
    "KerrEccentricInterpAmplitude",
    "KerrSphericalInterpAmplitude",
    "SchwarzEccentricInterpAmplitude",
    "SchwarzEccentricRomanAmplitude",
]
