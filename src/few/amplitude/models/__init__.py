"""
The models subpackage contains the amplitude models for calculating waveform amplitudes from orbital parameter trajectories.
"""
from .kerreccentric import KerrEccentricInterpAmplitude
from .kerrspherical import KerrSphericalInterpAmplitude
from .schwarzeccentric import SchwarzEccentricInterpAmplitude
from .romannet import SchwarzEccentricRomanAmplitude
from ...core.deprecation import RenamedKeyDict, renamed_attributes

_RENAMED = {
    "AmpInterpKerrEccEq": "KerrEccentricInterpAmplitude",
    "AmpInterpKerrSpherical": "KerrSphericalInterpAmplitude",
    "AmpInterpSchwarzEcc": "SchwarzEccentricInterpAmplitude",
    "RomanAmplitude": "SchwarzEccentricRomanAmplitude",
}
__getattr__ = renamed_attributes(__name__, globals(), _RENAMED)

STOCK_AMPLITUDE_OPTIONS = RenamedKeyDict({
    "KerrEccentricInterpAmplitude": KerrEccentricInterpAmplitude,
    "KerrSphericalInterpAmplitude": KerrSphericalInterpAmplitude,
    "SchwarzEccentricInterpAmplitude": SchwarzEccentricInterpAmplitude,
    "SchwarzEccentricRomanAmplitude": SchwarzEccentricRomanAmplitude,
}, _RENAMED)
