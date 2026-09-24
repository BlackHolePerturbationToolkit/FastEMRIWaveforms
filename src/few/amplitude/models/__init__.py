"""
The models subpackage contains the amplitude models for calculating waveform amplitudes from orbital parameter trajectories.
"""
from .kerrecceq import AmpInterpKerrEccEq
from .kerrspherical import AmpInterpKerrSpherical
from .schwarzecc import AmpInterpSchwarzEcc
from .romannet import RomanAmplitude

STOCK_AMPLITUDE_OPTIONS = {
    "AmpInterpKerrEccEq": AmpInterpKerrEccEq,
    "AmpInterpKerrSpherical": AmpInterpKerrSpherical,
    "AmpInterpSchwarzEcc": AmpInterpSchwarzEcc,
    "RomanAmplitude": RomanAmplitude,
}
