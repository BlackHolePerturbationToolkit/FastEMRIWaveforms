"""
The waveform package houses the waveform models. A waveform model combines a trajectory model,
an amplitude model and a mode summation. It is built once, and then called with a dictionary of
source parameters to obtain a :class:`~few.waveform.base.WaveformGenerator`, from which the
polarisations, modes or multipoles of the waveform are computed. New waveform models can be built
from a trajectory model and an amplitude model with :func:`~few.waveform.models.construct_model`.
"""

from .models import (
    GSFCircular1PAT1RWaveform,
    GSFEccentricWaveform,
    GSFSphericalWaveform,
    Pn5AAKWaveform,
)

__all__ = [
    "GSFCircular1PAT1RWaveform",
    "GSFEccentricWaveform",
    "GSFSphericalWaveform",
    "Pn5AAKWaveform",
]
