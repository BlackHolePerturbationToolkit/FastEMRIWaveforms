from ..amplitude.models import AmpInterpKerrEccEq, AmpInterpKerrSpherical
from ..trajectory.models import KerrEccEqFluxPEX, KerrSphericalFluxPEX, PN5
from .base import WaveformModelBase, AAKWaveformModelBase


def construct_model(traj, amp):
    """
    Build a waveform model class from the given trajectory and amplitude models.
    """

    class WaveformModel(WaveformModelBase):
        @property
        def trajectory_model(self):
            return traj

        @property
        def amplitude_model(self):
            return amp

    return WaveformModel


DEFAULT_MODEL_SPECIFICATION = {
    "eccentric": {
        "precessing": {
            "no_spin_spin": None,
            "spin_spin": None,
        },
        "non_precessing": {
            "no_spin_spin": construct_model(KerrEccEqFluxPEX, AmpInterpKerrEccEq),
            "spin_spin": None,
        },
    },
    "non_eccentric": {
        "precessing": {
            "no_spin_spin": construct_model(
                KerrSphericalFluxPEX, AmpInterpKerrSpherical
            ),
            "spin_spin": None,
        },
        "non_precessing": {"no_spin_spin": None, "spin_spin": None},
    },
    "Pn5AAK": {
        "precessing": {
            "no_spin_spin": construct_model(PN5, None),
            "spin_spin": None,
        }
    },
}


def get_model(specification: dict):
    eccentric = specification.get("eccentric", False)
    precessing = specification.get("precessing", False)
    spin_spin = specification.get("spin_spin", False)

    key1 = "eccentric" if eccentric else "non_eccentric"
    key2 = "precessing" if precessing else "non_precessing"
    key3 = "spin_spin" if spin_spin else "no_spin_spin"

    model = DEFAULT_MODEL_SPECIFICATION[key1][key2][key3]
    if model is None:
        raise ValueError(f"No model available for specification: {specification}")
    return model


class GSFEccentricWaveform(WaveformModelBase):
    @property
    def trajectory_model(self):
        return KerrEccEqFluxPEX

    @property
    def amplitude_model(self):
        return AmpInterpKerrEccEq


class GSFSphericalWaveform(WaveformModelBase):
    @property
    def trajectory_model(self):
        return KerrSphericalFluxPEX

    @property
    def amplitude_model(self):
        return AmpInterpKerrSpherical


class Pn5AAKWaveform(AAKWaveformModelBase):
    @property
    def trajectory_model(self):
        return PN5

    @property
    def amplitude_model(self):
        return None
