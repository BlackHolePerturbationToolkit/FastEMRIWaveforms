"""The models put through the generic model tests, and the inputs those tests use.

To test a new model, add a `ModelCase` for it to the relevant list below.
"""

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Optional

import numpy as np

from few.amplitude.models import (
    STOCK_AMPLITUDE_OPTIONS,
    SchwarzEccentricInterpAmplitude,
)
from few.trajectory.interface import EvolveTrajectory
from few.trajectory.models import SchwarzEccentric0PAFluxPEX
from few.waveform.models import (
    GSFCircular1PAT1RWaveform,
    GSFEccentricWaveform,
    GSFSphericalWaveform,
    Pn5AAKWaveform,
    construct_model,
)


@dataclass(frozen=True, eq=False)
class ModelCase:
    """A model under test, with the inputs and properties the generic model tests use."""

    name: str
    """Name of the case, used in test IDs and selected with ``--model``."""
    build: Callable[..., Any]
    """Builds the model under test; keyword arguments go to its constructor."""
    params: dict
    """Valid input parameters, away from the domain edges. Trajectories must not plunge
    within a year."""
    invalid_params: tuple = ()
    """Input parameters the model must reject with a ValueError."""
    mirror: Optional[Callable[[dict], dict]] = None
    """Maps `params` to those of the same system seen with the spin axis reversed, for models
    that have this symmetry (see the `test_mirror_symmetry` tests)."""
    odd_labels: tuple = ("Phi_phi",)
    """Trajectory state elements that change sign under `mirror`."""
    frame: str = "source"
    """Frame of the waveform output."""
    tags: frozenset = field(default_factory=frozenset)
    """Properties enabling further tests: "adiabatic" (0PA trajectory) and "equatorial"."""
    heavy_tests: frozenset = field(default_factory=frozenset)
    """Names of the generic tests marked 'heavy' for this case (run only with --run-heavy),
    for expensive checks that another case already exercises in the default run."""

    def __repr__(self):
        return self.name


def _flip(*names):
    """A mirror negating the named parameters."""
    return lambda params: {**params, **{n: -params[n] for n in names}}


def _flip_waveform(params):
    # Reversing the z axis is a rotation by pi about the x axis: theta -> pi - theta and the
    # (locked) observer phi = -pi/2 -> pi/2, the latter equivalent to shifting Phi_phi by -pi.
    return {
        **_flip("chi1", "x")(params),
        "theta": np.pi - params["theta"],
        "Phi_phi": -params.get("Phi_phi", 0.0) - np.pi,
    }


MASSES = dict(m1=1e6, m2=10.0)
# constants of motion (E, L) of (p, e, x) = (10, 0.3, 1), for chi1 = 0.5 and 0
EL_KERR = dict(E=0.9576513091024135, L=3.6055864458830076)
EL_SCHWARZ = dict(E=0.9596791552607403, L=3.8041792845426676)


def _trajectory(model):
    return partial(EvolveTrajectory, model=model)


TRAJECTORY_CASES = [
    ModelCase(
        "SchwarzEccentric0PAFluxPEX",
        _trajectory("SchwarzEccentric0PAFluxPEX"),
        dict(MASSES, p=10.0, e=0.3),
        invalid_params=(dict(MASSES, p=5.0, e=0.3), dict(MASSES, p=10.0, e=0.95)),
        tags=frozenset({"adiabatic"}),
    ),
    ModelCase(
        "SchwarzEccentric0PAFluxELQ",
        _trajectory("SchwarzEccentric0PAFluxELQ"),
        dict(MASSES, **EL_SCHWARZ),
        invalid_params=(dict(MASSES, E=1.1, L=EL_SCHWARZ["L"]),),
        tags=frozenset({"adiabatic"}),
    ),
    ModelCase(
        "KerrEccentric0PAFluxPEX",
        _trajectory("KerrEccentric0PAFluxPEX"),
        dict(MASSES, chi1=0.5, p=10.0, e=0.3, x=1.0),
        invalid_params=(
            dict(MASSES, chi1=0.5, p=3.0, e=0.3, x=1.0),
            dict(MASSES, chi1=0.5, p=10.0, e=0.3, x=0.5),
            dict(MASSES, chi1=1.5, p=10.0, e=0.3, x=1.0),
        ),
        mirror=_flip("chi1", "x"),
        tags=frozenset({"adiabatic"}),
    ),
    ModelCase(
        "KerrEccentric0PAFluxELQ",
        _trajectory("KerrEccentric0PAFluxELQ"),
        dict(MASSES, chi1=0.5, **EL_KERR),
        invalid_params=(dict(MASSES, chi1=0.5, E=1.1, L=EL_KERR["L"]),),
        mirror=_flip("chi1", "L"),
        odd_labels=("L", "Phi_phi"),
        tags=frozenset({"adiabatic"}),
        # each builds a further model (seconds); KerrEccentric0PAFluxPEX runs them by default
        heavy_tests=frozenset(
            {
                "test_rhs_kernel_matches_python_rhs",
                "test_pickled_trajectory_reproduces_the_original",
                "test_new_parameters_replace_the_old",
                "test_using_a_model_before_setting_its_parameters_says_what_to_do",
            }
        ),
    ),
    ModelCase(
        "PN5",
        _trajectory("PN5"),
        dict(MASSES, chi1=0.5, p=10.0, e=0.3, Y=0.8),
        invalid_params=(
            dict(MASSES, chi1=0.5, p=2.0, e=0.3, Y=0.8),
            dict(MASSES, chi1=0.5, p=10.0, e=0.3, Y=1.5),
        ),
        tags=frozenset({"adiabatic"}),
    ),
    ModelCase(
        "Circular1PAT1R",
        _trajectory("Circular1PAT1R"),
        dict(MASSES, chi1=1e-4, chi2=0.1, p=10.0),
        invalid_params=(
            dict(MASSES, chi1=1e-4, chi2=0.1, p=5.0),
            dict(MASSES, chi1=1e-4, chi2=0.1, p=10.0, e=0.3),
        ),
    ),
]


def _points(n=6, **params):
    return {
        k: np.full(n, v) if np.isscalar(v) and k != "chi1" else v
        for k, v in params.items()
    }


_NU_1PAT1R = 1e6 * 10.0 / (1e6 + 10.0) ** 2

AMPLITUDE_CASES = [
    ModelCase(
        "SchwarzEccentricInterpAmplitude",
        STOCK_AMPLITUDE_OPTIONS["SchwarzEccentricInterpAmplitude"],
        _points(p=np.linspace(9.0, 12.0, 6), e=0.2),
        invalid_params=(_points(1, p=np.array([5.0]), e=0.2),),
    ),
    ModelCase(
        "SchwarzEccentricRomanAmplitude",
        STOCK_AMPLITUDE_OPTIONS["SchwarzEccentricRomanAmplitude"],
        _points(p=np.linspace(9.0, 12.0, 6), e=0.2),
        invalid_params=(_points(1, p=np.array([5.0]), e=0.2),),
    ),
    ModelCase(
        "KerrEccentricInterpAmplitude",
        STOCK_AMPLITUDE_OPTIONS["KerrEccentricInterpAmplitude"],
        _points(chi1=0.5, p=np.linspace(9.0, 12.0, 6), e=0.2, x=1.0),
        invalid_params=(
            _points(1, chi1=0.5, p=np.array([3.0]), e=0.2, x=1.0),
            _points(1, chi1=0.5, p=np.array([10.0]), e=0.2, x=0.5),
        ),
        mirror=_flip("chi1", "x"),
    ),
    ModelCase(
        "Circular1PAT1RInterpAmplitude",
        STOCK_AMPLITUDE_OPTIONS["Circular1PAT1RInterpAmplitude"],
        # nu is that of the masses (m1 = 1e6, m2 = 10) the amplitude tests add for the scale
        # factor: the model rejects a nu inconsistent with the masses it is given
        _points(chi1=1e-4, chi2=0.1, nu=_NU_1PAT1R, p=np.linspace(9.0, 12.0, 6)),
        invalid_params=(
            _points(1, chi1=1e-4, chi2=0.1, nu=_NU_1PAT1R, p=np.array([5.0])),
        ),
    ),
]


ANGLES = dict(distance=1.0, theta=0.7, phi=-np.pi / 2)

WAVEFORM_CASES = [
    ModelCase(
        "SchwarzEccentricWaveform",
        construct_model(SchwarzEccentric0PAFluxPEX, SchwarzEccentricInterpAmplitude),
        dict(MASSES, p=10.0, e=0.3, **ANGLES),
        tags=frozenset({"equatorial"}),
    ),
    ModelCase(
        "GSFEccentricWaveform",
        GSFEccentricWaveform,
        dict(MASSES, chi1=0.5, p=10.0, e=0.3, x=1.0, **ANGLES),
        mirror=_flip_waveform,
        tags=frozenset({"equatorial"}),
    ),
    ModelCase(
        "Pn5AAKWaveform",
        Pn5AAKWaveform,
        dict(
            MASSES,
            chi1=0.5,
            p=10.0,
            e=0.3,
            Y=0.8,
            distance=1.0,
            delta=0.3,
            alpha=1.0,
            thetazS=0.8,
            phizS=0.4,
        ),
        frame="detector",
    ),
    ModelCase(
        "GSFCircular1PAT1RWaveform",
        GSFCircular1PAT1RWaveform,
        dict(MASSES, chi1=1e-4, chi2=0.1, p=10.0, **ANGLES),
        tags=frozenset({"equatorial"}),
    ),
]

# Cases of models that are not available yet (their data is not distributed with FEW, so
# building them raises NotImplementedError). Kept out of CASES until the models are released.
UNRELEASED_CASES = dict(
    trajectory=[
        ModelCase(
            "KerrSpherical0PAFluxPEX",
            _trajectory("KerrSpherical0PAFluxPEX"),
            dict(MASSES, chi1=0.6, p=9.0, x=0.7),
            invalid_params=(dict(MASSES, chi1=-0.6, p=9.0, x=0.7),),
            tags=frozenset({"adiabatic"}),
        ),
    ],
    amplitude=[
        ModelCase(
            "KerrSphericalInterpAmplitude",
            STOCK_AMPLITUDE_OPTIONS["KerrSphericalInterpAmplitude"],
            _points(chi1=0.6, p=np.linspace(6.0, 9.0, 6), x=0.7),
            invalid_params=(_points(1, chi1=-0.6, p=np.array([8.0]), x=0.7),),
        ),
    ],
    waveform=[
        ModelCase(
            "GSFSphericalWaveform",
            GSFSphericalWaveform,
            dict(MASSES, chi1=0.6, p=9.0, x=0.7, **ANGLES),
        ),
    ],
)

CASES = dict(
    trajectory=TRAJECTORY_CASES, amplitude=AMPLITUDE_CASES, waveform=WAVEFORM_CASES
)
