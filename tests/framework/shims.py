"""Minimal models for the framework tests.

Framework tests exercise FEW's model-independent machinery, so they run on these shims rather
than on the stock models: a fault in a stock model (or a missing data file) then cannot make a
framework test fail. The shims need no data files and are cheap to build.
"""

import numpy as np

from few.amplitude.base import AmplitudeLMKNPEXBase
from few.amplitude.library import ModeBuilder
from few.parameters.base import ParameterRole, VacuumGRModelParameters
from few.parameters.coordinates import ELQ, PEX, PEXY
from few.parameters.domains import SeparatrixDomain
from few.trajectory.geodesic import (
    ELQ_to_pex,
    Y_to_x,
    get_fundamental_frequencies,
    get_kerr_geo_constants_of_motion,
)
from few.trajectory.models.base import InspiralPEXBase
from few.waveform.base import WaveformModelBase

STATE = ParameterRole.STATE
STATIC = ParameterRole.STATIC


class ShimModelParameters(VacuumGRModelParameters):
    """Parameters of the shim models: masses and spin, the orbit in the chosen coordinates
    (``"pex"`` and ``"elq"`` equatorial, ``"pey"`` inclined), and the phases. The domain is
    bounded by the separatrix (plus a buffer) and ``p_max``."""

    def __init__(
        self,
        kind: str = "trajectory",
        state_vector_coordinates: str = "pex",
        bounded: bool = True,
        edge_buffer: float = 0.1,
        p_max: float = 1e3,
    ):
        self.state = {"pex": PEX, "pey": PEXY, "elq": ELQ}[state_vector_coordinates]
        self.domain = (
            SeparatrixDomain(edge_buffer=edge_buffer, p_max=p_max) if bounded else None
        )
        super().__init__(self._declare(kind, state_vector_coordinates))

    def _declare(self, kind, coordinates):
        spin = self.from_template("chi1", bounds=(-0.99, 0.99))
        orbital = {
            "pex": [
                self.from_template("p", role=STATE),
                self.from_template("e", role=STATE, bounds=(0.0, 0.9)),
                self.from_template(
                    "x", role=STATIC, default=1.0, restricted_to=(-1.0, 1.0)
                ),
            ],
            "pey": [
                self.from_template("p", role=STATE),
                self.from_template("e", role=STATE, bounds=(0.0, 0.9)),
                self.from_template("Y", role=STATE, bounds=(-1.0, 1.0)),
            ],
            "elq": [
                self.from_template("E", role=STATE),
                self.from_template("L", role=STATE),
            ],
        }[coordinates]
        if kind == "amplitude":
            return [spin, *orbital]
        phases = (
            ["Phi_phi", "Phi_theta", "Phi_r"]
            if coordinates == "pey"
            else ["Phi_phi", "Phi_r"]
        )
        return [
            self.from_template("m1"),
            self.from_template("m2"),
            spin,
            *orbital,
            *(self.from_template(name) for name in phases),
        ]


def _peters_pe(p, e):
    """Leading-order (dp/dt, de/dt), per unit mass ratio, in units of M."""
    f = (1 - e**2) ** 1.5
    pdot = -64.0 / 5.0 * f / p**3 * (1 + 7.0 / 8.0 * e**2)
    edot = -304.0 / 15.0 * e * f / p**4 * (1 + 121.0 / 304.0 * e**2)
    return pdot, edot


def _pe_rates_to_el(chi1, p, e, x, pdot, edot, h=1e-6):
    """Map (dp/dt, de/dt) to (dE/dt, dL/dt) along equatorial geodesics (central differences)."""

    def el(p, e):
        E, L, _ = get_kerr_geo_constants_of_motion(chi1, p, e, x)
        return np.array([E, L])

    he = min(h, e / 2) if e > 0 else h
    d_dp = (el(p + h, e) - el(p - h, e)) / (2 * h)
    d_de = (el(p, e + he) - el(p, max(e - he, 0.0))) / (he + min(he, e))
    return d_dp * pdot + d_de * edot


class ShimInspiral(InspiralPEXBase):
    """A toy inspiral, evolved in the coordinates `state_vector_coordinates`.

    args:
        flux_scale: Multiplies the fluxes (an option for checking that constructor options
            reach the model).
    """

    model_parameters_class = ShimModelParameters

    def __init__(self, *args, flux_scale: float = 1.0, **kwargs):
        self.flux_scale = flux_scale
        super().__init__(*args, **kwargs)

    @property
    def phase_labels(self) -> list[str]:
        if self.state_vector_coordinates == "pey":
            return ["Phi_phi", "Phi_theta", "Phi_r"]
        return ["Phi_phi", "Phi_r"]

    def get_pex(self, y):
        chi1 = self.parameters["chi1"]
        if self.state_vector_coordinates == "pex":
            return y[0], y[1], self.parameters["x"]
        if self.state_vector_coordinates == "pey":
            return y[0], y[1], Y_to_x(chi1, y[0], y[1], y[2])
        return ELQ_to_pex(chi1, y[0], y[1], 0.0)

    def evaluate_rhs(self, ydot, y):
        p, e, x = self.get_pex(y)
        rate = self.flux_scale * self.parameters["nu"]
        omega_phi, omega_theta, omega_r = get_fundamental_frequencies(
            self.parameters["chi1"], p, e, x
        )
        pdot, edot = _peters_pe(p, e)
        if self.state_vector_coordinates == "elq":
            pdot, edot = _pe_rates_to_el(self.parameters["chi1"], p, e, x, pdot, edot)
        ydot[:2] = rate * pdot, rate * edot
        if self.state_vector_coordinates == "pey":
            ydot[2] = 0.0
            ydot[3:6] = omega_phi, omega_theta, omega_r
        else:
            ydot[2:4] = omega_phi, omega_r


class ShimInspiralPEX(ShimInspiral):
    """Equatorial toy inspiral in ``(p, e)``, with ``x = +-1`` a parameter."""

    state_vector_coordinates = "pex"


class ShimInspiralPEY(ShimInspiral):
    """Inclined toy inspiral in ``(p, e, Y)``, at constant ``Y``."""

    state_vector_coordinates = "pey"


class ShimInspiralELQ(ShimInspiral):
    """Equatorial toy inspiral in ``(E, L)``."""

    state_vector_coordinates = "elq"


class ShimAmplitude(AmplitudeLMKNPEXBase):
    """Smooth analytic amplitudes for the equatorial ``(l, m, 0, n)`` modes with ``l <= lmax``
    and ``|n| <= nmax``, independent of the spin:
    ``A_lmkn = scale * (6 / p)^(l / 2) * (e / 2)^|n| * i^l * exp(0.1 i n (m + 1)) / l``.
    The m = 0 modes satisfy the reality relation ``A_l0k(-n) = (-1)^l conj(A_l0kn)``, and the
    zero-frequency modes (m = n = 0) vanish.

    args:
        scale: Multiplies the amplitudes (an option for checking that constructor options reach
            the model).
        lmax, nmax: Largest ``l`` and ``|n|`` of the modes.
    """

    def __init__(
        self,
        scale: float = 1.0,
        lmax: int = 4,
        nmax: int = 5,
        force_backend=None,
        **kwargs,
    ):
        self.scale = scale
        mode_numbers = ModeBuilder(force_backend=force_backend)(lmax=lmax, nmax=nmax)
        AmplitudeLMKNPEXBase.__init__(
            self,
            mode_numbers=mode_numbers,
            # valid down to the separatrix, beyond the end of the inspirals
            model_parameters=ShimModelParameters(kind="amplitude", edge_buffer=0.0),
            force_backend=force_backend,
            **kwargs,
        )

    def _evaluate_amplitudes(self, a, p, e, x, mode_indices=None):
        xp = self.xp
        modes = self.mode_library.mode_arr_no_mask
        if mode_indices is not None:
            modes = modes[xp.asarray(mode_indices)]
        l, m, n = (modes[:, i][None, :].astype(xp.float64) for i in (0, 1, 3))
        p = xp.atleast_1d(xp.asarray(p, dtype=xp.float64))[:, None]
        e = xp.atleast_1d(xp.asarray(e, dtype=xp.float64))[:, None]
        modulus = self.scale * (6.0 / p) ** (l / 2) * (e / 2) ** xp.abs(n) / l
        modulus = modulus * ((m != 0) | (n != 0))  # zero-frequency modes do not radiate
        return modulus * (1j**l) * xp.exp(0.1j * n * (m + 1))


class ShimWaveform(WaveformModelBase):
    """`ShimInspiralPEX` with `ShimAmplitude`."""

    @property
    def trajectory_model(self):
        return ShimInspiralPEX

    @property
    def amplitude_model(self):
        return ShimAmplitude


#: Valid inputs for each shim, away from the domain edges (none plunges within a year).
PEX_PARAMS = dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.3, x=1.0)
PEY_PARAMS = dict(m1=1e6, m2=10.0, chi1=0.9, p=10.0, e=0.4, Y=0.6)
WAVEFORM_PARAMS = dict(PEX_PARAMS, distance=1.0, theta=0.7, phi=-np.pi / 2)
