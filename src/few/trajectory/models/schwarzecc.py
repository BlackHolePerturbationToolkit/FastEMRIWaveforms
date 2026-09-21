import numpy as np
from multispline.spline import BicubicSpline

from ...parameters.models.schwarzecc import (
    SchwarzEccModelParameters,
)
from ...parameters.mappings.schwarzecc import EMAX_SCHW, PMAX_SCHW
from ...parameters.mappings.jacobian import ELdot_to_PEdot_Jacobian_inner

from .base import InspiralPEXBase, InterpolantWithOptionalFallback

from ...utils.numba import jit
from ...utils.multispline_wrappers import pack_bicubic_spline, bicubic_eval

from .kernels import (
    BOUNDS_OK, BOUNDS_OUT_FALLBACK, BOUNDS_OUT_NO_FALLBACK,
    RHS_KERNEL_FAILURE, RHS_KERNEL_SUCCESS,
    _flux_kernel_supported,
    _fill_nan,
)
from .common import _ELdot_PN
from ..geodesic import (
    ELQ_to_pex,
    get_fundamental_frequencies,
    _ELQ_to_pex_kernel_inner,
    _KerrGeoCoordinateFrequencies_kernel_inner,
)

class SchwarzEccFluxInterpolant(InterpolantWithOptionalFallback):
    def __init__(
        self,
        **kwargs,
    ):
        super().__init__(**kwargs)  # call parent constructor to set up fallback
        from ...utils.globals import get_file_manager

        fp = "FluxNewMinusPNScaled_fixed_y_order.dat"
        data = np.loadtxt(get_file_manager().get_file(fp))
        x = np.unique(data[:, 0])
        y = np.unique(data[:, 1])

        self.Edot_interp = BicubicSpline(x, y, data[:, 2].reshape(33, 50).T)
        self.Ldot_interp = BicubicSpline(x, y, data[:, 3].reshape(33, 50).T)

    def interpolate(
        self, p: float, e: float, Omega_phi: float, convention: str = "pe"
    ) -> tuple[float, float]:
        self._raise_for_status(_schwarz_flux_bounds_status(p, e))

        splines = self.get_kernel_data()
        Edot, Ldot = _schwarz_flux_interpolate(p, e, Omega_phi, *splines)

        if convention == "EL":
            return Edot, Ldot
        elif convention == "pe":
            return ELdot_to_PEdot_Jacobian_inner(0.0, p, e, 1.0, Edot, Ldot)
        else:
            raise ValueError(
                f"Unsupported convention {convention} for flux output. Supported conventions are 'EL' and 'pe'."
            )

    def _build_kernel_data(self) -> tuple:
        # both conventions interpolate the same fluxes; the pe conversion happens afterwards
        return (
            pack_bicubic_spline(self.Edot_interp),
            pack_bicubic_spline(self.Ldot_interp),
        )

@jit
def _schwarz_flux_bounds_status(p, e):
    """Directional grid-bounds test for the Schwarzschild flux grid (indexed by ``p``/``e``
    directly). Returns a :data:`~few.trajectory.models.kernels.BOUNDS_OK`-family code: below the
    inner ``p``/``e`` edge is no-fallback, beyond the outer edge permits the fallback."""
    if e < 0.0:
        return BOUNDS_OUT_NO_FALLBACK
    if e > EMAX_SCHW:
        return BOUNDS_OUT_FALLBACK
    if p < 6 + 2 * e + 0.05:
        return BOUNDS_OUT_NO_FALLBACK
    if p > PMAX_SCHW + 2.0 * e:
        return BOUNDS_OUT_FALLBACK
    return BOUNDS_OK

@jit
def _schwarz_flux_interpolate(p, e, Omega_phi, Edot_spl, Ldot_spl):
    """The Schwarzschild flux algorithm (``EL`` convention), written once for both the Python
    interpolant and the jitted RHS kernels. Operates on packed bicubic splines; the ``pe``
    convention applies :func:`ELdot_to_PEdot_Jacobian_inner` to the result afterwards."""
    y1 = np.log((p - 2.0 * e - 2.1))
    yPN = Omega_phi ** (2 / 3)

    Edot_PN, Ldot_PN = _ELdot_PN(e, yPN)

    Edot = -(bicubic_eval(Edot_spl, y1, e) * yPN**6 + Edot_PN)
    Ldot = -(bicubic_eval(Ldot_spl, y1, e) * yPN ** (9 / 2) + Ldot_PN)
    return Edot, Ldot


@jit
def schwarz_ecc_flux_pex_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.SchwarzEccFluxPEX`.

    State vector: ``(p, e, Phi_phi, Phi_r)``.

    Args tuple: ``(nu, Edot_spl, Ldot_spl)``.
    """
    nu, Edot_spl, Ldot_spl = args

    p = y[0]
    e = y[1]

    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(0.0, p, e, 1.0)

    if _schwarz_flux_bounds_status(p, e) != BOUNDS_OK:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    Edot, Ldot = _schwarz_flux_interpolate(p, e, Omega_phi, Edot_spl, Ldot_spl)
    y1dot, y2dot = ELdot_to_PEdot_Jacobian_inner(0.0, p, e, 1.0, Edot, Ldot)

    ydot[0] = y1dot * nu
    ydot[1] = y2dot * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS


@jit
def schwarz_ecc_flux_elq_rhs(t, y, ydot, args):
    """RHS kernel for :class:`few.trajectory.models.SchwarzEccFluxELQ`.

    State vector: ``(E, L, Phi_phi, Phi_r)``.

    Args tuple: ``(nu, Edot_spl, Ldot_spl)``.
    """
    nu, Edot_spl, Ldot_spl = args

    p, e, _ = _ELQ_to_pex_kernel_inner(0.0, y[0], y[1], 0.0)

    Omega_phi, _, Omega_r = _KerrGeoCoordinateFrequencies_kernel_inner(0.0, p, e, 1.0)

    if _schwarz_flux_bounds_status(p, e) != BOUNDS_OK:
        _fill_nan(ydot)
        return RHS_KERNEL_FAILURE

    y1dot, y2dot = _schwarz_flux_interpolate(p, e, Omega_phi, Edot_spl, Ldot_spl)

    ydot[0] = y1dot * nu
    ydot[1] = y2dot * nu
    ydot[2] = Omega_phi
    ydot[3] = Omega_r
    return RHS_KERNEL_SUCCESS

class _SchwarzEccFluxBase(InspiralPEXBase):
    """
    Schwarzschild eccentric flux ODE base class.
    """

    model_parameters_class = SchwarzEccModelParameters
    """The model parameters class describing this family of models."""

    flux_convention: str = "pe"
    """The flux output convention this variant integrates in (``"pe"`` or ``"EL"``). Set per
    coordinate variant, alongside :attr:`state_vector_coordinates` and :meth:`get_pex`."""

    _fallback_convention: str = "peY"
    """The convention passed to the out-of-grid fallback, matching :attr:`flux_convention`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # construct the BicubicSpline object from the expected file
        self.flux_interpolant = SchwarzEccFluxInterpolant(
            model_parameters=self.model_parameters, **kwargs
        )

    @property
    def phase_labels(self) -> list[str]:
        return ["Phi_phi", "Phi_r"]

    def distance_to_backward_boundary(
        self, state_vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> float:
        if self.flux_interpolant.fallback is not None:
            p, e, x = self.get_pex(state_vector)
            dist_p = 3.817 - np.log((p - 2.0 * e - 2.1))
            dist_e = 0.75 - e

            if dist_p < 0 or dist_e < 0:
                mult = -1
            else:
                mult = 1

            dist = mult * min(abs(dist_p), abs(dist_e))
            return dist
        else:
            return 1e100

    def get_forcing_functions(
        self, p: float, e: float, Omega_phi: float
    ) -> tuple[float, ...]:
        y1dot, y2dot = self.flux_interpolant(
            p,
            e,
            Omega_phi,
            convention=self.flux_convention,
            fallback_args=(0.0, p, e, 1.0),
            fallback_kwargs={"convention": self._fallback_convention, "p_sep": 6 + 2 * e},
        )
        return y1dot * self.parameters["nu"], y2dot * self.parameters["nu"]

    def get_rhs_kernel(self):
        if not _flux_kernel_supported(self):
            return None
        if self.flux_convention == "EL":
            return schwarz_ecc_flux_elq_rhs
        return schwarz_ecc_flux_pex_rhs

    def get_rhs_kernel_args(self) -> tuple:
        splines = self.flux_interpolant.get_kernel_data()
        return (
            float(self.parameters["nu"]),
            *splines,
        )

    def evaluate_rhs(
        self,
        ydot: np.ndarray[tuple[int], np.dtype[np.float64]],
        y: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> None:
        p, e, _ = self.get_pex(y)
        Omega_phi, _, Omega_r = get_fundamental_frequencies(0.0, p, e, 1.0)  # type: ignore
        y1dot, y2dot = self.get_forcing_functions(p, e, Omega_phi)  # type: ignore
        ydot[0] = y1dot
        ydot[1] = y2dot
        ydot[2] = Omega_phi
        ydot[3] = Omega_r

class SchwarzEccFluxPEX(_SchwarzEccFluxBase):
    state_vector_coordinates = "pex"
    flux_convention = "pe"
    _fallback_convention = "peY"

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return y[0], y[1], 1.0


class SchwarzEccFluxELQ(_SchwarzEccFluxBase):
    """
    N.B. Bounds checking is not performed for ELQ coordinates.
    """

    state_vector_coordinates = "elq"
    flux_convention = "EL"
    _fallback_convention = "ELQ"

    def get_pex(self, y: np.ndarray) -> tuple[float, float, float]:
        return ELQ_to_pex(0.0, y[0], y[1], 0.0)  # type: ignore