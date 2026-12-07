from dataclasses import dataclass
from typing import Optional, Union

import h5py
import numpy as np

from ...core.citations import REFERENCE
from ...core.globals import get_file_manager
from ...core.modules import BackendLike, xp_ndarray
from ...interpolate.piecewise import StackedCubicSplineInterpolant
from ...parameters.containers import parameter_getter
from ...parameters.mappings.common import chi_to_chit
from ...parameters.models import Circular1PAT1RModelParameters
from ...trajectory.models.circular1pat1r import P_ISCO_SCHW
from ..base import (
    AmplitudeLMKNBase,
    ModeTransformResult,
    SignedInclinationModeTransform,
)
from ..library import ModeBuilder

AMPLITUDE_PIECES = ("0PA", "1PA", "1PAchi1", "1PAchi2", "1PAdeltam")
"""The terms of the post-adiabatic expansion of the 1PAT1R amplitudes, Eq. (138) of
arXiv:2510.16113."""

_SPLINE_KEYS = ("0PA", "1PA/d2G", "1PA/E1h1", "1PAchi1", "1PAchi2")


@dataclass
class Circular1PAT1RTransformResult(ModeTransformResult):
    """The evaluation parameters and mode layout of a 1PAT1R amplitude evaluation: a
    :class:`~few.amplitude.base.ModeTransformResult` (with ``a`` the initial primary spin,
    ``e = 0`` and ``x = 1``) which also carries the parameters specific to this model."""

    chi2: Optional[xp_ndarray] = None
    nu: Optional[xp_ndarray] = None
    deltaM: Optional[xp_ndarray] = None
    delta_chit1: Optional[xp_ndarray] = None


class Circular1PAT1RInterpAmplitude(AmplitudeLMKNBase):
    """Calculate the waveform mode amplitudes of the 1PAT1R model (first post-adiabatic order,
    quasi-circular, slowly spinning primary and spinning secondary) with 1D cubic spline
    interpolation.

    The data are organised into the terms of the post-adiabatic (PA) expansion: 0PA, 1PA,
    1PAchi1, 1PAchi2 and 1PAdeltam, corresponding to the amplitudes in Eq. (138) of
    `arXiv:2510.16113 <https://arxiv.org/abs/2510.16113>`_. The odd azimuthal modes are
    additionally resummed with a factor ``sqrt(1 - 4 nu)``, as in Eqs. (2.11)-(2.13) of the
    1PAT1R technical document.

    The model has the modes ``(l, m, 0, 0)`` with ``2 <= l <= 5``, and is evaluated on the
    parameters ``(chi1, chi2, nu, p, deltaM, delta_chit1)``, with ``chi1`` the initial primary
    spin, and ``deltaM`` and ``delta_chit1`` the changes in the primary's mass and reduced spin
    from their initial values (see :class:`few.trajectory.models.Circular1PAT1R`). If ``nu`` is not supplied it is computed from
    ``m1`` and ``m2``; if all three are supplied they must be consistent.

    This module is available for GPU and CPU. The amplitudes are evaluated on the host with
    NumPy whatever the backend, and moved to the device once: the evaluation is a few small
    array operations on the points of a sparse trajectory, for which the per-operation overhead
    of a GPU array library far outweighs the arithmetic.

    args:
        filename: Name of the HDF5 file containing the amplitude data. If None, the default
            file is used.
        zero_PA_amps_only: If True, all 1PA contributions are set to zero. Note that the 0PA odd
            azimuthal modes are still resummed. Defaults to False.
        force_backend: Backend to use for computation (optional).
        **kwargs: Optional keyword arguments for the base class:
            :class:`few.amplitude.base.AmplitudeLMKNBase`.
    """

    default_filename = "Amplitudes1PAT1R_v2.h5"

    evaluation_labels: list[str] = ["chi1", "chi2", "nu", "p", "deltaM", "delta_chit1"]
    """The model-parameter names this class evaluates on, in order."""

    mode_transform = SignedInclinationModeTransform()
    """Only the negative-``m`` symmetry is needed: the primary spin is signed, and the orbit is
    always ``x = 1``."""

    evaluates_parameters_on_host = True
    """The evaluation parameters stay on the host, where the amplitudes are evaluated."""

    amp_keys = list(AMPLITUDE_PIECES)
    """The pieces available from :meth:`get_amplitudes_single_piece`."""

    def __init__(
        self,
        filename: Optional[str] = None,
        zero_PA_amps_only: bool = False,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        AmplitudeLMKNBase.__init__(
            self,
            mode_numbers=ModeBuilder()(lmax=5, kmax=0, nmax=0),
            model_parameters=Circular1PAT1RModelParameters(kind="amplitude"),
            force_backend=force_backend,
            **kwargs,
        )
        self.filename = self.default_filename if filename is None else filename
        self.zero_PA_amps_only = bool(zero_PA_amps_only)

        file_path = get_file_manager().get_file(self.filename)

        l_arr = np.asarray(self._to_host(self.mode_library.l_arr_no_mask)[0])
        m_arr = np.asarray(self._to_host(self.mode_library.m_arr_no_mask)[0])
        self._num_stored = len(l_arr)
        # everything used to evaluate the amplitudes lives on the host (see the class docstring)
        self._m_modes = np.asarray(m_arr, dtype=np.float64)
        self._odd_m = np.asarray(m_arr % 2 != 0)

        self.amp_spline: dict[str, StackedCubicSplineInterpolant] = {}
        """The interpolant of each stored piece: for every mode, ``|A / x^n|`` followed by
        ``arg(A / x^n) - 2 w ln w``, splined in ``v = sqrt(x)``. These are host (CPU)
        interpolants on every backend."""
        self.r_min: dict[str, float] = {}
        """Inner edge in ``p`` of each piece: that of its data or, for the 1PA piece, its pole
        at ``p = 6``, which is itself excluded."""
        self.r_max: dict[str, float] = {}
        """Largest ``p`` covered by the data of each piece."""
        self._piece_power = {}  # the power n of each mode of each stored piece

        with h5py.File(file_path, "r") as f:
            # Each piece is stored as |A/x^n| and arg(A/x^n) - 2 w ln w (w = m v^3, v = sqrt(x),
            # n the attribute "n" of each dataset) on an increasing grid in x = 1/p, which may
            # include x = 0, and splined in v; m = 0 modes vanish and are not stored. 1PA is
            # stored as two pieces, d2G and E1h1 (see _amplitudes_single_piece).
            for data_key in _SPLINE_KEYS:
                group, _, piece = data_key.partition("/")
                grid = f[f"/{group}/Grid"][()]
                r_min = 1.0 / grid.max()
                r_max = np.inf if grid.min() == 0 else 1.0 / grid.min()
                self.r_min[data_key] = r_min
                self.r_max[data_key] = r_max
                self.r_min[group] = max(self.r_min.get(group, 0.0), r_min)
                self.r_max[group] = min(self.r_max.get(group, np.inf), r_max)

                mode_data = np.zeros(
                    (2 * self._num_stored, len(grid)), dtype=np.float64
                )
                power = np.zeros(self._num_stored)
                for k, (ell, emm) in enumerate(zip(l_arr, m_arr)):
                    if emm == 0:
                        continue
                    ds = f[f"/{group}/l{ell}/m{emm}/{piece or 'Infinity'}"]
                    tmp = ds[()]
                    mode_data[k] = tmp[:, 0]
                    mode_data[k + self._num_stored] = tmp[:, 1]
                    power[k] = ds.attrs["n"]

                self._piece_power[data_key] = power
                self.amp_spline[data_key] = StackedCubicSplineInterpolant(
                    np.sqrt(grid), mode_data, force_backend="cpu"
                )
        # the 1PA and 1PAdeltam pieces also use the 0PA piece and its derivative, and the 1PA
        # piece is used only outside its pole at p = 6
        self.r_min["1PA"] = max(self.r_min["1PA"], self.r_min["0PA"], P_ISCO_SCHW)
        self.r_max["1PA"] = min(self.r_max["1PA"], self.r_max["0PA"])
        self.r_min["1PAdeltam"] = self.r_min["0PA"]
        self.r_max["1PAdeltam"] = self.r_max["0PA"]

        # the domain of the model is the range of p covered by every piece it evaluates
        used = ("0PA",) if self.zero_PA_amps_only else AMPLITUDE_PIECES
        domain = self.model_parameters.domain
        domain.p_min = max(self.r_min[key] for key in used)
        domain.p_max = min(self.r_max[key] for key in used)

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.CIRC_1PAT1R] + super().module_references()

    # -- the pieces of the post-adiabatic expansion ----------------------------------------

    def _check_piece_range(self, p: np.ndarray, data_key: str) -> None:
        if np.any(p > self.r_max[data_key]) or np.any(p < self.r_min[data_key]):
            raise ValueError(
                "(Circular1PAT1RInterpAmplitude) Some values of p lie outside the amplitude "
                f"data range [{self.r_min[data_key]}, {self.r_max[data_key]}] for the "
                f"{data_key} piece"
            )

    def _amplitudes_single_piece(
        self,
        p: np.ndarray,
        data_key: str,
        mode_indices: np.ndarray,
        deriv_order: int = 0,
        zero_pa: Optional[tuple] = None,
    ) -> np.ndarray:
        """Evaluate, on the host, one contribution to the 1PA amplitudes of the stored
        (``m >= 0``) modes ``mode_indices``, or its derivative with respect to ``p``.

        Args:
            p: Semi-latus rectum (1D host array).
            data_key: The piece: one of :data:`AMPLITUDE_PIECES`, or a stored spline key.
            mode_indices: Indices of the stored modes to evaluate (host array).
            deriv_order: Order of the derivative with respect to ``p``. Default is 0.
            zero_pa: The 0PA piece and its ``p``-derivative at ``p`` (used by ``"1PA"`` and
                ``"1PAdeltam"``; computed if None).

        Returns:
            Host array of complex amplitudes of shape ``(len(p), len(mode_indices))``.
        """
        p = np.asarray(p, dtype=np.float64)
        pc = np.reshape(p, (-1, 1))

        def zero_pa_pieces():
            if zero_pa is not None:
                return zero_pa
            return (
                self._amplitudes_single_piece(p, "0PA", mode_indices),
                self._amplitudes_single_piece(p, "0PA", mode_indices, deriv_order=1),
            )

        self._check_piece_range(p, data_key)

        # "1PAdeltam" is not a spline key: the coefficient of deltaM in the 1PA amplitudes is
        # computed from the 0PA amplitudes using Eq. (120) of arXiv:2510.16113 and applying the
        # same reasoning as below Eq. (89), corrected by Eq. (5.1) of the technical document.
        if data_key == "1PAdeltam":
            if deriv_order != 0:
                raise ValueError(
                    "(Circular1PAT1RInterpAmplitude) only deriv_order 0 is available for the "
                    "1PAdeltam piece"
                )
            A0, dA0_dp = zero_pa_pieces()
            return -(2.0 / 3.0 * pc) * dA0_dp - A0

        # The 1PA piece, the first line of Eq. (2.13) of the technical document (the extra
        # 2 A_0PA of the odd-m modes is added when the pieces are combined):
        #   A_1PA + A_0PA + (2/3) (1 + dM) p dA_0PA/dp,   dM = -(1/p) / sqrt(1 - 3/p),
        # with A_1PA = d2G + E1h1 / (p - 6) and d2G and E1h1 splined; E1h1 is the term with the
        # 0PA rate of change of the orbital radius (which diverges at p = 6) times p - 6.
        if data_key == "1PA":
            if deriv_order != 0:
                raise ValueError(
                    "(Circular1PAT1RInterpAmplitude) only deriv_order 0 is available for the "
                    "1PA piece"
                )
            if np.any(p <= P_ISCO_SCHW):
                raise ValueError(
                    "(Circular1PAT1RInterpAmplitude) The 1PA piece diverges at "
                    f"p = {P_ISCO_SCHW} and is available only for larger p"
                )
            dM = -(1.0 / pc) / np.sqrt(1.0 - 3.0 / pc)
            A0, dA0_dp = zero_pa_pieces()
            return (
                self._amplitudes_single_piece(p, "1PA/d2G", mode_indices)
                + self._amplitudes_single_piece(p, "1PA/E1h1", mode_indices)
                / (pc - P_ISCO_SCHW)
                + A0
                + (2.0 / 3.0) * (1.0 + dM) * pc * dA0_dp
            )

        if deriv_order > 1:
            raise ValueError(
                "(Circular1PAT1RInterpAmplitude) only deriv_order 0 and 1 are available for "
                f"the {data_key} piece"
            )

        # A = |A/x^n| v^(2n) exp(i (arg(A/x^n) - 2 w ln w + 2 w ln w)), from the splines in
        # v = sqrt(x) = 1/sqrt(p)
        v_1d = 1.0 / np.sqrt(p)
        v = np.reshape(v_1d, (-1, 1))
        n = self._piece_power[data_key][mode_indices]
        m = self._m_modes[mode_indices]
        w = m * v**3
        # w ln w and v^2 ln w vanish at w = 0
        log_w = np.log(np.where(w > 0, w, 1.0))

        # all of the modes are evaluated, and the requested ones then selected
        spline = self.amp_spline[data_key]
        spl = np.atleast_2d(spline(v_1d).T)
        abs_A = spl[:, mode_indices]
        phi = spl[:, mode_indices + self._num_stored]
        # FEW v2 multiplied these amplitudes by -1 to agree with its convention. FEW v3 adopts
        # a new polarisation convention, under which the amplitudes carry the opposite overall
        # sign to those of FEW v2, so here the stored data are used as they are: the 0PA piece
        # then agrees with KerrEccentricInterpAmplitude at chi1 = 0, e = 0.
        teuk_modes = v ** (2 * n) * np.exp(1j * (phi + 2 * w * log_w))
        if deriv_order == 0:
            return abs_A * teuk_modes

        # dA/dp = -(v^3/2) dA/dv
        dspl = np.atleast_2d(spline(v_1d, deriv_order=1).T)
        dabs_A = dspl[:, mode_indices]
        dphi = dspl[:, mode_indices + self._num_stored]
        # d/dv of the full phase arg(A/x^n)
        dpsi = dphi + 6 * m * v**2 * (log_w + 1)
        return v**2 * (
            -0.5 * teuk_modes * (2 * n * abs_A + v * (dabs_A + 1j * abs_A * dpsi))
        )

    def get_amplitudes_single_piece(
        self,
        p: Union[float, xp_ndarray],
        *,
        data_key: str = "0PA",
        specific_modes: Optional[Union[list, xp_ndarray]] = None,
        deriv_order: int = 0,
    ) -> xp_ndarray:
        """Generate one of the contributions to the 1PA amplitudes.

        The 1PAdeltam piece is computed from the 0PA piece and its first derivative. Note that
        the 0PA piece differs from the complete amplitude even if ``zero_PA_amps_only`` is
        True, since the odd azimuthal modes are resummed in the complete amplitude.

        Args:
            p: Semi-latus rectum.
            data_key: Identifier of the piece of the PA expansion: one of ``"0PA"``, ``"1PA"``,
                ``"1PAchi1"``, ``"1PAchi2"``, ``"1PAdeltam"``. Default is ``"0PA"``.
            specific_modes: Modes to be generated, as a list of ``(l, m, k, n)`` tuples or a 2D
                array of mode numbers. If None, all of the ``m >= 0`` modes are generated.
            deriv_order: Order of the derivative with respect to ``p``. Default is 0.

        Returns:
            Array of complex mode amplitudes, of shape ``(len(p), number of modes)``.

        Raises:
            ValueError: If ``data_key`` is not a piece of the expansion, or ``p`` lies outside
                the data of that piece.
        """
        if data_key not in self.amp_keys:
            raise ValueError(
                f"(Circular1PAT1RInterpAmplitude) key '{data_key}' is not in accepted list of "
                f"amplitude pieces {self.amp_keys}"
            )
        xp = self.xp
        (p,) = self._to_host(p)
        p = np.atleast_1d(np.asarray(p, dtype=np.float64))

        if specific_modes is not None:
            specific_modes = xp.asarray(specific_modes)
        layout = self.mode_transform.transform_modes(
            xp, self.mode_library, specific_modes, 1
        ).finalise(xp)
        (mode_indices,) = self._to_host(layout.mode_indices)
        amps = xp.asarray(
            self._amplitudes_single_piece(
                p, data_key, mode_indices, deriv_order=deriv_order
            )
        )
        transform = ModeTransformResult.from_parts(None, p, None, None, layout)
        return self._apply_mode_symmetry(amps, transform)

    def _combine_pieces(
        self,
        data_pieces: dict,
        nu: np.ndarray,
        chit1: np.ndarray,
        chit2: np.ndarray,
        deltaM: np.ndarray,
        mode_indices: np.ndarray,
    ) -> np.ndarray:
        nu, chit1, chit2, deltaM = (
            np.reshape(np.asarray(v, dtype=np.float64), (-1, 1))
            for v in (nu, chit1, chit2, deltaM)
        )

        combined = data_pieces["0PA"]
        if len(data_pieces) > 1:  # not zero_PA_amps_only
            combined = (
                combined
                + nu * data_pieces["1PA"]
                + chit1 * data_pieces["1PAchi1"]
                + chit2 * data_pieces["1PAchi2"]
                + nu * deltaM * data_pieces["1PAdeltam"]
            )

        # the odd-m modes are resummed: a factor sqrt(1 - 4 nu) is factored out of their
        # mass-ratio expansion
        odd_m_mask = self._odd_m[mode_indices][None, :]
        odd_m_correction = np.where(odd_m_mask, 2 * nu * data_pieces["0PA"], 0.0)
        scale = np.where(odd_m_mask, np.sqrt(1 - 4 * nu), 1.0)
        return scale * (combined + odd_m_correction)

    # -- hooks of the amplitude template ---------------------------------------------------

    def get_model_parameters(self, parameters) -> tuple:
        """
        Extracts ``(chi1, chi2, nu, p, deltaM, delta_chit1)`` from a dictionary or trajectory.

        If ``nu`` is absent it is computed from ``m1`` and ``m2``; if all three are given they
        must be consistent. Defaults are filled in for absent parameters (``deltaM`` and
        ``delta_chit1`` default to zero), the implicit ``e = 0`` and ``x = 1`` are validated,
        and the values are bounds-checked.
        """
        get = parameter_getter(parameters)
        inputs = {}
        for label in (*self.evaluation_labels, "e", "x"):
            value = get(label, None)
            if value is not None:
                (inputs[label],) = self._to_host(value)
        m1, m2 = get("m1", None), get("m2", None)
        if m1 is not None and m2 is not None:
            m1, m2 = self._to_host(m1, m2)
            nu_from_masses = m1 * m2 / (m1 + m2) ** 2
            if "nu" not in inputs:
                inputs["nu"] = nu_from_masses
            elif not np.allclose(inputs["nu"], nu_from_masses, rtol=1e-10, atol=0.0):
                raise ValueError(
                    f"(Circular1PAT1RInterpAmplitude) nu = {inputs['nu']} is inconsistent with "
                    f"m1 m2 / (m1 + m2)^2 = {nu_from_masses} from the supplied m1 and m2; "
                    "supply either nu or the masses."
                )

        values = self.model_parameters.values_in_order(
            inputs, names=self.evaluation_labels
        )
        named = dict(zip(self.evaluation_labels, values))
        self.model_parameters.check_bounds(named, xp=self.parameter_xp)
        named = self.model_parameters.normalise(named, xp=self.parameter_xp)
        return tuple(named[label] for label in self.evaluation_labels)

    def _adjust_parameters_and_mode_indices(
        self,
        chi1,
        chi2,
        nu,
        p,
        deltaM,
        delta_chit1,
        specific_modes_arr: Optional[xp_ndarray] = None,
        mode_layout_cache: Optional[dict] = None,
    ) -> Circular1PAT1RTransformResult:
        """Bundle the evaluation parameters with the layout of the requested modes."""
        xp = self.xp
        orientation = 1
        layout = (
            None if mode_layout_cache is None else mode_layout_cache.get(orientation)
        )
        if layout is None:
            layout = self.mode_transform.transform_modes(
                xp, self.mode_library, specific_modes_arr, orientation
            ).finalise(xp)
            if mode_layout_cache is not None:
                mode_layout_cache[orientation] = layout

        # the evaluation parameters stay on the host; the mode layout is on the backend
        p = np.asarray(p, dtype=np.float64)
        return Circular1PAT1RTransformResult(
            a=np.asarray(chi1, dtype=np.float64),
            p=p,
            e=np.zeros_like(p),
            x=np.ones_like(p),
            modes=layout.modes,
            mode_indices=layout.mode_indices,
            prefactors=layout.prefactors,
            conjugate_mask=layout.conjugate_mask,
            layout=layout,
            chi2=np.asarray(chi2, dtype=np.float64),
            nu=np.asarray(nu, dtype=np.float64),
            deltaM=np.asarray(deltaM, dtype=np.float64),
            delta_chit1=np.asarray(delta_chit1, dtype=np.float64),
        )

    def _evaluate_amplitudes(
        self,
        chi1: xp_ndarray,
        chi2: xp_ndarray,
        nu: xp_ndarray,
        p: xp_ndarray,
        deltaM: xp_ndarray,
        delta_chit1: xp_ndarray,
        mode_indices: Optional[xp_ndarray] = None,
    ) -> xp_ndarray:
        """
        Evaluate the amplitudes of the stored (``m >= 0``) modes ``mode_indices``.

        Args:
            chi1: Initial dimensionless spin of the primary.
            chi2: Dimensionless spin of the secondary.
            nu: Symmetric mass ratio.
            p: Semi-latus rectum.
            deltaM: Change in the mass of the primary, ``(m1(t) - m1) / (nu (m1 + m2))``.
            delta_chit1: Deviation of the reduced primary spin from its initial value.
            mode_indices: Indices of the stored modes to be generated (optional; defaults to
                all of them).

        The inputs may be host or backend arrays; the evaluation runs on the host and the result
        is moved to the backend once.

        Returns:
            Array of complex mode amplitudes, of shape ``(len(p), number of modes)``.
        """
        chi1, chi2, nu, p, deltaM, delta_chit1 = self._to_host(
            chi1, chi2, nu, p, deltaM, delta_chit1
        )
        if mode_indices is None:
            mode_indices = np.arange(self._num_stored)
        else:
            (mode_indices,) = self._to_host(mode_indices)

        # (chi1, chi2, nu, delta_chit1) -> (chit1(t), chit2)
        chit1_0, chit2 = chi_to_chit(chi1, chi2, nu)
        chit1 = chit1_0 + delta_chit1

        data_pieces = {"0PA": self._amplitudes_single_piece(p, "0PA", mode_indices)}
        # with zero_PA_amps_only the 0PA piece is combined alone (its odd azimuthal modes are
        # still resummed)
        if not self.zero_PA_amps_only:
            # the 0PA piece and its p-derivative enter the 1PA and 1PAdeltam pieces
            zero_pa = (
                data_pieces["0PA"],
                self._amplitudes_single_piece(p, "0PA", mode_indices, deriv_order=1),
            )
            for key in AMPLITUDE_PIECES[1:]:
                data_pieces[key] = self._amplitudes_single_piece(
                    p, key, mode_indices, zero_pa=zero_pa
                )

        return self.xp.asarray(
            self._combine_pieces(data_pieces, nu, chit1, chit2, deltaM, mode_indices)
        )

    def _evaluate_amplitudes_from_transform(
        self, transform: Circular1PAT1RTransformResult
    ) -> xp_ndarray:
        return self._evaluate_amplitudes(
            transform.a,
            transform.chi2,
            transform.nu,
            transform.p,
            transform.deltaM,
            transform.delta_chit1,
            mode_indices=transform.mode_indices,
        )
