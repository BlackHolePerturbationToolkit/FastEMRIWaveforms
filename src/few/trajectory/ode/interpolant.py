from abc import ABC, abstractmethod
from typing import Callable, Optional, Union

import h5py
import numpy as np
from multispline.spline import BicubicSpline, CubicSpline, TricubicSpline

from ...parameters.mappings.jacobian import ELdot_to_PEdot_Jacobian
from ...parameters.mappings.kerrspherical import U_EDGE_BUFFER
from ...utils.exceptions import (
    InterpolantOutofBoundsException,
    InterpolantOutofBoundsNoFallbackException,
)
from ...utils.multispline_wrappers import pack_bicubic_spline, pack_tricubic_spline
from ...utils.numba import jit
from ..geodesic import get_separatrix

PMAX_SCHW = 47.6
EMAX_SCHW = 0.755


class InterpolantWithOptionalFallback(ABC):
    """
    This base class acts as a scaffold for the interpolation requirements of specific models.
    Subclasses are responsible for loading, storing and interpolating data. Multiple datasets
    can be handled by the same Interpolant class for more efficient access.

    They also implement safeguards against out-of-bounds interpolation, and can be provided with a callable
    fall-back for when accessing the interpolant out of bounds (e.g. Post-Newtonian information).
    """

    def __init__(self, fallback: Optional[Callable] = None, **kwargs):
        """
        Initialise the interpolant.

        Arguments:
            fallback: Optional class that can be used when the interpolant is accessed with out-of-bounds
            values. This should be a callable that takes the same arguments as `interpolate` and returns
            the interpolated values in the same order.
            **kwargs: Additional keyword arguments, for flexibility. Also passed to the fallback when it is instantiated.
        """
        self.fallback = fallback(**kwargs) if fallback is not None else None

    @abstractmethod
    def interpolate(self, *args, **kwargs) -> tuple[Union[float, np.ndarray]]:
        """
        Method to return interpolated values for the given parameters. The specific parameters will depend on the model,
        but for the purposes of efficiency they are expected to be passed in as separate arguments rather than as a
        dictionary or other data structure.

        To implement bounds checking and fallback usage, define the `in_interpolant_bounds` method
        and call it in this method; it should raise a `few.utils.exceptions.InterpolantOutofBoundsException`
        when the input parameters are out of bounds.

        Ensure that the return values should be in the order expected by any dependent models.

        Subclasses must implement this method.

        Parameters:
            *args: Positional arguments for interpolation. The specific arguments and their order will depend on the model.
            **kwargs: Keyword arguments for interpolation. The specific arguments will depend on the model.

        Returns:
            tuple(float or np.ndarray): The interpolated values in the order expected by the model.
        """

    def in_interpolant_bounds(self, *args, **kwargs):
        """
        Method to check whether the given parameters are within the bounds of the interpolant.
        If the parameters are in in bounds, this function does nothing. If they are out of bounds, a
        `few.utils.exceptions.InterpolantOutofBoundsException` error should be raised.
        This method is used to determine whether to use the interpolant or fall back to a different method (e.g. PN).

        If not implemented, this method does nothing (i.e. assumes the interpolant is valid for all parameters).
        """
        pass

    def from_fallback(self, *args, **kwargs) -> tuple[float, ...]:
        """
        Method to return values from a fall-back method (e.g. Post-Newtonian information) for the given parameters.
        This method is used when the parameters are out of bounds of the interpolant.
        By default, this will call the `fallback` callable provided at initialisation, but this method can be
        redefined to implement a different fall-back mechanism if desired.

        The arguments and keyword arguments for this method map from the `fallback_args` and `fallback_kwargs`
        arguments of the `__call__` method, which is required for flexibility with different models.

        If no fallback is supplied (or this method is not redefined), this method will raise a NotImplementedError.
        """
        if self.fallback is not None:
            return self.fallback(*args, **kwargs)
        else:
            raise NotImplementedError(
                "This model does not have a fall-back method for out-of-bounds parameters."
            )

    def get_kernel_data(self, convention: str = "pe") -> Optional[tuple]:
        """
        Return the interpolation data required to evaluate this interpolant from JIT-compiled
        code. The result is cached per convention on first use: call
        `clear_kernel_data_cache` to release it.

        Arguments:
            convention: The output convention the data will be used for, matching the
                `convention` argument of `interpolate`.

        Returns:
            A tuple of packed spline data, or None if jitted evaluation is unsupported.
        """
        cache = self.__dict__.setdefault("_kernel_data_cache", {})
        if convention not in cache:
            cache[convention] = self._build_kernel_data(convention)
        return cache[convention]

    def _build_kernel_data(self, convention: str) -> Optional[tuple]:
        """
        Build the packed spline data returned by `get_kernel_data`.

        Subclasses that support jitted evaluation should implement this method, returning the
        spline data packed with the helpers in `few.utils.multispline_wrappers`. Returning None (the
        default) indicates that this interpolant can only be evaluated from Python.

        Arguments:
            convention: The output convention the data will be used for.

        Returns:
            A tuple of packed spline data, or None if jitted evaluation is unsupported.
        """
        return None

    def clear_kernel_data_cache(self) -> None:
        """Release the packed spline data cached by `get_kernel_data`."""
        self.__dict__.pop("_kernel_data_cache", None)

    def __getstate__(self):
        # TODO this is quite hacky but more elegant than what we had before. Will break
        # if the user adds their own unpickleable things to the class.
        state = self.__dict__.copy()
        # the packed kernel data is large and can be rebuilt from the splines on demand
        state.pop("_kernel_data_cache", None)
        for key in list(state.keys()):
            if isinstance(state[key], (CubicSpline, BicubicSpline, TricubicSpline)):
                state.pop(key)
        return state

    def __setstate__(self, state):
        self.__init__()
        self.__dict__.update(state)  # type: ignore

    def __call__(
        self, *args, fallback_args=[], fallback_kwargs={}, **kwargs
    ) -> tuple[float, ...]:
        try:
            return self.interpolate(*args, **kwargs)
        except InterpolantOutofBoundsException:
            try:
                return self.from_fallback(*fallback_args, **fallback_kwargs)
            except NotImplementedError:
                raise ValueError(
                    "Interpolant evaluated out of bounds with no fallback in place."
                )
        except InterpolantOutofBoundsNoFallbackException:
            raise ValueError(
                "Interpolant evaluated out of bounds with no fallback permitted."
            )


@jit
def _ELdot_PN(e, yPN):
    Edot_PN = (
        (96 + 292 * pow(e, 2) + 37 * pow(e, 4))
        / (15.0 * pow(1 - pow(e, 2), 3.5))
        * pow(yPN, 5)
    )
    Ldot_PN = (
        (4 * (8 + 7 * pow(e, 2))) / (5.0 * pow(-1 + pow(e, 2), 2)) * pow(yPN, 7.0 / 2.0)
    )
    return Edot_PN, Ldot_PN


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

        self.separatrix_buffer_dist_grid = 0.05
        """The buffer distance to the separatrix for the grid of this interpolant."""

    def interpolate(
        self, p: float, e: float, Omega_phi: float, convention: str = "pe"
    ) -> tuple[float, float]:
        self.in_interpolant_bounds(p, e)

        y1 = np.log((p - 2.0 * e - 2.1))
        yPN = Omega_phi ** (2 / 3)

        Edot_PN, Ldot_PN = _ELdot_PN(e, yPN)

        Edot = -(self.Edot_interp(y1, e) * yPN**6 + Edot_PN)
        Ldot = -(self.Ldot_interp(y1, e) * yPN ** (9 / 2) + Ldot_PN)

        if convention == "EL":
            return Edot, Ldot
        elif convention == "pe":
            pdot, edot = ELdot_to_PEdot_Jacobian(0.0, p, e, 1.0, Edot, Ldot)
            return pdot, edot
        else:
            raise ValueError(
                f"Unsupported convention {convention} for flux output. Supported conventions are 'EL' and 'pe'."
            )

    def _build_kernel_data(self, convention: str) -> tuple:
        if convention not in ("pe", "EL"):
            raise ValueError(
                f"Unsupported convention {convention} for flux output. Supported conventions are 'EL' and 'pe'."
            )
        # both conventions interpolate the same fluxes; the conversion happens afterwards
        return (
            pack_bicubic_spline(self.Edot_interp),
            pack_bicubic_spline(self.Ldot_interp),
        )

    def in_interpolant_bounds(self, p: float, e: float):
        if e < 0.0:
            raise InterpolantOutofBoundsNoFallbackException(
                "Interpolation: e below lower bound."
            )
        elif e > EMAX_SCHW:
            raise InterpolantOutofBoundsException("Interpolation: e above upper bound.")
        if p < 6 + 2 * e + 0.05:
            raise InterpolantOutofBoundsNoFallbackException(
                "Interpolation: p below lower bound."
            )
        elif p > PMAX_SCHW + 2.0 * e:
            raise InterpolantOutofBoundsException("Interpolation: p above upper bound.")


@jit
def _PN_alt(p, e):
    """
    https://arxiv.org/pdf/2201.07044.pdf
    eq 91
    """
    oneme2 = (1 - e**2) ** 1.5
    Edot = 32.0 / 5.0 * p ** (-5) * oneme2 * (1 + 73 / 24 * e**2 + 37 / 96 * e**4)
    Ldot = 32.0 / 5.0 * p ** (-7 / 2) * oneme2 * (1 + 7.0 / 8.0 * e**2)
    return Edot, Ldot


@jit
def _pdot_PN(p, e, risco, p_sep):
    return (8.0 * (1.0 - (e * e)) ** 1.5 * (8.0 + 7.0 * (e * e))) / (
        5.0 * p * (((p - risco) * (p - risco)) - ((-risco + p_sep) * (-risco + p_sep)))
    )


@jit
def _edot_PN(p, e, risco, p_sep):
    return (((1.0 - (e * e)) ** 1.5) * (304.0 + 121.0 * (e * e))) / (
        15.0
        * (p * p)
        * (((p - risco) * (p - risco)) - ((-risco + p_sep) * (-risco + p_sep)))
    )


class KerrEccEqFluxInterpolant(InterpolantWithOptionalFallback):
    def __init__(
        self,
        downsample: Optional[list[tuple[int, int, int]]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)  # call parent constructor to set up fallback

        from ...parameters.mappings.kerrecceq import DELTAPMIN
        from ...utils.globals import get_file_manager

        fp = "KerrEccEqFluxData.h5"

        if downsample is None:
            downsample = [(1, 1, 1), (1, 1, 1)]

        downsample_inner = downsample[0]
        downsample_outer = downsample[1]

        fm = get_file_manager()
        file_path = fm.get_file(fp)

        with h5py.File(file_path, "r") as fluxData:
            self._set_interpolants_for_region(
                fluxData["regionA"], downsample_inner, regionA=True
            )

            self._set_interpolants_for_region(
                fluxData["regionB"], downsample_outer, regionA=False
            )

        self.separatrix_buffer_dist_grid = DELTAPMIN
        """The buffer distance to the separatrix for the grid of this interpolant."""

    def _set_interpolants_for_region(
        self,
        fluxRegion: h5py.Group,
        downsample: list[tuple[int, int, int]],
        regionA: bool = True,
    ):
        from ...parameters.mappings.kerrecceq import (
            apex_of_UWYZ,
            apex_of_uwyz,
        )

        u = np.linspace(0, 1, fluxRegion.attrs["NU"])[:: downsample[0]]
        w = np.linspace(0, 1, fluxRegion.attrs["NW"])[:: downsample[1]]
        z = np.linspace(0, 1, fluxRegion.attrs["NZ"])[:: downsample[2]]

        ugrid, wgrid, zgrid = np.asarray(np.meshgrid(u, w, z, indexing="ij")).reshape(
            3, -1
        )

        if regionA:
            agrid, pgrid, egrid, xgrid = apex_of_uwyz(
                ugrid, wgrid, np.ones_like(zgrid), zgrid
            )
        else:
            agrid, pgrid, egrid, xgrid = apex_of_UWYZ(
                ugrid, wgrid, np.ones_like(zgrid), zgrid, True
            )

        Edot = fluxRegion["Edot"][()][
            :: downsample[0],
            :: downsample[1],
            :: downsample[2],
        ]
        Ldot = fluxRegion["Ldot"][()][
            :: downsample[0],
            :: downsample[1],
            :: downsample[2],
        ]

        EdotPN, LdotPN = _PN_alt(pgrid, egrid)
        EdotPN = EdotPN.reshape(u.size, w.size, z.size)
        LdotPN = LdotPN.reshape(u.size, w.size, z.size)

        if regionA:
            self.Edot_splA = TricubicSpline(u, w, z, Edot / EdotPN)
            self.Ldot_splA = TricubicSpline(u, w, z, Ldot / LdotPN)
        else:
            self.Edot_splB = TricubicSpline(u, w, z, Edot / EdotPN)
            self.Ldot_splB = TricubicSpline(u, w, z, Ldot / LdotPN)

        # calculate pdot and edot from Edot and Ldot
        Edothere = (Edot).flatten()
        Ldothere = (Ldot).flatten()
        xgrid = np.sign(agrid)
        xgrid[xgrid == 0] = 1

        Ldothere = Ldothere * xgrid
        agrid = np.abs(agrid)

        out_pdot_edot = np.asarray(
            [
                ELdot_to_PEdot_Jacobian(
                    agrid[i],
                    pgrid[i],
                    egrid[i],
                    xgrid[i],
                    Edothere[i],
                    Ldothere[i],
                )
                for i in range(Edothere.size)
            ]
        )

        # check whether there are no nans in the output and Edot and Ldot
        if (
            np.isnan(out_pdot_edot).any()
            or np.isnan(Edot).any()
            or np.isnan(Ldot).any()
        ):
            raise ValueError("Interpolation: nans in pdot, edot or Edot, Ldot.")

        pdot = out_pdot_edot[:, 0].reshape(u.size, w.size, z.size)
        edot = out_pdot_edot[:, 1].reshape(u.size, w.size, z.size)

        risco = get_separatrix(
            agrid.flatten(), np.zeros_like(agrid.flatten()), xgrid.flatten()
        )
        psep = get_separatrix(agrid.flatten(), egrid.flatten(), xgrid.flatten())
        pdot_pn = _pdot_PN(pgrid.flatten(), egrid.flatten(), risco, psep).reshape(
            u.size, w.size, z.size
        )
        edot_pn = _edot_PN(pgrid.flatten(), egrid.flatten(), risco, psep).reshape(
            u.size, w.size, z.size
        )

        if regionA:
            self.pdot_splA = TricubicSpline(u, w, z, pdot / pdot_pn)
            self.edot_splA = TricubicSpline(u, w, z, edot / edot_pn)
        else:
            self.pdot_splB = TricubicSpline(u, w, z, pdot / pdot_pn)
            self.edot_splB = TricubicSpline(u, w, z, edot / edot_pn)

    def _build_kernel_data(self, convention: str) -> tuple:
        if convention == "pe":
            splines = (self.pdot_splA, self.edot_splA, self.pdot_splB, self.edot_splB)
        elif convention == "EL":
            splines = (self.Edot_splA, self.Ldot_splA, self.Edot_splB, self.Ldot_splB)
        else:
            raise ValueError(
                f"Unsupported convention {convention} for flux output. Supported conventions are 'EL' and 'pe'."
            )
        return tuple(pack_tricubic_spline(spline) for spline in splines)

    def in_interpolant_bounds(self, u: float, w: float, z: float):
        edge_buffer = -1e-8
        if u < edge_buffer:
            raise InterpolantOutofBoundsNoFallbackException(
                "Interpolation: p below lower bound."
            )
        elif u > 1 - edge_buffer:
            raise InterpolantOutofBoundsException("Interpolation: p above upper bound.")
        if w < edge_buffer:
            raise InterpolantOutofBoundsNoFallbackException(
                "Interpolation: e below lower bound."
            )
        elif w > 1 - edge_buffer:
            raise InterpolantOutofBoundsException("Interpolation: e above upper bound.")
        if not (edge_buffer < z < 1 - edge_buffer):
            raise InterpolantOutofBoundsNoFallbackException(
                "Interpolation: a out of bounds."
            )

    def interpolate(
        self,
        a: float,
        p: float,
        e: float,
        x: float,
        p_sep: Optional[float] = None,
        convention: str = "pe",
    ) -> tuple[float, float]:
        from ...parameters.mappings.kerrecceq import _kerrecceq_flux_forward_map

        if p_sep is None:
            p_sep = get_separatrix(a, e, x)

        u, w, _, z, in_region_A = _kerrecceq_flux_forward_map(a * x, p, e, 1.0, p_sep)  #  type: ignore

        self.in_interpolant_bounds(u, w, z)

        if convention == "EL":
            EdotPN, LdotPN = _PN_alt(p, e)
            if in_region_A:
                y1dot = -self.Edot_splA(u, w, z) * EdotPN
                y2dot = -self.Ldot_splA(u, w, z) * LdotPN
            else:
                y1dot = -self.Edot_splB(u, w, z) * EdotPN
                y2dot = -self.Ldot_splB(u, w, z) * LdotPN
        elif convention == "pe":
            risco = get_separatrix(a * x, 0.0, 1.0)
            pdotPN = _pdot_PN(p, e, risco, p_sep)
            edotPN = _edot_PN(p, e, risco, p_sep)
            if in_region_A:
                y1dot = -self.pdot_splA(u, w, z) * pdotPN
                y2dot = -self.edot_splA(u, w, z) * edotPN
            else:
                y1dot = -self.pdot_splB(u, w, z) * pdotPN
                y2dot = -self.edot_splB(u, w, z) * edotPN
        else:
            raise ValueError(
                f"Unsupported convention {convention} for flux output. Supported conventions are 'EL' and 'pe'."
            )

        return y1dot, y2dot


@jit
def _rdot_PN_scaling(p):
    return p ** (-3)


@jit
def _xdot_PN_scaling(p):
    return p ** (-5.5)


@jit
def _Edot_PN_scaling(p):
    return p ** (-5)


@jit
def _Ldot_PN_scaling(p):
    return p ** (-7 / 2)


class KerrSphericalFluxInterpolant(InterpolantWithOptionalFallback):
    def __init__(
        self,
        downsample: Optional[list[tuple[int, int, int]]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)  # call parent constructor to set up fallback

        from ...parameters.mappings.kerrspherical import DELTAPMIN
        from ...utils.globals import get_file_manager

        fp = "KerrSphericalFluxData_v2.h5"

        if downsample is None:
            downsample = [(1, 1, 1), (1, 1, 1)]

        downsample_inner = downsample[0]
        downsample_outer = downsample[1]

        fm = get_file_manager()
        file_path = fm.get_file(fp)

        with h5py.File(file_path, "r") as fluxData:
            self._set_interpolants_for_region(
                fluxData["regionA"], downsample_inner, regionA=True
            )

            self._set_interpolants_for_region(
                fluxData["regionB"], downsample_outer, regionA=False
            )

        self.separatrix_buffer_dist_grid = DELTAPMIN
        """The buffer distance to the separatrix for the grid of this interpolant."""

    def _set_interpolants_for_region(
        self,
        fluxRegion: h5py.Group,
        downsample: list[tuple[int, int, int]],
        regionA: bool = True,
    ):
        from ...parameters.mappings.kerrspherical import (
            apex_of_UWYZ as apex_of_UWYZ_spher,
        )
        from ...parameters.mappings.kerrspherical import (
            apex_of_uwyz as apex_of_uwyz_spher,
        )

        u = np.linspace(0, 1, fluxRegion.attrs["NU"])[:: downsample[0]]
        y = np.linspace(0, 1, fluxRegion.attrs["NY"])[:: downsample[1]]
        z = np.linspace(0, 1, fluxRegion.attrs["NZ"])[:: downsample[2]]

        ugrid, ygrid, zgrid = np.asarray(np.meshgrid(u, y, z, indexing="ij")).reshape(
            3, -1
        )

        if regionA:
            agrid, pgrid, egrid, xgrid = apex_of_uwyz_spher(
                ugrid, np.zeros_like(zgrid), ygrid, zgrid
            )
        else:
            agrid, pgrid, egrid, xgrid = apex_of_UWYZ_spher(
                ugrid, np.zeros_like(zgrid), ygrid, zgrid
            )

        pdot = fluxRegion["pdot"][()]
        xdot = fluxRegion["xdot_norm"][()]
        Edot = fluxRegion["Edot"][()]
        Ldot = fluxRegion["Ldot"][()]

        psepgrid = get_separatrix(agrid, egrid, xgrid)
        norm = (pgrid - psepgrid).reshape(pdot.shape)
        pdot_norm = norm * pdot / _rdot_PN_scaling(pgrid).reshape(pdot.shape)
        xdot_norm = xdot / _xdot_PN_scaling(pgrid).reshape(xdot.shape)

        Edot_norm = Edot / _Edot_PN_scaling(pgrid).reshape(Edot.shape)
        Ldot_norm = Ldot / _Ldot_PN_scaling(pgrid).reshape(Ldot.shape)

        if regionA:
            self.Edot_splA = TricubicSpline(u, y, z, Edot_norm)
            self.Ldot_splA = TricubicSpline(u, y, z, Ldot_norm)
        else:
            self.Edot_splB = TricubicSpline(u, y, z, Edot_norm)
            self.Ldot_splB = TricubicSpline(u, y, z, Ldot_norm)

        if regionA:
            self.pdot_splA = TricubicSpline(u, y, z, pdot_norm)
            self.xdot_splA = TricubicSpline(u, y, z, xdot_norm)
        else:
            self.pdot_splB = TricubicSpline(u, y, z, pdot_norm)
            self.xdot_splB = TricubicSpline(u, y, z, xdot_norm)

    def in_interpolant_bounds(self, u: float, y: float, z: float):
        if u < U_EDGE_BUFFER[0]:
            raise InterpolantOutofBoundsNoFallbackException(
                "Interpolation: p below lower bound."
            )
        elif u > 1 - U_EDGE_BUFFER[1]:
            raise InterpolantOutofBoundsException("Interpolation: p above upper bound.")
        if y < 0.0:
            raise InterpolantOutofBoundsNoFallbackException(
                "Interpolation: x below lower bound."
            )
        elif y > 1.0:
            raise InterpolantOutofBoundsException("Interpolation: x above upper bound.")
        if not (0.0 <= z <= 1.0):
            raise InterpolantOutofBoundsNoFallbackException(
                "Interpolation: a out of bounds."
            )

    def _Qdot_from_ELdot(self, a, En, Lz, Qc, p, Edot, Ldot):
        # Common sub-expressions to simplify the calculation
        term_a_en_lz = -a * En + Lz
        term_a_lz_en = -a * Lz + En * (a**2 + p**2)
        term_circ = -(a**2) + 2 * p - p**2
        term_q_comp = -(term_a_en_lz**2) - p**2 - Qc

        # The repeating large polynomial term
        poly_const = (
            -2 * a**2
            + 2 * a**2 * En**2
            - 2 * Lz**2
            + 12 * p
            - 12 * p**2
            + 12 * En**2 * p**2
            - 2 * Qc
        )

        # Common Denominator
        # Mathematica: -((2-2p)*(2p*term_circ + 4*En*p*term_a_lz_en - 2*term_q_comp + 2*p*term_q_comp)) + term_circ*poly_const
        denom = (
            -(
                (2 - 2 * p)
                * (
                    2 * p * term_circ
                    + 4 * En * p * term_a_lz_en
                    - 2 * term_q_comp
                    + 2 * p * term_q_comp
                )
            )
            + term_circ * poly_const
        )

        # Numerator for Ldot term
        num_ldot = (2 * term_a_en_lz * (2 - 2 * p) - 4 * a * En * p) * (
            -2 * p * term_circ
            - 4 * En * p * term_a_lz_en
            + 2 * term_q_comp
            - 2 * p * term_q_comp
        ) + (2 * term_a_en_lz * term_circ - 2 * a * term_a_lz_en) * poly_const

        # Numerator for Edot term
        num_edot = (
            -2 * a * term_a_en_lz * (2 - 2 * p)
            + 4 * En * p * (a**2 + p**2)
            + 4 * p * term_a_lz_en
        ) * (
            -2 * p * term_circ
            - 4 * En * p * term_a_lz_en
            + 2 * term_q_comp
            - 2 * p * term_q_comp
        ) + (
            -2 * a * term_a_en_lz * term_circ + 2 * (a**2 + p**2) * term_a_lz_en
        ) * poly_const

        return -(Ldot * num_ldot / denom) - (Edot * num_edot / denom)

    def interpolate(
        self,
        a: float,
        p: float,
        e: float,
        x: float,
        p_sep: Optional[float] = None,
        convention: str = "pex",
    ) -> tuple[float, float]:
        from ...parameters.mappings.kerrspherical import _kerrspherical_flux_forward_map

        if p_sep is None:
            p_sep = get_separatrix(a, e, x)

        u, _, y, z, in_region_A = _kerrspherical_flux_forward_map(a, p, 0.0, x, p_sep)  #  type: ignore

        self.in_interpolant_bounds(u, y, z)

        # if convention == "ELQ":
        #     if in_region_A:
        #         Edot = -self.Edot_splA(u, y, z) * _Edot_PN_scaling(p)
        #         Ldot = -self.Ldot_splA(u, y, z) * _Ldot_PN_scaling(p)
        #     else:
        #         Edot = -self.Edot_splB(u, y, z) * _Edot_PN_scaling(p)
        #         Ldot = -self.Ldot_splB(u, y, z) * _Ldot_PN_scaling(p)

        #     if a < 0:
        #         Ldot *= -1

        #     E, L, Q = get_kerr_geo_constants_of_motion(a, p, e, x)

        #     y1dot, y2dot, y3dot = Edot, Ldot, self._Qdot_from_ELdot(a, E, L, Q, p, Edot, Ldot)
        # elif convention == "pex":

        if in_region_A:
            pdot = -self.pdot_splA(u, y, z) / (p - p_sep) * _rdot_PN_scaling(p)
            xdot = -self.xdot_splA(u, y, z) * (1.0 - x * x) * _xdot_PN_scaling(p)
        else:
            pdot = -self.pdot_splB(u, y, z) / (p - p_sep) * _rdot_PN_scaling(p)
            xdot = -self.xdot_splB(u, y, z) * (1.0 - x * x) * _xdot_PN_scaling(p)

        y1dot, y2dot = pdot, xdot
        # else:
        #     raise ValueError(
        #         f"Unsupported convention {convention} for flux output. Supported conventions are 'EL' and 'pe'."
        #     )

        return y1dot, y2dot
