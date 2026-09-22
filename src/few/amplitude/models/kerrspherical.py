import h5py
from typing import Optional, Union

from ...utils.baseclasses import (
    BackendLike,
    xp_ndarray,
)
from ...utils.globals import get_file_manager
from ...parameters.mappings.kerrspherical import U_EDGE_BUFFER
from ...parameters.models import KerrSphericalModelParameters
from ..base import AmplitudeLMKNPEXBase, ModeTransform
from ...interpolate.bsplines import StackedLinearBicubicBSplineEvaluator
from ...utils.citations import REFERENCE
from .common import ModeBuilder

def load_region_amplitude_data_spherical(
        file_path: str,
        region_ref: str,
    ):
    region_name = "region" + region_ref
    coeffs_name = "CoeffsRegion" + region_ref

    with h5py.File(file_path, "r") as f:
            region = f[region_name]
            coeffs = region[coeffs_name][()]

            u_knots = region["u_knots"][()]
            y_knots = region["y_knots"][()]
            z_knots = region["z_knots"][()]

    return u_knots, y_knots, z_knots, coeffs

class AmpInterpKerrSpherical(AmplitudeLMKNPEXBase):
    """Calculate Teukolsky amplitudes in the Kerr spherical regime with a bicubic spline + linear
    interpolation scheme.

    When called with arguments :math:`(a, p, e, x)`, these parameters are transformed into a set of
    interpolation coordinates and the bicubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients. To interpolate in the :math"`a` direction, the bicubic spline is evaluated at
    the adjacent grid points and a linear interpolation is performed.

    This module is available for GPU and CPU.

    args:
        fp: The coefficients file name in `file_directory`.
        **kwargs: Optional keyword arguments for the base classes:
            :class:`few.utils.baseclasses.AmplitudeBase`,
            :class:`few.utils.baseclasses.KerrEccentricEquatorial`.
    """

    filename: str

    interp_A: StackedLinearBicubicBSplineEvaluator
    interp_B: StackedLinearBicubicBSplineEvaluator

    z_values: xp_ndarray
    downsample_Z: int

    def __init__(
        self,
        filename: Optional[str] = None,
        downsample_Z: int = 1,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        mode_builder = ModeBuilder(force_backend=force_backend)
        mode_numbers = mode_builder(lmax=10, kmax=25)
        self.num_modes = len(mode_numbers)

        AmplitudeLMKNPEXBase.__init__(self,
            mode_numbers=mode_numbers,
            model_parameters=KerrSphericalModelParameters(kind="amplitude"),
            force_backend = force_backend,
            **kwargs
        )
        
        self.filename = (
            "ZNAmps_l10_m10_k25_n0_DS2Outer_v2.h5" if filename is None else filename
        )
        self.downsample_Z = downsample_Z

        file_path = get_file_manager().get_file(self.filename)

        u_knots, y_knots, z_knots, coeffsA = load_region_amplitude_data_spherical(file_path, region_ref="A")
        self.interp_A = self.build_with_same_backend(
            StackedLinearBicubicBSplineEvaluator,
            args=[
                u_knots,
                y_knots,
                z_knots,
                coeffsA,
            ],
        )
        u_knots, y_knots, z_knots, coeffsB = load_region_amplitude_data_spherical(file_path, region_ref="B")
        self.interp_B = self.build_with_same_backend(
            StackedLinearBicubicBSplineEvaluator,
            args=[
                u_knots,
                y_knots,
                z_knots,
                coeffsB,
            ],
        )

        num_modes_A = self.interp_A.num_grids
        num_modes_B = self.interp_B.num_grids

        assert num_modes_A == num_modes_B if hasattr(self, "interp_B") else True, "Number of modes in region A and region B must be the same."
        assert num_modes_A == self.num_modes, "Number of modes in region A must match the number of modes specified by the mode indices."
        self.z_values = self.xp.asarray(z_knots)

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.KERR_SPHERICAL] + super().module_references()

    @property
    def output_frame(self) -> str:
        """Output frame of the waveform; currently, either 'source' or 'detector'."""
        return "source"

    def __reduce__(self):
        return (self.__class__, (self.filename, self.downsample_Z))

    def _adjust_parameters_and_mode_indices(
        self, a, p, e, x, specific_modes_arr=None
    ):
        a_in = self.xp.ones(p.size) * a
        x_in = self.xp.ones_like(p) * x

        if specific_modes_arr is None:
            specific_modes_arr = self.mode_library.mode_arr_no_mask

        assert specific_modes_arr.ndim == 2, "specific_modes_arr must be a 2D array."
        assert specific_modes_arr.shape[1] == self.mode_library.num_mode_labels

        mode_indices = self.mode_library.get_mode_indices(specific_modes_arr)
        negative_m_mask = specific_modes_arr[:, 1] < 0

        prefactors = self.xp.ones(mode_indices.shape[0], dtype=self.xp.complex128)
        sign_mask = (specific_modes_arr[:, 0] + specific_modes_arr[:, 2]) % 2 == 1
        prefactors[negative_m_mask & sign_mask] *= -1

        return ModeTransform(
            a=a_in,
            p=p,
            e=e,
            x=x_in,
            modes=specific_modes_arr,
            mode_indices=mode_indices,
            prefactors=prefactors,
            conjugate_mask=negative_m_mask,
        )

    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,x). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        if self.xp.any(self.xp.asarray(e) != 0):
            raise ValueError(f"The eccentricity passed in (e={e}) is nonzero.")

        a_host, p_host, e_host, x_host = (
            v.get() if hasattr(v, "get") else v for v in (a, p, e, x)
        )

        u, w, y, z, region_mask = self.model_parameters.domain.forward_map(
            a_host,
            p_host,
            e_host,
            x_host,
            return_mask=True,
        )

        u = self.xp.asarray(u)
        y = self.xp.asarray(y)
        z = self.xp.asarray(z)
        in_region_A = self.xp.asarray(region_mask)

        if self.xp.any((u < U_EDGE_BUFFER[0]) | (u > 1 - U_EDGE_BUFFER[1])):
            raise ValueError("Amplitude interpolant accessed out-of-bounds in u.")
        for name, elem in (("y", y), ("z", z)):
            if self.xp.any((elem < 0) | (elem > 1)):
                raise ValueError(
                    f"Amplitude interpolant accessed out-of-bounds in {name}."
                )

        if mode_indices is not None:
            num_modes_eval = len(mode_indices)
        else:
            num_modes_eval = self.num_modes

        amps = self.xp.zeros(
            (y.size, num_modes_eval), dtype=self.xp.complex128
        )

        for interpolant, region_select in (
            (self.interp_A, in_region_A),
            (self.interp_B, self.xp.logical_not(in_region_A)),
        ):
            if not self.xp.any(region_select):
                continue

            amps[region_select] = interpolant(
                y[region_select],
                u[region_select],
                z[region_select],
                grid_indices=mode_indices,
            )

        return amps