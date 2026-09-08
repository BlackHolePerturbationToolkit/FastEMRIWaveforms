from typing import Optional, Union

from ..base import AmplitudeLMKNAPEXBase
from ...parameters.mappings.kerrecceq import kerrecceq_forward_map
from ...parameters.specifications import KerrEccEqSpecification
from ...interpolate.bsplines import (
    StackedLinearBicubicBSplineEvaluator,
)
from ...utils.baseclasses import (
    BackendLike,
    xp_ndarray,
)
from ...utils.citations import REFERENCE
from ...utils.globals import get_file_manager
from .common import ModeBuilder, load_region_amplitude_data

class AmpInterpKerrEccEq(AmplitudeLMKNAPEXBase):
    """Calculate waveform mode amplitudes in the Kerr eccentric equatorial regime with a bicubic spline + linear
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

    interp_dict: dict[str, StackedLinearBicubicBSplineEvaluator]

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
        mode_numbers = mode_builder(lmax=10, nmax=55)
        self.num_modes = len(mode_numbers)

        AmplitudeLMKNAPEXBase.__init__(self, 
            mode_numbers=mode_numbers, 
            specification=KerrEccEqSpecification(kind="amplitude"),
            force_backend=force_backend,
            **kwargs
        )

        self.filename = (
            "ZNAmps_l10_m10_n55_DS2Outer.h5" if filename is None else filename
        )
        self.downsample_Z = downsample_Z

        file_path = get_file_manager().get_file(self.filename)

        self.interp_dict = {}
        for region_ref in ["A", "B"]:
            w_knots, u_knots, z_knots, coeffsA = load_region_amplitude_data(file_path, region_ref=region_ref)
            self.interp_dict[region_ref] = self.build_with_same_backend(
                StackedLinearBicubicBSplineEvaluator,
                args=[
                    w_knots,
                    u_knots,
                    z_knots,
                    coeffsA,
                ],
            )
        
        num_modes_A = self.interp_dict["A"].num_grids
        num_modes_B = self.interp_dict["B"].num_grids

        assert num_modes_A == num_modes_B if hasattr(self, "interp_B") else True, "Number of modes in region A and region B must be the same."
        assert num_modes_A == self.num_modes, "Number of modes in region A must match the number of modes specified by the mode indices."
        self.z_values = self.xp.asarray(z_knots)

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.KERR_ECC_EQ] + super().module_references()

    @property
    def output_frame(self) -> str:
        """Output frame of the waveform; currently, either 'source' or 'detector'."""
        return "source"

    def __reduce__(self):
        return (self.__class__, (self.filename, self.downsample_Z))
        
    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            x: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating waveform mode amplitudes for a given set of parameters (a,p,e,x). This function must be implemented in child classes.
        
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
        assert self.xp.all(x == 1.0)  # all equatorial orbits with x = 1

        try:
            u, w, y, z, region_mask = kerrecceq_forward_map(
                a.get(),
                p.get(),
                e.get(),
                x.get(),
                return_mask=True,
                kind="amplitude",
            )

        except AttributeError:
            u, w, y, z, region_mask = kerrecceq_forward_map(
                a,
                p,
                e,
                x,
                return_mask=True,
                kind="amplitude",
            )
        z_check = z[0].item()

        region_mask = self.xp.asarray(region_mask)
        u = self.xp.asarray(u)
        w = self.xp.asarray(w)
        z = self.xp.asarray(z)

        for elem in [u, w, z]:
            if self.xp.any((elem < 0) | (elem > 1)):
                raise ValueError("Amplitude interpolant accessed out-of-bounds.")
            
        if mode_indices is not None:
            num_modes_eval = len(mode_indices)
        else:
            num_modes_eval = self.num_modes
        
        amps = self.xp.zeros(
            (region_mask.size, num_modes_eval), dtype=self.xp.complex128
        )
        if self.xp.any(region_mask):
            amps[region_mask, :] = self.interp_dict["A"](
                w[region_mask], u[region_mask], z_check, grid_indices=mode_indices
            )

        if self.xp.any(~region_mask):
            amps[~region_mask, :] = self.interp_dict["B"](
                w[~region_mask], u[~region_mask], z_check, grid_indices=mode_indices
            )

        return amps

    def _adjust_parameters_and_mode_indices(
        self,
        a: Union[float, xp_ndarray],
        p: Union[float, xp_ndarray],
        e: Union[float, xp_ndarray],
        x: Union[float, xp_ndarray],
        specific_modes_arr: Optional[xp_ndarray] = None
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive x, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            x: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, x, transformation prefactors, and relevant mode indices.
        """
        return self._transform_to_positive_x(a, p, e, x, specific_modes_arr)