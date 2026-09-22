from typing import Optional, Union

from ..base import GridRegionAmplitudeBase
from ...parameters.models import KerrEccEqModelParameters
from ...interpolate.bsplines import (
    StackedLinearBicubicBSplineEvaluator,
)
from ...utils.baseclasses import (
    xp_ndarray,
)
from ...utils.citations import REFERENCE
from .common import load_region_amplitude_data

class AmpInterpKerrEccEq(GridRegionAmplitudeBase):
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

    interp_dict: dict[str, StackedLinearBicubicBSplineEvaluator]
    z_values: xp_ndarray

    model_parameters_class = KerrEccEqModelParameters
    default_filename = "ZNAmps_l10_m10_n55_DS2Outer.h5"
    mode_builder_kwargs = dict(lmax=10, nmax=55)

    def _load_interpolants(self, file_path: str) -> None:
        self.interp_dict = {}
        for region_ref in ["A", "B"]:
            w_knots, u_knots, z_knots, coeffs = load_region_amplitude_data(
                file_path, region_ref=region_ref
            )
            self.interp_dict[region_ref] = self.build_with_same_backend(
                StackedLinearBicubicBSplineEvaluator,
                args=[w_knots, u_knots, z_knots, coeffs],
            )

        num_modes_A = self.interp_dict["A"].num_grids
        num_modes_B = self.interp_dict["B"].num_grids
        assert num_modes_A == num_modes_B, "Number of modes in region A and region B must be the same."
        assert num_modes_A == self.num_modes, "Number of modes in region A must match the number of modes specified by the mode indices."
        self.z_values = self.xp.asarray(z_knots)

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.KERR_ECC_EQ] + super().module_references()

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

        a_host, p_host, e_host, x_host = self._to_host(a, p, e, x)
        u, w, y, z, region_mask = self.model_parameters.domain.forward_map(
            a_host, p_host, e_host, x_host, return_mask=True,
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