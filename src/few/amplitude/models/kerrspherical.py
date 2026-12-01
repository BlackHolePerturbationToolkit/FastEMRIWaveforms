from typing import Optional, Union

import h5py

from ...core.citations import REFERENCE
from ...core.modules import (
    xp_ndarray,
)
from ...interpolate.bsplines import StackedLinearBicubicBSplineEvaluator
from ...parameters.models import KerrSphericalModelParameters
from ..base import GridRegionAmplitudeBase, SignedInclinationModeTransform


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


class KerrSphericalInterpAmplitude(GridRegionAmplitudeBase):
    """Calculate Teukolsky amplitudes in the Kerr spherical regime with a bicubic spline + linear
    interpolation scheme.

    .. warning::
        This model is not available yet. Its amplitude data is not distributed with FEW, so
        constructing it raises :class:`NotImplementedError`. The class is kept so the spherical
        framework (parameters, domains and mode transforms) stays in place for a future release.

    When called with arguments :math:`(a, p, e, x)`, these parameters are transformed into a set of
    interpolation coordinates and the bicubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients. To interpolate in the :math"`a` direction, the bicubic spline is evaluated at
    the adjacent grid points and a linear interpolation is performed.

    This module is available for GPU and CPU.

    args:
        fp: The coefficients file name in `file_directory`.
        **kwargs: Optional keyword arguments for the base classes:
            :class:`few.amplitude.base.GridRegionAmplitudeBase`.
    """

    interp_A: StackedLinearBicubicBSplineEvaluator
    interp_B: StackedLinearBicubicBSplineEvaluator
    z_values: xp_ndarray

    model_parameters_class = KerrSphericalModelParameters
    default_filename = "ZNAmps_l10_m10_k25_n0_DS2Outer_v2.h5"
    mode_builder_kwargs = dict(lmax=10, kmax=25)
    mode_transform = SignedInclinationModeTransform()

    def __init__(self, *args, **kwargs):
        # The Kerr spherical model is not released yet and its data file is not in the file
        # registry. Remove this guard (and restore the registry entry) to enable the model.
        raise NotImplementedError(
            "KerrSphericalInterpAmplitude is not available yet: the Kerr spherical model has not "
            "been released and its amplitude data is not distributed with FEW."
        )

    def _load_interpolants(self, file_path: str) -> None:
        u_knots, y_knots, z_knots, coeffsA = load_region_amplitude_data_spherical(
            file_path, region_ref="A"
        )
        # FEW v3 adopts a new polarisation convention under which these self-force amplitudes
        # carry the opposite overall sign to the stored data, so flip the sign after loading.
        coeffsA *= -1
        self.interp_A = self.build_with_same_backend(
            StackedLinearBicubicBSplineEvaluator,
            args=[u_knots, y_knots, z_knots, coeffsA],
        )
        u_knots, y_knots, z_knots, coeffsB = load_region_amplitude_data_spherical(
            file_path, region_ref="B"
        )
        coeffsB *= -1  # v3 polarisation sign flip, as for region A above
        self.interp_B = self.build_with_same_backend(
            StackedLinearBicubicBSplineEvaluator,
            args=[u_knots, y_knots, z_knots, coeffsB],
        )

        num_modes_A = self.interp_A.num_grids
        num_modes_B = self.interp_B.num_grids
        assert num_modes_A == num_modes_B, (
            "Number of modes in region A and region B must be the same."
        )
        assert num_modes_A == self.num_modes, (
            "Number of modes in region A must match the number of modes specified by the mode indices."
        )
        self.z_values = self.xp.asarray(z_knots)

    @classmethod
    def module_references(cls) -> list[REFERENCE]:
        """Return citations related to this module"""
        return [REFERENCE.KERR_SPHERICAL] + super().module_references()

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
        a_host, p_host, e_host, x_host = self._to_host(a, p, e, x)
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

        if mode_indices is not None:
            num_modes_eval = len(mode_indices)
        else:
            num_modes_eval = self.num_modes

        amps = self.xp.zeros((y.size, num_modes_eval), dtype=self.xp.complex128)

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
