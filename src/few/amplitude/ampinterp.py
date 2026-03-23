# Flux-based Schwarzschild Eccentric amplitude module for Fast EMRI Waveforms
# performs calculation with a Roman network

import os
import pathlib
from copy import deepcopy
from typing import List, Optional, Union

import h5py
import numpy as np
from scipy.interpolate import RectBivariateSpline

# Cython/C++ imports
# Python imports
from ..utils.baseclasses import (
    BackendLike,
    KerrEccentricEquatorial,
    ParallelModuleBase,
    SchwarzschildEccentric,
    KerrGeneric,
    xp_ndarray,
)
from ..utils.citations import REFERENCE
from ..trajectory.geodesic import get_separatrix
from ..utils.mappings.kerrecceq import kerrecceq_forward_map
from ..utils.mappings.schwarzecc import schwarzecc_p_to_y
from .base import AmplitudeLMKNAPEXBase

class StackedBicubicInterpolator(ParallelModuleBase):
    r"""Calculate a stack of bicubic splines to interpolate many complex functions sampled on the same 2D grids.

    This class is initialised by providing a stack of spline coefficients array with shape (Ns, 2, Nx1*Nx2),
    where :math:`Ns` is the number of functions to be interpolated, and :math:`Nx1` and :math:`Nx2` are the number of
    spline coefficients in the :math:`x1` and :math:`x2` directions, respectively. The dimension of size 2 holds the real and imaginary
    parts of the coefficients.
    
    These coefficients can be computed for user-supplied data with the TODO METHOD method of this class.

    When called with arguments :math:`(x1, x2)`, the bicubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients.

    This module is available for GPU and CPU.

    args:
        x1_knots: The knots in the x1 direction.
        x2_knots: The knots in the x2 direction.
        coefficients: The stacked grid of bicubic spline coefficients to be interpolated.
        **kwargs: Optional keyword arguments for the base class:
            :class:`few.utils.baseclasses.ParallelModuleBase`.
    """

    num_grids: int
    """Total number of mode amplitude grids this interpolant stores."""

    knots: list[xp_ndarray]
    """Arrays holding spline knots in each dimension."""

    coeff: xp_ndarray
    """Array holding all spline coefficient information."""

    len_indiv_c: int
    """Total number of coefficients per mode amplitude grid."""

    def __init__(
        self,
        x1_knots: xp_ndarray,
        x2_knots: xp_ndarray,
        coefficients: xp_ndarray,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.num_grids = len(coefficients)

        assert coefficients.ndim == 3, "Coefficients must be a 3D array."
        assert coefficients.shape[1] == 2
        assert coefficients.shape[2] == (x1_knots.shape[0] - 4) * (x2_knots.shape[0] - 4)

        self.knots = [
            self.xp.asarray(x1_knots),
            self.xp.asarray(x2_knots),
        ]

        self.coeff = self.xp.asarray(coefficients)
        """np.ndarray: Array holding all spline coefficient information."""

        self.len_indiv_c = self.coeff.shape[2]

    @property
    def interp2D(self) -> callable:
        """GPU or CPU interp2D"""
        return self.backend.interp2D

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        *args,
        grid_indices: Optional[xp_ndarray] = None,
        **kwargs,
    ) -> xp_ndarray:
        """
        Evaluate the spline at given positions.

        Args:
            x1: First interpolation parameter.
            x2: Second interpolation parameter.
            grid_indices: Array indices of grids to be interpolated (optional; defaults to all grids).
        Returns:
            Complex interpolated values at the requested points.
        """
        x1 = self.xp.asarray(x1)
        x2 = self.xp.asarray(x2)

        tx1, tx2 = self.knots
        c = self.coeff
        kx1 = kx2 = 3

        # standard Numpy broadcasting
        if x1.shape != x2.shape:
            x1, x2 = np.broadcast_arrays(x1, x2)

        shape = x1.shape
        x1 = x1.ravel()
        x2 = x2.ravel()

        if x1.size == 0 or x2.size == 0:
            return np.zeros(shape, dtype=x1.dtype)

        nx1 = tx1.shape[0]
        nx2 = tx2.shape[0]
        mx1 = x1.shape[0]
        mx2 = x2.shape[0]

        assert mx1 == mx2

        if grid_indices is None:
            grid_indices = self.xp.arange(self.num_grids)

        # TODO: perform this in the kernel
        c_in = c[grid_indices].flatten()

        num_indiv_c = 2 * len(grid_indices)  # Re and Im
        len_indiv_c = self.len_indiv_c

        z = self.xp.zeros((num_indiv_c * mx1))

        self.interp2D(
            z, tx1, nx1, tx2, nx2, c_in, kx1, kx2, x1, mx1, x2, mx2, num_indiv_c, len_indiv_c
        )

        z = z.reshape(num_indiv_c // 2, 2, mx1).transpose(2, 1, 0)

        z = z[:, 0] + 1j * z[:, 1]
        return z
    
class StackedBicubicLinearInterpolator(ParallelModuleBase):
    r"""Calculate a stack of bicubic + linear splines to interpolate many functions sampled on the same 3D grids.

    This class is initialised by providing a stack of spline coefficients array with shape (Nx3, Ns, 2, Nx1*Nx2),
    where :math:`Ns` is the number of functions to be interpolated, and :math:`Nx1`, :math:`Nx2`, and :math:`Nx3` are the number of
    spline coefficients in the :math:`x1`, :math:`x2`, and :math:`x3` directions, respectively. The dimension of size 2 holds the real and imaginary
    parts of the coefficients, and linear interpolation is performed in the :math:`x3` direction.

    These coefficients can be computed for user-supplied data with the TODO METHOD method of this class.

    When called with arguments :math:`(x1, x2, x3)`, the bicubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients.

    This module is available for GPU and CPU.

    args:
        x1_knots: The knots in the x1 direction.
        x2_knots: The knots in the x2 direction.
        x3_knots: The knots in the x3 direction.
        coefficients: The stacked grid of bicubic spline coefficients to be interpolated. The dimension of size 0 should 
        correspond to the x3 direction, and the dimension of size 1 should correspond to the different mode amplitude grids.
        **kwargs: Optional keyword arguments for the base class:
            :class:`few.utils.baseclasses.ParallelModuleBase`.
    """

    bicubic_interpolators: list[StackedBicubicInterpolator]

    num_grids: int
    """Total number of mode amplitude grids this interpolant stores."""

    knots: list[xp_ndarray]
    """Arrays holding spline knots in each dimension."""

    coeff: xp_ndarray
    """Array holding all spline coefficient information."""

    def __init__(
        self,
        x1_knots: xp_ndarray,
        x2_knots: xp_ndarray,
        x3_knots: xp_ndarray,
        coefficients: xp_ndarray,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.num_grids = coefficients.shape[1]

        self.knots = [
            self.xp.asarray(x1_knots),
            self.xp.asarray(x2_knots),
            self.xp.asarray(x3_knots),
        ]

        self.coeff = self.xp.asarray(coefficients)
        """np.ndarray: Array holding all spline coefficient information."""

        assert self.coeff.ndim == 4, "Coefficients must be a 4D array."
        assert self.coeff.shape[0] == self.knots[2].shape[0]
        assert self.coeff.shape[2] == 2
        assert self.coeff.shape[3] == (self.knots[0].shape[0] - 4) * (self.knots[1].shape[0] - 4)

        self.bicubic_interpolators = [
            self.build_with_same_backend(
                StackedBicubicInterpolator,
                args=[
                    self.knots[0],
                    self.knots[1],
                    self.coeff[i],
                ],
            )
            for i in range(self.knots[2].size)
        ]

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def _evaluate_bicubic_interpolant_at_index(
            self, 
            index: int, 
            x1: Union[float, xp_ndarray],
            x2: Union[float, xp_ndarray],
            grid_indices: Optional[xp_ndarray] = None
        ) -> xp_ndarray:
        z_out = self.xp.zeros(
            (x1.size, self.num_grids), dtype=self.xp.complex128
        )

        z_out = self.bicubic_interpolators[index](
            x1, x2, grid_indices=grid_indices
        )

        return z_out
    
    def _evaluate_bicubic_interpolant_at_indices(
            self, 
            indices: List[int], 
            x1: Union[float, xp_ndarray],
            x2: Union[float, xp_ndarray],
            grid_indices: Optional[xp_ndarray] = None
        ) -> xp_ndarray:
        z_out = self.xp.zeros(
            (len(indices), x1.size, self.num_grids), dtype=self.xp.complex128
        )

        # TODO: perform this in the kernel
        z_out = [self.bicubic_interpolators[index](
            x1, x2, grid_indices=grid_indices
        ) for index in indices]

        return z_out
    
    def _evaluate_linear_interpolant_at_x3(
            self, 
            z_below: Union[float, xp_ndarray], 
            z_above: Union[float, xp_ndarray], 
            x3_below: Union[float, xp_ndarray], 
            x3_above: Union[float, xp_ndarray], 
            x3: Union[float, xp_ndarray]
        ) -> xp_ndarray:
        z = ((z_above - z_below) / (x3_above - x3_below)) * (
            x3 - x3_below
        ) + z_below

        return z
    
    def _evaluate_interpolant_at_x3(
        self,
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        x3: float,
        *args,
        grid_indices: Optional[xp_ndarray] = None,
        **kwargs,
    ) -> xp_ndarray:
        """
        Evaluate the spline at given positions (x1, x2) for a single value of x3.

        Args:
            x1: First interpolation parameter.
            x2: Second interpolation parameter.
            x3: Third interpolation parameter.
            grid_indices: Array indices of grids to be interpolated (optional; defaults to all grids).
        Returns:
            Complex interpolated values at the requested points.
        """
        assert x1.shape == x2.shape

        if x3 in self.knots[2]:
            index = self.xp.where(self.knots[2] == x3)[0]
            try:
                ind_1 = index.get()[0]
            except AttributeError:
                ind_1 = index[0]

            z = self._evaluate_bicubic_interpolant_at_index(
                ind_1, x1, x2, grid_indices=grid_indices
            )

        else:
            try:
                ind_above = self.xp.where(self.knots[2] > x3)[0].get()[0]
            except AttributeError:
                ind_above = self.xp.where(self.knots[2] > x3)[0][0]
            ind_below = ind_above - 1
            assert ind_above < len(self.knots[2])
            assert ind_below >= 0

            x3_above = self.knots[2][ind_above]
            z_above = self._evaluate_bicubic_interpolant_at_index(
                ind_above, x1, x2, grid_indices=grid_indices
            )

            x3_below = self.knots[2][ind_below]
            z_below = self._evaluate_bicubic_interpolant_at_index(
                ind_below, x1, x2, grid_indices=grid_indices
            )

            z = self._evaluate_linear_interpolant_at_x3(z_below, z_above, x3_below, x3_above, x3)

        return z

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        x3: float,
        *args,
        grid_indices: Optional[xp_ndarray] = None,
        **kwargs,
    ) -> xp_ndarray:
        """
        Evaluate the spline at given positions (x1, x2) for single value of x3.

        Args:
            x1: First interpolation parameter.
            x2: Second interpolation parameter.
            x3: Third interpolation parameter.
            grid_indices: Array indices of grids to be interpolated (optional; defaults to all grids).
        Returns:
            Complex interpolated values at the requested points.
        """
        return self._evaluate_interpolant_at_x3(x1, x2, x3, *args, grid_indices=grid_indices, **kwargs)
    
class StackedBicubicLinearInterpolatorInKernel(ParallelModuleBase):
    r"""Calculate a stack of bicubic + linear splines to interpolate many functions sampled on the same 3D grids.

    This class is initialised by providing a stack of spline coefficients array with shape (Nx3, Ns, 2, Nx1*Nx2),
    where :math:`Ns` is the number of functions to be interpolated, and :math:`Nx1`, :math:`Nx2`, and :math:`Nx3` are the number of
    spline coefficients in the :math:`x1`, :math:`x2`, and :math:`x3` directions, respectively. The dimension of size 2 holds the real and imaginary
    parts of the coefficients, and linear interpolation is performed in the :math:`x3` direction.

    These coefficients can be computed for user-supplied data with the TODO METHOD method of this class.

    When called with arguments :math:`(x1, x2, x3)`, the bicubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients.

    This module is available for GPU and CPU.

    args:
        x1_knots: The knots in the x1 direction.
        x2_knots: The knots in the x2 direction.
        x3_knots: The knots in the x3 direction.
        coefficients: The stacked grid of bicubic spline coefficients to be interpolated. The dimension of size 0 should 
        correspond to the x3 direction, and the dimension of size 1 should correspond to the different mode amplitude grids.
        **kwargs: Optional keyword arguments for the base class:
            :class:`few.utils.baseclasses.ParallelModuleBase`.
    """
    num_grids: int
    """Total number of mode amplitude grids this interpolant stores."""

    knots: list[xp_ndarray]
    """Arrays holding spline knots in each dimension."""

    coeff: xp_ndarray
    """Array holding all spline coefficient information."""

    coeff_flatten: xp_ndarray
    """Flattened array holding all spline coefficient information."""

    def __init__(
        self,
        x1_knots: xp_ndarray,
        x2_knots: xp_ndarray,
        x3_knots: xp_ndarray,
        coefficients: xp_ndarray,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.knots = [
            self.xp.asarray(x1_knots),
            self.xp.asarray(x2_knots),
            self.xp.asarray(x3_knots),
        ]

        self.coeff = self.xp.asarray(coefficients)
        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff_flatten = self.coeff.flatten()
        """Flattened array holding all spline coefficient information."""

        assert self.coeff.ndim == 4, "Coefficients must be a 4D array."
        assert self.coeff.shape[0] == self.knots[2].shape[0]
        assert self.coeff.shape[2] == 2
        assert self.coeff.shape[3] == (self.knots[0].shape[0] - 4) * (self.knots[1].shape[0] - 4)

        self.num_grids = coefficients.shape[1]
        self.len_indiv_c = self.coeff.shape[3]

    @property
    def interp3D(self) -> callable:
        """GPU or CPU interp3D"""
        return self.backend.interp3D_bicubic_linear

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        x3: float,
        *args,
        grid_indices: Optional[xp_ndarray] = None,
        **kwargs,
    ) -> xp_ndarray:
        """
        Evaluate the spline at given positions (x1, x2) for single value of x3.

        Args:
            x1: First interpolation parameter.
            x2: Second interpolation parameter.
            x3: Third interpolation parameter.
            grid_indices: Array indices of grids to be interpolated (optional; defaults to all grids).
        Returns:
            Complex interpolated values at the requested points.
        """
        x1 = self.xp.asarray(x1)
        x2 = self.xp.asarray(x2)
        x3 = self.xp.asarray(x3)

        if x3.size == 1:
            x3 = self.xp.ones_like(x1) * x3

        tx1, tx2, tx3 = self.knots
        kx1 = kx2 = 3

        # # standard Numpy broadcasting
        # if x1.shape != x2.shape != x3.shape:
        #     x1, x2, x3 = np.broadcast_arrays(x1, x2, x3)

        shape = x1.shape
        x1 = x1.ravel()
        x2 = x2.ravel()
        x3 = x3.ravel()

        if x1.size == 0 or x2.size == 0 or x3.size == 0:
            return np.zeros(shape, dtype=x1.dtype)

        nx1 = tx1.shape[0]
        nx2 = tx2.shape[0]
        nx3 = tx3.shape[0]
        mx1 = x1.shape[0]
        mx2 = x2.shape[0]
        mx3 = x3.shape[0]

        assert mx1 == mx2 == mx3, "Input arrays must all have the same shape. Currently x1, x2, and x3 have shapes {}, {}, and {}, respectively.".format(x1.shape, x2.shape, x3.shape)

        if grid_indices is None:
            grid_indices = self.xp.arange(self.num_grids, dtype=self.xp.int32)
        else:
            grid_indices = self.xp.asarray(grid_indices, dtype=self.xp.int32)

        c_in = self.coeff_flatten

        num_indiv_c = 2 * len(grid_indices)  # Re and Im
        total_num_grid_modes = 2 * self.num_grids
        len_indiv_c = self.len_indiv_c

        z = self.xp.zeros((num_indiv_c * mx1))

        self.interp3D(
            z, tx1, nx1, tx2, nx2, tx3, nx3, c_in,
            grid_indices, len(grid_indices), total_num_grid_modes,
            kx1, kx2, x1, mx1, x2, mx2, x3, mx3, num_indiv_c, len_indiv_c
        )

        z = z.reshape(num_indiv_c // 2, 2, mx1).transpose(2, 1, 0)

        z = z[:, 0] + 1j * z[:, 1]
        return z

class AmpInterpKerrEccEq(AmplitudeLMKNAPEXBase, KerrEccentricEquatorial):
    """Calculate Teukolsky amplitudes in the Kerr eccentric equatorial regime with a bicubic spline + linear
    interpolation scheme.

    When called with arguments :math:`(a, p, e, xI)`, these parameters are transformed into a set of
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

    interp_A: StackedBicubicLinearInterpolatorInKernel
    interp_B: StackedBicubicLinearInterpolatorInKernel

    z_values: xp_ndarray

    def __init__(
        self,
        filename: Optional[str] = None,
        downsample_Z: int = 1,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        AmplitudeLMKNAPEXBase.__init__(self, lmax = 10, nmax = 55, force_backend=force_backend)
        KerrEccentricEquatorial.__init__(self, force_backend=force_backend, **kwargs)

        self.filename = (
            "ZNAmps_l10_m10_n55_DS2Outer.h5" if filename is None else filename
        )

        from few import get_file_manager

        file_path = get_file_manager().get_file(self.filename)

        with h5py.File(file_path, "r") as f:
            regionA = f["regionA"]
            coeffsA = regionA["CoeffsRegionA"][()]

            w_knots = regionA["w_knots"][()]
            u_knots = regionA["u_knots"][()]
            z_knots = regionA["z_knots"][()]

            z_knots = z_knots[::downsample_Z]
            coeffsA = coeffsA[::downsample_Z]

            self.interp_A = self.build_with_same_backend(
                    StackedBicubicLinearInterpolatorInKernel,
                    args=[
                        w_knots,
                        u_knots,
                        z_knots,
                        coeffsA,
                    ],
                )

            try:
                regionB = f["regionB"]
                coeffsB = regionB["CoeffsRegionB"][()]

                w_knots = regionB["w_knots"][()]
                u_knots = regionB["u_knots"][()]
                z_knots = regionB["z_knots"][()]

                z_knots = z_knots[::downsample_Z]

                coeffsB = coeffsB[::downsample_Z]

                self.interp_B = self.build_with_same_backend(
                    StackedBicubicLinearInterpolatorInKernel,
                    args=[
                        w_knots,
                        u_knots,
                        z_knots,
                        coeffsB,
                    ],
                )
            except KeyError:
                pass

        self.z_values = self.xp.asarray(z_knots)

    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,xI). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        assert self.xp.all(xI == 1.0)  # all equatorial orbits with xI = 1
        if not isinstance(a, float):
            assert self.xp.all(a == a[0]), "All spins must be the same value."

        try:
            u, w, y, z, region_mask = kerrecceq_forward_map(
                a.get(),
                p.get(),
                e.get(),
                xI.get(),
                return_mask=True,
                kind="amplitude",
            )

        except AttributeError:
            u, w, y, z, region_mask = kerrecceq_forward_map(
                a,
                p,
                e,
                xI,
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
            amps[region_mask, :] = self.interp_A(
                w[region_mask], u[region_mask], z_check, grid_indices=mode_indices
            )

        if self.xp.any(~region_mask):
            amps[~region_mask, :] = self.interp_B(
                w[~region_mask], u[~region_mask], z_check, grid_indices=mode_indices
            )

        return amps

    def _adjust_parameters_and_mode_indices(
        self,
        a: Union[float, xp_ndarray],
        p: Union[float, xp_ndarray],
        e: Union[float, xp_ndarray],
        xI: Union[float, xp_ndarray],
        specific_modes_arr: Optional[xp_ndarray] = None
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive xI, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, xI, transformation prefactors, and relevant mode indices.
        """
        return self._transform_to_positive_xI(a, p, e, xI, specific_modes_arr)
    
    def get_parameters(self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, xI) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, xI) arrays.
        """
        a = parameters.get("a")
        p = parameters.get("p")
        e = parameters.get("e")

        try:
            xI = parameters.get("xI")
        except KeyError:
            xI = self.xp.ones_like(p)

        return (a, p, e, xI)

class AmpInterpSchwarzEcc(AmplitudeLMKNAPEXBase, SchwarzschildEccentric):
    """Calculate Teukolsky amplitudes in the Schwarzschild eccentric regime with a bicubic spline interpolation.

    When called with arguments :math:`(a, p, e, xI)`, these parameters are transformed into a set of
    interpolation coordinates and the bicubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients.

    This class is retained for legacy compatibility with the original Schwarzschild eccentric models. It is
    recommended to use `AmpInterpKerrEccEq` instead of this class.

    This module is available for GPU and CPU.

    args:
        filenames: The coefficients file names.
        **kwargs: Optional keyword arguments for the base classes:
            :class:`few.utils.baseclasses.AmplitudeBase`,
            :class:`few.utils.baseclasses.SchwarzschildEccentric`.
    """

    filename: str
    """Coefficient file name."""

    interp_A: StackedBicubicInterpolator

    num_teuk_modes: int
    """Total number of mode amplitude grids this interpolant stores."""

    def __init__(
        self,
        filenames: Optional[List[str]] = None,
        force_backend: BackendLike = None,
        **kwargs,
    ):
        AmplitudeLMKNAPEXBase.__init__(self, lmax = 10, nmax = 30, force_backend=force_backend)
        SchwarzschildEccentric.__init__(self, force_backend=force_backend, **kwargs)

        if filenames is None:
            self.filename = "Teuk_amps_a0.0_lmax_10_nmax_30_new.h5"
        else:
            if isinstance(filenames, list):
                assert len(filenames) == 1
            self.filename = filenames[0]

        # check if user has the necessary data
        # if not, the data will automatically download
        from few import get_file_manager

        file_path = get_file_manager().get_file(self.filename)

        data = {}
        with h5py.File(file_path, "r") as f:
            # load attributes in the right order for correct mode sorting later
            format_string1 = "l{}m{}"
            format_string2 = "n{}k0"
            savestring = "l{}m{}k0n{}"
            grid = f["grid"][:]
            for l, m, n in zip(self.l_arr, self.m_arr, self.n_arr):
                if m >= 0:
                    key1 = format_string1.format(l, m)
                    key2 = format_string2.format(n)
                    tmp = f[key1 + "/" + key2][:]
                    tmp2 = tmp[:, 0] + 1j * tmp[:, 1]
                    data[savestring.format(l, m, n)] = tmp2.T

            # create the coefficients file

            # adjust the grid
            p = grid.T[1].copy()
            e = grid.T[2].copy()
            u = np.round(schwarzecc_p_to_y(p, e, use_gpu=False), 8)
            w = e.copy()

            grid_size = p.shape[0]

            unique_u = np.unique(u)
            unique_w = np.unique(w)
            num_u = len(unique_u)
            num_w = len(unique_w)

            data_copy = deepcopy(data)
            for mode, vals in data.items():
                data_copy[mode] = data_copy[mode].reshape(num_w, num_u)

            data = deepcopy(data_copy)

            data = {name: val[:, ::-1] for name, val in data.items()}

            spl2D = {
                name: [
                    RectBivariateSpline(unique_w, unique_u, val.real, kx=3, ky=3),
                    RectBivariateSpline(unique_w, unique_u, val.imag, kx=3, ky=3),
                ]
                for name, val in data.items()
            }

            mode_keys = list(data.keys())

            first_key = list(spl2D.keys())[0]
            example_spl = spl2D[first_key][0]
            tck_last_entry = np.zeros((len(data), 2, grid_size))
            for i, mode in enumerate(mode_keys):
                tck_last_entry[i, 0] = spl2D[mode][0].tck[2]
                tck_last_entry[i, 1] = spl2D[mode][1].tck[2]

        self.interp_A = self.build_with_same_backend(
                StackedBicubicInterpolator,
                args=[
                    example_spl.tck[0],
                    example_spl.tck[1],
                    tck_last_entry.copy(),
                ],
            )

        self.num_teuk_modes = self.interp_A.num_grids

    @property
    def interp2D(self) -> callable:
        """GPU or CPU interp2D"""
        return self.backend.interp2D
    
    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,xI). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        assert a == 0.0
        assert self.xp.all(xI == 1.0)

        u = self.xp.asarray(schwarzecc_p_to_y(p, e, use_gpu=self.backend.uses_gpu))
        w = e.copy()

        # standard Numpy broadcasting
        if w.shape != u.shape:
            w, u = np.broadcast_arrays(w, u)

        shape = w.shape
        w = w.ravel()
        u = u.ravel()

        if w.size == 0 or u.size == 0:
            return np.zeros(shape, dtype=self.interp_A.coeff.dtype)

        z = self.interp_A(w, u, grid_indices=mode_indices)

        return z
    
    def _adjust_parameters_and_mode_indices(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            specific_modes_arr: Optional[xp_ndarray] = None
        ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive xI, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, xI, transformation prefactors, and relevant mode indices.
        """
        return self._transform_to_positive_xI(a, p, e, xI, specific_modes_arr)
    
    def get_parameters(self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, xI) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, xI) arrays.
        """
        p = parameters.get("p")
        e = parameters.get("e")

        try:
            a = parameters.get("a")
        except KeyError:
            a = self.xp.zeros_like(p)

        try:
            xI = parameters.get("xI")
        except KeyError:
            xI = self.xp.ones_like(p)

        return (a, p, e, xI)

    def __reduce__(self):
        return (self.__class__, (self.filename,))


class AmpInterpKerrGeneric(AmplitudeLMKNAPEXBase, KerrGeneric):
    def __init__(
        self,
        force_backend = None,
        **kwargs,
    ):
        AmplitudeLMKNAPEXBase.__init__(self, lmax = 6, kmax = 6, nmax = 30, force_backend=force_backend)
        KerrGeneric.__init__(self, force_backend=force_backend, **kwargs)

        self.filename = (
            "ScottGenericAmps_1.h5"
        )

        # from few import get_file_manager

        # file_path = get_file_manager().get_file(self.filename)

        # with h5py.File(file_path, "r") as f:
        with h5py.File('./ScottGenericAmps_1.h5') as f:
            coeffsA = f["CoeffsRegionA"][()]
            w_knots = f["w_knots"][()]
            u_knots = f["u_knots"][()]
            x_knots = f["x_knots"][()]

            self.interp_A = self.build_with_same_backend(
                StackedBicubicLinearInterpolator,
                args=[
                    w_knots,
                    u_knots,
                    x_knots,
                    coeffsA,
                ],
            )

    def _evaluate_amplitudes(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            mode_indices: Optional[Union[list, xp_ndarray]] = None,
        ) -> xp_ndarray:
        """
        Subfunction for evaluating Teukolsky amplitudes for a given set of parameters (a,p,e,xI). This function must be implemented in child classes.
    
        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            mode_indices: Indices of modes to be generated (optional; defaults to all modes). Must be
                a 1D array of mode indices (i1, i2, i3, ...) where i1 is the index of the first mode
                (l[i1], m[i1], k[i1], n[i1]), i2 is the index of the second mode (l[i2], m[i2], k[i2], n[i2]), etc.
        Returns:
            An array of complex mode amplitudes.
        """
        if not isinstance(a, float):
            assert self.xp.all(a == a[0]), "All spins must be the same value."

        assert self.xp.all(a * xI <= 0.0) or self.xp.all(
            a * xI >= 0.0
        )  # either all prograde or all retrograde
        assert self.xp.all(a == 0.7)

        pLSO = self.xp.asarray(get_separatrix(a.item(), e, xI))
        u = self.xp.log2((p - pLSO + 8.999)/9)**0.25
        w = (e / (0.25 + 0.25 * u**2))**0.5

        u = self.xp.asarray(u)
        w = self.xp.asarray(w)
        xI = self.xp.asarray(xI)

        for elem in [u, w, xI]:
            if self.xp.any((elem < 0) | (elem > 1)):
                raise ValueError("Amplitude interpolant accessed out-of-bounds.")
        
        amps = self.interp_A(
            w, u, xI[:,None], grid_indices=mode_indices
        )

        return amps
    
    def _adjust_parameters_and_mode_indices(
            self,
            a: Union[float, xp_ndarray],
            p: Union[float, xp_ndarray],
            e: Union[float, xp_ndarray],
            xI: Union[float, xp_ndarray],
            specific_modes_arr: Optional[xp_ndarray] = None
        ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Subfunction for transforming parameters and mode indices as needed for evaluation. This function must be implemented in child classes.
        This may include transforming to positive xI, etc.

        Args:
            a: Dimensionless spin parameter of MBH.
            p: Dimensionless semi-latus rectum.
            e: Eccentricity.
            xI: Cosine of orbital inclination.
            specific_modes_arr: Indices of modes to be generated. If None, all modes are generated. Can either
                Otherwise must be a 2D array of (l, m, k, n) values. Defualts to None.

        Returns:
            Transformed a, p, e, xI, transformation prefactors, and relevant mode indices.
        """
        # perform identity transformation because I do not know the data set (ZN)
        mode_indices = self.get_mode_indices(specific_modes_arr)
        return a, p, e, xI, self.xp.ones_like(mode_indices), mode_indices
    
    def get_parameters(self, 
        parameters: dict
    ) -> tuple[xp_ndarray, xp_ndarray, xp_ndarray, xp_ndarray]:
        """
        Extracts the (a, p, e, xI) parameters from the input dictionary. May be useful to override in child classes.

        Args:
            parameters: Dictionary or related object containing the orbital parameters.
        Returns:
            Tuple of (a, p, e, xI) arrays.
        """
        p = parameters.get("p")
        e = parameters.get("e")
        xI = parameters.get("xI")

        try:
            a = parameters.get("a")
        except KeyError:
            a = self.xp.ones_like(p) * 0.7

        return (a, p, e, xI)


def _spline_coefficients_to_file(
    fp: os.PathLike, l_arr, m_arr, n_arr, output_directory: os.PathLike
) -> pathlib.Path:
    data = {}
    # get information about this specific model from the file
    with h5py.File(fp, "r") as f:
        # load attributes in the right order for correct mode sorting later
        kerr_format_string = "l{}m{}k0n{}"
        grid = f["grid"][:]
        for l, m, n in zip(l_arr, m_arr, n_arr):
            if m >= 0:
                key1 = kerr_format_string.format(l, m, n)
                tmp = f[key1][:]
                tmp2 = tmp[:, 0] + 1j * tmp[:, 1]
                data[key1] = tmp2

    # create the coefficients file

    # adjust the grid
    a = grid.T[0].copy()
    p = grid.T[1].copy()
    # e = grid.T[2].copy()
    xI = grid.T[3].copy()
    u = np.round(grid.T[4].copy(), 8)  # fix rounding errors in the files
    # sep = grid.T[5].copy()
    w = grid.T[6].copy()

    assert np.all(a == a[0])
    assert np.all(xI == xI[0])

    # retrograde needs sign flip to be applied to a
    a *= xI
    a_val_store = a[0]

    out_fp = f"KerrEqEccAmpCoeffs_a{a_val_store:.3f}.h5"
    out_filepath = pathlib.Path(output_directory) / out_fp
    outfile = h5py.File(out_filepath, "w")
    outfile.attrs["signed_spin"] = a_val_store
    outfile.attrs["is_coefficients"] = True

    grid_size = p.shape[0]

    unique_u = np.unique(u)
    unique_w = np.unique(w)
    num_u = len(unique_u)
    num_w = len(unique_w)

    data_copy = deepcopy(data)
    for mode, vals in data.items():
        data_copy[mode] = data_copy[mode].reshape(num_w, num_u)

    data = deepcopy(data_copy)

    data = {name: val[:, ::-1] for name, val in data.items()}

    spl2D = {
        name: [
            RectBivariateSpline(unique_w, unique_u, val.real, kx=3, ky=3),
            RectBivariateSpline(unique_w, unique_u, val.imag, kx=3, ky=3),
        ]
        for name, val in data.items()
    }

    mode_keys = list(data.keys())
    num_teuk_modes = len(mode_keys)

    outfile.attrs["num_teuk_modes"] = num_teuk_modes

    first_key = list(spl2D.keys())[0]
    example_spl = spl2D[first_key][0]
    tck_last_entry = np.zeros((len(data), 2, grid_size))
    for i, mode in enumerate(mode_keys):
        tck_last_entry[i, 0] = spl2D[mode][0].tck[2]
        tck_last_entry[i, 1] = spl2D[mode][1].tck[2]

    degrees = example_spl.degrees

    len_indiv_c = tck_last_entry.shape[-1]

    outfile.attrs["spline_degree_x"] = degrees[0]
    outfile.attrs["spline_degree_y"] = degrees[1]
    outfile.attrs["points_per_modegrid"] = len_indiv_c

    outfile.create_dataset("x1", data=example_spl.tck[0])
    outfile.create_dataset("x2", data=example_spl.tck[1])
    outfile.create_dataset("c", data=tck_last_entry.copy())

    outfile.close()

    return out_filepath


if __name__ == "__main__":
    # try and instantiate the amplitude class
    spin_values = np.r_[np.linspace(0.0, 0.9, 10), 0.95, 0.99]
    spin_values = np.r_[-np.flip(spin_values)[:-1], spin_values]

    base_path = "Teuk_amps_a{:.2f}_{}lmax_10_nmax_50_new_m+.h5"
    filepaths = []
    for spin in spin_values:
        part1 = abs(spin)
        if spin < 0:
            part2 = "r_"
        elif spin > 0:
            part2 = "p_"
        elif spin == 0:
            part2 = ""
        filepaths.append(base_path.format(part1, part2))

    # running this should auto-produce coefficients files
    AmpInterpKerrEccEq(filenames=filepaths)
    from few import get_logger

    amp = AmpInterpKerrEccEq()
    get_logger().info(amp(0.0, np.array([10.0]), np.array([0.3]), np.array([1.0])))
