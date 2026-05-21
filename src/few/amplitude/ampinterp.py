# Flux-based Schwarzschild Eccentric amplitude module for Fast EMRI Waveforms
# performs calculation with a Roman network

from typing import List, Optional, Union
import numpy as np

# Cython/C++ imports
# Python imports
from ..utils.baseclasses import (
    BackendLike,
    ParallelModuleBase,
    xp_ndarray,
)

class StackedCubicInterpolator(ParallelModuleBase):
    r"""Calculate a stack of cubic splines to interpolate many complex functions sampled on the same 1D grids.

    This class is initialised by providing a stack of spline coefficients array with shape (Ns, 2, Nx1),
    where :math:`Ns` is the number of functions to be interpolated, and :math:`Nx1` is the number of
    spline coefficients in the :math:`x1` direction. The dimension of size 2 holds the real and imaginary
    parts of the coefficients.
    
    These coefficients can be computed for user-supplied data with the TODO METHOD method of this class.

    When called with arguments :math:`(x1)`, the cubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients.

    This module is available for GPU and CPU.

    args:
        x1_knots: The knots in the x1 direction.
        coefficients: The stacked grid of cubic spline coefficients to be interpolated.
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
        coefficients: xp_ndarray,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.num_grids = len(coefficients)

        assert coefficients.ndim == 3, "Coefficients must be a 3D array."
        assert coefficients.shape[1] == 2
        assert coefficients.shape[2] == (x1_knots.shape[0] - 4)

        self.knots = self.xp.asarray(x1_knots)

        self.coeff = self.xp.asarray(coefficients)
        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff_flatten = self.coeff.flatten()
        self.len_indiv_c = self.coeff.shape[2]

    @property
    def interp1D(self) -> callable:
        """GPU or CPU interp1D"""
        return self.backend.interp1D

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        *args,
        grid_indices: Optional[xp_ndarray] = None,
        **kwargs,
    ) -> xp_ndarray:
        """
        Evaluate the spline at given positions.

        Args:
            x1: First interpolation parameter.
            grid_indices: Array indices of grids to be interpolated (optional; defaults to all grids).
        Returns:
            Complex interpolated values at the requested points.
        """
        x1 = self.xp.asarray(x1)

        tx1 = self.knots
        c = self.coeff
        kx1 = 3

        shape = x1.shape
        x1 = x1.ravel()

        if x1.size == 0:
            return np.zeros(shape, dtype=x1.dtype)

        nx1 = tx1.shape[0]
        mx1 = x1.shape[0]

        if grid_indices is None:
            grid_indices = self.xp.arange(self.num_grids, dtype=self.xp.int32)
        else:
            grid_indices = self.xp.asarray(grid_indices, dtype=self.xp.int32)

        c_in = self.coeff_flatten

        num_indiv_c = 2 * len(grid_indices)  # Re and Im
        len_indiv_c = self.len_indiv_c

        z = self.xp.zeros((num_indiv_c * mx1))

        self.interp1D(
            z, tx1, nx1, c_in, grid_indices, len(grid_indices), kx1, x1, mx1, len_indiv_c
        )

        z = z.reshape(num_indiv_c // 2, 2, mx1).transpose(2, 1, 0)

        z = z[:, 0] + 1j * z[:, 1]
        return z
    
class StackedUniformCubicInterpolator(ParallelModuleBase):
    r"""Calculate a stack of cubic splines to interpolate many complex functions sampled on the same uniform 1D grids.

    This class is initialised by providing a stack of spline coefficients array with shape (Ns, 2, Nx1),
    where :math:`Ns` is the number of functions to be interpolated, and :math:`Nx1` is the number of
    spline coefficients in the :math:`x1` direction. The dimension of size 2 holds the real and imaginary
    parts of the coefficients.
    
    These coefficients can be computed for user-supplied data with the TODO METHOD method of this class.

    When called with arguments :math:`(x1)`, the cubic spline interpolant is evaluated at these coordinates for
    all sets of coefficients.

    This module is available for GPU and CPU.

    args:
        x1_knots: The knots in the x1 direction.
        coefficients: The stacked grid of cubic spline coefficients to be interpolated.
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
        coefficients: xp_ndarray,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.num_grids = len(coefficients)

        assert coefficients.ndim == 3, "Coefficients must be a 3D array."
        assert coefficients.shape[1] == 2
        assert coefficients.shape[2] == (x1_knots.shape[0])

        self.x1_min = x1_knots[0]
        self.dx1 = x1_knots[1] - x1_knots[0]
        self.nx1 = x1_knots.shape[0]

        assert np.allclose(np.diff(x1_knots), self.dx1), "x1_knots must be uniformly spaced."

        self.coeff = self.xp.asarray(coefficients)
        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff_flatten = self.coeff.flatten()
        self.len_indiv_c = self.coeff.shape[2]

    @property
    def interp1D(self) -> callable:
        """GPU or CPU interp1D"""
        return self.backend.interp1D_uniform

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        *args,
        grid_indices: Optional[xp_ndarray] = None,
        **kwargs,
    ) -> xp_ndarray:
        """
        Evaluate the spline at given positions.

        Args:
            x1: First interpolation parameter.
            grid_indices: Array indices of grids to be interpolated (optional; defaults to all grids).
        Returns:
            Complex interpolated values at the requested points.
        """
        x1 = self.xp.asarray(x1)

        kx1 = 3
        dx1 = self.dx1
        x1_min = self.x1_min
        nx1 = self.nx1

        shape = x1.shape
        x1 = x1.ravel()

        if x1.size == 0:
            return np.zeros(shape, dtype=x1.dtype)

        mx1 = x1.shape[0]

        if grid_indices is None:
            grid_indices = self.xp.arange(self.num_grids, dtype=self.xp.int32)
        else:
            grid_indices = self.xp.asarray(grid_indices, dtype=self.xp.int32)

        c_in = self.coeff_flatten

        num_indiv_c = 2 * len(grid_indices)  # Re and Im
        len_indiv_c = self.len_indiv_c

        z = self.xp.zeros((num_indiv_c * mx1))

        self.interp1D(
            z, nx1, c_in, grid_indices, len(grid_indices), kx1, x1, mx1, len_indiv_c, x1_min, dx1
        )

        z = z.reshape(num_indiv_c // 2, 2, mx1).transpose(2, 1, 0)

        z = z[:, 0] + 1j * z[:, 1]
        return z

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

        self.coeff_flatten = self.coeff.flatten()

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
            grid_indices = self.xp.arange(self.num_grids, dtype=self.xp.int32)
        else:
            grid_indices = self.xp.asarray(grid_indices, dtype=self.xp.int32)

        c_in = self.coeff_flatten

        num_indiv_c = 2 * len(grid_indices)  # Re and Im
        len_indiv_c = self.len_indiv_c

        z = self.xp.zeros((num_indiv_c * mx1))

        self.interp2D(
            z, tx1, nx1, tx2, nx2, c_in, grid_indices, len(grid_indices), kx1, kx2, x1, mx1, x2, mx2, len_indiv_c
        )

        z = z.reshape(num_indiv_c // 2, 2, mx1).transpose(2, 1, 0)

        z = z[:, 0] + 1j * z[:, 1]
        return z
    
class StackedUniformBicubicInterpolator(ParallelModuleBase):
    r"""Calculate a stack of bicubic splines to interpolate many complex functions sampled on the same uniform 2D grids.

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
        assert coefficients.shape[2] == (x1_knots.shape[0]) * (x2_knots.shape[0])

        self.x1_min = x1_knots[0]
        self.dx1 = x1_knots[1] - x1_knots[0]
        self.nx1 = x1_knots.shape[0]

        self.x2_min = x2_knots[0]
        self.dx2 = x2_knots[1] - x2_knots[0]
        self.nx2 = x2_knots.shape[0]
        assert np.allclose(np.diff(x1_knots), self.dx1), "x1_knots must be uniformly spaced."
        assert np.allclose(np.diff(x2_knots), self.dx2), "x2_knots must be uniformly spaced."

        self.coeff = self.xp.asarray(coefficients)
        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff_flatten = self.coeff.flatten()

        self.len_indiv_c = self.coeff.shape[2]

    @property
    def interp2D(self) -> callable:
        """GPU or CPU interp2D"""
        return self.backend.interp2D_uniform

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

        kx1 = kx2 = 3
        x1_min = self.x1_min
        dx1 = self.dx1
        nx1 = self.nx1
        x2_min = self.x2_min
        dx2 = self.dx2
        nx2 = self.nx2

        # standard Numpy broadcasting
        if x1.shape != x2.shape:
            x1, x2 = np.broadcast_arrays(x1, x2)

        shape = x1.shape
        x1 = x1.ravel()
        x2 = x2.ravel()

        if x1.size == 0 or x2.size == 0:
            return np.zeros(shape, dtype=x1.dtype)

        mx1 = x1.shape[0]
        mx2 = x2.shape[0]

        assert mx1 == mx2

        if grid_indices is None:
            grid_indices = self.xp.arange(self.num_grids, dtype=self.xp.int32)
        else:
            grid_indices = self.xp.asarray(grid_indices, dtype=self.xp.int32)

        c_in = self.coeff_flatten

        num_indiv_c = 2 * len(grid_indices)  # Re and Im
        len_indiv_c = self.len_indiv_c

        z = self.xp.zeros((num_indiv_c * mx1))

        self.interp2D(
            z, nx1, nx2, c_in, grid_indices, len(grid_indices), kx1, kx2, x1, mx1, x2, mx2, len_indiv_c, x1_min, dx1, x2_min, dx2
        )

        z = z.reshape(num_indiv_c // 2, 2, mx1).transpose(2, 1, 0)

        z = z[:, 0] + 1j * z[:, 1]
        return z
    
class StackedBicubicLinearInterpolatorLegacy(ParallelModuleBase):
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
        return self.backend.interp3D_bivariate_linear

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
        len_indiv_c = self.len_indiv_c
        num_grids = self.num_grids

        z = self.xp.zeros((num_indiv_c * mx1))

        self.interp3D(
            z, tx1, nx1, tx2, nx2, tx3, nx3, c_in,
            grid_indices, len(grid_indices),
            kx1, kx2, x1, mx1, x2, mx2, x3, mx3, num_grids, len_indiv_c
        )

        z = z.reshape(num_indiv_c // 2, 2, mx1).transpose(2, 1, 0)

        z = z[:, 0] + 1j * z[:, 1]
        return z
    
class StackedUniformTricubicInterpolator(ParallelModuleBase):
    r"""Calculate a stack of tricubic splines to interpolate many functions sampled on the same uniform3D grids.

    This class is initialised by providing a stack of spline coefficients array with shape (Ns, 2, Nx1*Nx2*Nx3),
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
        coefficients: The stacked grid of bicubic spline coefficients to be interpolated. The 0-dimension 
        should correspond to the different mode amplitude grids.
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

        self.x1_min = x1_knots[0]
        self.dx1 = x1_knots[1] - x1_knots[0]
        self.nx1 = x1_knots.shape[0]

        self.x2_min = x2_knots[0]
        self.dx2 = x2_knots[1] - x2_knots[0]
        self.nx2 = x2_knots.shape[0]

        self.x3_min = x3_knots[0]
        self.dx3 = x3_knots[1] - x3_knots[0]
        self.nx3 = x3_knots.shape[0]
        
        assert np.allclose(np.diff(x1_knots), self.dx1), "x1_knots must be uniformly spaced."
        assert np.allclose(np.diff(x2_knots), self.dx2), "x2_knots must be uniformly spaced."
        assert np.allclose(np.diff(x3_knots), self.dx3), "x3_knots must be uniformly spaced."

        self.coeff = self.xp.asarray(coefficients)
        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff_flatten = self.coeff.flatten()
        """Flattened array holding all spline coefficient information."""

        assert self.coeff.ndim == 3, "Coefficients must be a 3D array."
        assert self.coeff.shape[1] == 2
        assert self.coeff.shape[2] == self.nx1 * self.nx2 * self.nx3 

        self.num_grids = coefficients.shape[0]
        self.len_indiv_c = self.coeff.shape[2]

    @property
    def interp3D(self) -> callable:
        """GPU or CPU interp3D"""
        return self.backend.interp3D_uniform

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

        kx1 = kx2 = kx3 = 3
        x1_min = self.x1_min
        dx1 = self.dx1
        nx1 = self.nx1
        x2_min = self.x2_min
        dx2 = self.dx2
        nx2 = self.nx2
        x3_min = self.x3_min
        dx3 = self.dx3
        nx3 = self.nx3

        # # standard Numpy broadcasting
        # if x1.shape != x2.shape != x3.shape:
        #     x1, x2, x3 = np.broadcast_arrays(x1, x2, x3)

        shape = x1.shape
        x1 = x1.ravel()
        x2 = x2.ravel()
        x3 = x3.ravel()

        if x1.size == 0 or x2.size == 0 or x3.size == 0:
            return np.zeros(shape, dtype=x1.dtype)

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
        len_indiv_c = self.len_indiv_c

        z = self.xp.zeros((num_indiv_c * mx1))

        self.interp3D(
            z, nx1, nx2, nx3, c_in,
            grid_indices, len(grid_indices),
            kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3, len_indiv_c,
            x1_min, dx1, x2_min, dx2, x3_min, dx3
        )

        z = z.reshape(num_indiv_c // 2, 2, mx1).transpose(2, 1, 0)

        z = z[:, 0] + 1j * z[:, 1]
        return z

