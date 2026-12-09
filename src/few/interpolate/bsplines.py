# B-spline evaluation classes

from typing import List, Optional, Union

import numpy as np

# Cython/C++ imports
# Python imports
from ..core.modules import (
    BackendLike,
    ParallelModuleBase,
    xp_ndarray,
)


def _contiguous_with_flat_view(
    xp, coeff: xp_ndarray
) -> "tuple[xp_ndarray, xp_ndarray]":
    """Return `coeff` as a C-contiguous array together with a flat view of it.

    The kernels read the coefficients as one flat array. Taking a view instead of
    `coeff.flatten()` avoids holding a second full copy, which for the amplitude models is
    several GB.
    """
    coeff = xp.ascontiguousarray(coeff)
    return coeff, coeff.reshape(-1)


def _broadcast_eval_points(xp, *xs) -> "tuple[tuple, list[xp_ndarray]]":
    """Broadcast evaluation coordinates and flatten them for the kernels.

    Each input is cast to float64 (the kernels read ``double*``) and promoted to at
    least 1-D, so scalar inputs give shape ``(1,)``. The inputs are broadcast together
    following NumPy rules and returned as contiguous 1-D arrays, since the kernels
    take raw pointers and ignore strides.

    Returns:
        (shape, flat): the broadcast shape, and a list of flat contiguous arrays.
    """
    xs = xp.broadcast_arrays(
        *(xp.atleast_1d(xp.asarray(x, dtype=xp.float64)) for x in xs)
    )
    return xs[0].shape, [xp.ascontiguousarray(x.ravel()) for x in xs]


def _grid_index_arrays(evaluator, grid_indices) -> "tuple[xp_ndarray, xp_ndarray]":
    """The grid indices to evaluate as an int32 array, and their flat indices into the
    coefficient array (real and imaginary parts interleaved for complex output).

    They are kept for the last `grid_indices` seen (None, or an array, matched by identity), as
    callers on a hot path pass the same array on every call (e.g. the mode indices of an
    amplitude model's cached mode layout); this saves the small kernels building them. An array
    passed as `grid_indices` must therefore not be modified in place between calls."""
    cache = evaluator.__dict__.get("_grid_index_cache")
    if cache is not None and cache[0] is grid_indices:
        return cache[1], cache[2]
    xp = evaluator.xp
    if grid_indices is None:
        mode_gi = xp.arange(evaluator.num_grids, dtype=xp.int32)
    else:
        mode_gi = xp.asarray(grid_indices, dtype=xp.int32)
    if evaluator.complex_output:
        flat_gi = (
            xp.stack([2 * mode_gi, 2 * mode_gi + 1], axis=1).ravel().astype(xp.int32)
        )
    else:
        flat_gi = mode_gi
    if grid_indices is None or hasattr(grid_indices, "shape"):
        evaluator.__dict__["_grid_index_cache"] = (grid_indices, mode_gi, flat_gi)
    return mode_gi, flat_gi


def _complex_from_parts(xp, real, imag) -> xp_ndarray:
    """``real + 1j * imag`` as a new C-contiguous complex array, written through the real and
    imaginary views of the output rather than via a complex temporary."""
    out = xp.empty(real.shape, dtype=xp.complex128)
    out.real[...] = real
    out.imag[...] = imag
    return out


class StackedCubicBSplineEvaluator(ParallelModuleBase):
    r"""Evaluate a stack of cubic B-splines coefficients to interpolate many complex functions sampled on the same 1D grids.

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
            :class:`few.core.modules.ParallelModuleBase`.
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
        complex_output: bool = True,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.complex_output = complex_output

        nc = x1_knots.shape[0] - 4
        if complex_output:
            assert coefficients.ndim == 3, "Coefficients must be a 3D array."
            assert coefficients.shape[1] == 2
            assert coefficients.shape[2] == nc
            self.coeff = self.xp.asarray(coefficients)
        else:
            assert coefficients.ndim == 2, (
                "For complex_output=False, coefficients must have shape (Ns, Nc)."
            )
            assert coefficients.shape[1] == nc
            self.coeff = self.xp.asarray(coefficients)

        self.num_grids = self.coeff.shape[0]
        self.knots = self.xp.asarray(x1_knots)

        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff, self.coeff_flatten = _contiguous_with_flat_view(self.xp, self.coeff)
        self.len_indiv_c = nc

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
        kx1 = 3

        shape = x1.shape
        x1 = x1.ravel()

        if x1.size == 0:
            return np.zeros(shape, dtype=x1.dtype)

        nx1 = tx1.shape[0]
        mx1 = x1.shape[0]

        c_in = self.coeff_flatten
        len_indiv_c = self.len_indiv_c

        mode_gi, flat_gi = _grid_index_arrays(self, grid_indices)

        z = self.xp.zeros(len(flat_gi) * mx1)

        self.interp1D(
            z, tx1, nx1, c_in, flat_gi, len(flat_gi), kx1, x1, mx1, len_indiv_c
        )

        if self.complex_output:
            z = z.reshape(len(mode_gi), 2, mx1).transpose(
                2, 1, 0
            )  # (mx1, 2, len(mode_gi))
            return _complex_from_parts(self.xp, z[:, 0], z[:, 1])
        else:
            return z.reshape(len(mode_gi), mx1).T  # (mx1, len(mode_gi))


class StackedUniformCubicBSplineEvaluator(ParallelModuleBase):
    r"""Evaluate a stack of cubic B-splines coefficients to interpolate many complex functions sampled on the same uniform 1D grid.

    Initialised from a stack of B-spline coefficients with shape ``(Ns, 2, Nc1)``, where :math:`Ns` is
    the number of functions to be interpolated and :math:`Nc1` is the number of coefficients per
    function in the :math:`x1` direction (depends on ``bc``; see below). The size-2 axis holds the
    real and imaginary parts of each coefficient.

    When called with argument :math:`x1`, the interpolant is evaluated at those coordinates for all
    stored coefficient sets.

    This module is available for GPU and CPU.

    args:
        x1_knots: Uniformly-spaced data-point knots in the :math:`x1` direction,
            shape ``(nx1,)``.
        coefficients: Stacked B-spline coefficients, shape ``(Ns, 2, Nc1)``.
            The required value of ``Nc1`` depends on ``bc``:

            * ``'mirror'``: ``Nc1 = nx1``
            * ``'not-a-knot'``: ``Nc1 = nx1``
            * ``'clamped'``: ``Nc1 = nx1 + 2``

        bc: Boundary condition used when computing the coefficients. One of:

            * ``'mirror'``: mirror / spline-filter boundary (scipy
              ``ndimage.spline_filter`` convention).
            * ``'not-a-knot'`` *(default)*: not-a-knot B-spline (scipy ``RegularGridInterpolator``
              with ``method='cubic'``).
            * ``'clamped'``: Hermite / clamped B-spline (scipy
              ``make_interp_spline`` with prescribed endpoint derivatives).

        extrapolate: If ``True`` and ``bc`` is ``'not-a-knot'`` or ``'clamped'``, evaluate
            out-of-domain points by extending the boundary polynomial piece.
            If ``False`` *(default)*, out-of-domain points are clamped to the
            nearest boundary value. Ignored when ``bc='mirror'``.
        force_backend: Optional backend override passed to
            :class:`few.core.modules.ParallelModuleBase`.
    """

    num_grids: int
    """Total number of mode amplitude grids this interpolant stores."""

    coeff: xp_ndarray
    """Array holding all spline coefficient information."""

    len_indiv_c: int
    """Total number of coefficients per mode amplitude grid."""

    def __init__(
        self,
        x1_knots: xp_ndarray,
        coefficients: xp_ndarray,
        bc: str = "not-a-knot",
        extrapolate: bool = False,
        complex_output: bool = True,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        if bc not in ("mirror", "not-a-knot", "clamped"):
            raise ValueError(
                f"bc={bc!r} is not valid; choose from ('mirror', 'not-a-knot', 'clamped')."
            )
        self.bc = bc
        self.extrapolate = extrapolate
        self.complex_output = complex_output

        nx1 = x1_knots.shape[0]
        self.x1_min = x1_knots[0]
        self.dx1 = x1_knots[1] - x1_knots[0]
        self.nx1 = nx1

        assert np.allclose(np.diff(x1_knots), self.dx1), (
            "x1_knots must be uniformly spaced."
        )

        # For k=3: clamped needs n + (k-1) = n + 2 coefficients; mirror/nak need n.
        nc1 = (nx1 + 2) if bc == "clamped" else nx1

        if complex_output:
            assert coefficients.ndim == 3, "Coefficients must be a 3D array."
            assert coefficients.shape[1] == 2
            assert coefficients.shape[2] == nc1, (
                f"For bc={bc!r} with nx1={nx1}, expected {nc1} coefficients per mode "
                f"in x1, got {coefficients.shape[2]}."
            )
            self.coeff = self.xp.asarray(coefficients)
        else:
            assert coefficients.ndim == 2, (
                "For complex_output=False, coefficients must have shape (Ns, Nc1)."
            )
            assert coefficients.shape[1] == nc1, (
                f"For bc={bc!r} with nx1={nx1}, expected Nc1={nc1} coefficients, "
                f"got {coefficients.shape[1]}."
            )
            self.coeff = self.xp.asarray(coefficients)

        self.num_grids = self.coeff.shape[0]

        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff, self.coeff_flatten = _contiguous_with_flat_view(self.xp, self.coeff)
        self.len_indiv_c = nc1

    @property
    def interp1D(self) -> callable:
        """Backend interpolation function selected by ``bc``."""
        if self.bc == "not-a-knot":
            return self.backend.interp1D_nak_uniform
        elif self.bc == "clamped":
            return self.backend.interp1D_clamped_uniform
        else:  # 'mirror'
            return self.backend.interp1D_mirror_uniform

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        *args,
        grid_indices: Optional[xp_ndarray] = None,
    ) -> xp_ndarray:
        """
        Evaluate the cubic spline at the given coordinates.

        Args:
            x1: Evaluation coordinate(s) in the :math:`x1` direction. Scalar or
                array; must lie within the knot domain unless ``extrapolate=True``
                was set at construction (only effective for ``bc='not-a-knot'`` or
                ``bc='clamped'``; ``bc='mirror'`` always clamps).
            grid_indices: Indices into the stacked coefficient array selecting
                which functions to evaluate (optional; defaults to all grids).
        Returns:
            Complex interpolated values, shape ``(len(x1), len(grid_indices))``.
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

        c_in = self.coeff_flatten
        len_indiv_c = self.len_indiv_c

        mode_gi, flat_gi = _grid_index_arrays(self, grid_indices)

        z = self.xp.zeros(len(flat_gi) * mx1)

        if self.bc in ("not-a-knot", "clamped"):
            self.interp1D(
                z,
                nx1,
                c_in,
                flat_gi,
                len(flat_gi),
                kx1,
                x1,
                mx1,
                len_indiv_c,
                x1_min,
                dx1,
                self.extrapolate,
            )
        else:
            self.interp1D(
                z,
                nx1,
                c_in,
                flat_gi,
                len(flat_gi),
                kx1,
                x1,
                mx1,
                len_indiv_c,
                x1_min,
                dx1,
            )

        if self.complex_output:
            z = z.reshape(len(mode_gi), 2, mx1).transpose(
                2, 1, 0
            )  # (mx1, 2, len(mode_gi))
            return _complex_from_parts(self.xp, z[:, 0], z[:, 1])
        else:
            return z.reshape(len(mode_gi), mx1).T  # (mx1, len(mode_gi))


class StackedBicubicBSplineEvaluator(ParallelModuleBase):
    r"""Evaluate a stack of bicubic B-splines coefficients to interpolate many complex functions sampled on the same 2D grids.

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
            :class:`few.core.modules.ParallelModuleBase`.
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
        complex_output: bool = True,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.complex_output = complex_output

        nc = (x1_knots.shape[0] - 4) * (x2_knots.shape[0] - 4)

        if complex_output:
            assert coefficients.ndim == 3, "Coefficients must be a 3D array."
            assert coefficients.shape[1] == 2
            assert coefficients.shape[2] == nc
            self.coeff = self.xp.asarray(coefficients)
        else:
            assert coefficients.ndim == 2, (
                "For complex_output=False, coefficients must have shape (Ns, Nc1*Nc2)."
            )
            assert coefficients.shape[1] == nc
            self.coeff = self.xp.asarray(coefficients)

        self.num_grids = self.coeff.shape[0]
        self.knots = [
            self.xp.asarray(x1_knots),
            self.xp.asarray(x2_knots),
        ]

        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff, self.coeff_flatten = _contiguous_with_flat_view(self.xp, self.coeff)

        self.len_indiv_c = nc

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

        c_in = self.coeff_flatten
        len_indiv_c = self.len_indiv_c

        mode_gi, flat_gi = _grid_index_arrays(self, grid_indices)

        z = self.xp.zeros(len(flat_gi) * mx1)

        self.interp2D(
            z,
            tx1,
            nx1,
            tx2,
            nx2,
            c_in,
            flat_gi,
            len(flat_gi),
            kx1,
            kx2,
            x1,
            mx1,
            x2,
            mx2,
            len_indiv_c,
        )

        if self.complex_output:
            z = z.reshape(len(mode_gi), 2, mx1).transpose(
                2, 1, 0
            )  # (mx1, 2, len(mode_gi))
            return _complex_from_parts(self.xp, z[:, 0], z[:, 1])
        else:
            return z.reshape(len(mode_gi), mx1).T  # (mx1, len(mode_gi))


class StackedUniformBicubicBSplineEvaluator(ParallelModuleBase):
    r"""Evaluate a stack of bicubic B-splines coefficients to interpolate many complex functions sampled on the same uniform 2D grid.

    Initialised from a stack of B-spline coefficients with shape ``(Ns, 2, Nc1*Nc2)``, where :math:`Ns`
    is the number of functions to be interpolated and :math:`Nc1`, :math:`Nc2` are the numbers of
    coefficients per function in the :math:`x1` and :math:`x2` directions (depend on ``bc``; see below).
    The size-2 axis holds the real and imaginary parts of each coefficient.

    When called with arguments :math:`(x1, x2)`, the interpolant is evaluated at those coordinates for
    all stored coefficient sets.

    This module is available for GPU and CPU.

    args:
        x1_knots: Uniformly-spaced data-point knots in the :math:`x1` direction,
            shape ``(nx1,)``.
        x2_knots: Uniformly-spaced data-point knots in the :math:`x2` direction,
            shape ``(nx2,)``.
        coefficients: Stacked B-spline coefficients, shape ``(Ns, 2, Nc1*Nc2)``.
            The required values of ``Nc1`` and ``Nc2`` depend on ``bc``:

            * ``'mirror'``: ``Nc1 = nx1``, ``Nc2 = nx2``
            * ``'not-a-knot'``: ``Nc1 = nx1``, ``Nc2 = nx2``
            * ``'clamped'``: ``Nc1 = nx1 + 2``, ``Nc2 = nx2 + 2``

        bc: Boundary condition used when computing the coefficients. One of:

            * ``'mirror'``: mirror / spline-filter boundary (scipy
              ``ndimage.spline_filter`` convention).
            * ``'not-a-knot'`` *(default)*: not-a-knot B-spline (scipy ``RegularGridInterpolator``
              with ``method='cubic'``).
            * ``'clamped'``: Hermite / clamped B-spline (scipy
              ``make_interp_spline`` with prescribed endpoint derivatives).

        extrapolate: If ``True`` and ``bc`` is ``'not-a-knot'`` or ``'clamped'``, evaluate
            out-of-domain points by extending the boundary polynomial piece in
            each dimension. If ``False`` *(default)*, out-of-domain points are
            clamped to the nearest boundary value. Ignored when ``bc='mirror'``.
        force_backend: Optional backend override passed to
            :class:`few.core.modules.ParallelModuleBase`.
    """

    num_grids: int
    """Total number of mode amplitude grids this interpolant stores."""

    coeff: xp_ndarray
    """Array holding all spline coefficient information."""

    len_indiv_c: int
    """Total number of coefficients per mode amplitude grid."""

    def __init__(
        self,
        x1_knots: xp_ndarray,
        x2_knots: xp_ndarray,
        coefficients: xp_ndarray,
        bc: str = "not-a-knot",
        extrapolate: bool = False,
        complex_output: bool = True,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        if bc not in ("mirror", "not-a-knot", "clamped"):
            raise ValueError(
                f"bc={bc!r} is not valid; choose from ('mirror', 'not-a-knot', 'clamped')."
            )
        self.bc = bc
        self.extrapolate = extrapolate
        self.complex_output = complex_output

        nx1 = x1_knots.shape[0]
        nx2 = x2_knots.shape[0]
        self.x1_min = x1_knots[0]
        self.dx1 = x1_knots[1] - x1_knots[0]
        self.nx1 = nx1

        self.x2_min = x2_knots[0]
        self.dx2 = x2_knots[1] - x2_knots[0]
        self.nx2 = nx2
        assert np.allclose(np.diff(x1_knots), self.dx1), (
            "x1_knots must be uniformly spaced."
        )
        assert np.allclose(np.diff(x2_knots), self.dx2), (
            "x2_knots must be uniformly spaced."
        )

        # For k=3: clamped needs n + (k-1) = n + 2 coefficients per axis.
        nc1 = (nx1 + 2) if bc == "clamped" else nx1
        nc2 = (nx2 + 2) if bc == "clamped" else nx2
        nc = nc1 * nc2

        if complex_output:
            assert coefficients.ndim == 3, "Coefficients must be a 3D array."
            assert coefficients.shape[1] == 2
            assert coefficients.shape[2] == nc, (
                f"For bc={bc!r} with nx1={nx1}, nx2={nx2}, expected {nc} coefficients per mode, "
                f"got {coefficients.shape[2]}."
            )
            self.coeff = self.xp.asarray(coefficients)
        else:
            assert coefficients.ndim == 2, (
                "For complex_output=False, coefficients must have shape (Ns, Nc1*Nc2)."
            )
            assert coefficients.shape[1] == nc, (
                f"For bc={bc!r} with nx1={nx1}, nx2={nx2}, expected Nc={nc} coefficients, "
                f"got {coefficients.shape[1]}."
            )
            self.coeff = self.xp.asarray(coefficients)

        self.num_grids = self.coeff.shape[0]

        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff, self.coeff_flatten = _contiguous_with_flat_view(self.xp, self.coeff)

        self.len_indiv_c = nc

    @property
    def interp2D(self) -> callable:
        """Backend interpolation function selected by ``bc``."""
        if self.bc == "not-a-knot":
            return self.backend.interp2D_nak_uniform
        elif self.bc == "clamped":
            return self.backend.interp2D_clamped_uniform
        else:  # 'mirror'
            return self.backend.interp2D_mirror_uniform

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        *args,
        grid_indices: Optional[xp_ndarray] = None,
    ) -> xp_ndarray:
        """
        Evaluate the bicubic spline at the given coordinates.

        Args:
            x1: Evaluation coordinate(s) in the :math:`x1` direction. Scalar or
                array; broadcast-compatible with ``x2``.
            x2: Evaluation coordinate(s) in the :math:`x2` direction. Scalar or
                array; broadcast-compatible with ``x1``.
                Out-of-domain behaviour is controlled by ``extrapolate`` (only
                effective for ``bc='not-a-knot'`` or ``bc='clamped'``; ``bc='mirror'``
                always clamps).
            grid_indices: Indices into the stacked coefficient array selecting
                which functions to evaluate (optional; defaults to all grids).
        Returns:
            Complex interpolated values, shape ``(len(x1), len(grid_indices))``.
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

        c_in = self.coeff_flatten
        len_indiv_c = self.len_indiv_c

        mode_gi, flat_gi = _grid_index_arrays(self, grid_indices)

        z = self.xp.zeros(len(flat_gi) * mx1)

        if self.bc in ("not-a-knot", "clamped"):
            self.interp2D(
                z,
                nx1,
                nx2,
                c_in,
                flat_gi,
                len(flat_gi),
                kx1,
                kx2,
                x1,
                mx1,
                x2,
                mx2,
                len_indiv_c,
                x1_min,
                dx1,
                x2_min,
                dx2,
                self.extrapolate,
            )
        else:
            self.interp2D(
                z,
                nx1,
                nx2,
                c_in,
                flat_gi,
                len(flat_gi),
                kx1,
                kx2,
                x1,
                mx1,
                x2,
                mx2,
                len_indiv_c,
                x1_min,
                dx1,
                x2_min,
                dx2,
            )

        if self.complex_output:
            z = z.reshape(len(mode_gi), 2, mx1).transpose(
                2, 1, 0
            )  # (mx1, 2, len(mode_gi))
            return _complex_from_parts(self.xp, z[:, 0], z[:, 1])
        else:
            return z.reshape(len(mode_gi), mx1).T  # (mx1, len(mode_gi))


class StackedLinearBicubicBSplineEvaluatorLegacy(ParallelModuleBase):
    r"""Evaluate a stack of linear + bicubic B-splines coefficients to interpolate many functions sampled on the same 3D grids.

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
            :class:`few.core.modules.ParallelModuleBase`.
    """

    bicubic_interpolators: list[StackedBicubicBSplineEvaluator]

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
        complex_output: bool = True,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.complex_output = complex_output
        self.num_grids = coefficients.shape[1]

        self.knots = [
            self.xp.asarray(x1_knots),
            self.xp.asarray(x2_knots),
            self.xp.asarray(x3_knots),
        ]

        self.coeff = self.xp.asarray(coefficients)
        """np.ndarray: Array holding all spline coefficient information."""

        nc2d = (self.knots[0].shape[0] - 4) * (self.knots[1].shape[0] - 4)
        if complex_output:
            assert self.coeff.ndim == 4, (
                "Coefficients must be a 4D array with shape (Nx3, Ns, 2, Nc2d)."
            )
            assert self.coeff.shape[0] == self.knots[2].shape[0]
            assert self.coeff.shape[2] == 2
            assert self.coeff.shape[3] == nc2d
        else:
            assert self.coeff.ndim == 3, (
                "For complex_output=False, coefficients must have shape (Nx3, Ns, Nc2d)."
            )
            assert self.coeff.shape[0] == self.knots[2].shape[0]
            assert self.coeff.shape[2] == nc2d

        self.bicubic_interpolators = [
            self.build_with_same_backend(
                StackedBicubicBSplineEvaluator,
                args=[
                    self.knots[0],
                    self.knots[1],
                    self.coeff[i],
                ],
                kwargs={"complex_output": complex_output},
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
        grid_indices: Optional[xp_ndarray] = None,
    ) -> xp_ndarray:
        z_out = self.xp.zeros((x1.size, self.num_grids), dtype=self.xp.complex128)

        z_out = self.bicubic_interpolators[index](x1, x2, grid_indices=grid_indices)

        return z_out

    def _evaluate_bicubic_interpolant_at_indices(
        self,
        indices: List[int],
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        grid_indices: Optional[xp_ndarray] = None,
    ) -> xp_ndarray:
        z_out = self.xp.zeros(
            (len(indices), x1.size, self.num_grids), dtype=self.xp.complex128
        )

        # TODO: perform this in the kernel
        z_out = [
            self.bicubic_interpolators[index](x1, x2, grid_indices=grid_indices)
            for index in indices
        ]

        return z_out

    def _evaluate_linear_interpolant_at_x3(
        self,
        z_below: Union[float, xp_ndarray],
        z_above: Union[float, xp_ndarray],
        x3_below: Union[float, xp_ndarray],
        x3_above: Union[float, xp_ndarray],
        x3: Union[float, xp_ndarray],
    ) -> xp_ndarray:
        z = ((z_above - z_below) / (x3_above - x3_below)) * (x3 - x3_below) + z_below

        return z

    def _evaluate_interpolant_at_x3(
        self,
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        x3: float,
        *args,
        grid_indices: Optional[xp_ndarray] = None,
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

            z = self._evaluate_linear_interpolant_at_x3(
                z_below, z_above, x3_below, x3_above, x3
            )

        return z

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        x3: float,
        *args,
        grid_indices: Optional[xp_ndarray] = None,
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
        return self._evaluate_interpolant_at_x3(
            x1, x2, x3, *args, grid_indices=grid_indices
        )


class StackedLinearBicubicBSplineEvaluator(ParallelModuleBase):
    r"""Evaluate a stack of linear + bicubic B-splines coefficients to interpolate many functions sampled on the same 3D grids.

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
            :class:`few.core.modules.ParallelModuleBase`.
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
        complex_output: bool = True,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        self.complex_output = complex_output

        self.knots = [
            self.xp.asarray(x1_knots),
            self.xp.asarray(x2_knots),
            self.xp.asarray(x3_knots),
        ]

        nc2d = (self.knots[0].shape[0] - 4) * (self.knots[1].shape[0] - 4)

        if complex_output:
            _c = self.xp.asarray(coefficients)
            assert _c.ndim == 4, (
                "Coefficients must be a 4D array with shape (Nx3, Ns, 2, Nc2d)."
            )
            assert _c.shape[0] == self.knots[2].shape[0]
            assert _c.shape[2] == 2
            assert _c.shape[3] == nc2d
            self.coeff = _c
            self.num_grids = _c.shape[1]
            self.len_indiv_c = _c.shape[3]
        else:
            _c = self.xp.asarray(coefficients)
            assert _c.ndim == 3, (
                "For complex_output=False, coefficients must have shape (Nx3, Ns, Nc2d)."
            )
            assert _c.shape[0] == self.knots[2].shape[0]
            assert _c.shape[2] == nc2d
            self.coeff = _c
            self.num_grids = _c.shape[1]
            self.len_indiv_c = _c.shape[2]

        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff, self.coeff_flatten = _contiguous_with_flat_view(self.xp, self.coeff)
        """Flattened array holding all spline coefficient information."""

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
        x3: Union[float, xp_ndarray],
        *args,
        grid_indices: Optional[xp_ndarray] = None,
    ) -> xp_ndarray:
        """
        Evaluate the spline at the given positions (x1, x2, x3).

        Args:
            x1: First interpolation parameter. Scalar or array.
            x2: Second interpolation parameter. Scalar or array.
            x3: Third interpolation parameter. Scalar or array.
                ``x1``-``x3`` are broadcast against each other following NumPy
                rules and cast to float64.
            grid_indices: Array indices of grids to be interpolated (optional; defaults to all grids).
        Returns:
            Interpolated values with shape ``(*S, len(grid_indices))``, where ``S`` is
            the broadcast shape of the inputs (scalars count as shape ``(1,)``).
            Complex if ``complex_output=True``, otherwise float64.
        """
        shape, (x1, x2, x3) = _broadcast_eval_points(self.xp, x1, x2, x3)
        mx1 = mx2 = mx3 = x1.shape[0]

        tx1, tx2, tx3 = self.knots
        kx1 = kx2 = 3

        if mx1 == 0:
            n_modes = self.num_grids if grid_indices is None else len(grid_indices)
            dtype = self.xp.complex128 if self.complex_output else self.xp.float64
            return self.xp.zeros(shape + (n_modes,), dtype=dtype)

        nx1 = tx1.shape[0]
        nx2 = tx2.shape[0]
        nx3 = tx3.shape[0]

        c_in = self.coeff_flatten
        len_indiv_c = self.len_indiv_c

        mode_gi, flat_gi = _grid_index_arrays(self, grid_indices)
        total_num_grid_modes = (
            2 * self.num_grids if self.complex_output else self.num_grids
        )

        # the kernel writes every element, so the output need not be zeroed first
        z = self.xp.empty(len(flat_gi) * mx1)

        self.interp3D(
            z,
            tx1,
            nx1,
            tx2,
            nx2,
            tx3,
            nx3,
            c_in,
            flat_gi,
            len(flat_gi),
            kx1,
            kx2,
            x1,
            mx1,
            x2,
            mx2,
            x3,
            mx3,
            total_num_grid_modes,
            len_indiv_c,
        )

        if self.complex_output:
            z = z.reshape(len(mode_gi), 2, mx1).transpose(
                2, 1, 0
            )  # (mx1, 2, len(mode_gi))
            out = _complex_from_parts(self.xp, z[:, 0], z[:, 1])
        else:
            out = z.reshape(len(mode_gi), mx1).T  # (mx1, len(mode_gi))
        return out.reshape(shape + (len(mode_gi),))


class StackedUniformTricubicBSplineEvaluator(ParallelModuleBase):
    r"""Evaluate a stack of tricubic B-splines coefficients to interpolate many functions sampled on the same uniform 3D grid.

    Initialised from a stack of B-spline coefficients with shape ``(Ns, 2, Nc1*Nc2*Nc3)``, where
    :math:`Ns` is the number of functions to be interpolated and :math:`Nc1`, :math:`Nc2`,
    :math:`Nc3` are the numbers of coefficients per function in the :math:`x1`, :math:`x2`, and
    :math:`x3` directions (depend on ``bc``; see below). The size-2 axis holds the real and
    imaginary parts of each coefficient.

    When called with arguments :math:`(x1, x2, x3)`, the interpolant is evaluated at those
    coordinates for all stored coefficient sets.

    This module is available for GPU and CPU.

    args:
        x1_knots: Uniformly-spaced data-point knots in the :math:`x1` direction,
            shape ``(nx1,)``.
        x2_knots: Uniformly-spaced data-point knots in the :math:`x2` direction,
            shape ``(nx2,)``.
        x3_knots: Uniformly-spaced data-point knots in the :math:`x3` direction,
            shape ``(nx3,)``.
        coefficients: Stacked B-spline coefficients, shape ``(Ns, 2, Nc1*Nc2*Nc3)``.
            The required values of ``Nc1``, ``Nc2``, and ``Nc3`` depend on ``bc``:

            * ``'mirror'``: ``Nci = nxi`` for each dimension
            * ``'not-a-knot'``: ``Nci = nxi`` for each dimension
            * ``'clamped'``: ``Nci = nxi + 2`` for each dimension

        bc: Boundary condition used when computing the coefficients. One of:

            * ``'mirror'``: mirror / spline-filter boundary (scipy
              ``ndimage.spline_filter`` convention).
            * ``'not-a-knot'`` *(default)*: not-a-knot B-spline (scipy ``RegularGridInterpolator``
              with ``method='cubic'``).
            * ``'clamped'``: Hermite / clamped B-spline (scipy
              ``make_interp_spline`` with prescribed endpoint derivatives).

        extrapolate: If ``True`` and ``bc`` is ``'not-a-knot'`` or ``'clamped'``, evaluate
            out-of-domain points by extending the boundary polynomial piece in
            each dimension. If ``False`` *(default)*, out-of-domain points are
            clamped to the nearest boundary value. Ignored when ``bc='mirror'``.
        force_backend: Optional backend override passed to
            :class:`few.core.modules.ParallelModuleBase`.
    """

    num_grids: int
    """Total number of mode amplitude grids this interpolant stores."""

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
        bc: str = "not-a-knot",
        extrapolate: bool = False,
        complex_output: bool = True,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        if bc not in ("mirror", "not-a-knot", "clamped"):
            raise ValueError(
                f"bc={bc!r} is not valid; choose from ('mirror', 'not-a-knot', 'clamped')."
            )
        self.bc = bc
        self.extrapolate = extrapolate
        self.complex_output = complex_output

        nx1 = x1_knots.shape[0]
        nx2 = x2_knots.shape[0]
        nx3 = x3_knots.shape[0]

        self.x1_min = x1_knots[0]
        self.dx1 = x1_knots[1] - x1_knots[0]
        self.nx1 = nx1

        self.x2_min = x2_knots[0]
        self.dx2 = x2_knots[1] - x2_knots[0]
        self.nx2 = nx2

        self.x3_min = x3_knots[0]
        self.dx3 = x3_knots[1] - x3_knots[0]
        self.nx3 = nx3

        assert np.allclose(np.diff(x1_knots), self.dx1), (
            "x1_knots must be uniformly spaced."
        )
        assert np.allclose(np.diff(x2_knots), self.dx2), (
            "x2_knots must be uniformly spaced."
        )
        assert np.allclose(np.diff(x3_knots), self.dx3), (
            "x3_knots must be uniformly spaced."
        )

        # For k=3: clamped needs n + (k-1) = n + 2 coefficients per axis.
        nc1 = (nx1 + 2) if bc == "clamped" else nx1
        nc2 = (nx2 + 2) if bc == "clamped" else nx2
        nc3 = (nx3 + 2) if bc == "clamped" else nx3
        nc = nc1 * nc2 * nc3

        if complex_output:
            _c = self.xp.asarray(coefficients)
            assert _c.ndim == 3, (
                "Coefficients must be a 3D array with shape (Ns, 2, Nc1*Nc2*Nc3)."
            )
            assert _c.shape[1] == 2
            assert _c.shape[2] == nc, (
                f"For bc={bc!r} with nx1={nx1}, nx2={nx2}, nx3={nx3}, expected {nc} "
                f"coefficients per mode, got {_c.shape[2]}."
            )
            self.coeff = _c
        else:
            _c = self.xp.asarray(coefficients)
            assert _c.ndim == 2, (
                "For complex_output=False, coefficients must have shape (Ns, Nc1*Nc2*Nc3)."
            )
            assert _c.shape[1] == nc, (
                f"For bc={bc!r} with nx1={nx1}, nx2={nx2}, nx3={nx3}, expected Nc={nc} "
                f"coefficients, got {_c.shape[1]}."
            )
            self.coeff = self.xp.asarray(coefficients)

        self.num_grids = self.coeff.shape[0]

        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff, self.coeff_flatten = _contiguous_with_flat_view(self.xp, self.coeff)
        """Flattened array holding all spline coefficient information."""

        self.len_indiv_c = nc

    @property
    def interp3D(self) -> callable:
        """Backend interpolation function selected by ``bc``."""
        if self.bc == "not-a-knot":
            return self.backend.interp3D_nak_uniform
        elif self.bc == "clamped":
            return self.backend.interp3D_clamped_uniform
        else:  # 'mirror'
            return self.backend.interp3D_mirror_uniform

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        x3: Union[float, xp_ndarray],
        *args,
        grid_indices: Optional[xp_ndarray] = None,
    ) -> xp_ndarray:
        """
        Evaluate the tricubic spline at the given coordinates.

        Args:
            x1: Evaluation coordinate(s) in the :math:`x1` direction. Scalar or array.
            x2: Evaluation coordinate(s) in the :math:`x2` direction. Scalar or array.
            x3: Evaluation coordinate(s) in the :math:`x3` direction. Scalar or array.
                ``x1``-``x3`` are broadcast against each other following NumPy rules
                and cast to float64. Out-of-domain behaviour in all dimensions is
                controlled by ``extrapolate`` (only effective for ``bc='not-a-knot'``
                or ``bc='clamped'``; ``bc='mirror'`` always clamps).
            grid_indices: Indices into the stacked coefficient array selecting
                which functions to evaluate (optional; defaults to all grids).
        Returns:
            Interpolated values with shape ``(*S, len(grid_indices))``, where ``S`` is
            the broadcast shape of the inputs (scalars count as shape ``(1,)``).
            Complex if ``complex_output=True``, otherwise float64.
        """
        shape, (x1, x2, x3) = _broadcast_eval_points(self.xp, x1, x2, x3)
        mx1 = mx2 = mx3 = x1.shape[0]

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

        if mx1 == 0:
            n_modes = self.num_grids if grid_indices is None else len(grid_indices)
            dtype = self.xp.complex128 if self.complex_output else self.xp.float64
            return self.xp.zeros(shape + (n_modes,), dtype=dtype)

        c_in = self.coeff_flatten
        len_indiv_c = self.len_indiv_c

        mode_gi, flat_gi = _grid_index_arrays(self, grid_indices)

        z = self.xp.zeros(len(flat_gi) * mx1)

        if self.bc in ("not-a-knot", "clamped"):
            self.interp3D(
                z,
                nx1,
                nx2,
                nx3,
                c_in,
                flat_gi,
                len(flat_gi),
                kx1,
                kx2,
                kx3,
                x1,
                mx1,
                x2,
                mx2,
                x3,
                mx3,
                len_indiv_c,
                x1_min,
                dx1,
                x2_min,
                dx2,
                x3_min,
                dx3,
                self.extrapolate,
            )
        else:
            self.interp3D(
                z,
                nx1,
                nx2,
                nx3,
                c_in,
                flat_gi,
                len(flat_gi),
                kx1,
                kx2,
                kx3,
                x1,
                mx1,
                x2,
                mx2,
                x3,
                mx3,
                len_indiv_c,
                x1_min,
                dx1,
                x2_min,
                dx2,
                x3_min,
                dx3,
            )

        if self.complex_output:
            z = z.reshape(len(mode_gi), 2, mx1).transpose(
                2, 1, 0
            )  # (mx1, 2, len(mode_gi))
            out = _complex_from_parts(self.xp, z[:, 0], z[:, 1])
        else:
            out = z.reshape(len(mode_gi), mx1).T  # (mx1, len(mode_gi))
        return out.reshape(shape + (len(mode_gi),))


class StackedUniformQuadcubicBSplineEvaluator(ParallelModuleBase):
    r"""Evaluate a stack of quadcubic B-splines coefficients to interpolate many functions sampled on the same uniform 4D grid.

    Initialised from a stack of B-spline coefficients with shape ``(Ns, 2, Nc1*Nc2*Nc3*Nc4)``, where
    :math:`Ns` is the number of functions to be interpolated and :math:`Nc1`, :math:`Nc2`,
    :math:`Nc3`, :math:`Nc4` are the numbers of coefficients per function in the :math:`x1`, :math:`x2`, :math:`x3`, and
    :math:`x4` directions (depend on ``bc``; see below). The size-2 axis holds the real and
    imaginary parts of each coefficient.

    When called with arguments :math:`(x1, x2, x3, x4)`, the interpolant is evaluated at those
    coordinates for all stored coefficient sets.

    This module is available for GPU and CPU.

    args:
        x1_knots: Uniformly-spaced data-point knots in the :math:`x1` direction,
            shape ``(nx1,)``.
        x2_knots: Uniformly-spaced data-point knots in the :math:`x2` direction,
            shape ``(nx2,)``.
        x3_knots: Uniformly-spaced data-point knots in the :math:`x3` direction,
            shape ``(nx3,)``.
        x4_knots: Uniformly-spaced data-point knots in the :math:`x4` direction,
                    shape ``(nx4,)``.
        coefficients: Stacked B-spline coefficients, shape ``(Ns, 2, Nc1*Nc2*Nc3*Nc4)``.
            The required values of ``Nc1``, ``Nc2``, ``Nc3``, and ``Nc4`` depend on ``bc``:

            * ``'mirror'``: ``Nci = nxi`` for each dimension
            * ``'not-a-knot'``: ``Nci = nxi`` for each dimension
            * ``'clamped'``: ``Nci = nxi + 2`` for each dimension

        bc: Boundary condition used when computing the coefficients. One of:

            * ``'mirror'``: mirror / spline-filter boundary (scipy
              ``ndimage.spline_filter`` convention).
            * ``'not-a-knot'`` *(default)*: not-a-knot B-spline (scipy ``RegularGridInterpolator``
              with ``method='cubic'``).
            * ``'clamped'``: Hermite / clamped B-spline (scipy
              ``make_interp_spline`` with prescribed endpoint derivatives).

        extrapolate: If ``True`` and ``bc`` is ``'not-a-knot'`` or ``'clamped'``, evaluate
            out-of-domain points by extending the boundary polynomial piece in
            each dimension. If ``False`` *(default)*, out-of-domain points are
            clamped to the nearest boundary value. Ignored when ``bc='mirror'``.
        force_backend: Optional backend override passed to
            :class:`few.core.modules.ParallelModuleBase`.
    """

    num_grids: int
    """Total number of mode amplitude grids this interpolant stores."""

    coeff: xp_ndarray
    """Array holding all spline coefficient information."""

    coeff_flatten: xp_ndarray
    """Flattened array holding all spline coefficient information."""

    def __init__(
        self,
        x1_knots: xp_ndarray,
        x2_knots: xp_ndarray,
        x3_knots: xp_ndarray,
        x4_knots: xp_ndarray,
        coefficients: xp_ndarray,
        bc: str = "not-a-knot",
        extrapolate: bool = False,
        complex_output: bool = True,
        force_backend: BackendLike = None,
    ):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

        if bc not in ("mirror", "not-a-knot", "clamped"):
            raise ValueError(
                f"bc={bc!r} is not valid; choose from ('mirror', 'not-a-knot', 'clamped')."
            )
        self.bc = bc
        self.extrapolate = extrapolate
        self.complex_output = complex_output

        nx1 = x1_knots.shape[0]
        nx2 = x2_knots.shape[0]
        nx3 = x3_knots.shape[0]
        nx4 = x4_knots.shape[0]

        self.x1_min = x1_knots[0]
        self.dx1 = x1_knots[1] - x1_knots[0]
        self.nx1 = nx1

        self.x2_min = x2_knots[0]
        self.dx2 = x2_knots[1] - x2_knots[0]
        self.nx2 = nx2

        self.x3_min = x3_knots[0]
        self.dx3 = x3_knots[1] - x3_knots[0]
        self.nx3 = nx3

        self.x4_min = x4_knots[0]
        self.dx4 = x4_knots[1] - x4_knots[0]
        self.nx4 = nx4

        assert np.allclose(np.diff(x1_knots), self.dx1), (
            "x1_knots must be uniformly spaced."
        )
        assert np.allclose(np.diff(x2_knots), self.dx2), (
            "x2_knots must be uniformly spaced."
        )
        assert np.allclose(np.diff(x3_knots), self.dx3), (
            "x3_knots must be uniformly spaced."
        )
        assert np.allclose(np.diff(x4_knots), self.dx4), (
            "x4_knots must be uniformly spaced."
        )

        # For k=3: clamped needs n + (k-1) = n + 2 coefficients per axis.
        nc1 = (nx1 + 2) if bc == "clamped" else nx1
        nc2 = (nx2 + 2) if bc == "clamped" else nx2
        nc3 = (nx3 + 2) if bc == "clamped" else nx3
        nc4 = (nx4 + 2) if bc == "clamped" else nx4
        nc = nc1 * nc2 * nc3 * nc4

        if complex_output:
            _c = self.xp.asarray(coefficients)
            assert _c.ndim == 3, (
                "Coefficients must be a 3D array with shape (Ns, 2, Nc1*Nc2*Nc3*Nc4)."
            )
            assert _c.shape[1] == 2
            assert _c.shape[2] == nc, (
                f"For bc={bc!r} with nx1={nx1}, nx2={nx2}, nx3={nx3}, nx4={nx4}, expected {nc} "
                f"coefficients per mode, got {_c.shape[2]}."
            )
            self.coeff = _c
        else:
            _c = self.xp.asarray(coefficients)
            assert _c.ndim == 2, (
                "For complex_output=False, coefficients must have shape (Ns, Nc1*Nc2*Nc3*Nc4)."
            )
            assert _c.shape[1] == nc, (
                f"For bc={bc!r} with nx1={nx1}, nx2={nx2}, nx3={nx3}, nx4={nx4}, expected Nc={nc} "
                f"coefficients, got {_c.shape[1]}."
            )
            self.coeff = self.xp.asarray(coefficients)

        self.num_grids = self.coeff.shape[0]

        """np.ndarray: Array holding all spline coefficient information."""

        self.coeff, self.coeff_flatten = _contiguous_with_flat_view(self.xp, self.coeff)
        """Flattened array holding all spline coefficient information."""

        self.len_indiv_c = nc

    @property
    def interp4D(self) -> callable:
        """Backend interpolation function selected by ``bc``."""
        if self.bc == "not-a-knot":
            return self.backend.interp4D_nak_uniform
        elif self.bc == "clamped":
            return self.backend.interp4D_clamped_uniform
        else:  # 'mirror'
            return self.backend.interp4D_mirror_uniform

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(
        self,
        x1: Union[float, xp_ndarray],
        x2: Union[float, xp_ndarray],
        x3: Union[float, xp_ndarray],
        x4: Union[float, xp_ndarray],
        *args,
        grid_indices: Optional[xp_ndarray] = None,
    ) -> xp_ndarray:
        """
        Evaluate the quadcubic spline at the given coordinates.

        Args:
            x1: Evaluation coordinate(s) in the :math:`x1` direction. Scalar or array.
            x2: Evaluation coordinate(s) in the :math:`x2` direction. Scalar or array.
            x3: Evaluation coordinate(s) in the :math:`x3` direction. Scalar or array.
            x4: Evaluation coordinate(s) in the :math:`x4` direction. Scalar or array.
                ``x1``-``x4`` are broadcast against each other following NumPy rules
                and cast to float64. Out-of-domain behaviour in all dimensions is
                controlled by ``extrapolate`` (only effective for ``bc='not-a-knot'``
                or ``bc='clamped'``; ``bc='mirror'`` always clamps).
            grid_indices: Indices into the stacked coefficient array selecting
                which functions to evaluate (optional; defaults to all grids).
        Returns:
            Interpolated values with shape ``(*S, len(grid_indices))``, where ``S`` is
            the broadcast shape of the inputs (scalars count as shape ``(1,)``).
            Complex if ``complex_output=True``, otherwise float64.
        """
        shape, (x1, x2, x3, x4) = _broadcast_eval_points(self.xp, x1, x2, x3, x4)
        mx1 = mx2 = mx3 = mx4 = x1.shape[0]

        kx1 = kx2 = kx3 = kx4 = 3
        x1_min = self.x1_min
        dx1 = self.dx1
        nx1 = self.nx1
        x2_min = self.x2_min
        dx2 = self.dx2
        nx2 = self.nx2
        x3_min = self.x3_min
        dx3 = self.dx3
        nx3 = self.nx3
        x4_min = self.x4_min
        dx4 = self.dx4
        nx4 = self.nx4

        if mx1 == 0:
            n_modes = self.num_grids if grid_indices is None else len(grid_indices)
            dtype = self.xp.complex128 if self.complex_output else self.xp.float64
            return self.xp.zeros(shape + (n_modes,), dtype=dtype)

        c_in = self.coeff_flatten
        len_indiv_c = self.len_indiv_c

        mode_gi, flat_gi = _grid_index_arrays(self, grid_indices)

        z = self.xp.zeros(len(flat_gi) * mx1)

        if self.bc in ("not-a-knot", "clamped"):
            self.interp4D(
                z,
                nx1,
                nx2,
                nx3,
                nx4,
                c_in,
                flat_gi,
                len(flat_gi),
                kx1,
                kx2,
                kx3,
                kx4,
                x1,
                mx1,
                x2,
                mx2,
                x3,
                mx3,
                x4,
                mx4,
                len_indiv_c,
                x1_min,
                dx1,
                x2_min,
                dx2,
                x3_min,
                dx3,
                x4_min,
                dx4,
                self.extrapolate,
            )
        else:
            self.interp4D(
                z,
                nx1,
                nx2,
                nx3,
                nx4,
                c_in,
                flat_gi,
                len(flat_gi),
                kx1,
                kx2,
                kx3,
                kx4,
                x1,
                mx1,
                x2,
                mx2,
                x3,
                mx3,
                x4,
                mx4,
                len_indiv_c,
                x1_min,
                dx1,
                x2_min,
                dx2,
                x3_min,
                dx3,
                x4_min,
                dx4,
            )

        if self.complex_output:
            z = z.reshape(len(mode_gi), 2, mx1).transpose(
                2, 1, 0
            )  # (mx1, 2, len(mode_gi))
            out = _complex_from_parts(self.xp, z[:, 0], z[:, 1])
        else:
            out = z.reshape(len(mode_gi), mx1).T  # (mx1, len(mode_gi))
        return out.reshape(shape + (len(mode_gi),))


# ==================================================================================
# B-SPLINE COEFFICIENT COMPUTATION
# ==================================================================================


def compute_bspline_coeffs_1d(x, y, bc="not-a-knot", dy_left=0.0, dy_right=0.0):
    r"""Compute cubic B-spline coefficients for a (batch of) real-valued function(s)
    on a uniform 1D grid.

    The output is compatible with :class:`StackedUniformCubicInterpolator`; see
    :func:`build_1d_interp_coeffs` to assemble the full ``(Ns, 2, Nc1)`` stacked
    array directly from complex-valued mode data.

    args:
        x: Uniformly-spaced knots, shape ``(nx,)``.
        y: Function values at ``x``.  Shape ``(nx,)`` for a single function, or
           ``(nx, ...)`` for a batch where the leading axis is the knot axis.
        bc: Boundary condition type:

            * ``'not-a-knot'`` *(default)*: not-a-knot B-spline, computed with
              :func:`scipy.interpolate.make_interp_spline` and no prescribed
              endpoint derivatives.  Returns ``Nc1 = nx`` coefficients.
            * ``'mirror'``: mirror / spline-filter preconditioning via
              :func:`scipy.ndimage.spline_filter1d`.
              Returns ``Nc1 = nx`` coefficients.
            * ``'clamped'``: Hermite (clamped) B-spline via
              :func:`scipy.interpolate.make_interp_spline` with
              ``bc_type=((1, dy_left), (1, dy_right))``.
              Returns ``Nc1 = nx + 2`` coefficients.

        dy_left: :math:`f'(x[0])` used when ``bc='clamped'``.  Scalar, or an array
            broadcast-compatible with the trailing dimensions of ``y``.
            Default ``0``.
        dy_right: :math:`f'(x[-1])` used when ``bc='clamped'``.  Same broadcast
            rules as ``dy_left``.  Default ``0``.

    returns:
        Coefficient array, shape ``(Nc1,)`` or ``(Nc1, ...)`` matching the trailing
        dimensions of ``y``.  ``Nc1 = nx`` for ``'not-a-knot'``/``'mirror'``;
        ``Nc1 = nx + 2`` for ``'clamped'``.

    raises:
        ValueError: if ``bc`` is not one of ``'not-a-knot'``, ``'mirror'``,
            ``'clamped'``.
    """
    if bc not in ("not-a-knot", "mirror", "clamped"):
        raise ValueError(
            f"bc={bc!r} is not valid; choose from ('not-a-knot', 'mirror', 'clamped')."
        )

    y = np.asarray(y, dtype=np.float64)

    if bc == "mirror":
        from scipy.ndimage import spline_filter1d

        return spline_filter1d(y, order=3, axis=0)

    if bc == "not-a-knot":
        from scipy.interpolate import make_interp_spline

        return make_interp_spline(x, y, k=3).c

    # clamped
    from scipy.interpolate import make_interp_spline

    return make_interp_spline(x, y, k=3, bc_type=((1, dy_left), (1, dy_right))).c


def compute_bspline_coeffs_2d(
    x1,
    x2,
    y,
    bc="not-a-knot",
    dy_dx1_left=None,
    dy_dx1_right=None,
    dy_dx2_left=None,
    dy_dx2_right=None,
    d2f_dx1dx2=None,
):
    r"""Compute cubic tensor-product B-spline coefficients for a real-valued function
    on a uniform 2D grid.

    The output (flattened, row-major) is compatible with
    :class:`StackedUniformBicubicInterpolator`; see :func:`build_2d_interp_coeffs`
    to assemble the ``(Ns, 2, Nc1*Nc2)`` stacked array from complex-valued mode data.

    **Mirror** applies :func:`scipy.ndimage.spline_filter` along both axes
    simultaneously.

    **Not-a-knot** uses :class:`scipy.interpolate.RegularGridInterpolator` with
    ``method='cubic'``, which solves a fully coupled 2D not-a-knot B-spline
    interpolation problem; coefficients are extracted from the private
    ``._spline.c`` attribute (stable since scipy 1.10).

    **Clamped** uses a mathematically exact two-pass tensor-product construction:

    *Pass 1 (x1 direction).* For each :math:`x_2` column :math:`j`, fit a clamped
    cubic spline in :math:`x_1` using the supplied :math:`\partial f/\partial x_1`
    boundary values.  This produces an intermediate coefficient matrix
    :math:`C_1 \in \mathbb{R}^{(n_1+2) \times n_2}`.

    *Pass 2 (x2 direction).* The :math:`x_2` boundary conditions for each coefficient
    row :math:`i` are obtained by fitting a clamped cubic spline in :math:`x_1` to
    the :math:`\partial f/\partial x_2` boundary data at :math:`x_2 = x_2[0]` and
    :math:`x_2 = x_2[-1]`, with the four corner mixed derivatives
    :math:`\partial^2 f / \partial x_1 \partial x_2` as the endpoint conditions of
    that auxiliary spline fit.  Concretely:

    .. code-block:: none

        bc_left[i]  = (x1-clamped spline through dy_dx2_left  with BCs d2f[0,0], d2f[1,0]).c[i]
        bc_right[i] = (x1-clamped spline through dy_dx2_right with BCs d2f[0,1], d2f[1,1]).c[i]

    Each coefficient row is then fitted with a clamped :math:`x_2` spline using
    ``bc_left[i]`` / ``bc_right[i]`` as its endpoint derivative conditions.  This
    construction is exact: it correctly propagates all four species of boundary
    data (function values, :math:`x_1`-derivatives, :math:`x_2`-derivatives, and
    mixed corner derivatives) into the final coefficient tensor.

    When ``dy_dx2_left``, ``dy_dx2_right``, and ``d2f_dx1dx2`` are all zero (the
    default), the construction degenerates to the previous zero-BC pass-2 behaviour.

    args:
        x1: Uniformly-spaced knots in the :math:`x_1` direction, shape ``(nx1,)``.
        x2: Uniformly-spaced knots in the :math:`x_2` direction, shape ``(nx2,)``.
        y: Function values on the grid, shape ``(nx1, nx2)``.
        bc: Boundary condition type (``'not-a-knot'``, ``'mirror'``,
            or ``'clamped'``).
        dy_dx1_left: :math:`\partial f/\partial x_1` at :math:`x_1 = x_1[0]` for
            every :math:`x_2` value, shape ``(nx2,)`` or scalar.
            Used only when ``bc='clamped'``.  Default ``0``.
        dy_dx1_right: :math:`\partial f/\partial x_1` at :math:`x_1 = x_1[-1]` for
            every :math:`x_2` value, shape ``(nx2,)`` or scalar.
            Used only when ``bc='clamped'``.  Default ``0``.
        dy_dx2_left: :math:`\partial f/\partial x_2` at :math:`x_2 = x_2[0]` for
            every :math:`x_1` value, shape ``(nx1,)`` or scalar.
            Used only when ``bc='clamped'``.  Default ``0``.
        dy_dx2_right: :math:`\partial f/\partial x_2` at :math:`x_2 = x_2[-1]` for
            every :math:`x_1` value, shape ``(nx1,)`` or scalar.
            Used only when ``bc='clamped'``.  Default ``0``.
        d2f_dx1dx2: Mixed partial derivatives
            :math:`\partial^2 f / \partial x_1 \partial x_2` at the four domain
            corners, shape ``(2, 2)`` or scalar (broadcast to all corners).
            Layout::

                d2f_dx1dx2[0, 0]  →  (x1[0],  x2[0])
                d2f_dx1dx2[0, 1]  →  (x1[0],  x2[-1])
                d2f_dx1dx2[1, 0]  →  (x1[-1], x2[0])
                d2f_dx1dx2[1, 1]  →  (x1[-1], x2[-1])

            Used only when ``bc='clamped'``.  Default ``0``.

    returns:
        Coefficient array, shape ``(Nc1 * Nc2,)``, row-major (C) order.
        ``Nc1 = nx1``, ``Nc2 = nx2`` for ``'not-a-knot'``/``'mirror'``;
        ``Nc1 = nx1 + 2``, ``Nc2 = nx2 + 2`` for ``'clamped'``.

    raises:
        ValueError: if ``bc`` is not valid.
    """
    if bc not in ("not-a-knot", "mirror", "clamped"):
        raise ValueError(
            f"bc={bc!r} is not valid; choose from ('not-a-knot', 'mirror', 'clamped')."
        )

    y = np.asarray(y, dtype=np.float64)

    if bc == "mirror":
        from scipy.ndimage import spline_filter

        return spline_filter(y, order=3).ravel()

    if bc == "not-a-knot":
        from scipy.interpolate import RegularGridInterpolator

        rgi = RegularGridInterpolator([x1, x2], y, method="cubic")
        return rgi._spline.c.ravel()

    # clamped — two-pass tensor-product construction
    from scipy.interpolate import make_interp_spline

    nx1_n, nx2_n = len(x1), len(x2)
    nc1 = nx1_n + 2

    # Broadcast x1 boundary derivative arrays to length-nx2
    d1l = np.broadcast_to(
        np.asarray(dy_dx1_left if dy_dx1_left is not None else 0.0, dtype=np.float64),
        (nx2_n,),
    ).copy()
    d1r = np.broadcast_to(
        np.asarray(dy_dx1_right if dy_dx1_right is not None else 0.0, dtype=np.float64),
        (nx2_n,),
    ).copy()

    # Broadcast x2 boundary derivative arrays to length-nx1
    d2l = np.broadcast_to(
        np.asarray(dy_dx2_left if dy_dx2_left is not None else 0.0, dtype=np.float64),
        (nx1_n,),
    ).copy()
    d2r = np.broadcast_to(
        np.asarray(dy_dx2_right if dy_dx2_right is not None else 0.0, dtype=np.float64),
        (nx1_n,),
    ).copy()

    # Broadcast corner mixed derivatives to shape (2, 2)
    d2 = np.broadcast_to(
        np.asarray(d2f_dx1dx2 if d2f_dx1dx2 is not None else 0.0, dtype=np.float64),
        (2, 2),
    ).copy()
    # d2[0,0] = d²f/dx1dx2 at (x1[0],  x2[0])
    # d2[0,1] = d²f/dx1dx2 at (x1[0],  x2[-1])
    # d2[1,0] = d²f/dx1dx2 at (x1[-1], x2[0])
    # d2[1,1] = d²f/dx1dx2 at (x1[-1], x2[-1])

    # Pass 1: fit a clamped 1D spline in x1 for each x2 column
    c1 = np.empty((nc1, nx2_n))
    for j in range(nx2_n):
        c1[:, j] = make_interp_spline(
            x1, y[:, j], k=3, bc_type=((1, d1l[j]), (1, d1r[j]))
        ).c

    # Compute the x2 boundary conditions for each of the nc1 coefficient rows.
    #
    # Identity: the x1 B-spline coefficients of (df/dx2)(·, x2_bdy) equal the
    # x1-clamped-spline coefficients fitted to the values dy_dx2_bdy[i], with
    # the corner mixed derivatives d²f/dx1dx2(x1[0], x2_bdy) and
    # d²f/dx1dx2(x1[-1], x2_bdy) as the endpoint derivative BCs.
    bc_left = make_interp_spline(
        x1, d2l, k=3, bc_type=((1, d2[0, 0]), (1, d2[1, 0]))
    ).c  # shape (nc1,)
    bc_right = make_interp_spline(
        x1, d2r, k=3, bc_type=((1, d2[0, 1]), (1, d2[1, 1]))
    ).c  # shape (nc1,)

    # Pass 2: fit a clamped 1D spline in x2 for each x1 coefficient row,
    # using the analytically derived x2 boundary conditions.
    nc2 = nx2_n + 2
    c2 = np.empty((nc1, nc2))
    for i in range(nc1):
        c2[i, :] = make_interp_spline(
            x2, c1[i, :], k=3, bc_type=((1, bc_left[i]), (1, bc_right[i]))
        ).c

    return c2.ravel()


def build_1d_interp_coeffs(x, y_stack, bc="not-a-knot", dy_left=0.0, dy_right=0.0):
    r"""Build the ``(Ns, 2, Nc1)`` coefficient array for
    :class:`StackedUniformCubicInterpolator`.

    Applies :func:`compute_bspline_coeffs_1d` to every function in the stack,
    splitting complex-valued data into real and imaginary parts, and assembles
    the result into the ``[Re, Im]`` layout expected by
    :class:`StackedUniformCubicInterpolator`.

    args:
        x: Uniformly-spaced knots, shape ``(nx,)``.
        y_stack: Stacked function values, shape ``(Ns, nx)``.  May be
            complex-valued; real and imaginary parts are processed independently.
        bc: Boundary condition (``'not-a-knot'``, ``'mirror'``, or ``'clamped'``).
        dy_left: :math:`f'(x[0])` for ``bc='clamped'``.  Scalar (same for all
            modes) or shape ``(Ns,)`` (one value per mode).  Default ``0``.
        dy_right: :math:`f'(x[-1])` for ``bc='clamped'``.  Same shape rules as
            ``dy_left``.  Default ``0``.

    returns:
        Coefficient array, shape ``(Ns, 2, Nc1)``.  Axis 1 holds ``[Re, Im]``.
        Suitable as the ``coefficients`` argument to
        :class:`StackedUniformCubicInterpolator` (with matching ``bc``).
    """
    y_stack = np.asarray(y_stack)
    Ns = y_stack.shape[0]

    dy_left = np.broadcast_to(np.asarray(dy_left, dtype=np.float64), (Ns,)).copy()
    dy_right = np.broadcast_to(np.asarray(dy_right, dtype=np.float64), (Ns,)).copy()

    def _coeffs_for_part(y_real):
        # y_real: shape (Ns, nx), real-valued float64
        if bc in ("not-a-knot", "mirror"):
            # Vectorised path: transpose to (nx, Ns), compute, transpose back
            return compute_bspline_coeffs_1d(x, y_real.T, bc=bc).T  # (Ns, nc1)
        # Clamped: per-mode derivatives require a loop
        return np.stack(
            [
                compute_bspline_coeffs_1d(
                    x, y_real[i], bc=bc, dy_left=dy_left[i], dy_right=dy_right[i]
                )
                for i in range(Ns)
            ]
        )  # (Ns, nc1)

    if np.iscomplexobj(y_stack):
        c_re = _coeffs_for_part(np.asarray(y_stack.real, dtype=np.float64))
        c_im = _coeffs_for_part(np.asarray(y_stack.imag, dtype=np.float64))
    else:
        c_re = _coeffs_for_part(np.asarray(y_stack, dtype=np.float64))
        c_im = np.zeros_like(c_re)

    return np.stack([c_re, c_im], axis=1)  # (Ns, 2, nc1)


def build_2d_interp_coeffs(
    x1,
    x2,
    y_stack,
    bc="not-a-knot",
    dy_dx1_left=None,
    dy_dx1_right=None,
    dy_dx2_left=None,
    dy_dx2_right=None,
    d2f_dx1dx2=None,
):
    r"""Build the ``(Ns, 2, Nc1*Nc2)`` coefficient array for
    :class:`StackedUniformBicubicInterpolator`.

    Applies :func:`compute_bspline_coeffs_2d` to every function in the stack,
    splitting complex-valued data into real and imaginary parts, and assembles
    the result into the ``[Re, Im]`` layout expected by
    :class:`StackedUniformBicubicInterpolator`.

    args:
        x1: Uniformly-spaced knots in :math:`x_1`, shape ``(nx1,)``.
        x2: Uniformly-spaced knots in :math:`x_2`, shape ``(nx2,)``.
        y_stack: Stacked function values, shape ``(Ns, nx1, nx2)``.  May be
            complex-valued.
        bc: Boundary condition (``'not-a-knot'``, ``'mirror'``, or ``'clamped'``).
        dy_dx1_left: :math:`\partial f/\partial x_1` at :math:`x_1[0]` for every
            :math:`x_2` value, shape ``(Ns, nx2)``, ``(nx2,)``, or scalar.
            (clamped only).  Default ``0``.
        dy_dx1_right: Same as ``dy_dx1_left`` but at :math:`x_1[-1]`.
            (clamped only).  Default ``0``.
        dy_dx2_left: :math:`\partial f/\partial x_2` at :math:`x_2[0]` for every
            :math:`x_1` value, shape ``(Ns, nx1)``, ``(nx1,)``, or scalar.
            (clamped only).  Default ``0``.
        dy_dx2_right: Same as ``dy_dx2_left`` but at :math:`x_2[-1]`.
            (clamped only).  Default ``0``.
        d2f_dx1dx2: Mixed partial derivatives
            :math:`\partial^2 f / \partial x_1 \partial x_2` at the four domain
            corners, shape ``(Ns, 2, 2)``, ``(2, 2)``, or scalar.  Layout::

                [..., 0, 0]  →  (x1[0],  x2[0])
                [..., 0, 1]  →  (x1[0],  x2[-1])
                [..., 1, 0]  →  (x1[-1], x2[0])
                [..., 1, 1]  →  (x1[-1], x2[-1])

            (clamped only).  Default ``0``.

    returns:
        Coefficient array, shape ``(Ns, 2, Nc1*Nc2)``.  Axis 1 holds ``[Re, Im]``.
        Suitable as the ``coefficients`` argument to
        :class:`StackedUniformBicubicInterpolator` (with matching ``bc``).
    """
    y_stack = np.asarray(y_stack)
    Ns, nx1_data, nx2_data = y_stack.shape

    def _bcast(d, shape):
        if d is None:
            return np.zeros((Ns,) + shape)
        return np.broadcast_to(np.asarray(d, dtype=np.float64), (Ns,) + shape).copy()

    d1l = _bcast(dy_dx1_left, (nx2_data,))
    d1r = _bcast(dy_dx1_right, (nx2_data,))
    d2l = _bcast(dy_dx2_left, (nx1_data,))
    d2r = _bcast(dy_dx2_right, (nx1_data,))
    d2_mix = _bcast(d2f_dx1dx2, (2, 2))

    def _coeffs_for_part(y_real):
        # y_real: shape (Ns, nx1, nx2), real-valued float64
        return np.stack(
            [
                compute_bspline_coeffs_2d(
                    x1,
                    x2,
                    y_real[i],
                    bc=bc,
                    dy_dx1_left=d1l[i],
                    dy_dx1_right=d1r[i],
                    dy_dx2_left=d2l[i],
                    dy_dx2_right=d2r[i],
                    d2f_dx1dx2=d2_mix[i],
                )
                for i in range(Ns)
            ]
        )  # (Ns, nc1*nc2)

    if np.iscomplexobj(y_stack):
        c_re = _coeffs_for_part(np.asarray(y_stack.real, dtype=np.float64))
        c_im = _coeffs_for_part(np.asarray(y_stack.imag, dtype=np.float64))
    else:
        c_re = _coeffs_for_part(np.asarray(y_stack, dtype=np.float64))
        c_im = np.zeros_like(c_re)

    return np.stack([c_re, c_im], axis=1)  # (Ns, 2, nc1*nc2)
