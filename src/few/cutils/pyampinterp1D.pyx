import numpy as np
cimport numpy as np
from libcpp.string cimport string
from libc.stddef cimport size_t

from few.cutils.wrappers import pointer_adjust

assert sizeof(int) == sizeof(np.int32_t)

cdef extern from "AmpInterp1D.hh":
    void interp1D_univariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1,
       double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, const double* x1, int mx1,
       int num_indiv_c, size_t len_indiv_c) except+
    void interp1D_uniform_univariate_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, const double* x1, int mx1,
       int num_indiv_c, size_t len_indiv_c,
       double x1_min, double dx1) except+


@pointer_adjust
def interp1D(z, tx, nx, c, grid_indices, num_grid_indices, total_num_grid_modes, kx, x, mx, num_indiv_c, len_indiv_c):

    cdef size_t z_in = z
    cdef size_t c_in = c
    cdef size_t tx_in = tx
    cdef size_t grid_indices_in = grid_indices
    cdef size_t x_in = x

    interp1D_univariate_fp_bspline_wrap(<double*> z_in, <double*> tx_in, nx, <double*> c_in,
            <int*> grid_indices_in, num_grid_indices, total_num_grid_modes,
            kx, <double*> x_in, mx, num_indiv_c, len_indiv_c)


@pointer_adjust
def interp1D_uniform(z, nx, c, grid_indices, num_grid_indices, total_num_grid_modes, kx, x, mx, num_indiv_c, len_indiv_c, x_min, dx):

    cdef size_t z_in = z
    cdef size_t c_in = c
    cdef size_t grid_indices_in = grid_indices
    cdef size_t x_in = x

    interp1D_uniform_univariate_bspline_wrap(<double*> z_in, nx, <double*> c_in,
            <int*> grid_indices_in, num_grid_indices, total_num_grid_modes,
            kx, <double*> x_in, mx, num_indiv_c, len_indiv_c,
            x_min, dx)
