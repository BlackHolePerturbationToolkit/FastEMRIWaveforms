import numpy as np
cimport numpy as np
from libcpp.string cimport string
from libc.stddef cimport size_t

from few.cutils.wrappers import pointer_adjust

assert sizeof(int) == sizeof(np.int32_t)

cdef extern from "AmpInterp2D.hh":
    void interp2D_bivariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       int num_indiv_c, size_t len_indiv_c) except+
    
    void interp2D_uniform_bivariate_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       int num_indiv_c, size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2) except+


@pointer_adjust
def interp2D(z, tx, nx, ty, ny, c, grid_indices, num_grid_indices, total_num_grid_modes, kx, ky, x, mx, y, my, num_indiv_c, len_indiv_c):
    cdef size_t z_in = z
    cdef size_t c_in = c
    cdef size_t tx_in = tx
    cdef size_t ty_in = ty
    cdef size_t grid_indices_in = grid_indices
    cdef size_t x_in = x
    cdef size_t y_in = y

    interp2D_bivariate_fp_bspline_wrap(<double*> z_in, <double*> tx_in, nx, <double*> ty_in, ny, <double*> c_in,
            <int*> grid_indices_in, num_grid_indices, total_num_grid_modes,
            kx, ky, <double*> x_in, mx,
            <double*> y_in, my, num_indiv_c, len_indiv_c)

@pointer_adjust
def interp2D_uniform(z, nx1, nx2, c, grid_indices, num_grid_indices, total_num_grid_modes, kx1, kx2, x1, mx1, x2, mx2, num_indiv_c, len_indiv_c, x1_min, dx1, x2_min, dx2):
    cdef size_t z_in = z
    cdef size_t c_in = c
    cdef size_t grid_indices_in = grid_indices
    cdef size_t x1_in = x1
    cdef size_t x2_in = x2

    interp2D_uniform_bivariate_bspline_wrap(<double*> z_in, nx1, nx2,
        <double*> c_in, <int*> grid_indices_in, num_grid_indices, total_num_grid_modes,
        kx1, kx2, <double*> x1_in, mx1, <double*> x2_in, mx2,
        num_indiv_c, len_indiv_c, x1_min, dx1, x2_min, dx2)
