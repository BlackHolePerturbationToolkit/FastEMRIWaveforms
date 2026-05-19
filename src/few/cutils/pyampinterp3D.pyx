import numpy as np
cimport numpy as np
from libcpp.string cimport string

from few.cutils.wrappers import pointer_adjust

assert sizeof(int) == sizeof(np.int32_t)

cdef extern from "AmpInterp3D.hh":
    void interp3D_bicubic_linear_wrap(double *z, const double* tx1, int nx1, const double* tx2, int nx2, 
            const double* tx3, int nx3, double* c,
            const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
            int kx1, int kx2, const double* x1, int mx1,
            const double* x2, int mx2, const double* x3, int mx3,
            int num_indiv_c, int len_indiv_c) except+

    void interp3D_tricubic_wrap(double *z, const double* tx1, int nx1, const double* tx2, int nx2, 
            const double* tx3, int nx3, double* c,
            const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
            int kx1, int kx2, int kx3, const double* x1, int mx1,
            const double* x2, int mx2, const double* x3, int mx3,
            int num_indiv_c, int len_indiv_c) except+


@pointer_adjust
def interp3D_bicubic_linear(z, tx1, nx1, tx2, nx2, tx3, nx3, c, grid_indices, num_grid_indices, total_num_grid_modes, kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3, num_indiv_c, len_indiv_c):

    cdef size_t z_in = z
    cdef size_t c_in = c
    cdef size_t tx1_in = tx1
    cdef size_t tx2_in = tx2
    cdef size_t tx3_in = tx3
    cdef size_t grid_indices_in = grid_indices
    cdef size_t x1_in = x1
    cdef size_t x2_in = x2
    cdef size_t x3_in = x3

    interp3D_bicubic_linear_wrap(<double*> z_in, <double*> tx1_in, nx1, <double*> tx2_in, nx2, 
            <double*> tx3_in, nx3, <double*> c_in,
            <int*> grid_indices_in, num_grid_indices, total_num_grid_modes,
            kx1, kx2, kx3, <double*> x1_in, mx1,
            <double*> x2_in, mx2, <double*> x3_in, mx3, num_indiv_c, len_indiv_c)

@pointer_adjust
def interp3D_tricubic(z, tx1, nx1, tx2, nx2, tx3, nx3, c, grid_indices, num_grid_indices, total_num_grid_modes, kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3, num_indiv_c, len_indiv_c):

    cdef size_t z_in = z
    cdef size_t c_in = c
    cdef size_t tx1_in = tx1
    cdef size_t tx2_in = tx2
    cdef size_t tx3_in = tx3
    cdef size_t grid_indices_in = grid_indices
    cdef size_t x1_in = x1
    cdef size_t x2_in = x2
    cdef size_t x3_in = x3

    interp3D_tricubic_wrap(<double*> z_in, <double*> tx1_in, nx1, <double*> tx2_in, nx2, 
            <double*> tx3_in, nx3, <double*> c_in,
            <int*> grid_indices_in, num_grid_indices, total_num_grid_modes,
            kx1, kx2, kx3, <double*> x1_in, mx1,
            <double*> x2_in, mx2, <double*> x3_in, mx3, num_indiv_c, len_indiv_c)
