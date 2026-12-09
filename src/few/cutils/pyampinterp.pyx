import numpy as np
cimport numpy as np
from libcpp.string cimport string
from libc.stddef cimport size_t

from few.cutils.wrappers import pointer_adjust, current_stream_ptr

assert sizeof(int) == sizeof(np.int32_t)

# Every wrapper takes the caller's CUDA stream (CuPy's current stream; ignored by the CPU build),
# launches its kernel on it and waits for that stream only. The calls release the GIL, so host
# threads that each use their own stream can evaluate amplitudes on one GPU concurrently. All
# arguments are converted to C values before the GIL is released.

cdef extern from "AmpInterpWrappers.hh" nogil:
    int amp_interp_gpu_build()

    void interp1D_univariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c, void *stream) except+
    void interp1D_mirror_uniform_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1, void *stream) except+
    void interp1D_nak_uniform_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bint extrapolate, void *stream) except+
    void interp1D_clamped_uniform_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bint extrapolate, void *stream) except+

    void interp2D_bivariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c, void *stream) except+
    void interp2D_mirror_uniform_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, void *stream) except+
    void interp2D_nak_uniform_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2,
       bint extrapolate, void *stream) except+
    void interp2D_clamped_uniform_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2,
       bint extrapolate, void *stream) except+

    void interp3D_bivariate_bspline_plus_linear_wrap(
        double* z, const double* tx1, int nx1, const double* tx2, int nx2,
        const double* tx3, int nx3, double* c,
        const int* grid_indices, int num_grid_indices,
        int kx1, int kx2, const double* x1, int mx1,
        const double* x2, int mx2, const double* x3, int mx3,
        int total_num_grid_modes, size_t len_indiv_c, void *stream) except+
    void interp3D_trivariate_fp_bspline_wrap(
        double* z, const double* tx1, int nx1, const double* tx2, int nx2,
        const double* tx3, int nx3, double* c,
        const int* grid_indices, int num_grid_indices,
        int kx1, int kx2, int kx3, const double* x1, int mx1,
        const double* x2, int mx2, const double* x3, int mx3,
        size_t len_indiv_c, void *stream) except+
    void interp3D_mirror_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       void *stream) except+
    void interp3D_nak_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bint extrapolate, void *stream) except+
    void interp3D_clamped_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bint extrapolate, void *stream) except+

    void interp4D_quadvariate_fp_bspline_wrap(
        double* z,
        const double* tx1, int nx1, const double* tx2, int nx2,
        const double* tx3, int nx3, const double* tx4, int nx4,
        double* c, const int* grid_indices, int num_grid_indices,
        int kx1, int kx2, int kx3, int kx4,
        const double* x1, int mx1, const double* x2, int mx2,
        const double* x3, int mx3, const double* x4, int mx4,
        size_t len_indiv_c, void *stream) except+
    void interp4D_mirror_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       double x4_min, double dx4, void *stream) except+
    void interp4D_nak_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3, double x4_min, double dx4,
       bint extrapolate, void *stream) except+
    void interp4D_clamped_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3, double x4_min, double dx4,
       bint extrapolate, void *stream) except+


cdef size_t _stream():
    # only the GPU build needs it (and only it may import CuPy for it)
    return current_stream_ptr() if amp_interp_gpu_build() else 0


# --- 1D -----------------------------------------------------------------------------------------

@pointer_adjust
def interp1D(z, tx, nx, c, grid_indices, num_grid_indices, kx, x, mx, len_indiv_c):
    cdef size_t z_in = z, c_in = c, tx_in = tx, grid_indices_in = grid_indices, x_in = x
    cdef int nx_in = nx, num_grid_indices_in = num_grid_indices, kx_in = kx, mx_in = mx
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef size_t stream_in = _stream()

    with nogil:
        interp1D_univariate_fp_bspline_wrap(<double*> z_in, <double*> tx_in, nx_in, <double*> c_in,
                <int*> grid_indices_in, num_grid_indices_in,
                kx_in, <double*> x_in, mx_in, len_indiv_c_in, <void*> stream_in)


@pointer_adjust
def interp1D_mirror_uniform(z, nx, c, grid_indices, num_grid_indices, kx, x, mx, len_indiv_c, x_min, dx):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices, x_in = x
    cdef int nx_in = nx, num_grid_indices_in = num_grid_indices, kx_in = kx, mx_in = mx
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x_min_in = x_min, dx_in = dx
    cdef size_t stream_in = _stream()

    with nogil:
        interp1D_mirror_uniform_bspline_wrap(<double*> z_in, nx_in, <double*> c_in,
                <int*> grid_indices_in, num_grid_indices_in,
                kx_in, <double*> x_in, mx_in, len_indiv_c_in,
                x_min_in, dx_in, <void*> stream_in)


@pointer_adjust
def interp1D_nak_uniform(z, nx, c, grid_indices, num_grid_indices, kx, x, mx, len_indiv_c, x_min, dx, extrapolate=False):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices, x_in = x
    cdef int nx_in = nx, num_grid_indices_in = num_grid_indices, kx_in = kx, mx_in = mx
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x_min_in = x_min, dx_in = dx
    cdef bint extrapolate_in = extrapolate
    cdef size_t stream_in = _stream()

    with nogil:
        interp1D_nak_uniform_bspline_wrap(<double*> z_in, nx_in, <double*> c_in,
                <int*> grid_indices_in, num_grid_indices_in,
                kx_in, <double*> x_in, mx_in, len_indiv_c_in,
                x_min_in, dx_in, extrapolate_in, <void*> stream_in)


@pointer_adjust
def interp1D_clamped_uniform(z, nx, c, grid_indices, num_grid_indices, kx, x, mx, len_indiv_c, x_min, dx, extrapolate=False):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices, x_in = x
    cdef int nx_in = nx, num_grid_indices_in = num_grid_indices, kx_in = kx, mx_in = mx
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x_min_in = x_min, dx_in = dx
    cdef bint extrapolate_in = extrapolate
    cdef size_t stream_in = _stream()

    with nogil:
        interp1D_clamped_uniform_bspline_wrap(<double*> z_in, nx_in, <double*> c_in,
                <int*> grid_indices_in, num_grid_indices_in,
                kx_in, <double*> x_in, mx_in, len_indiv_c_in,
                x_min_in, dx_in, extrapolate_in, <void*> stream_in)


# --- 2D -----------------------------------------------------------------------------------------

@pointer_adjust
def interp2D(z, tx, nx, ty, ny, c, grid_indices, num_grid_indices, kx, ky, x, mx, y, my, len_indiv_c):
    cdef size_t z_in = z, c_in = c, tx_in = tx, ty_in = ty, grid_indices_in = grid_indices
    cdef size_t x_in = x, y_in = y
    cdef int nx_in = nx, ny_in = ny, num_grid_indices_in = num_grid_indices
    cdef int kx_in = kx, ky_in = ky, mx_in = mx, my_in = my
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef size_t stream_in = _stream()

    with nogil:
        interp2D_bivariate_fp_bspline_wrap(<double*> z_in, <double*> tx_in, nx_in, <double*> ty_in, ny_in, <double*> c_in,
                <int*> grid_indices_in, num_grid_indices_in,
                kx_in, ky_in, <double*> x_in, mx_in,
                <double*> y_in, my_in, len_indiv_c_in, <void*> stream_in)


@pointer_adjust
def interp2D_mirror_uniform(z, nx1, nx2, c, grid_indices, num_grid_indices, kx1, kx2, x1, mx1, x2, mx2, len_indiv_c, x1_min, dx1, x2_min, dx2):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices, x1_in = x1, x2_in = x2
    cdef int nx1_in = nx1, nx2_in = nx2, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, mx1_in = mx1, mx2_in = mx2
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x1_min_in = x1_min, dx1_in = dx1, x2_min_in = x2_min, dx2_in = dx2
    cdef size_t stream_in = _stream()

    with nogil:
        interp2D_mirror_uniform_bspline_wrap(<double*> z_in, nx1_in, nx2_in,
            <double*> c_in, <int*> grid_indices_in, num_grid_indices_in,
            kx1_in, kx2_in, <double*> x1_in, mx1_in, <double*> x2_in, mx2_in,
            len_indiv_c_in, x1_min_in, dx1_in, x2_min_in, dx2_in, <void*> stream_in)


@pointer_adjust
def interp2D_nak_uniform(z, nx1, nx2, c, grid_indices, num_grid_indices, kx1, kx2, x1, mx1, x2, mx2, len_indiv_c, x1_min, dx1, x2_min, dx2, extrapolate=False):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices, x1_in = x1, x2_in = x2
    cdef int nx1_in = nx1, nx2_in = nx2, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, mx1_in = mx1, mx2_in = mx2
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x1_min_in = x1_min, dx1_in = dx1, x2_min_in = x2_min, dx2_in = dx2
    cdef bint extrapolate_in = extrapolate
    cdef size_t stream_in = _stream()

    with nogil:
        interp2D_nak_uniform_bspline_wrap(<double*> z_in, nx1_in, nx2_in,
            <double*> c_in, <int*> grid_indices_in, num_grid_indices_in,
            kx1_in, kx2_in, <double*> x1_in, mx1_in, <double*> x2_in, mx2_in,
            len_indiv_c_in, x1_min_in, dx1_in, x2_min_in, dx2_in, extrapolate_in, <void*> stream_in)


@pointer_adjust
def interp2D_clamped_uniform(z, nx1, nx2, c, grid_indices, num_grid_indices, kx1, kx2, x1, mx1, x2, mx2, len_indiv_c, x1_min, dx1, x2_min, dx2, extrapolate=False):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices, x1_in = x1, x2_in = x2
    cdef int nx1_in = nx1, nx2_in = nx2, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, mx1_in = mx1, mx2_in = mx2
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x1_min_in = x1_min, dx1_in = dx1, x2_min_in = x2_min, dx2_in = dx2
    cdef bint extrapolate_in = extrapolate
    cdef size_t stream_in = _stream()

    with nogil:
        interp2D_clamped_uniform_bspline_wrap(<double*> z_in, nx1_in, nx2_in,
            <double*> c_in, <int*> grid_indices_in, num_grid_indices_in,
            kx1_in, kx2_in, <double*> x1_in, mx1_in, <double*> x2_in, mx2_in,
            len_indiv_c_in, x1_min_in, dx1_in, x2_min_in, dx2_in, extrapolate_in, <void*> stream_in)


# --- 3D -----------------------------------------------------------------------------------------

@pointer_adjust
def interp3D_bivariate_bspline_plus_linear(z, tx1, nx1, tx2, nx2, tx3, nx3, c, grid_indices, num_grid_indices, kx1, kx2, x1, mx1, x2, mx2, x3, mx3, total_num_grid_modes, len_indiv_c):
    cdef size_t z_in = z, c_in = c, tx1_in = tx1, tx2_in = tx2, tx3_in = tx3
    cdef size_t grid_indices_in = grid_indices, x1_in = x1, x2_in = x2, x3_in = x3
    cdef int nx1_in = nx1, nx2_in = nx2, nx3_in = nx3, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, mx1_in = mx1, mx2_in = mx2, mx3_in = mx3
    cdef int total_num_grid_modes_in = total_num_grid_modes
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef size_t stream_in = _stream()

    with nogil:
        interp3D_bivariate_bspline_plus_linear_wrap(<double*> z_in, <double*> tx1_in, nx1_in, <double*> tx2_in, nx2_in,
                <double*> tx3_in, nx3_in, <double*> c_in,
                <int*> grid_indices_in, num_grid_indices_in,
                kx1_in, kx2_in, <double*> x1_in, mx1_in,
                <double*> x2_in, mx2_in, <double*> x3_in, mx3_in,
                total_num_grid_modes_in, len_indiv_c_in, <void*> stream_in)


@pointer_adjust
def interp3D_trivariate_bspline(z, tx1, nx1, tx2, nx2, tx3, nx3, c, grid_indices, num_grid_indices, kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3, len_indiv_c):
    cdef size_t z_in = z, c_in = c, tx1_in = tx1, tx2_in = tx2, tx3_in = tx3
    cdef size_t grid_indices_in = grid_indices, x1_in = x1, x2_in = x2, x3_in = x3
    cdef int nx1_in = nx1, nx2_in = nx2, nx3_in = nx3, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, kx3_in = kx3, mx1_in = mx1, mx2_in = mx2, mx3_in = mx3
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef size_t stream_in = _stream()

    with nogil:
        interp3D_trivariate_fp_bspline_wrap(<double*> z_in, <double*> tx1_in, nx1_in, <double*> tx2_in, nx2_in,
                <double*> tx3_in, nx3_in, <double*> c_in,
                <int*> grid_indices_in, num_grid_indices_in,
                kx1_in, kx2_in, kx3_in, <double*> x1_in, mx1_in,
                <double*> x2_in, mx2_in, <double*> x3_in, mx3_in, len_indiv_c_in, <void*> stream_in)


@pointer_adjust
def interp3D_mirror_uniform(z, nx1, nx2, nx3, c, grid_indices, num_grid_indices, kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3, len_indiv_c, x1_min, dx1, x2_min, dx2, x3_min, dx3):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices
    cdef size_t x1_in = x1, x2_in = x2, x3_in = x3
    cdef int nx1_in = nx1, nx2_in = nx2, nx3_in = nx3, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, kx3_in = kx3, mx1_in = mx1, mx2_in = mx2, mx3_in = mx3
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x1_min_in = x1_min, dx1_in = dx1, x2_min_in = x2_min, dx2_in = dx2
    cdef double x3_min_in = x3_min, dx3_in = dx3
    cdef size_t stream_in = _stream()

    with nogil:
        interp3D_mirror_uniform_bspline_wrap(<double*> z_in, nx1_in, nx2_in, nx3_in,
                <double*> c_in, <int*> grid_indices_in, num_grid_indices_in,
                kx1_in, kx2_in, kx3_in,
                <double*> x1_in, mx1_in, <double*> x2_in, mx2_in, <double*> x3_in, mx3_in,
                len_indiv_c_in,
                x1_min_in, dx1_in, x2_min_in, dx2_in, x3_min_in, dx3_in, <void*> stream_in)


@pointer_adjust
def interp3D_nak_uniform(z, nx1, nx2, nx3, c, grid_indices, num_grid_indices, kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3, len_indiv_c, x1_min, dx1, x2_min, dx2, x3_min, dx3, extrapolate=False):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices
    cdef size_t x1_in = x1, x2_in = x2, x3_in = x3
    cdef int nx1_in = nx1, nx2_in = nx2, nx3_in = nx3, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, kx3_in = kx3, mx1_in = mx1, mx2_in = mx2, mx3_in = mx3
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x1_min_in = x1_min, dx1_in = dx1, x2_min_in = x2_min, dx2_in = dx2
    cdef double x3_min_in = x3_min, dx3_in = dx3
    cdef bint extrapolate_in = extrapolate
    cdef size_t stream_in = _stream()

    with nogil:
        interp3D_nak_uniform_bspline_wrap(<double*> z_in, nx1_in, nx2_in, nx3_in,
                <double*> c_in, <int*> grid_indices_in, num_grid_indices_in,
                kx1_in, kx2_in, kx3_in,
                <double*> x1_in, mx1_in, <double*> x2_in, mx2_in, <double*> x3_in, mx3_in,
                len_indiv_c_in,
                x1_min_in, dx1_in, x2_min_in, dx2_in, x3_min_in, dx3_in, extrapolate_in,
                <void*> stream_in)


@pointer_adjust
def interp3D_clamped_uniform(z, nx1, nx2, nx3, c, grid_indices, num_grid_indices, kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3, len_indiv_c, x1_min, dx1, x2_min, dx2, x3_min, dx3, extrapolate=False):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices
    cdef size_t x1_in = x1, x2_in = x2, x3_in = x3
    cdef int nx1_in = nx1, nx2_in = nx2, nx3_in = nx3, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, kx3_in = kx3, mx1_in = mx1, mx2_in = mx2, mx3_in = mx3
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x1_min_in = x1_min, dx1_in = dx1, x2_min_in = x2_min, dx2_in = dx2
    cdef double x3_min_in = x3_min, dx3_in = dx3
    cdef bint extrapolate_in = extrapolate
    cdef size_t stream_in = _stream()

    with nogil:
        interp3D_clamped_uniform_bspline_wrap(<double*> z_in, nx1_in, nx2_in, nx3_in,
                <double*> c_in, <int*> grid_indices_in, num_grid_indices_in,
                kx1_in, kx2_in, kx3_in,
                <double*> x1_in, mx1_in, <double*> x2_in, mx2_in, <double*> x3_in, mx3_in,
                len_indiv_c_in,
                x1_min_in, dx1_in, x2_min_in, dx2_in, x3_min_in, dx3_in, extrapolate_in,
                <void*> stream_in)


# --- 4D -----------------------------------------------------------------------------------------

@pointer_adjust
def interp4D_quadvariate_bspline(z, tx1, nx1, tx2, nx2, tx3, nx3, tx4, nx4, c, grid_indices, num_grid_indices,
                                kx1, kx2, kx3, kx4, x1, mx1, x2, mx2, x3, mx3, x4, mx4, len_indiv_c):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices
    cdef size_t tx1_in = tx1, tx2_in = tx2, tx3_in = tx3, tx4_in = tx4
    cdef size_t x1_in = x1, x2_in = x2, x3_in = x3, x4_in = x4
    cdef int nx1_in = nx1, nx2_in = nx2, nx3_in = nx3, nx4_in = nx4, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, kx3_in = kx3, kx4_in = kx4
    cdef int mx1_in = mx1, mx2_in = mx2, mx3_in = mx3, mx4_in = mx4
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef size_t stream_in = _stream()

    with nogil:
        interp4D_quadvariate_fp_bspline_wrap(<double*> z_in,
                <double*> tx1_in, nx1_in, <double*> tx2_in, nx2_in,
                <double*> tx3_in, nx3_in, <double*> tx4_in, nx4_in, <double*> c_in,
                <int*> grid_indices_in, num_grid_indices_in,
                kx1_in, kx2_in, kx3_in, kx4_in,
                <double*> x1_in, mx1_in, <double*> x2_in, mx2_in,
                <double*> x3_in, mx3_in, <double*> x4_in, mx4_in, len_indiv_c_in, <void*> stream_in)


@pointer_adjust
def interp4D_mirror_uniform(z, nx1, nx2, nx3, nx4, c, grid_indices, num_grid_indices, kx1, kx2, kx3, kx4, x1, mx1, x2, mx2, x3, mx3, x4, mx4, len_indiv_c, x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices
    cdef size_t x1_in = x1, x2_in = x2, x3_in = x3, x4_in = x4
    cdef int nx1_in = nx1, nx2_in = nx2, nx3_in = nx3, nx4_in = nx4, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, kx3_in = kx3, kx4_in = kx4
    cdef int mx1_in = mx1, mx2_in = mx2, mx3_in = mx3, mx4_in = mx4
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x1_min_in = x1_min, dx1_in = dx1, x2_min_in = x2_min, dx2_in = dx2
    cdef double x3_min_in = x3_min, dx3_in = dx3, x4_min_in = x4_min, dx4_in = dx4
    cdef size_t stream_in = _stream()

    with nogil:
        interp4D_mirror_uniform_bspline_wrap(<double*> z_in, nx1_in, nx2_in, nx3_in, nx4_in,
                <double*> c_in, <int*> grid_indices_in, num_grid_indices_in,
                kx1_in, kx2_in, kx3_in, kx4_in,
                <double*> x1_in, mx1_in, <double*> x2_in, mx2_in, <double*> x3_in, mx3_in, <double*> x4_in, mx4_in,
                len_indiv_c_in,
                x1_min_in, dx1_in, x2_min_in, dx2_in, x3_min_in, dx3_in, x4_min_in, dx4_in, <void*> stream_in)


@pointer_adjust
def interp4D_nak_uniform(z, nx1, nx2, nx3, nx4, c, grid_indices, num_grid_indices, kx1, kx2, kx3, kx4, x1, mx1, x2, mx2, x3, mx3, x4, mx4, len_indiv_c, x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4, extrapolate=False):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices
    cdef size_t x1_in = x1, x2_in = x2, x3_in = x3, x4_in = x4
    cdef int nx1_in = nx1, nx2_in = nx2, nx3_in = nx3, nx4_in = nx4, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, kx3_in = kx3, kx4_in = kx4
    cdef int mx1_in = mx1, mx2_in = mx2, mx3_in = mx3, mx4_in = mx4
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x1_min_in = x1_min, dx1_in = dx1, x2_min_in = x2_min, dx2_in = dx2
    cdef double x3_min_in = x3_min, dx3_in = dx3, x4_min_in = x4_min, dx4_in = dx4
    cdef bint extrapolate_in = extrapolate
    cdef size_t stream_in = _stream()

    with nogil:
        interp4D_nak_uniform_bspline_wrap(<double*> z_in, nx1_in, nx2_in, nx3_in, nx4_in,
                <double*> c_in, <int*> grid_indices_in, num_grid_indices_in,
                kx1_in, kx2_in, kx3_in, kx4_in,
                <double*> x1_in, mx1_in, <double*> x2_in, mx2_in, <double*> x3_in, mx3_in, <double*> x4_in, mx4_in,
                len_indiv_c_in,
                x1_min_in, dx1_in, x2_min_in, dx2_in, x3_min_in, dx3_in, x4_min_in, dx4_in, extrapolate_in,
                <void*> stream_in)


@pointer_adjust
def interp4D_clamped_uniform(z, nx1, nx2, nx3, nx4, c, grid_indices, num_grid_indices, kx1, kx2, kx3, kx4, x1, mx1, x2, mx2, x3, mx3, x4, mx4, len_indiv_c, x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4, extrapolate=False):
    cdef size_t z_in = z, c_in = c, grid_indices_in = grid_indices
    cdef size_t x1_in = x1, x2_in = x2, x3_in = x3, x4_in = x4
    cdef int nx1_in = nx1, nx2_in = nx2, nx3_in = nx3, nx4_in = nx4, num_grid_indices_in = num_grid_indices
    cdef int kx1_in = kx1, kx2_in = kx2, kx3_in = kx3, kx4_in = kx4
    cdef int mx1_in = mx1, mx2_in = mx2, mx3_in = mx3, mx4_in = mx4
    cdef size_t len_indiv_c_in = len_indiv_c
    cdef double x1_min_in = x1_min, dx1_in = dx1, x2_min_in = x2_min, dx2_in = dx2
    cdef double x3_min_in = x3_min, dx3_in = dx3, x4_min_in = x4_min, dx4_in = dx4
    cdef bint extrapolate_in = extrapolate
    cdef size_t stream_in = _stream()

    with nogil:
        interp4D_clamped_uniform_bspline_wrap(<double*> z_in, nx1_in, nx2_in, nx3_in, nx4_in,
                <double*> c_in, <int*> grid_indices_in, num_grid_indices_in,
                kx1_in, kx2_in, kx3_in, kx4_in,
                <double*> x1_in, mx1_in, <double*> x2_in, mx2_in, <double*> x3_in, mx3_in, <double*> x4_in, mx4_in,
                len_indiv_c_in,
                x1_min_in, dx1_in, x2_min_in, dx2_in, x3_min_in, dx3_in, x4_min_in, dx4_in, extrapolate_in,
                <void*> stream_in)
