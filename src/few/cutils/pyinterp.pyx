import numpy as np
cimport numpy as np
from libcpp cimport bool

from few.cutils.wrappers import wrapper, current_stream_ptr

assert sizeof(int) == sizeof(np.int32_t)

cdef extern from "interpolate.hh" nogil:
    ctypedef void* cmplx 'cmplx'
    void interpolate_arrays(double *t_arr, double *interp_array, int ninterps, int length, void *B, void *upper_diag, void *diag, void *lower_diag, bool single_precision, void *stream) except+

    void get_waveform(cmplx *d_waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                    cmplx *d_Ylms, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes, int n_out_array,
                    bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t, bool group_modes, int num_groups, int *group_inds,
                    bool single_precision, bool time_derivative, int dev, void *stream);

    void get_waveform_half(cmplx *d_waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                           cmplx *d_Ylms, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes,
                           bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t,
                           bool time_derivative, int dev, void *stream) except+

    int interpolate_gpu_build()

    void get_fd_bin_ranges(int *bin_start, int *bin_end, double *t_knots, double *phase_interp_array, int *mode_inds,
                           int n_knots, int num_modes, double *f_grid, int n_f, double sign, double t_lo, double t_hi, int dev, void *stream);

    void get_waveform_fd(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                         cmplx *weights, int *mode_inds, int *bin_start, int *bin_end,
                         int n_knots, int num_modes, int n_out_array, double *f_grid, int *mirror_inds,
                         double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, int *group_inds, int polish_steps, double t_lo, double t_hi, bool time_derivative, int dev, void *stream);


cdef size_t _stream():
    # the caller's CuPy stream on the GPU backend; ignored (0) on the CPU backend
    return current_stream_ptr() if interpolate_gpu_build() else 0


def interpolate_arrays_wrap(*args, single_precision=False, **kwargs):
    """Fit not-a-knot cubic splines. With single_precision, B and the diagonals must be float32
    and the fit is computed in single precision; otherwise they must be float64."""

    targs, kwargs = wrapper(*args, **kwargs)

    t_arr, interp_array, ninterps, length, B, upper_diag, diag, lower_diag = targs

    cdef size_t t_arr_in = t_arr
    cdef size_t interp_array_in = interp_array
    cdef size_t B_in = B
    cdef size_t upper_diag_in = upper_diag
    cdef size_t diag_in = diag
    cdef size_t lower_diag_in = lower_diag

    cdef int ninterps_in = ninterps
    cdef int length_in = length
    cdef size_t stream_in = _stream()
    cdef bool single_precision_in = single_precision

    with nogil:
        interpolate_arrays(<double *>t_arr_in, <double *>interp_array_in, ninterps_in, length_in, <void *>B_in, <void *>upper_diag_in, <void *>diag_in, <void *>lower_diag_in, single_precision_in, <void *>stream_in)


def get_waveform_wrap(*args, time_derivative=False, **kwargs):
    """Time-domain mode sum. With ``time_derivative=True``, sums the time derivative of the
    waveform instead (each mode amplitude A replaced by dA/dt - i A dPhi/dt)."""

    targs, kwargs = wrapper(*args, **kwargs)

    (
        d_waveform,
        t_knots,
        interp_array,
        phase_interp_array,
        ylms,
        mode_inds,
        dense_knot_bounds,
        init_len,
        num_teuk_modes,
        n_out_array,
        use_custom_t_grid,
        custom_t_grid,
        t0,
        delta_t,
        group_modes,
        num_groups,
        group_inds,
        single_precision,
        device
    ) = targs

    cdef size_t d_waveform_in = d_waveform
    cdef size_t t_knots_in = t_knots
    cdef size_t interp_array_in = interp_array
    cdef size_t phase_interp_array_in = phase_interp_array
    cdef size_t ylms_in = ylms
    cdef size_t mode_inds_in = mode_inds
    cdef size_t dense_knot_bounds_in = dense_knot_bounds
    cdef size_t custom_t_grid_in = custom_t_grid
    cdef size_t group_inds_in = group_inds

    cdef int init_len_in = init_len
    cdef int num_teuk_modes_in = num_teuk_modes
    cdef int n_out_array_in = n_out_array
    cdef bool use_custom_t_grid_in = use_custom_t_grid
    cdef double t0_in = t0
    cdef double delta_t_in = delta_t
    cdef bool group_modes_in = group_modes
    cdef int num_groups_in = num_groups
    cdef bool single_precision_in = single_precision
    cdef bool time_derivative_in = time_derivative
    cdef int device_in = device
    cdef size_t stream_in = _stream()

    with nogil:
        get_waveform(
            <cmplx *>d_waveform_in,
            <double *>t_knots_in,
            <double *>interp_array_in,
            <double *>phase_interp_array_in,
            <cmplx *>ylms_in,
            <int *>mode_inds_in,
            <int *>dense_knot_bounds_in,
            init_len_in,
            num_teuk_modes_in,
            n_out_array_in,
            use_custom_t_grid_in,
            <double *>custom_t_grid_in,
            t0_in,
            delta_t_in,
            group_modes_in,
            num_groups_in,
            <int *>group_inds_in,
            single_precision_in,
            time_derivative_in,
            device_in,
            <void *>stream_in,
        )


def get_waveform_half_wrap(*args, time_derivative=False, **kwargs):
    """Half-precision (tensor-core) time-domain mode sum; GPU only. The summation plan and scratch
    space are built internally from the mode indices. With ``time_derivative=True``, sums the time
    derivative of the waveform (with the derivative amplitudes in cubic Hermite form)."""

    targs, kwargs = wrapper(*args, **kwargs)

    (
        d_waveform,
        t_knots,
        interp_array,
        phase_interp_array,
        ylms,
        mode_inds,
        dense_knot_bounds,
        init_len,
        num_teuk_modes,
        use_custom_t_grid,
        custom_t_grid,
        t0,
        delta_t,
        device
    ) = targs

    cdef size_t d_waveform_in = d_waveform
    cdef size_t t_knots_in = t_knots
    cdef size_t interp_array_in = interp_array
    cdef size_t phase_interp_array_in = phase_interp_array
    cdef size_t ylms_in = ylms
    cdef size_t mode_inds_in = mode_inds
    cdef size_t dense_knot_bounds_in = dense_knot_bounds
    cdef size_t custom_t_grid_in = custom_t_grid

    cdef int init_len_in = init_len
    cdef int num_teuk_modes_in = num_teuk_modes
    cdef bool use_custom_t_grid_in = use_custom_t_grid
    cdef double t0_in = t0
    cdef double delta_t_in = delta_t
    cdef bool time_derivative_in = time_derivative
    cdef int device_in = device
    cdef size_t stream_in = _stream()

    with nogil:
        get_waveform_half(
            <cmplx *>d_waveform_in,
            <double *>t_knots_in,
            <double *>interp_array_in,
            <double *>phase_interp_array_in,
            <cmplx *>ylms_in,
            <int *>mode_inds_in,
            <int *>dense_knot_bounds_in,
            init_len_in,
            num_teuk_modes_in,
            use_custom_t_grid_in,
            <double *>custom_t_grid_in,
            t0_in,
            delta_t_in,
            time_derivative_in,
            device_in,
            <void *>stream_in,
        )


def get_fd_bin_ranges_wrap(*args, **kwargs):

    targs, kwargs = wrapper(*args, **kwargs)

    (
        bin_start,
        bin_end,
        t_knots,
        phase_interp_array,
        mode_inds,
        n_knots,
        num_modes,
        f_grid,
        n_f,
        sign,
        t_lo,
        t_hi,
        device
    ) = targs

    cdef size_t bin_start_in = bin_start
    cdef size_t bin_end_in = bin_end
    cdef size_t t_knots_in = t_knots
    cdef size_t phase_interp_array_in = phase_interp_array
    cdef size_t mode_inds_in = mode_inds
    cdef size_t f_grid_in = f_grid

    cdef int n_knots_in = n_knots
    cdef int num_modes_in = num_modes
    cdef int n_f_in = n_f
    cdef double sign_in = sign
    cdef double t_lo_in = t_lo
    cdef double t_hi_in = t_hi
    cdef int device_in = device
    cdef size_t stream_in = _stream()

    with nogil:
        get_fd_bin_ranges(
            <int *>bin_start_in,
            <int *>bin_end_in,
            <double *>t_knots_in,
            <double *>phase_interp_array_in,
            <int *>mode_inds_in,
            n_knots_in,
            num_modes_in,
            <double *>f_grid_in,
            n_f_in,
            sign_in,
            t_lo_in,
            t_hi_in,
            device_in,
            <void *>stream_in,
        )


def get_waveform_fd_wrap(*args, time_derivative=False, **kwargs):
    """Frequency-domain (stationary-phase) mode sum. With ``time_derivative=True``, transforms the
    time derivative of the waveform instead (each mode amplitude A replaced by dA/dt - i A dPhi/dt)."""

    targs, kwargs = wrapper(*args, **kwargs)

    (
        waveform,
        t_knots,
        interp_array,
        phase_interp_array,
        weights,
        mode_inds,
        bin_start,
        bin_end,
        n_knots,
        num_modes,
        n_out_array,
        f_grid,
        mirror_inds,
        sign,
        write_conjugate,
        write_mirror,
        group_modes,
        num_groups,
        group_inds,
        polish_steps,
        t_lo,
        t_hi,
        device
    ) = targs

    cdef size_t waveform_in = waveform
    cdef size_t t_knots_in = t_knots
    cdef size_t interp_array_in = interp_array
    cdef size_t phase_interp_array_in = phase_interp_array
    cdef size_t weights_in = weights
    cdef size_t mode_inds_in = mode_inds
    cdef size_t bin_start_in = bin_start
    cdef size_t bin_end_in = bin_end
    cdef size_t f_grid_in = f_grid
    cdef size_t mirror_inds_in = mirror_inds
    cdef size_t group_inds_in = group_inds

    cdef int n_knots_in = n_knots
    cdef int num_modes_in = num_modes
    cdef int n_out_array_in = n_out_array
    cdef double sign_in = sign
    cdef bool write_conjugate_in = write_conjugate
    cdef bool write_mirror_in = write_mirror
    cdef bool group_modes_in = group_modes
    cdef int num_groups_in = num_groups
    cdef int polish_steps_in = polish_steps
    cdef double t_lo_in = t_lo
    cdef double t_hi_in = t_hi
    cdef bool time_derivative_in = time_derivative
    cdef int device_in = device
    cdef size_t stream_in = _stream()

    with nogil:
        get_waveform_fd(
            <cmplx *>waveform_in,
            <double *>t_knots_in,
            <double *>interp_array_in,
            <double *>phase_interp_array_in,
            <cmplx *>weights_in,
            <int *>mode_inds_in,
            <int *>bin_start_in,
            <int *>bin_end_in,
            n_knots_in,
            num_modes_in,
            n_out_array_in,
            <double *>f_grid_in,
            <int *>mirror_inds_in,
            sign_in,
            write_conjugate_in,
            write_mirror_in,
            group_modes_in,
            num_groups_in,
            <int *>group_inds_in,
            polish_steps_in,
            t_lo_in,
            t_hi_in,
            time_derivative_in,
            device_in,
            <void *>stream_in,
        )
