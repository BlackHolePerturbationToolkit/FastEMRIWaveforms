import numpy as np
cimport numpy as np
from libcpp cimport bool

from few.cutils.wrappers import wrapper

assert sizeof(int) == sizeof(np.int32_t)

cdef extern from "interpolate.hh":
    ctypedef void* cmplx 'cmplx'
    void interpolate_arrays(double *t_arr, double *interp_array, int ninterps, int length, double *B, double *upper_diag, double *diag, double *lower_diag)

    void get_waveform(cmplx *d_waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                    cmplx *d_Ylms, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes, int n_out_array,
                    bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t, bool group_modes, int num_groups, int *group_inds, int dev);

    void get_waveform_generic_fd(cmplx *waveform,
             double *interp_array, double *phase_interp_t, double *phase_interp_coeffs,
              int *m_arr_in, int *k_arr_in, int *n_arr_in, int num_teuk_modes,
              double delta_t, double *old_time_arr, int init_length, int data_length,
              double *frequencies, int *mode_start_inds, int *mode_end_inds, int num_segments, cmplx *Ylm_all, int zero_index,
              bool include_minus_m, bool separate_modes);

    void get_fd_bin_ranges(int *bin_start, int *bin_end, double *t_knots, double *phase_interp_array, int *mode_inds,
                           int n_knots, int num_modes, double *f_grid, int n_f, double sign, int dev);

    void get_waveform_fd(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                         cmplx *weights, int *mode_inds, int *bin_start, int *bin_end,
                         int n_knots, int num_modes, int n_out_array, double *f_grid, int *mirror_inds,
                         double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, int *group_inds, int polish_steps, int dev);


def interpolate_arrays_wrap(*args, **kwargs):

    targs, kwargs = wrapper(*args, **kwargs)

    t_arr, interp_array, ninterps, length, B, upper_diag, diag, lower_diag = targs

    cdef size_t t_arr_in = t_arr
    cdef size_t interp_array_in = interp_array
    cdef size_t B_in = B
    cdef size_t upper_diag_in = upper_diag
    cdef size_t diag_in = diag
    cdef size_t lower_diag_in = lower_diag

    interpolate_arrays(<double *>t_arr_in, <double *>interp_array_in, ninterps, length, <double *>B_in, <double *>upper_diag_in, <double *>diag_in, <double *>lower_diag_in)


def get_waveform_wrap(*args, **kwargs):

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

    get_waveform(
        <cmplx *>d_waveform_in,
        <double *>t_knots_in,
        <double *>interp_array_in,
        <double *>phase_interp_array_in,
        <cmplx *>ylms_in,
        <int *>mode_inds_in,
        <int *>dense_knot_bounds_in,
        init_len,
        num_teuk_modes,
        n_out_array,
        use_custom_t_grid,
        <double *>custom_t_grid_in,
        t0,
        delta_t,
        group_modes,
        num_groups,
        <int *>group_inds_in,
        device
    )


def get_waveform_generic_fd_wrap(*args, **kwargs):

    targs, kwargs = wrapper(*args, **kwargs)

    (waveform,
             interp_array, phase_interp_t, phase_interp_coeffs,
              m_arr_in, k_arr_in, n_arr_in, num_teuk_modes,
              delta_t, old_time_arr, init_length, data_length,
              frequencies, mode_start_inds, mode_end_inds, num_segments, Ylm_all, zero_index, include_minus_m, separate_modes) = targs

    cdef size_t waveform_in = waveform
    cdef size_t interp_array_in = interp_array
    cdef size_t phase_interp_t_in = phase_interp_t
    cdef size_t phase_interp_coeffs_in = phase_interp_coeffs
    cdef size_t m_arr_in_in = m_arr_in
    cdef size_t k_arr_in_in = k_arr_in
    cdef size_t n_arr_in_in = n_arr_in
    cdef size_t old_time_arr_in = old_time_arr
    cdef size_t frequencies_in = frequencies
    cdef size_t mode_start_inds_in = mode_start_inds
    cdef size_t mode_end_inds_in = mode_end_inds
    cdef size_t Ylm_all_in = Ylm_all

    get_waveform_generic_fd(<cmplx *>waveform_in,
              <double *>interp_array_in,  <double *>phase_interp_t_in, <double *>phase_interp_coeffs_in,
              <int *>m_arr_in_in, <int *>k_arr_in_in, <int *>n_arr_in_in, num_teuk_modes,
              delta_t, <double *>old_time_arr_in, init_length, data_length,
              <double *>frequencies_in, <int *>mode_start_inds_in, <int *>mode_end_inds_in, num_segments,
              <cmplx *>Ylm_all_in, zero_index, include_minus_m, separate_modes)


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
        device
    ) = targs

    cdef size_t bin_start_in = bin_start
    cdef size_t bin_end_in = bin_end
    cdef size_t t_knots_in = t_knots
    cdef size_t phase_interp_array_in = phase_interp_array
    cdef size_t mode_inds_in = mode_inds
    cdef size_t f_grid_in = f_grid

    get_fd_bin_ranges(
        <int *>bin_start_in,
        <int *>bin_end_in,
        <double *>t_knots_in,
        <double *>phase_interp_array_in,
        <int *>mode_inds_in,
        n_knots,
        num_modes,
        <double *>f_grid_in,
        n_f,
        sign,
        device
    )


def get_waveform_fd_wrap(*args, **kwargs):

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

    get_waveform_fd(
        <cmplx *>waveform_in,
        <double *>t_knots_in,
        <double *>interp_array_in,
        <double *>phase_interp_array_in,
        <cmplx *>weights_in,
        <int *>mode_inds_in,
        <int *>bin_start_in,
        <int *>bin_end_in,
        n_knots,
        num_modes,
        n_out_array,
        <double *>f_grid_in,
        <int *>mirror_inds_in,
        sign,
        write_conjugate,
        write_mirror,
        group_modes,
        num_groups,
        <int *>group_inds_in,
        polish_steps,
        device
    )
