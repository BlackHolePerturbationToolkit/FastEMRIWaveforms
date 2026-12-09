#ifndef __INTERP_H__
#define __INTERP_H__

#include "global.h"

#ifdef __CUDACC__
#include "cusparse.h"

/*
CuSparse error checking
*/
#define ERR_NE(X, Y)                                                                 \
    do                                                                               \
    {                                                                                \
        if ((X) != (Y))                                                              \
        {                                                                            \
            fprintf(stderr, "Error in %s at %s:%d\n", __func__, __FILE__, __LINE__); \
            exit(-1);                                                                \
        }                                                                            \
    } while (0)

#define CUDA_CALL(X) ERR_NE((X), cudaSuccess)
#define CUSPARSE_CALL(X) ERR_NE((X), CUSPARSE_STATUS_SUCCESS)

#endif

// not-a-knot cubic spline fit; B and the diagonals are float scratch if single_precision, else double
void interpolate_arrays(double *t_arr, double *interp_array, int ninterps, int length, void *B, void *upper_diag, void *diag, void *lower_diag, bool single_precision, void *stream);

void get_waveform(cmplx *d_waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                  cmplx *d_Ylms, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes, int n_out_array,
                  bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t, bool group_modes, int num_groups, int *group_inds,
                  bool single_precision, bool time_derivative, int dev, void *stream);

// half-precision (tensor-core) summed TD waveform, GPU only; see the notes above TD_HALF_MT in interpolate.cu
void get_waveform_half(cmplx *d_waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                       cmplx *d_Ylms, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes,
                       bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t, bool time_derivative,
                       int dev, void *stream);

void get_fd_bin_ranges(int *bin_start, int *bin_end, double *t_knots, double *phase_interp_array, int *mode_inds,
                       int n_knots, int num_modes, double *f_grid, int n_f, double sign, double t_lo, double t_hi, int dev, void *stream);

void get_waveform_fd(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                     cmplx *weights, int *mode_inds, int *bin_start, int *bin_end,
                     int n_knots, int num_modes, int n_out_array, double *f_grid, int *mirror_inds,
                     double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, int *group_inds, int polish_steps,
                     double t_lo, double t_hi, bool time_derivative, int dev, void *stream);


int interpolate_gpu_build();

#endif // __INTERP_H__
