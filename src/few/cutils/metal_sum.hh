#ifndef __FEW_METAL_SUM_HH__
#define __FEW_METAL_SUM_HH__

// Apple Metal implementation of the interpolated time-domain mode sum (see metal_sum.mm).
// The interface is plain C so that it can be called from Cython without Objective-C headers.

#ifdef __cplusplus
extern "C" {
#endif

// Message describing the most recent failure on the calling thread.
const char *few_metal_sum_last_error();

// Create the Metal device, command queue and runtime-compiled pipelines. Returns NULL on failure.
void *few_metal_sum_context_create();

void few_metal_sum_context_destroy(void *context);

// Add the mode sum to `waveform` (n_out complex values stored as (re, im) pairs).
//
// The arguments follow get_waveform in interpolate.hh, restricted to an ungrouped sum (no mode
// grouping):
//   t_knots[n_knots]                               knot times
//   interp_array[4 * n_knots * 2 * num_modes]      amplitude cubic coefficients
//   phase_interp_array[8 * n_knots * 3]            phase spline coefficients
//   ylms[2 * num_modes] (complex)                  plus-m block, then minus-m block
//   mode_inds[4 * num_modes]                       [l..., m..., k..., n...]
//   dense_knot_bounds[n_knots]                     first output sample of each knot interval
// `single_precision` selects single-precision arithmetic after the base phase reduction; otherwise
// the sum is evaluated in double-single (pairs of floats) arithmetic. `time_derivative` sums the
// time derivative of the waveform instead of the waveform. `gpu_seconds`, if not NULL,
// receives the GPU execution time. Returns 0 on success, -1 on failure (see
// few_metal_sum_last_error). Invalid inputs are rejected before anything is added to the waveform.
int few_metal_sum_evaluate(void *context, double *waveform, const double *t_knots, const double *interp_array,
                           const double *phase_interp_array, const double *ylms, const int *mode_inds,
                           const int *dense_knot_bounds, int n_knots, int num_modes, int n_out,
                           int use_custom_t_grid, const double *custom_t_grid, double t0, double delta_t,
                           int single_precision, int time_derivative, double *gpu_seconds);

#ifdef __cplusplus
}
#endif

#endif // __FEW_METAL_SUM_HH__
