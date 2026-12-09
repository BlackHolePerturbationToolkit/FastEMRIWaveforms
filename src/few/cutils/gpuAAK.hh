#ifndef __GPU_AAK_HH__
#define __GPU_AAK_HH__

#include "global.h"

void get_waveform(cmplx *waveform, double* interp_array,
              double M_phys, double S_phys, double mu, double qS, double phiS, double qK, double phiK, double dist,
              int nmodes, bool mich,
              int init_len, double *h_t, int *knot_boundary_inds,
              double t0, double delta_t, double *t_grid, bool use_custom_t_grid, void *stream);

int aak_gpu_build();

#endif // __GPU_AAK_HH__
