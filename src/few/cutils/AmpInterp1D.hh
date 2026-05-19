#ifndef __AMP_INTERP_1D_HH__
#define __AMP_INTERP_1D_HH__

#include "global.h"

CUDA_CALLABLE_MEMBER
void bspline_evaluation_subroutine_1d(
    double* z,
    const double* c,
    int lx1,
    int kx1,
    const double* wx1);

void interp1D_cubic_wrap(
    double* z, const double* tx1, int nx1, double* c,
    const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
    int kx1, const double* x1, int mx1,
    int num_indiv_c, int len_indiv_c);

#endif // __AMP_INTERP_1D_HH__