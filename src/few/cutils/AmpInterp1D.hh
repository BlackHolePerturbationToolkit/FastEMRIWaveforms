#ifndef __AMP_INTERP_1D_HH__
#define __AMP_INTERP_1D_HH__

#include "global.h"
#include "splutils.hh"

void interp1D_univariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1,
       double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, const double* x1, int mx1,
       int num_indiv_c, size_t len_indiv_c);

void interp1D_uniform_univariate_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, const double* x1, int mx1,
       int num_indiv_c, size_t len_indiv_c,
       double x1_min, double dx1);

#endif // __AMP_INTERP_1D_HH__