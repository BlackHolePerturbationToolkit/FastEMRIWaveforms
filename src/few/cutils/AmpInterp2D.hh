#ifndef __AMP_INTERP_2D_HH__
#define __AMP_INTERP_2D_HH__

#include "global.h"
#include "splutils.hh"

void bivariate_bspline_evaluation_subroutine(
    double* z,
    const double* c,
    int nx2,
    int kx1,
    int kx2,
    int lx1,
    int lx2,
    const double* wx1,
    const double* wx2);

void interp2D_bivariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       int num_indiv_c, size_t len_indiv_c);

void interp2D_uniform_bivariate_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       int num_indiv_c, size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2);

#endif // __AMP_INTERP_2D_HH__
