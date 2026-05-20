#ifndef __AMP_INTERP_3D_HH__
#define __AMP_INTERP_3D_HH__

#include "global.h"
#include "splutils.hh"

void interp3D_bivariate_bspline_plus_linear_wrap(
    double* z, const double* tx1, int nx1, const double* tx2, int nx2, 
    const double* tx3, int nx3, double* c,
    const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
    int kx1, int kx2, const double* x1, int mx1,
    const double* x2, int mx2, const double* x3, int mx3,
    int num_indiv_c, size_t len_indiv_c);

void interp3D_trivariate_fp_bspline_wrap(
    double* z, const double* tx1, int nx1, const double* tx2, int nx2, 
    const double* tx3, int nx3, double* c,
    const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
    int kx1, int kx2, int kx3, const double* x1, int mx1,
    const double* x2, int mx2, const double* x3, int mx3,
    int num_indiv_c, size_t len_indiv_c);

void interp3D_uniform_trivariate_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       int num_indiv_c, size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3);

#endif // __AMP_INTERP_3D_HH__
