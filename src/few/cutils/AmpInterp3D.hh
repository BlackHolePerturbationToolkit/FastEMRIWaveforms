#ifndef __AMP_INTERP_3D_HH__
#define __AMP_INTERP_3D_HH__

#include "global.h"

void interp3D_bicubic_linear_wrap(
    double* z, const double* tx1, int nx1, const double* tx2, int nx2, 
    const double* tx3, int nx3, double* c,
    const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
    int kx1, int kx2, const double* x1, int mx1,
    const double* x2, int mx2, const double* x3, int mx3,
    int num_indiv_c, int len_indiv_c);

void interp3D_tricubic_with_ddx3_wrap(
    double* z, const double* tx1, int nx1, const double* tx2, int nx2, 
    const double* tx3, int nx3, double* c, double* c_ddx3,
    const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
    int kx1, int kx2, const double* x1, int mx1,
    const double* x2, int mx2, const double* x3, int mx3,
    int num_indiv_c, int len_indiv_c);

#endif // __AMP_INTERP_3D_HH__
