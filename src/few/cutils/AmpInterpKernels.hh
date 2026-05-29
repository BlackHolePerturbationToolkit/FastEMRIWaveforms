#ifndef __AMP_INTERP_KERNELS_HH__
#define __AMP_INTERP_KERNELS_HH__

#include "global.h"

CUDA_KERNEL void interp1D_univariate_fp_bspline(
       double* z, const double* tx1, int nx1,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c);

CUDA_KERNEL void interp1D_uniform_univariate_bspline(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1);

CUDA_KERNEL void interp2D_bivariate_fp_bspline(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c);

CUDA_KERNEL void interp2D_uniform_bivariate_bspline(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2);

CUDA_KERNEL void interp3D_bivariate_bspline_plus_linear(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       const double* tx3, int nx3,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1,
       const double* x2, int mx2, const double* x3, int mx3,
       int num_grids, size_t len_indiv_c);

CUDA_KERNEL void interp3D_trivariate_fp_bspline(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       const double* tx3, int nx3,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, const double* x1, int mx1,
       const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c);

CUDA_KERNEL void interp3D_uniform_trivariate_bspline(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3);

#endif // __AMP_INTERP_KERNELS_HH__