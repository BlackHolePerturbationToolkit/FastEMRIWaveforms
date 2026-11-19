#ifndef __AMP_INTERP_KERNELS_HH__
#define __AMP_INTERP_KERNELS_HH__

#include "global.h"

CUDA_KERNEL void interp1D_univariate_fp_bspline(
       double* z, const double* tx1, int nx1,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c);

CUDA_KERNEL void interp1D_mirror_uniform_bspline(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1);

// Not-a-knot uniform B-spline (scipy NdBSpline / RegularGridInterpolator).
// n B-spline coefficients per mode; kx1 = degree (must be odd, e.g. 1, 3, 5).
// Knot vector reconstructed from nx1, x1_min, dx1; len_indiv_c = nx1.
// extrapolate=false (default): clamp x to [x_min, x_max] before evaluation.
// extrapolate=true: use the boundary polynomial piece to extrapolate beyond the domain.
CUDA_KERNEL void interp1D_nak_uniform_bspline(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bool extrapolate);

// Clamped (Hermite BC) uniform B-spline (scipy make_interp_spline with endpoint derivatives).
// n + kx1 - 1 B-spline coefficients per mode; len_indiv_c = nx1 + kx1 - 1.
CUDA_KERNEL void interp1D_clamped_uniform_bspline(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bool extrapolate);

// Not-a-knot uniform B-spline 2D.
// len_indiv_c = nx1 * nx2.
CUDA_KERNEL void interp2D_nak_uniform_bspline(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2,
       bool extrapolate);

// Clamped uniform B-spline 2D.
// len_indiv_c = (nx1+kx1-1) * (nx2+kx2-1).
CUDA_KERNEL void interp2D_clamped_uniform_bspline(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2,
       bool extrapolate);

// Not-a-knot uniform B-spline 3D.
// len_indiv_c = nx1 * nx2 * nx3.
CUDA_KERNEL void interp3D_nak_uniform_bspline(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bool extrapolate);

// Clamped uniform B-spline 3D.
// len_indiv_c = (nx1+kx1-1) * (nx2+kx2-1) * (nx3+kx3-1).
CUDA_KERNEL void interp3D_clamped_uniform_bspline(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bool extrapolate);

CUDA_KERNEL void interp2D_bivariate_fp_bspline(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c);

CUDA_KERNEL void interp2D_mirror_uniform_bspline(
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

CUDA_KERNEL void interp3D_mirror_uniform_bspline(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3);

////////////////////////////
// 4D splines 
////////////////////////////

// This approach should be checked, probably doesn't compile
// not even sure if implementing a relevant double bivariate spline is a worthwhile endeavour
CUDA_KERNEL void interp4D_bivariate_bspline_plus_bivariate_bspline(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       const double* tx3, int nx3, const double* tx4, int nx4,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1,
       const double* x2, int mx2, const double* x3, int mx3,
       const double* x4, int mx4, 
       int num_grids, size_t len_indiv_c);

CUDA_KERNEL void interp4D_quadvariate_fp_bspline(
       double* z, 
       const double* tx1, int nx1, 
       const double* tx2, int nx2,
       const double* tx3, int nx3, 
       const double* tx4, int nx4,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, const double* x1, int mx1,
       const double* x2, int mx2, const double* x3, int mx3,
       const double* x4, int mx4,
       size_t len_indiv_c);

CUDA_KERNEL void interp4D_mirror_uniform_bspline(
       double* z, int nx1, int nx2, int nx3, int nx4, 
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3, double x4_min, double dx4);

CUDA_KERNEL void interp4D_nak_uniform_bspline(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4,
       bool extrapolate);

CUDA_KERNEL void interp4D_clamped_uniform_bspline(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4,
       bool extrapolate);

#endif // __AMP_INTERP_KERNELS_HH__