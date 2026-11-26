#ifndef __AMP_INTERP_WRAPPERS_HH__
#define __AMP_INTERP_WRAPPERS_HH__

#include "global.h"
#include "AmpInterpKernels.hh"

// Every wrapper takes a `stream` (a cudaStream_t, or 0 for the legacy default stream; ignored by
// the CPU build). On the GPU it launches its kernel on that stream and waits for that stream only,
// so host threads that each use their own stream can share the device.

void interp1D_univariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c, void *stream);

void interp1D_mirror_uniform_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1, void *stream);

void interp2D_bivariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c, void *stream);

void interp2D_mirror_uniform_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, void *stream);

void interp3D_bivariate_bspline_plus_linear_wrap(
    double* z, const double* tx1, int nx1, const double* tx2, int nx2,
    const double* tx3, int nx3, double* c,
    const int* grid_indices, int num_grid_indices,
    int kx1, int kx2, const double* x1, int mx1,
    const double* x2, int mx2, const double* x3, int mx3,
    int total_num_grid_modes, size_t len_indiv_c, void *stream);

void interp3D_trivariate_fp_bspline_wrap(
    double* z, const double* tx1, int nx1, const double* tx2, int nx2, 
    const double* tx3, int nx3, double* c,
    const int* grid_indices, int num_grid_indices,
    int kx1, int kx2, int kx3, const double* x1, int mx1,
    const double* x2, int mx2, const double* x3, int mx3,
    size_t len_indiv_c, void *stream);

void interp4D_quadvariate_fp_bspline_wrap(
      double* z,
      const double* tx1, int nx1, const double* tx2, int nx2,
      const double* tx3, int nx3, const double* tx4, int nx4,
      double* c, const int* grid_indices, int num_grid_indices,
      int kx1, int kx2, int kx3, int kx4,
      const double* x1, int mx1, const double* x2, int mx2,
      const double* x3, int mx3, const double* x4, int mx4,
      size_t len_indiv_c, void *stream);

void interp3D_mirror_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3, void *stream);

void interp4D_mirror_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3, int nx4, 
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4, void *stream);

// Not-a-knot uniform B-spline wrappers (scipy NdBSpline / RegularGridInterpolator).
// len_indiv_c = nx1 [* nx2 [* nx3]]
// extrapolate=false: clamp x to domain; extrapolate=true: extend boundary polynomial.

void interp1D_nak_uniform_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bool extrapolate, void *stream);

void interp2D_nak_uniform_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2,
       bool extrapolate, void *stream);

void interp3D_nak_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bool extrapolate, void *stream);

void interp4D_nak_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4, 
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4,
       bool extrapolate, void *stream);

// Clamped (Hermite BC) uniform B-spline wrappers (scipy make_interp_spline).
// len_indiv_c = (nx1+kx1-1) [* (nx2+kx2-1) [* (nx3+kx3-1)]]

void interp1D_clamped_uniform_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bool extrapolate, void *stream);

void interp2D_clamped_uniform_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2,
       bool extrapolate, void *stream);

void interp3D_clamped_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bool extrapolate, void *stream);

void interp4D_clamped_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4,
       bool extrapolate, void *stream);

int amp_interp_gpu_build();

#endif // __AMP_INTERP_WRAPPERS_HH__
