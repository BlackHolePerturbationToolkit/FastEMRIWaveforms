// Precision note (checked on an NVIDIA L40S for 1-4 yr eccentric equatorial inspirals):
//
// These kernels compute in double precision right now. Amplitude interpolation is not 
// currently a bottleneck in time-domain waveform generation: it takes ~1% of the GPU
// time per waveform when the modes are fixed, and at most ~35% when all ~7000 modes are evaluated
// for mode selection (the share is that high only for the cheapest, near-circular systems).
//
//  Float32 arithmetic makes these kernels 2-3x faster (FP64 throughput is low on consumer and
//  workstation GPUs), but adds ~1e-7 point-to-point noise to the amplitudes.
//
// Revisit if the number of modes grows significantly, or if the amplitude evaluation becomes a
// bottleneck (e.g. after other parts of the waveform get faster).

#include "AmpInterpKernels.hh"

#define NUM_THREADS 256
#define MAX_SPLINE_DEGREE 5
#define MAX_WEIGHTS_SIZE (MAX_SPLINE_DEGREE + 1)

// Stable recurrence relation of de Boor and Cox for arbitrary variable knots
FEW_INLINE CUDA_CALLABLE_MEMBER void fpbspl(const double* t, int k, double x, int l, double* h)
{
    int i, j, li, lj;
    double f;
    double hh[MAX_SPLINE_DEGREE] = {0};
    h[0] = 1;
    for (j = 1; j <= k; j++) {
        for (i = 0; i < k; i++) {
            hh[i] = h[i];
        }
        h[0] = 0;
        for (i = 0; i < j; i++) {
            li = l + i;
            lj = li - j;
            f = hh[i] / (t[li] - t[lj]);
            h[i] += f * (t[li] - x);
            h[i + 1] = f * (x - t[lj]);
        }
    }
}

// Cox-De Boor recurrence specialized for uniform grids
FEW_INLINE CUDA_CALLABLE_MEMBER void uniform_weights(double t, int k, double* w)
{
    w[0] = 1.0;
    for (int j = 1; j <= k; j++) {
        double prev = 0.0;
        for (int i = 0; i <= j; i++) {
            double t_left = t + (j - i);
            double t_right = (i + 1) - t;
            double saved = w[i];
            w[i] = (t_left * prev + t_right * saved) / j;
            prev = saved;
        }
    }
}

// Boundary mirror index wrapping for uniform grid execution
FEW_INLINE CUDA_CALLABLE_MEMBER int mirror_boundary(int idx, int max_idx)
{
    if (idx < 0) idx = -idx;
    if (idx >= max_idx) idx = 2 * (max_idx - 1) - idx;
    if (idx < 0) return 0;
    if (idx >= max_idx) return max_idx - 1;
    return idx;
}

// Locates domain knot interval indices and handles boundary clipping for FITPACK evaluations
FEW_INLINE CUDA_CALLABLE_MEMBER void precompute_domain_idx_and_basis_values_subroutine(
    const double* tx, int nx, int kx, double x, int* domain_idx, double* basis_values)
{
    int l;
    int kx1 = kx + 1;
    int nkx1 = nx - kx1;
    double arg = x;
    double tb = tx[kx1 - 1];
    double te = tx[nkx1];

    if (arg < tb) arg = tb;
    if (arg > te) arg = te;

    l = kx1;
    while (!(arg < tx[l] || l == nkx1)) {
        l++;
    }

    fpbspl(tx, kx, arg, l, basis_values);
    *domain_idx = l - kx1;
}

FEW_INLINE CUDA_CALLABLE_MEMBER int floor_int(double x)
{
#ifdef __CUDA_ARCH__
    return __double2int_rd(x);   // GPU: single-instruction floor+cast
#else
    return (int)floor(x);        // CPU: standard math library
#endif
}

// -----------------------------------------------------------------------------
// AmpInterp layout helpers (mode indexing and per-mode pointer arithmetic)
// These are small, AmpInterp-specific helpers; colocating them with other
// spline utilities is convenient and keeps includes minimal.
// -----------------------------------------------------------------------------
FEW_INLINE CUDA_CALLABLE_MEMBER const double* compute_mode_ptr(const double* c, int full_mode_index, size_t len_indiv_c)
{
    return &c[(size_t)full_mode_index * len_indiv_c];
}

FEW_INLINE CUDA_CALLABLE_MEMBER double* compute_mode_ptr_mutable(double* c, int full_mode_index, size_t len_indiv_c)
{
    return &c[(size_t)full_mode_index * len_indiv_c];
}

// ========================================================
// ========================================================
// ========================================================
// 1D WRAPPER FUNCTIONS
// ========================================================
// ========================================================
// ========================================================

CUDA_CALLABLE_MEMBER
void univariate_bspline_evaluation_subroutine(
    double* z,
    const double* c,
    int kx1,
    int lx1,
    const double* wx1)
{
    // Evaluate the 1D spline at the given point using basis function values and coefficients.
    // Arguments:
    // z   : output value of spline at x
    // c   : coefficients array of B-spline
    // kx1 : degree of B-spline
    // lx1 : index of left knot in x direction
    // wx1 : precomputed basis function values

    int i1, kx1_1;
    double sp;

    kx1_1 = kx1 + 1; // degree + 1 gives number of nonzero basis functions

    sp = 0.0;
    int l2 = lx1;
    for (i1 = 0; i1 < kx1_1; i1++) {
        sp += c[l2++] * wx1[i1];
    }
    *z = sp;
}

CUDA_CALLABLE_MEMBER
void uniform_univariate_bspline_evaluation_subroutine(
    double* z, const double* c,
    int nx1, int kx1,
    double x1,
    double x1_min, double dx1)
{
    // 1. Transform coordinate to continuous index space
    double cx1 = (x1 - x1_min) / dx1;

    // 2. Compute left-most neighborhood anchor index
    int start_idx1 = floor_int(cx1 - (kx1 - 1.0) / 2.0);

    // 3. Compute fractional offset relative to the START of the window
    double tx1 = cx1 - (start_idx1 + 1);

    // Dynamic register overflow safeguard check
    if (kx1 > MAX_SPLINE_DEGREE) {
        *z = 0.0;
        return;
    }

    double wx1[MAX_WEIGHTS_SIZE] = {0.};
    uniform_weights(tx1, kx1, wx1);

    double sp = 0.0;

    // 4. Evaluate the (kx1+1) neighborhood loop with boundary mirroring
    for (int i = 0; i <= kx1; i++) {
        int sx1 = mirror_boundary(start_idx1 + i, nx1);
        sp += c[sx1] * wx1[i];
    }
    *z = sp;
}

// ============================================================================
// 1. EVALUATION METHOD FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ============================================================================

CUDA_KERNEL
void interp1D_univariate_fp_bspline(
       double* z, const double* tx1, int nx1,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c)
{
  #ifdef __CUDACC__
  extern __shared__  unsigned char shared_mem[];
  double *tx1_shared = (double*) shared_mem;
  #else
  double* tx1_shared = new double[nx1];
  #endif

  #ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
  #else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
  #endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    #ifdef __CUDACC__
    for (int i = threadIdx.x; i < nx1; i += blockDim.x) tx1_shared[i] = tx1[i];
    CUDA_SYNC_THREADS;
    #else
    for (int i = 0; i < nx1; ++i) tx1_shared[i] = tx1[i];
    #endif

    double* c_mode = compute_mode_ptr_mutable(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      int lx1;
      double wx[MAX_WEIGHTS_SIZE] = {0.};

      precompute_domain_idx_and_basis_values_subroutine(tx1_shared, nx1, kx1, x1[i], &lx1, wx);

      double z_i;
      univariate_bspline_evaluation_subroutine(&z_i, c_mode, kx1, lx1, wx);

      z[c_i * mx1 + i] = z_i;
    }
  }

  #ifndef __CUDACC__
  delete[] tx1_shared;
  #endif
}

// ============================================================================
// 2. EVALUATION METHOD FOR UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE FILTER STYLE)
// ============================================================================

CUDA_KERNEL
void interp1D_mirror_uniform_bspline(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1)
{
  #ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
  #else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
  #endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      uniform_univariate_bspline_evaluation_subroutine(
          &z_i, c_mode, nx1, kx1, x1[i], x1_min, dx1
      );

      z[c_i * mx1 + i] = z_i;
    }
  }
}

// ============================================================================
// HELPERS FOR IMPLICIT UNIFORM KNOT VECTORS (GENERALIZED TO DEGREE k)
// ============================================================================

// Local knot window for fpbspl needs t[l-k .. l+k-1] (2k values); allocate 2k+1.
#define MAX_LOCAL_KNOT_SIZE (2 * MAX_SPLINE_DEGREE + 1)

// Not-a-knot knot vector for n data points and odd degree k
// (n + k + 1 total knots, n B-spline coefficients).
// The first and last (k-1)/2 interior data knots are omitted (not-a-knot condition):
//   t[0..k]     = x_min                         (k+1-fold left clamp)
//   t[k+1..n-1] = x_min + (j-(k+1)/2)*dx       (interior knots x[(k+1)/2]..x[n-(k+3)/2])
//   t[n..n+k]   = x_max                          (k+1-fold right clamp)
FEW_INLINE CUDA_CALLABLE_MEMBER double nak_knot(int j, int n, int k, double x_min, double dx)
{
    if (j <= k) return x_min;
    if (j >= n) return x_min + (n - 1) * dx;
    return x_min + (j - (k + 1) / 2) * dx;
}

// Clamped knot vector for n data points and degree k, with prescribed endpoint derivatives
// (n + 2k total knots, n + k - 1 B-spline coefficients).
// All interior data points appear as single knots:
//   t[0..k]        = x_min
//   t[k+1..n+k-2]  = x_min + (j-k)*dx           (interior knots x[1]..x[n-2])
//   t[n+k-1..n+2k] = x_max
FEW_INLINE CUDA_CALLABLE_MEMBER double clamped_knot(int j, int n, int k, double x_min, double dx)
{
    if (j <= k) return x_min;
    if (j >= n + k - 1) return x_min + (n - 1) * dx;
    return x_min + (j - k) * dx;
}

// Not-a-knot: compute fpbspl interval l and basis weights h[0..k].
// The (k-1)/2 merged boundary intervals each map to one wide B-spline interval.
// extrapolate=false: clamp x to [x_min,x_max] before evaluating the polynomial.
// extrapolate=true : select the boundary interval from the clamped x, but pass the
//                    original x to fpbspl so the boundary polynomial is extrapolated.
FEW_INLINE CUDA_CALLABLE_MEMBER void nak_uniform_compute_l_and_h(
    double x, int nx, int k, double x_min, double dx,
    int* domain_idx, double* h, bool extrapolate)
{
    double x_max = x_min + (nx - 1) * dx;
    double x_eval = x;              // save original for extrapolation
    if (x < x_min) x = x_min;      // clamp for interval selection only
    if (x > x_max) x = x_max;

    double cx = (x - x_min) / dx;
    int j = floor_int(cx);
    if (j >= nx - 1) j = nx - 2;

    int m = (k - 1) / 2;           // knots removed per boundary side
    int l;
    if      (j <= m)           l = k + 1;
    else if (j >= nx - m - 2)  l = nx;
    else                        l = j + m + 2;   // = j + (k+1)/2 + 1

    *domain_idx = l - (k + 1);

    int l_base = l - k;
    double t_local[MAX_LOCAL_KNOT_SIZE];
    for (int i = 0; i < 2 * k + 1; i++) {
        t_local[i] = nak_knot(l_base + i, nx, k, x_min, dx);
    }
    for (int i = 0; i <= k; i++) h[i] = 0.0;
    fpbspl(&t_local[0] - l_base, k, extrapolate ? x_eval : x, l, h);
}

// Clamped (Hermite BC): all interior data points appear as knots, so each
// data interval maps 1-to-1 to a B-spline interval: l = j + k + 1.
FEW_INLINE CUDA_CALLABLE_MEMBER void clamped_uniform_compute_l_and_h(
    double x, int nx, int k, double x_min, double dx,
    int* domain_idx, double* h, bool extrapolate)
{
    double x_max = x_min + (nx - 1) * dx;
    double x_eval = x;              // save original for extrapolation
    if (x < x_min) x = x_min;      // clamp for interval selection only
    if (x > x_max) x = x_max;

    double cx = (x - x_min) / dx;
    int j = floor_int(cx);
    if (j >= nx - 1) j = nx - 2;

    int nkx1 = nx + k - 1;    // total number of coefficients
    int l = j + k + 1;
    if (l > nkx1) l = nkx1;
    *domain_idx = l - (k + 1);

    int l_base = l - k;
    double t_local[MAX_LOCAL_KNOT_SIZE];
    for (int i = 0; i < 2 * k + 1; i++) {
        t_local[i] = clamped_knot(l_base + i, nx, k, x_min, dx);
    }
    for (int i = 0; i <= k; i++) h[i] = 0.0;
    fpbspl(&t_local[0] - l_base, k, extrapolate ? x_eval : x, l, h);
}

// ============================================================================
// 1D EVALUATION SUBROUTINES
// ============================================================================

FEW_INLINE CUDA_CALLABLE_MEMBER void nak_uniform_bspline_evaluation_subroutine(
    double* z, const double* c, int nx, int k, double x, double x_min, double dx,
    bool extrapolate)
{
    int domain_idx;
    double h[MAX_WEIGHTS_SIZE];
    nak_uniform_compute_l_and_h(x, nx, k, x_min, dx, &domain_idx, h, extrapolate);
    double sp = 0.0;
    for (int i = 0; i <= k; i++) sp += c[domain_idx + i] * h[i];
    *z = sp;
}

FEW_INLINE CUDA_CALLABLE_MEMBER void clamped_uniform_bspline_evaluation_subroutine(
    double* z, const double* c, int nx, int k, double x, double x_min, double dx,
    bool extrapolate)
{
    int domain_idx;
    double h[MAX_WEIGHTS_SIZE];
    clamped_uniform_compute_l_and_h(x, nx, k, x_min, dx, &domain_idx, h, extrapolate);
    double sp = 0.0;
    for (int i = 0; i <= k; i++) sp += c[domain_idx + i] * h[i];
    *z = sp;
}

// ============================================================================
// 2D EVALUATION SUBROUTINES
// Coefficient layout: c[i1 * nc2 + i2] where
//   nc2 = nx2          for not-a-knot  (n coefficients per axis)
//   nc2 = nx2 + k2-1   for clamped     (n + k - 1 coefficients per axis)
// ============================================================================

FEW_INLINE CUDA_CALLABLE_MEMBER void nak_uniform_bivariate_bspline_evaluation_subroutine(
    double* z, const double* c,
    int nx1, int nx2, int k1, int k2,
    double x1, double x2,
    double x1_min, double dx1, double x2_min, double dx2,
    bool extrapolate)
{
    int d1, d2;
    double h1[MAX_WEIGHTS_SIZE], h2[MAX_WEIGHTS_SIZE];
    nak_uniform_compute_l_and_h(x1, nx1, k1, x1_min, dx1, &d1, h1, extrapolate);
    nak_uniform_compute_l_and_h(x2, nx2, k2, x2_min, dx2, &d2, h2, extrapolate);

    int nc2 = nx2;
    double sp = 0.0;
    for (int i = 0; i <= k1; i++) {
        double w1 = h1[i];
        int row = (d1 + i) * nc2;
        for (int j = 0; j <= k2; j++) {
            sp += c[row + d2 + j] * w1 * h2[j];
        }
    }
    *z = sp;
}

FEW_INLINE CUDA_CALLABLE_MEMBER void clamped_uniform_bivariate_bspline_evaluation_subroutine(
    double* z, const double* c,
    int nx1, int nx2, int k1, int k2,
    double x1, double x2,
    double x1_min, double dx1, double x2_min, double dx2,
    bool extrapolate)
{
    int d1, d2;
    double h1[MAX_WEIGHTS_SIZE], h2[MAX_WEIGHTS_SIZE];
    clamped_uniform_compute_l_and_h(x1, nx1, k1, x1_min, dx1, &d1, h1, extrapolate);
    clamped_uniform_compute_l_and_h(x2, nx2, k2, x2_min, dx2, &d2, h2, extrapolate);

    int nc2 = nx2 + k2 - 1;
    double sp = 0.0;
    for (int i = 0; i <= k1; i++) {
        double w1 = h1[i];
        int row = (d1 + i) * nc2;
        for (int j = 0; j <= k2; j++) {
            sp += c[row + d2 + j] * w1 * h2[j];
        }
    }
    *z = sp;
}

// ============================================================================
// 3D EVALUATION SUBROUTINES
// Coefficient layout: c[((i1)*nc2 + i2)*nc3 + i3] where
//   nc2/nc3 = nx2/nx3           for not-a-knot
//   nc2/nc3 = nx2/nx3 + k2/k3-1 for clamped
// ============================================================================

FEW_INLINE CUDA_CALLABLE_MEMBER void nak_uniform_trivariate_bspline_evaluation_subroutine(
    double* z, const double* c,
    int nx1, int nx2, int nx3, int k1, int k2, int k3,
    double x1, double x2, double x3,
    double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
    bool extrapolate)
{
    int d1, d2, d3;
    double h1[MAX_WEIGHTS_SIZE], h2[MAX_WEIGHTS_SIZE], h3[MAX_WEIGHTS_SIZE];
    nak_uniform_compute_l_and_h(x1, nx1, k1, x1_min, dx1, &d1, h1, extrapolate);
    nak_uniform_compute_l_and_h(x2, nx2, k2, x2_min, dx2, &d2, h2, extrapolate);
    nak_uniform_compute_l_and_h(x3, nx3, k3, x3_min, dx3, &d3, h3, extrapolate);

    int nc2 = nx2, nc3 = nx3;
    double sp = 0.0;
    for (int i = 0; i <= k1; i++) {
        double w1 = h1[i];
        size_t slice = (size_t)(d1 + i) * nc2;
        for (int j = 0; j <= k2; j++) {
            double w2 = w1 * h2[j];
            size_t row = (slice + d2 + j) * nc3;
            for (int kk = 0; kk <= k3; kk++) {
                sp += c[row + d3 + kk] * w2 * h3[kk];
            }
        }
    }
    *z = sp;
}

FEW_INLINE CUDA_CALLABLE_MEMBER void clamped_uniform_trivariate_bspline_evaluation_subroutine(
    double* z, const double* c,
    int nx1, int nx2, int nx3, int k1, int k2, int k3,
    double x1, double x2, double x3,
    double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
    bool extrapolate)
{
    int d1, d2, d3;
    double h1[MAX_WEIGHTS_SIZE], h2[MAX_WEIGHTS_SIZE], h3[MAX_WEIGHTS_SIZE];
    clamped_uniform_compute_l_and_h(x1, nx1, k1, x1_min, dx1, &d1, h1, extrapolate);
    clamped_uniform_compute_l_and_h(x2, nx2, k2, x2_min, dx2, &d2, h2, extrapolate);
    clamped_uniform_compute_l_and_h(x3, nx3, k3, x3_min, dx3, &d3, h3, extrapolate);

    int nc2 = nx2 + k2 - 1, nc3 = nx3 + k3 - 1;
    double sp = 0.0;
    for (int i = 0; i <= k1; i++) {
        double w1 = h1[i];
        size_t slice = (size_t)(d1 + i) * nc2;
        for (int j = 0; j <= k2; j++) {
            double w2 = w1 * h2[j];
            size_t row = (slice + d2 + j) * nc3;
            for (int kk = 0; kk <= k3; kk++) {
                sp += c[row + d3 + kk] * w2 * h3[kk];
            }
        }
    }
    *z = sp;
}

// ============================================================================
// 4D EVALUATION SUBROUTINES
// Coefficient layout: c[[((i1)*nc2 + i2)*nc3 + i3]*nc4 + i4]where
//   nc_d = nx_d            for not-a-knot
//   nc_d = nx_d + k_d - 1  for clamped
// ============================================================================


FEW_INLINE CUDA_CALLABLE_MEMBER void nak_uniform_quadvariate_bspline_evaluation_subroutine(
    double* z, const double* c,
    int nx1, int nx2, int nx3, int nx4, 
    int k1, int k2, int k3, int k4,
    double x1, double x2, double x3, double x4,
    double x1_min, double dx1, double x2_min, double dx2, 
    double x3_min, double dx3, double x4_min, double dx4,
    bool extrapolate)
{
    int d1, d2, d3, d4;
    double h1[MAX_WEIGHTS_SIZE], h2[MAX_WEIGHTS_SIZE], h3[MAX_WEIGHTS_SIZE], h4[MAX_WEIGHTS_SIZE];
    nak_uniform_compute_l_and_h(x1, nx1, k1, x1_min, dx1, &d1, h1, extrapolate);
    nak_uniform_compute_l_and_h(x2, nx2, k2, x2_min, dx2, &d2, h2, extrapolate);
    nak_uniform_compute_l_and_h(x3, nx3, k3, x3_min, dx3, &d3, h3, extrapolate);
    nak_uniform_compute_l_and_h(x4, nx4, k4, x4_min, dx4, &d4, h4, extrapolate);

    int nc2 = nx2, nc3 = nx3, nc4=nx4;
    double sp = 0.0;
    for (int i = 0; i <= k1; i++) {
        double w1 = h1[i];
        size_t slice = (size_t)(d1 + i) * nc2;
        for (int j = 0; j <= k2; j++) {
            double w2 = w1 * h2[j];
            size_t row = (slice + d2 + j) * nc3;
            for (int kk = 0; kk <= k3; kk++) {
                double w3 = w2 * h3[kk];
                size_t row2 = (row + d3 + kk) * nc4;
                for (int ll = 0; ll <= k4; ll++) {
                    sp += c[row2 + d4 + ll] * w3 * h4[ll];
                }
            }
        }
    }
    *z = sp;
}

FEW_INLINE CUDA_CALLABLE_MEMBER void clamped_uniform_quadvariate_bspline_evaluation_subroutine(
    double* z, const double* c,
    int nx1, int nx2, int nx3, int nx4, int k1, int k2, int k3, int k4,
    double x1, double x2, double x3, double x4,
    double x1_min, double dx1, double x2_min, double dx2, 
    double x3_min, double dx3, double x4_min, double dx4,
    bool extrapolate)
{
    int d1, d2, d3, d4;
    double h1[MAX_WEIGHTS_SIZE], h2[MAX_WEIGHTS_SIZE];
    double h3[MAX_WEIGHTS_SIZE], h4[MAX_WEIGHTS_SIZE];
    clamped_uniform_compute_l_and_h(x1, nx1, k1, x1_min, dx1, &d1, h1, extrapolate);
    clamped_uniform_compute_l_and_h(x2, nx2, k2, x2_min, dx2, &d2, h2, extrapolate);
    clamped_uniform_compute_l_and_h(x3, nx3, k3, x3_min, dx3, &d3, h3, extrapolate);
    clamped_uniform_compute_l_and_h(x4, nx4, k4, x4_min, dx4, &d4, h4, extrapolate);

    int nc2 = nx2 + k2 - 1, nc3 = nx3 + k3 - 1, nc4 = nx4 + k4 - 1;
    double sp = 0.0;
    for (int i = 0; i <= k1; i++) {
        double w1 = h1[i];
        size_t slice = (size_t)(d1 + i) * nc2;
        for (int j = 0; j <= k2; j++) {
            double w2 = w1 * h2[j];
            size_t row = (slice + d2 + j) * nc3;
            for (int kk = 0; kk <= k3; kk++) {
                double w3 = w2 * h3[kk];
                size_t row2 = (row + d3 + kk)* nc4;
                for (int ll = 0; ll <= k4; ll++){
                    sp += c[row2 + d4 + ll] * w3 * h4[ll];
                }
            }
        }
    }
    *z = sp;
}

// ============================================================================
// 3. NOT-A-KNOT UNIFORM B-SPLINE 1D  (scipy NdBSpline / RegularGridInterpolator)
// n B-spline coefficients; kx1 = degree (must be odd); len_indiv_c = nx1.
// ============================================================================

CUDA_KERNEL
void interp1D_nak_uniform_bspline(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bool extrapolate)
{
#ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
#else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
#endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      nak_uniform_bspline_evaluation_subroutine(&z_i, c_mode, nx1, kx1, x1[i], x1_min, dx1, extrapolate);
      z[c_i * mx1 + i] = z_i;
    }
  }
}

// ============================================================================
// 4. CLAMPED UNIFORM B-SPLINE 1D  (scipy make_interp_spline with Hermite BC)
// n + kx1 - 1 B-spline coefficients; len_indiv_c = nx1 + kx1 - 1.
// ============================================================================

CUDA_KERNEL
void interp1D_clamped_uniform_bspline(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bool extrapolate)
{
#ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
#else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
#endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      clamped_uniform_bspline_evaluation_subroutine(&z_i, c_mode, nx1, kx1, x1[i], x1_min, dx1, extrapolate);
      z[c_i * mx1 + i] = z_i;
    }
  }
}

// ========================================================
// ========================================================
// ========================================================
// 2D WRAPPER FUNCTIONS
// ========================================================
// ========================================================
// ========================================================

CUDA_CALLABLE_MEMBER
void bivariate_bspline_evaluation_subroutine(
    double* z,
    const double* c,
    int nx2,
    int kx1,
    int kx2,
    int lx1,
    int lx2,
    const double* wx1,
    const double* wx2)
{
    // Evaluate the spline at the given point using the provided basis function values and coefficients.

    // Arguments:
    // z output value of spline at (x,y)
    // c coefficients array of B-spline
    // nx2 number of coefficients in x2 direction
    // kx1 degree of B-spline in x1 direction
    // kx2 degree of B-spline in x2 direction
    // lx1 index of left knot in x1 direction
    // lx2 index of left knot in x2 direction
    // wx1 precomputed basis function values in x1 direction
    // wx2 precomputed basis function values in x2 direction

    int i1, j1, kx1_1, kx2_1, l, l1, l2, nkx2_1;
    double sp;

    kx1_1 = kx1 + 1; // degree + 1 gives number of nonzero basis functions
    kx2_1 = kx2 + 1; // degree + 1 gives number of nonzero basis functions
    nkx2_1 = nx2 - kx2_1; // stride to move to next row of coefficients

    l1 = lx1 * nkx2_1 + lx2;
    sp = 0;
    for (i1 = 0; i1 < kx1_1; i1++) {
        l2 = l1;
        for (j1 = 0; j1 < kx2_1; j1++) {
                sp += c[l2++] * wx1[i1] * wx2[j1];
        }
        l1 += nkx2_1;
    }
    *z = sp;
}

CUDA_CALLABLE_MEMBER
void uniform_bivariate_bspline_evaluation_subroutine(
    double* z, const double* c,
    int nx1, int nx2, int kx1, int kx2,
    double x1, double x2,
    double x1_min, double dx1, double x2_min, double dx2)
{
    // 1. Transform coordinates to continuous index space
    double cx1 = (x1 - x1_min) / dx1;
    double cx2 = (x2 - x2_min) / dx2;

    // 2. Compute left-most neighborhood anchor indices
    int start_idx1 = floor_int(cx1 - (kx1 - 1.0) / 2.0);
    int start_idx2 = floor_int(cx2 - (kx2 - 1.0) / 2.0);

    // 3. Compute fractional offsets relative to the START of the window
    double tx1 = cx1 - (start_idx1 + 1);
    double tx2 = cx2 - (start_idx2 + 1);

    // Dynamic register overflow safeguard check
    if (kx1 > MAX_SPLINE_DEGREE || kx2 > MAX_SPLINE_DEGREE) {
        *z = 0.0;
        return;
    }

    double wx1[MAX_WEIGHTS_SIZE] = {0.}, wx2[MAX_WEIGHTS_SIZE] = {0.};
    uniform_weights(tx1, kx1, wx1);
    uniform_weights(tx2, kx2, wx2);

    double sp = 0.0;

    // 4. Evaluate the (kx1+1) x (kx2+1) neighborhood
    for (int i = 0; i <= kx1; i++) {
        int sx1 = mirror_boundary(start_idx1 + i, nx1);
        double w1 = wx1[i];
        size_t row_offset = (size_t)sx1 * nx2;

        for (int j = 0; j <= kx2; j++) {
            int sx2 = mirror_boundary(start_idx2 + j, nx2);
            sp += c[row_offset + sx2] * w1 * wx2[j];
        }
    }
    *z = sp;
}

// ========================================================
// EVALUATION METHOD FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ========================================================

CUDA_KERNEL
void interp2D_bivariate_fp_bspline(
  double* z, const double* tx1, int nx1, const double* tx2, int nx2,
  double* c, const int* grid_indices, int num_grid_indices,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  size_t len_indiv_c)
{
  #ifdef __CUDACC__
  extern __shared__  unsigned char shared_mem[];
  double *shared_mem_in = (double*) shared_mem;
  #else
  double* shared_mem_in = new double[nx1 + nx2];
  #endif

  double *tx1_shared = &shared_mem_in[0];
  double *tx2_shared = &shared_mem_in[nx1];

  #ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
  #else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
  #endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
  #ifdef __CUDACC__
    for (int i = threadIdx.x; i < nx1; i += blockDim.x) tx1_shared[i] = tx1[i];
    for (int i = threadIdx.x; i < nx2; i += blockDim.x) tx2_shared[i] = tx2[i];
    CUDA_SYNC_THREADS;
  #else
    for (int i = 0; i < nx1; ++i) tx1_shared[i] = tx1[i];
    for (int i = 0; i < nx2; ++i) tx2_shared[i] = tx2[i];
  #endif

    double* c_mode = compute_mode_ptr_mutable(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      int lx1, lx2;
      double wx[MAX_WEIGHTS_SIZE] = {0.};
      double wy[MAX_WEIGHTS_SIZE] = {0.};

      precompute_domain_idx_and_basis_values_subroutine(tx1_shared, nx1, kx1, x1[i], &lx1, wx);
      precompute_domain_idx_and_basis_values_subroutine(tx2_shared, nx2, kx2, x2[i], &lx2, wy);

      double z_i;
      bivariate_bspline_evaluation_subroutine(&z_i, c_mode, nx2, kx1, kx2, lx1, lx2, wx, wy);

      z[c_i * mx1 + i] = z_i;
    }
  }

  #ifndef __CUDACC__
  delete[] shared_mem_in;
  #endif
}

// ==============================================================================
// EVALUATION METHOD FOR UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE_FILTER STYLE)
// ==============================================================================

CUDA_KERNEL
void interp2D_mirror_uniform_bspline(
  double* z, int nx1, int nx2,
  const double* c, const int* grid_indices, int num_grid_indices,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  size_t len_indiv_c,
  double x1_min, double dx1, double x2_min, double dx2)
{
  #ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
  #else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
  #endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      uniform_bivariate_bspline_evaluation_subroutine(
          &z_i, c_mode, nx1, nx2, kx1, kx2, x1[i], x2[i],
          x1_min, dx1, x2_min, dx2
      );

      z[c_i * mx1 + i] = z_i;
    }
  }
}

// ============================================================================
// 5. NOT-A-KNOT UNIFORM B-SPLINE 2D
// Coefficient layout: c[i1 * nx2 + i2]; len_indiv_c = nx1 * nx2.
// ============================================================================

CUDA_KERNEL
void interp2D_nak_uniform_bspline(
  double* z, int nx1, int nx2,
  const double* c, const int* grid_indices, int num_grid_indices,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  size_t len_indiv_c,
  double x1_min, double dx1, double x2_min, double dx2,
  bool extrapolate)
{
#ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
#else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
#endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      nak_uniform_bivariate_bspline_evaluation_subroutine(
          &z_i, c_mode, nx1, nx2, kx1, kx2,
          x1[i], x2[i], x1_min, dx1, x2_min, dx2, extrapolate);
      z[c_i * mx1 + i] = z_i;
    }
  }
}

// ============================================================================
// 6. CLAMPED UNIFORM B-SPLINE 2D
// Coefficient layout: c[i1 * (nx2+kx2-1) + i2]; len_indiv_c = (nx1+kx1-1)*(nx2+kx2-1).
// ============================================================================

CUDA_KERNEL
void interp2D_clamped_uniform_bspline(
  double* z, int nx1, int nx2,
  const double* c, const int* grid_indices, int num_grid_indices,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  size_t len_indiv_c,
  double x1_min, double dx1, double x2_min, double dx2,
  bool extrapolate)
{
#ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
#else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
#endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      clamped_uniform_bivariate_bspline_evaluation_subroutine(
          &z_i, c_mode, nx1, nx2, kx1, kx2,
          x1[i], x2[i], x1_min, dx1, x2_min, dx2, extrapolate);
      z[c_i * mx1 + i] = z_i;
    }
  }
}

// ========================================================
// ========================================================
// ========================================================
// 3D WRAPPER FUNCTIONS
// ========================================================
// ========================================================
// ========================================================

CUDA_CALLABLE_MEMBER
void trivariate_bspline_evaluation_subroutine(
    double* z,
    const double* c,
    int nx2,
    int nx3,
    int kx1,
    int kx2,
    int kx3,
    int lx1,
    int lx2,
    int lx3,
    const double* wx1,
    const double* wx2,
    const double* wx3)
{
    // Evaluate the spline at the given point using the provided basis function values and coefficients.

    // Arguments:
    // z output value of spline at (x1,x2,x3)
    // c coefficients array of B-spline
    // nx2 number of coefficients in x2 direction
    // nx3 number of coefficients in x3 direction
    // kx1 degree of B-spline in x1 direction
    // kx2 degree of B-spline in x2 direction
    // kx3 degree of B-spline in x3 direction
    // lx1 index of left knot in x1 direction
    // lx2 index of left knot in x2 direction
    // lx3 index of left knot in x3 direction
    // wx1 precomputed basis function values in x1 direction
    // wx2 precomputed basis function values in x2 direction
    // wx3 precomputed basis function values in x3 direction
    int i1, j1, k1, kx1_1, kx2_1, kx3_1, l, l1, l2, l3, nkx2_1, nkx3_1;
    double sp;

    kx1_1 = kx1 + 1; // degree + 1 gives number of nonzero basis functions
    kx2_1 = kx2 + 1; // degree + 1 gives number of nonzero basis functions
    kx3_1 = kx3 + 1; // degree + 1 gives number of nonzero basis functions
    nkx2_1 = nx2 - kx2_1; // stride to move to next row of coefficients
    nkx3_1 = nx3 - kx3_1; // stride to move to next column of coefficients

    l1 = ( lx1 * nkx2_1 + lx2 ) * nkx3_1 + lx3;
    sp = 0;
    for (i1 = 0; i1 < kx1_1; i1++) {
        l2 = l1;
        for (j1 = 0; j1 < kx2_1; j1++) {
        l3 = l2;
        for (k1 = 0; k1 < kx3_1; k1++) {
          sp += c[l3++] * wx1[i1] * wx2[j1] * wx3[k1];
        }
        l2 += nkx3_1;
        }
      l1 += nkx2_1 * nkx3_1;
    }
    *z = sp;
}

// Only supports uniform knots, but allows for arbitrary degree up to 5. Uses mirror boundary conditions for out-of-bounds access.
// To go to higher order, one needs to increase the max size allocated to wx1, wx2, wx3 
CUDA_CALLABLE_MEMBER
void uniform_trivariate_bspline_evaluation_subroutine(
    double* z, // output array
    const double* c, // coefficients
    int nx1, int nx2, int nx3, // number of points in each dimension of interpolated grid
    int kx1, int kx2, int kx3, // order of spline in each dimension
    double x1, double x2, double x3, // input value in each dimension
    double x1_min, double dx1, // minimum x1 and uniform dx1 spacing of interpolated grid
    double x2_min, double dx2, // minimum x2 and uniform dx2 spacing of interpolated grid
    double x3_min, double dx3) // minimum x3 and uniform dx3 spacing of interpolated grid
{
    // 1. Transform coordinates to continuous index space
    double cx1 = (x1 - x1_min) / dx1;
    double cx2 = (x2 - x2_min) / dx2;
    double cx3 = (x3 - x3_min) / dx3;

    // 2. Compute left-most neighborhood anchor indices
    // This formula dynamically aligns the window for both even and odd splines
    int start_idx1 = floor_int(cx1 - (kx1 - 1.0) / 2.0);
    int start_idx2 = floor_int(cx2 - (kx2 - 1.0) / 2.0);
    int start_idx3 = floor_int(cx3 - (kx3 - 1.0) / 2.0);

    // 3. Compute fractional offsets relative to the START of the window
    // Cox-De Boor requires the offset measured from the leftmost tracking node
    double tx1 = cx1 - (start_idx1 + 1);
    double tx2 = cx2 - (start_idx2 + 1);
    double tx3 = cx3 - (start_idx3 + 1);

    // Add a quick device check to protect your stack registers
    if (kx1 > MAX_SPLINE_DEGREE || kx2 > MAX_SPLINE_DEGREE || kx3 > MAX_SPLINE_DEGREE) {
        *z = 0.0;
        return;
    }

    // 3. Compute dynamic weights (up to max supported degree MAX_WEIGHTS_SIZE = MAX_SPLINE_DEGREE + 1)
    double wx1[MAX_WEIGHTS_SIZE] = {0.}, wx2[MAX_WEIGHTS_SIZE] = {0.}, wx3[MAX_WEIGHTS_SIZE] = {0.};
    uniform_weights(tx1, kx1, wx1);
    uniform_weights(tx2, kx2, wx2);
    uniform_weights(tx3, kx3, wx3);

    double sp = 0.0;

    // 4. Evaluate the (kx1+1) x (kx2+1) x (kx3+1) neighborhood
    for (int i = 0; i <= kx1; i++) {
        int sx1 = mirror_boundary(start_idx1 + i, nx1);
        double w1 = wx1[i];

        for (int j = 0; j <= kx2; j++) {
            int sx2 = mirror_boundary(start_idx2 + j, nx2);
            double w2 = wx2[j];
            
            size_t slice_offset = ((size_t)sx1 * nx2 + sx2) * nx3;

            for (int k = 0; k <= kx3; k++) {
                int sx3 = mirror_boundary(start_idx3 + k, nx3);
                double w3 = wx3[k];

                sp += c[slice_offset + sx3] * w1 * w2 * w3;
            }
        }
    }
    *z = sp;
}

// ===========================================================================
// EVALUATION METHOD BIVARIATE + LINEAR FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ===========================================================================

CUDA_KERNEL
void interp3D_bivariate_bspline_plus_linear(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       const double* tx3, int nx3,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1,
       const double* x2, int mx2, const double* x3, int mx3,
       int total_num_grid_modes, size_t len_indiv_c)
{
#ifdef __CUDACC__
  extern __shared__  unsigned char shared_mem[];
  double *shared_mem_in = (double*) shared_mem;
#else
  double* shared_mem_in = new double[nx1 + nx2];
#endif

  double *tx1_shared = &shared_mem_in[0];
  double *tx2_shared = &shared_mem_in[nx1];

#ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;

  int start_thread = threadIdx.x;
  int thread_inc = blockDim.x;

  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
#else
  int start_block = 0;
  int block_inc = 1;

  int start_thread = 0;
  int thread_inc = 1;

  int full_loop_start = 0;
  int full_loop_inc = 1;
#endif
  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
#ifdef __CUDACC__
    for (int i = threadIdx.x; i < nx1; i += blockDim.x) tx1_shared[i] = tx1[i];
    for (int i = threadIdx.x; i < nx2; i += blockDim.x) tx2_shared[i] = tx2[i];
    CUDA_SYNC_THREADS;
#else
    for (int i = 0; i < nx1; ++i) tx1_shared[i] = tx1[i];
    for (int i = 0; i < nx2; ++i) tx2_shared[i] = tx2[i];
#endif

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      int lx1 = 0;
      int lx2 = 0;
      int x3_lo = 0;
      int x3_hi = 0;
      double dx3 = 0.0;
      double wx[MAX_WEIGHTS_SIZE] = {0.};
      double wy[MAX_WEIGHTS_SIZE] = {0.};

      precompute_domain_idx_and_basis_values_subroutine(
          tx1_shared,
          nx1,
          kx1,
          x1[i],
          &lx1,
          wx);

      precompute_domain_idx_and_basis_values_subroutine(
          tx2_shared,
          nx2,
          kx2,
          x2[i],
          &lx2,
          wy);

      if (nx3 > 1)
      {
        double x3_arg = x3[i];
        if (x3_arg <= tx3[0])
        {
          x3_lo = 0;
          x3_hi = 1;
          dx3 = 0.0;
        }
        else if (x3_arg >= tx3[nx3 - 1])
        {
          x3_lo = nx3 - 2;
          x3_hi = nx3 - 1;
          dx3 = 1.0;
        }
        else
        {
          x3_hi = 1;
          while (x3_hi < nx3 && x3_arg > tx3[x3_hi])
          {
            x3_hi++;
          }
          x3_lo = x3_hi - 1;

          double denom = tx3[x3_hi] - tx3[x3_lo];
          if (denom > 0.0)
          {
            dx3 = (x3_arg - tx3[x3_lo]) / denom;
          }
          else
          {
            dx3 = 0.0;
          }
        }
      }

      size_t base_lo = (size_t)(x3_lo * total_num_grid_modes + grid_indices[c_i]) * len_indiv_c;
      size_t base_hi = (size_t)(x3_hi * total_num_grid_modes + grid_indices[c_i]) * len_indiv_c;

      double z_lo;
      double z_hi;
      bivariate_bspline_evaluation_subroutine(
          &z_lo,
          &c[base_lo],
          nx2,
          kx1,
          kx2,
          lx1,
          lx2,
          wx,
          wy);

      bivariate_bspline_evaluation_subroutine(
          &z_hi,
          &c[base_hi],
          nx2,
          kx1,
          kx2,
          lx1,
          lx2,
          wx,
          wy);

      z[c_i * mx1 + i] = (1.0 - dx3) * z_lo + dx3 * z_hi;
    }
  }

#ifdef __CUDACC__
#else
  delete[] shared_mem_in;
#endif
}

// ===========================================================================
// EVALUATION METHOD TRIVARIATE FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ===========================================================================

CUDA_KERNEL
void interp3D_trivariate_fp_bspline(
  double* z, const double* tx1, int nx1, const double* tx2, int nx2,
  const double* tx3, int nx3,
  double* c, const int* grid_indices, int num_grid_indices,
  int kx1, int kx2, int kx3, const double* x1, int mx1,
  const double* x2, int mx2, const double* x3, int mx3,
  size_t len_indiv_c)
{
  // Kernel for constructing a tricubic B-spline interpolant for each of the selected modes and evaluating it at the given points.
  // This uses the FITPACK algorithm for choosing knots, but generalized to 3D
  //
  // Arguments:
  // z output array of interpolated values at points (x1,x2,x3)
  // tx1 array of knot values in x1 direction
  // nx1 number of knots in x1 direction
  // tx2 array of knot values in x2 direction
  // nx2 number of knots in x2 direction
  // tx3 array of knot values in x3 direction
  // nx3 number of knots in x3 direction
  // c array of B-spline coefficients for each mode, stored contiguously by mode
  // grid_indices array of indices of selected grids
  // num_grid_indices number of selected grids
  // total_num_grid_modes total number of modes across all grids
  // kx1 degree of B-spline in x1 direction
  // kx2 degree of B-spline in x2 direction
  // kx3 degree of B-spline in x3 direction
  // x1 array of x1 coordinates of points to evaluate
  // mx1 number of points in x1 direction (must be the same as mx2 and mx3)
  // x2 array of x2 coordinates of points to evaluate
  // mx2 number of points in x2 direction (must be the same as mx1 and mx3)
  // x3 array of x3 coordinates of points to evaluate
  // mx3 number of points in x3 direction (must be the same as mx1 and mx2)
  // len_indiv_c number of coefficients for each individual mode

  #ifdef __CUDACC__
  extern __shared__  unsigned char shared_mem[];
  double *shared_mem_in = (double*) shared_mem;
  #else
  double* shared_mem_in = new double[nx1 + nx2 + nx3];
  #endif

  double *tx1_shared = &shared_mem_in[0];
  double *tx2_shared = &shared_mem_in[nx1];
  double *tx3_shared = &shared_mem_in[nx1 + nx2];

  #ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;

  int start_thread = threadIdx.x;
  int thread_inc = blockDim.x;

  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
  #else
  int start_block = 0;
  int block_inc = 1;

  int start_thread = 0;
  int thread_inc = 1;

  int full_loop_start = 0;
  int full_loop_inc = 1;
  #endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    for (int i = start_thread; i < nx1; i += thread_inc)
    {
      tx1_shared[i] = tx1[i];
    }
    for (int i = start_thread; i < nx2; i += thread_inc)
    {
      tx2_shared[i] = tx2[i];
    }
    for (int i = start_thread; i < nx3; i += thread_inc)
    {
      tx3_shared[i] = tx3[i];
    }
    CUDA_SYNC_THREADS;
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      int lx1;
      int lx2;
      int lx3;
      double wx[MAX_WEIGHTS_SIZE] = {0.};
      double wy[MAX_WEIGHTS_SIZE] = {0.};
      double wz[MAX_WEIGHTS_SIZE] = {0.};

      precompute_domain_idx_and_basis_values_subroutine(
        tx1_shared,
        nx1,
        kx1,
        x1[i],
        &lx1,
        wx);

      precompute_domain_idx_and_basis_values_subroutine(
        tx2_shared,
        nx2,
        kx2,
        x2[i],
        &lx2,
        wy);
      
      precompute_domain_idx_and_basis_values_subroutine(
        tx3_shared,
        nx3,
        kx3,
        x3[i],
        &lx3,
        wz);

      double z_i;
      trivariate_bspline_evaluation_subroutine(
          &z_i,
          c_mode,
          nx2,
          nx3,
          kx1,
          kx2,
          kx3,
          lx1,
          lx2,
          lx3,
          wx,
          wy,
          wz
        );

      z[c_i * mx1 + i] = z_i;
    }
  }

  #ifdef __CUDACC__
  #else
  delete[] shared_mem_in;
  #endif
}

// ===========================================================================
// EVALUATION METHOD FOR TRIVARIATE UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE_FILTER STYLE)
// ===========================================================================

CUDA_KERNEL
void interp3D_mirror_uniform_bspline(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3)
{
  #ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
  #else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
  #endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      uniform_trivariate_bspline_evaluation_subroutine(
          &z_i,
          c_mode,
          nx1, nx2, nx3,
          kx1, kx2, kx3,
          x1[i], x2[i], x3[i],
          x1_min, dx1,
          x2_min, dx2,
          x3_min, dx3
      );

      z[c_i * mx1 + i] = z_i;
    }
  }
}

// ============================================================================
// 7. NOT-A-KNOT UNIFORM B-SPLINE 3D
// Coefficient layout: c[((i1)*nx2 + i2)*nx3 + i3]; len_indiv_c = nx1*nx2*nx3.
// ============================================================================

CUDA_KERNEL
void interp3D_nak_uniform_bspline(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bool extrapolate)
{
#ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
#else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
#endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      nak_uniform_trivariate_bspline_evaluation_subroutine(
          &z_i, c_mode,
          nx1, nx2, nx3, kx1, kx2, kx3,
          x1[i], x2[i], x3[i],
          x1_min, dx1, x2_min, dx2, x3_min, dx3, extrapolate);
      z[c_i * mx1 + i] = z_i;
    }
  }
}

// ============================================================================
// 8. CLAMPED UNIFORM B-SPLINE 3D
// Coefficient layout: c[((i1)*nc2 + i2)*nc3 + i3] where nc_d = nx_d + k_d - 1.
// len_indiv_c = (nx1+kx1-1)*(nx2+kx2-1)*(nx3+kx3-1).
// ============================================================================

CUDA_KERNEL
void interp3D_clamped_uniform_bspline(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bool extrapolate)
{
#ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
#else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
#endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      clamped_uniform_trivariate_bspline_evaluation_subroutine(
          &z_i, c_mode,
          nx1, nx2, nx3, kx1, kx2, kx3,
          x1[i], x2[i], x3[i],
          x1_min, dx1, x2_min, dx2, x3_min, dx3, extrapolate);
      z[c_i * mx1 + i] = z_i;
    }
  }
}


// ============================================================================
// 9. CLAMPED UNIFORM B-SPLINE 4D
// Coefficient layout: c[(((i1)*nc2 + i2)*nc3 + i3)*nc4 + i4] 
// where nc_d = nx_d + k_d - 1.
// len_indiv_c = (nx1+kx1-1)*(nx2+kx2-1)*(nx3+kx3-1)*(nx4+kx4-1).
// ============================================================================

CUDA_KERNEL
void interp4D_clamped_uniform_bspline(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4, 
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4, 
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4, 
       bool extrapolate)
{
#ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
#else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
#endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      clamped_uniform_quadvariate_bspline_evaluation_subroutine(
          &z_i, c_mode,
          nx1, nx2, nx3, nx4, kx1, kx2, kx3, kx4,
          x1[i], x2[i], x3[i], x4[i],
          x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4, extrapolate);
      z[c_i * mx1 + i] = z_i;
    }
  }
}

// ============================================================================
// 10. NOT-A-KNOT UNIFORM B-SPLINE 4D
// Coefficient layout: c[(((i1)*nx2 + i2)*nx3 + i3)*nx4 +i4]
//  len_indiv_c = nx1*nx2*nx3*nx4.
// ============================================================================

CUDA_KERNEL
void interp4D_nak_uniform_bspline(
       double* z, int nx1, int nx2, int nx3, int nx4, 
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4,
       bool extrapolate)
{
#ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
#else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
#endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      nak_uniform_quadvariate_bspline_evaluation_subroutine(
          &z_i, c_mode,
          nx1, nx2, nx3, nx4, kx1, kx2, kx3, kx4,
          x1[i], x2[i], x3[i], x4[i],
          x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4, extrapolate);
      z[c_i * mx1 + i] = z_i;
    }
  }
}


// ================================
// mirror uniform 4D spline
// ================================

// ===========================================================================
// EVALUATION METHOD QUADVARIATE FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ===========================================================================

// Only supports uniform knots, but allows for arbitrary degree up to 5. Uses mirror boundary conditions for out-of-bounds access.
// To go to higher order, one needs to increase the max size allocated to wx1, wx2, wx3, wx4 
CUDA_CALLABLE_MEMBER
void uniform_quadvariate_bspline_evaluation_subroutine(
    double* z, // output array
    const double* c, // coefficients
    int nx1, int nx2, int nx3, int nx4, // number of points in each dimension of interpolated grid
    int kx1, int kx2, int kx3, int kx4, // order of spline in each dimension
    double x1, double x2, double x3, double x4, // input value in each dimension
    double x1_min, double dx1, // minimum x1 and uniform dx1 spacing of interpolated grid
    double x2_min, double dx2, // minimum x2 and uniform dx2 spacing of interpolated grid
    double x3_min, double dx3, // minimum x3 and uniform dx3 spacing of interpolated grid
    double x4_min, double dx4) // minimum x4 and uniform dx4 spacing of interpolated grid
    {
    // 1. Transform coordinates to continuous index space
    double cx1 = (x1 - x1_min) / dx1;
    double cx2 = (x2 - x2_min) / dx2;
    double cx3 = (x3 - x3_min) / dx3;
    double cx4 = (x4 - x4_min) / dx4;

    // 2. Compute left-most neighborhood anchor indices
    // This formula dynamically aligns the window for both even and odd splines
    int start_idx1 = floor_int(cx1 - (kx1 - 1.0) / 2.0);
    int start_idx2 = floor_int(cx2 - (kx2 - 1.0) / 2.0);
    int start_idx3 = floor_int(cx3 - (kx3 - 1.0) / 2.0);
    int start_idx4 = floor_int(cx4 - (kx4 - 1.0) / 2.0);

    // 3. Compute fractional offsets relative to the START of the window
    // Cox-De Boor requires the offset measured from the leftmost tracking node
    double tx1 = cx1 - (start_idx1 + 1);
    double tx2 = cx2 - (start_idx2 + 1);
    double tx3 = cx3 - (start_idx3 + 1);
    double tx4 = cx4 - (start_idx4 + 1);

    // Add a quick device check to protect your stack registers
    if (kx1 > MAX_SPLINE_DEGREE || kx2 > MAX_SPLINE_DEGREE || kx3 > MAX_SPLINE_DEGREE || kx4 > MAX_SPLINE_DEGREE) {
        *z = 0.0;
        return;
    }

    // 3. Compute dynamic weights (up to max supported degree MAX_WEIGHTS_SIZE = MAX_SPLINE_DEGREE + 1)
    double wx1[MAX_WEIGHTS_SIZE] = {0.}, wx2[MAX_WEIGHTS_SIZE] = {0.}, wx3[MAX_WEIGHTS_SIZE] = {0.}, wx4[MAX_WEIGHTS_SIZE] = {0.};
    uniform_weights(tx1, kx1, wx1);
    uniform_weights(tx2, kx2, wx2);
    uniform_weights(tx3, kx3, wx3);
    uniform_weights(tx4, kx4, wx4);

    double sp = 0.0;

    // 4. Evaluate the (kx1+1) x (kx2+1) x (kx3+1) x (kx4+1) neighborhood
    for (int i = 0; i <= kx1; i++) {
        int sx1 = mirror_boundary(start_idx1 + i, nx1);
        double w1 = wx1[i];

        for (int j = 0; j <= kx2; j++) {
            int sx2 = mirror_boundary(start_idx2 + j, nx2);
            double w12 = w1 * wx2[j];
            size_t off12 = (size_t)sx1 * nx2 + sx2;

            for (int k = 0; k <= kx3; k++) {
                int sx3 = mirror_boundary(start_idx3 + k, nx3);
                double w123 = w12 * wx3[k];
                size_t off123 = (off12 * nx3 + sx3) * nx4;

                for (int ll = 0; ll <= kx4; ll++) {
                    int sx4 = mirror_boundary(start_idx4 + ll, nx4);
                    sp += c[off123 + sx4] * w123 * wx4[ll];
                }
            }
        }
      }
    *z = sp;
}

CUDA_CALLABLE_MEMBER
void quadvariate_bspline_evaluation_subroutine(
    double* z,
    const double* c,
    int nx2,
    int nx3,
    int nx4,
    int kx1,
    int kx2,
    int kx3,
    int kx4,
    int lx1,
    int lx2,
    int lx3,
    int lx4,
    const double* wx1,
    const double* wx2,
    const double* wx3,
    const double* wx4
  )
{
    // Evaluate the spline at the given point using the provided basis function values and coefficients.

    // Arguments:
    // z output value of spline at (x1,x2,x3, x4)
    // c coefficients array of B-spline
    // nx2 number of coefficients in x2 direction
    // nx3 number of coefficients in x3 direction
    // nx4 number of coefficients in x4 direction
    // kx1 degree of B-spline in x1 direction
    // kx2 degree of B-spline in x2 direction
    // kx3 degree of B-spline in x3 direction
    // kx4 degree of B-spline in x4 direction
    // lx1 index of left knot in x1 direction
    // lx2 index of left knot in x2 direction
    // lx3 index of left knot in x3 direction
    // lx4 index of left knot in x4 direction
    // wx1 precomputed basis function values in x1 direction
    // wx2 precomputed basis function values in x2 direction
    // wx3 precomputed basis function values in x3 direction
    // wx4 precomputed basis function values in x4 direction
    int i1, j1, k1, kk1, kx1_1, kx2_1, kx3_1, kx4_1, l1, l2, l3, l4, nkx2_1, nkx3_1, nkx4_1;
    double sp;

    kx1_1 = kx1 + 1; // degree + 1 gives number of nonzero basis functions
    kx2_1 = kx2 + 1; // degree + 1 gives number of nonzero basis functions
    kx3_1 = kx3 + 1; // degree + 1 gives number of nonzero basis functions
    kx4_1 = kx4 + 1; // degree + 1 gives number of nonzero basis functions

    nkx2_1 = nx2 - kx2_1; // stride to move to next row of coefficients
    nkx3_1 = nx3 - kx3_1; // stride to move to next column of coefficients
    nkx4_1 = nx4 - kx4_1; // stride to move to next column of coefficients

    l1 = (( lx1 * nkx2_1 + lx2 ) * nkx3_1 + lx3) * nkx4_1 + lx4;
    sp = 0;
    for (i1 = 0; i1 < kx1_1; i1++) {
        l2 = l1;
        for (j1 = 0; j1 < kx2_1; j1++) {
        l3 = l2;
        for (k1 = 0; k1 < kx3_1; k1++) {
          l4= l3;
          for (kk1 = 0; kk1 < kx4_1; kk1++) {
              sp += c[l4++] * wx1[i1] * wx2[j1] * wx3[k1] * wx4[kk1];
          }
          l3 += nkx4_1;
        }
        l2 += nkx3_1* nkx4_1;
        }
      l1 += nkx2_1 * nkx3_1 * nkx4_1;
    }
    *z = sp;
}

CUDA_KERNEL
void interp4D_quadvariate_fp_bspline(
  double* z, 
  const double* tx1, int nx1, const double* tx2, int nx2,
  const double* tx3, int nx3, const double* tx4, int nx4, 
  double* c, const int* grid_indices, int num_grid_indices,
  int kx1, int kx2, int kx3, int kx4,
  const double* x1, int mx1, const double* x2, int mx2, 
  const double* x3, int mx3, const double* x4, int mx4,
  size_t len_indiv_c)
{
  // Kernel for constructing a quadcubic B-spline interpolant for each of the selected modes and evaluating it at the given points.
  // This uses the FITPACK algorithm for choosing knots, but generalized to 4D
  //
  // Arguments:
  // z output array of interpolated values at points (x1,x2,x3,x4)
  // tx1 array of knot values in x1 direction
  // nx1 number of knots in x1 direction
  // tx2 array of knot values in x2 direction
  // nx2 number of knots in x2 direction
  // tx3 array of knot values in x3 direction
  // nx3 number of knots in x3 direction
  // tx4 array of knot values in x4 direction
  // nx4 number of knots in x4 direction
  // c array of B-spline coefficients for each mode, stored contiguously by mode
  // grid_indices array of indices of selected grids
  // num_grid_indices number of selected grids
  // total_num_grid_modes total number of modes across all grids
  // kx1 degree of B-spline in x1 direction
  // kx2 degree of B-spline in x2 direction
  // kx3 degree of B-spline in x3 direction
  // kx4 degree of B-spline in x4 direction
  // x1 array of x1 coordinates of points to evaluate
  // mx1 number of points in x1 direction (must be the same as mx2 and mx3 and mx4)
  // x2 array of x2 coordinates of points to evaluate
  // mx2 number of points in x2 direction (must be the same as mx1 and mx3 and mx4)
  // x3 array of x3 coordinates of points to evaluate
  // mx3 number of points in x3 direction (must be the same as mx1 and mx2 and mx4)
  // x4 array of x4 coordinates of points to evaluate
  // mx4 number of points in x4 direction (must be the same as mx1 and mx2 and mx3)
  // len_indiv_c number of coefficients for each individual mode

  #ifdef __CUDACC__
  extern __shared__  unsigned char shared_mem[];
  double *shared_mem_in = (double*) shared_mem;
  #else
  double* shared_mem_in = new double[nx1 + nx2 + nx3 + nx4];
  #endif

  double *tx1_shared = &shared_mem_in[0];
  double *tx2_shared = &shared_mem_in[nx1];
  double *tx3_shared = &shared_mem_in[nx1 + nx2];
  double *tx4_shared = &shared_mem_in[nx1 + nx2+ nx3];

  #ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;

  int start_thread = threadIdx.x;
  int thread_inc = blockDim.x;

  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
  #else
  int start_block = 0;
  int block_inc = 1;

  int start_thread = 0;
  int thread_inc = 1;

  int full_loop_start = 0;
  int full_loop_inc = 1;
  #endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    for (int i = start_thread; i < nx1; i += thread_inc)
    {
      tx1_shared[i] = tx1[i];
    }
    for (int i = start_thread; i < nx2; i += thread_inc)
    {
      tx2_shared[i] = tx2[i];
    }
    for (int i = start_thread; i < nx3; i += thread_inc)
    {
      tx3_shared[i] = tx3[i];
    }
    for (int i = start_thread; i < nx4; i += thread_inc)
    {
      tx4_shared[i] = tx4[i];
    }
    CUDA_SYNC_THREADS;
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      int lx1;
      int lx2;
      int lx3;
      int lx4;
      double wx[MAX_WEIGHTS_SIZE] = {0.};
      double wy[MAX_WEIGHTS_SIZE] = {0.};
      double wz[MAX_WEIGHTS_SIZE] = {0.};
      double wu[MAX_WEIGHTS_SIZE] = {0.};

      precompute_domain_idx_and_basis_values_subroutine(
        tx1_shared,
        nx1,
        kx1,
        x1[i],
        &lx1,
        wx);

      precompute_domain_idx_and_basis_values_subroutine(
        tx2_shared,
        nx2,
        kx2,
        x2[i],
        &lx2,
        wy);
      
      precompute_domain_idx_and_basis_values_subroutine(
        tx3_shared,
        nx3,
        kx3,
        x3[i],
        &lx3,
        wz);

      precompute_domain_idx_and_basis_values_subroutine(
        tx4_shared,
        nx4,
        kx4,
        x4[i],
        &lx4,
        wu);

      double z_i;
      quadvariate_bspline_evaluation_subroutine(
          &z_i,
          c_mode,
          nx2,
          nx3,
          nx4,
          kx1,
          kx2,
          kx3,
          kx4,
          lx1,
          lx2,
          lx3,
          lx4,
          wx,
          wy,
          wz,
          wu
        );

      z[c_i * mx1 + i] = z_i;
    }
  }

  #ifdef __CUDACC__
  #else
  delete[] shared_mem_in;
  #endif
}

CUDA_KERNEL
void interp4D_mirror_uniform_bspline(
       double* z, int nx1, int nx2, int nx3, int nx4, 
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4, 
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4)
{
  #ifdef __CUDACC__
  int start_block = blockIdx.y;
  int block_inc = gridDim.y;
  int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
  int full_loop_inc = blockDim.x * gridDim.x;
  #else
  int start_block = 0;
  int block_inc = 1;
  int full_loop_start = 0;
  int full_loop_inc = 1;
  #endif

  for (int c_i = start_block; c_i < num_grid_indices; c_i += block_inc)
  {
    const double* c_mode = compute_mode_ptr(c, grid_indices[c_i], len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      double z_i;
      uniform_quadvariate_bspline_evaluation_subroutine(
          &z_i,
          c_mode,
          nx1, nx2, nx3, nx4,
          kx1, kx2, kx3, kx4, 
          x1[i], x2[i], x3[i], x4[i],
          x1_min, dx1,
          x2_min, dx2,
          x3_min, dx3,
          x4_min, dx4
      );

      z[c_i * mx1 + i] = z_i;
    }
  }
}