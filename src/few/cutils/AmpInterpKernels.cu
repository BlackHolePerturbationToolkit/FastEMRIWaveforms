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
FEW_INLINE CUDA_CALLABLE_MEMBER int compute_full_mode_index_from_ci(const int* grid_indices, int ci)
{
    int selected_grid = grid_indices[ci / 2];
    int selected_reim = ci % 2;
    return 2 * selected_grid + selected_reim;
}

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

  int num_indiv_c = 2 * num_grid_indices;
  for (int c_i = start_block; c_i < num_indiv_c; c_i += block_inc)
  {
    #ifdef __CUDACC__
    for (int i = threadIdx.x; i < nx1; i += blockDim.x) tx1_shared[i] = tx1[i];
    CUDA_SYNC_THREADS;
    #else
    for (int i = 0; i < nx1; ++i) tx1_shared[i] = tx1[i];
    #endif

    int full_mode_index = compute_full_mode_index_from_ci(grid_indices, c_i);
    double* c_mode = compute_mode_ptr_mutable(c, full_mode_index, len_indiv_c);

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
void interp1D_uniform_univariate_bspline(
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

  int num_indiv_c = 2 * num_grid_indices;
  for (int c_i = start_block; c_i < num_indiv_c; c_i += block_inc)
  {
    int full_mode_index = compute_full_mode_index_from_ci(grid_indices, c_i);
    const double* c_mode = compute_mode_ptr(c, full_mode_index, len_indiv_c);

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

  int num_indiv_c = 2 * num_grid_indices;
  for (int c_i = start_block; c_i < num_indiv_c; c_i += block_inc)
  {
  #ifdef __CUDACC__
    for (int i = threadIdx.x; i < nx1; i += blockDim.x) tx1_shared[i] = tx1[i];
    for (int i = threadIdx.x; i < nx2; i += blockDim.x) tx2_shared[i] = tx2[i];
    CUDA_SYNC_THREADS;
  #else
    for (int i = 0; i < nx1; ++i) tx1_shared[i] = tx1[i];
    for (int i = 0; i < nx2; ++i) tx2_shared[i] = tx2[i];
  #endif

    int full_mode_index = compute_full_mode_index_from_ci(grid_indices, c_i);
    double* c_mode = compute_mode_ptr_mutable(c, full_mode_index, len_indiv_c);

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      int lx1, lx2;
      double wx[6] = {0.};
      double wy[6] = {0.};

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
void interp2D_uniform_bivariate_bspline(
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

  int num_indiv_c = 2 * num_grid_indices;
  for (int c_i = start_block; c_i < num_indiv_c; c_i += block_inc)
  {
    int full_mode_index = compute_full_mode_index_from_ci(grid_indices, c_i);
    const double* c_mode = compute_mode_ptr(c, full_mode_index, len_indiv_c);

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
       int num_grids, size_t len_indiv_c)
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
  int num_indiv_c = 2 * num_grid_indices;
  for (int c_i = start_block; c_i < num_indiv_c; c_i += block_inc)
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

      int full_mode_index = compute_full_mode_index_from_ci(grid_indices, c_i);
      int total_num_grid_modes = 2 * num_grids;
      size_t base_lo = (size_t)(x3_lo * total_num_grid_modes + full_mode_index) * len_indiv_c;
      size_t base_hi = (size_t)(x3_hi * total_num_grid_modes + full_mode_index) * len_indiv_c;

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

  int num_indiv_c = 2 * num_grid_indices;
  for (int c_i = start_block; c_i < num_indiv_c; c_i += block_inc)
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
    int selected_grid = grid_indices[c_i / 2];
    int selected_reim = c_i % 2;
    int full_mode_index = 2 * selected_grid + selected_reim;

    size_t mode_base_offset = (size_t)full_mode_index * (size_t) len_indiv_c;
    const double* c_mode = &c[mode_base_offset];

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
void interp3D_uniform_trivariate_bspline(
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

  int num_indiv_c = 2 * num_grid_indices;
  for (int c_i = start_block; c_i < num_indiv_c; c_i += block_inc)
  {
    int selected_grid = grid_indices[c_i / 2];
    int selected_reim = c_i % 2;
    int full_mode_index = 2 * selected_grid + selected_reim;

    size_t mode_base_offset = (size_t)full_mode_index * len_indiv_c;
    const double* c_mode = &c[mode_base_offset];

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