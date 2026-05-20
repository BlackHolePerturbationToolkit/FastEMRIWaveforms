#include "global.h"
#include "AmpInterp1D.hh"

#define NUM_THREADS 256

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
    int start_idx1 = (int)floor(cx1 - (kx1 + 1.0) / 2.0);

    // 3. Compute fractional offset relative to the START of the window
    double tx1 = cx1 - (start_idx1 + 1);

    // Dynamic register overflow safeguard check
    if (kx1 > MAX_SPLINE_DEGREE) {
        *z = 0.0;
        return;
    }

    double wx1[MAX_WEIGHTS_SIZE];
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
  double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, const double* x1, int mx1,
  int num_indiv_c, size_t len_indiv_c)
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

void interp1D_univariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1,
       double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, const double* x1, int mx1,
  int num_indiv_c, size_t len_indiv_c)
{
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
  }
  if (num_indiv_c != 2 * num_grid_indices)
  {
    throw std::invalid_argument("num_indiv_c must be exactly 2 * num_grid_indices.");
  }
  if (total_num_grid_modes < num_indiv_c)
  {
    throw std::invalid_argument("total_num_grid_modes is too small for selected modes.");
  }
  if (total_num_grid_modes % 2 != 0)
  {
    throw std::invalid_argument("total_num_grid_modes must be even.");
  }

  // Layout validation: 1D FITPACK footprint equals (n - k - 1)
  int expected_fp_len = nx1 - kx1 - 1;
  if (len_indiv_c != (size_t)expected_fp_len)
  {
    throw std::invalid_argument("len_indiv_c does not match 1D FITPACK layout requirements.");
  }

  int total_num_grids = total_num_grid_modes / 2;
  for (int i = 0; i < num_grid_indices; i++)
  {
    if (grid_indices[i] < 0 || grid_indices[i] >= total_num_grids)
    {
      throw std::invalid_argument("grid_indices contains an out-of-bounds entry.");
    }
  }

  #ifdef __CUDACC__
  auto shared_memory_size = nx1 * sizeof(double);
  gpuErrchk(cudaFuncSetAttribute(interp1D_univariate_fp_bspline, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_memory_size));

  int num_blocks = (mx1 + NUM_THREADS - 1) / NUM_THREADS;
  dim3 grid(num_blocks, num_indiv_c);
  interp1D_univariate_fp_bspline<<<grid, NUM_THREADS, shared_memory_size>>>(
    z, tx1, nx1, c, grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, x1, mx1, num_indiv_c, len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  #else
  interp1D_univariate_fp_bspline(
    z, tx1, nx1, c, grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, x1, mx1, num_indiv_c, len_indiv_c
  );
  #endif
}

// ============================================================================
// 2. EVALUATION METHOD FOR UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE_FILTER STYLE)
// ============================================================================

CUDA_KERNEL
void interp1D_uniform_univariate_bspline(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, const double* x1, int mx1,
  int num_indiv_c, size_t len_indiv_c,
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

void interp1D_uniform_univariate_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, const double* x1, int mx1,
  int num_indiv_c, size_t len_indiv_c,
       double x1_min, double dx1)
{
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
  }
  if (num_indiv_c != 2 * num_grid_indices)
  {
    throw std::invalid_argument("num_indiv_c must be exactly 2 * num_grid_indices.");
  }

  // Uniform validation checking: Enforces dense 1:1 footprint for 1D arrays
  size_t expected_dense_len = (size_t)nx1;
  if (len_indiv_c != expected_dense_len)
  {
    throw std::invalid_argument("len_indiv_c does not match dense uniform 1D coefficient dimension (nx1).");
  }

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_indiv_c);

  interp1D_uniform_univariate_bspline<<<grid, num_threads, 0>>>(
    z, nx1, c, grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, x1, mx1, num_indiv_c, len_indiv_c, x1_min, dx1
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  #else
  interp1D_uniform_univariate_bspline(
    z, nx1, c, grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, x1, mx1, num_indiv_c, len_indiv_c, x1_min, dx1
  );
  #endif
}