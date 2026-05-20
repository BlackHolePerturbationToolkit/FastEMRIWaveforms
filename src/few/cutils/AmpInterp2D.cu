#include "global.h"
#include "AmpInterp2D.hh"

#define NUM_THREADS 256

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
    int start_idx1 = (int)floor(cx1 - (kx1 + 1.0) / 2.0);
    int start_idx2 = (int)floor(cx2 - (kx2 + 1.0) / 2.0);

    // 3. Compute fractional offsets relative to the START of the window
    double tx1 = cx1 - (start_idx1 + 1);
    double tx2 = cx2 - (start_idx2 + 1);

    // Dynamic register overflow safeguard check
    if (kx1 > MAX_SPLINE_DEGREE || kx2 > MAX_SPLINE_DEGREE) {
        *z = 0.0;
        return;
    }

    double wx1[MAX_WEIGHTS_SIZE], wx2[MAX_WEIGHTS_SIZE];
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
  double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  int num_indiv_c, size_t len_indiv_c)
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

void interp2D_bivariate_fp_bspline_wrap(
  double* z, const double* tx1, int nx1, const double* tx2, int nx2,
  double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  int num_indiv_c, size_t len_indiv_c)
{
  if (mx1 != mx2)
  {
    throw std::invalid_argument("mx1 and mx2 must be the same value.");
  }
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

  // Layout validation: FITPACK layout enforces (n - k - 1) sizing footprints
  int expected_fp_len = (nx1 - kx1 - 1) * (nx2 - kx2 - 1);
  if (len_indiv_c != (size_t)expected_fp_len)
  {
    throw std::invalid_argument("len_indiv_c does not match 2D FITPACK layout requirements.");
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
  auto shared_memory_size = (nx1 + nx2) * sizeof(double);
  gpuErrchk(cudaFuncSetAttribute(interp2D_bivariate_fp_bspline, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_memory_size));

  int num_blocks = (mx1 + NUM_THREADS - 1) / NUM_THREADS;
  dim3 grid(num_blocks, num_indiv_c);
  interp2D_bivariate_fp_bspline<<<grid, NUM_THREADS, shared_memory_size>>>(
    z, tx1, nx1, tx2, nx2, c, grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, x1, mx1, x2, mx2, num_indiv_c, len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  #else
  interp2D_bivariate_fp_bspline(
    z, tx1, nx1, tx2, nx2, c, grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, x1, mx1, x2, mx2, num_indiv_c, len_indiv_c
  );
  #endif
}

// ==============================================================================
// EVALUATION METHOD FOR UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE_FILTER STYLE)
// ==============================================================================

CUDA_KERNEL
void interp2D_uniform_bivariate_bspline(
  double* z, int nx1, int nx2,
  const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  int num_indiv_c, size_t len_indiv_c,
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

void interp2D_uniform_bivariate_bspline_wrap(
  double* z, int nx1, int nx2,
  const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  int num_indiv_c, size_t len_indiv_c,
  double x1_min, double dx1, double x2_min, double dx2)
{
  if (mx1 != mx2)
  {
    throw std::invalid_argument("mx1 and mx2 must be the same value.");
  }
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
  }
  if (num_indiv_c != 2 * num_grid_indices)
  {
    throw std::invalid_argument("num_indiv_c must be exactly 2 * num_grid_indices.");
  }

  // Uniform validation checking: Enforces the clean, dense 1:1 footprint
  size_t expected_dense_len = (size_t)nx1 * nx2;
  if (len_indiv_c != expected_dense_len)
  {
    throw std::invalid_argument("len_indiv_c does not match dense uniform 2D coefficient dimensions (nx1 * nx2).");
  }

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_indiv_c);

  interp2D_uniform_bivariate_bspline<<<grid, num_threads, 0>>>(
    z, nx1, nx2, c, grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, x1, mx1, x2, mx2, num_indiv_c, len_indiv_c,
    x1_min, dx1, x2_min, dx2
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  #else
  interp2D_uniform_bivariate_bspline(
    z, nx1, nx2, c, grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, x1, mx1, x2, mx2, num_indiv_c, len_indiv_c,
    x1_min, dx1, x2_min, dx2
  );
  #endif
}
