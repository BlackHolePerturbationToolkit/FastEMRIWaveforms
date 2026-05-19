#include "global.h"

#include "AmpInterp1D.hh"
#include "AmpInterp2D.hh"

#define NUM_THREADS 256

FEW_INLINE CUDA_CALLABLE_MEMBER void fpbspl(const double* t, int k, double x, int l, double* h)
{
/*  subroutine fpbspl evaluates the (k+1) non-zero b-splines of
    degree k at t(l) <= x < t(l+1) using the stable recurrence
    relation of de boor and cox. */
  int i, j, li, lj;
  double f;
  double hh[5] = {0};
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

CUDA_CALLABLE_MEMBER
void bspline_evaluation_subroutine_1d(
    double* z,
    const double* c,
    int lx1,
    int kx1,
    const double* wx1)
  {
    int i1;
    int kx1_1 = kx1 + 1;
    double sp = 0.0;

    for (i1 = 0; i1 < kx1_1; i1++) {
      sp += c[lx1 + i1] * wx1[i1];
    }

    *z = sp;
  }

CUDA_CALLABLE_MEMBER
void precompute_domain_idx_and_basis_values_subroutine(
    const double* tx,
    int nx,
    int kx,
    double x,
    int* domain_idx,
    double* basis_values)
{
    int l;
    int kx1 = kx + 1;
    int nkx1 = nx - kx1;
    double arg;
    double tb;
    double te;

    tb = tx[kx1 - 1];
    te = tx[nkx1];
    l = kx1;
    arg = x;
    if (arg < tb)
    {
        arg = tb;
    }
    if (arg > te)
    {
        arg = te;
    }
    while (!(arg < tx[l] || l == nkx1))
    {
        l++;
    }
    fpbspl(tx, kx, arg, l, basis_values);
    *domain_idx = l - kx1;
}

CUDA_KERNEL
void interp1D_cubic(
  double* z, const double* tx1, int nx1,
  const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, const double* x1, int mx1,
       int num_indiv_c, int len_indiv_c)
{
  #ifdef __CUDACC__
  extern __shared__  unsigned char shared_mem[];
  double *shared_mem_in = (double*) shared_mem;
  #else
  double* shared_mem_in = new double[nx1];
  #endif

  double *tx1_shared = &shared_mem_in[0];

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

  for (int c_i = start_block; c_i < num_indiv_c; c_i += block_inc)
  {
    for (int i = start_thread; i < nx1; i += thread_inc)
    {
      tx1_shared[i] = tx1[i];
    }
    CUDA_SYNC_THREADS;

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      int lx1;
      double wx[6] = {0.};

        precompute_domain_idx_and_basis_values_subroutine(
          tx1_shared,
          nx1,
          kx1,
          x1[i],
          &lx1,
          wx);

      double z_i;
      bspline_evaluation_subroutine_1d(
          &z_i,
          &c[c_i * len_indiv_c],
          lx1,
          kx1,
          wx
        );
    
      z[c_i * mx1 + i] = z_i;
    }
  }

  #ifdef __CUDACC__
  #else
  delete[] shared_mem_in;
  #endif
}

void interp1D_cubic_wrap(
    double* z, const double* tx1, int nx1, double* c,
    const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
    int kx1, const double* x1, int mx1,
    int num_indiv_c, int len_indiv_c)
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
    throw std::invalid_argument("total_num_grid_modes must be even (real/imag pairs).");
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
  auto shared_memory_size = nx1 * sizeof(double) + len_indiv_c * sizeof(double);
  auto shared_memory_size = nx1 * sizeof(double);

  gpuErrchk(cudaFuncSetAttribute(
    interp1D_cubic,
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    shared_memory_size));

  int num_blocks = std::ceil((mx1 + NUM_THREADS - 1) / NUM_THREADS);
  dim3 grid(num_blocks, num_indiv_c);
  interp1D_cubic<<<grid, NUM_THREADS, shared_memory_size>>>(
    z,
    tx1, nx1, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, x1, mx1,
    num_indiv_c, len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  #else
  interp1D_cubic(
    z,
    tx1, nx1, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, x1, mx1,
    num_indiv_c, len_indiv_c
  );
  #endif
}

