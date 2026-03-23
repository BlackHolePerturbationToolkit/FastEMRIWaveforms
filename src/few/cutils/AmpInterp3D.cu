#include "global.h"

#include "AmpInterp2D.hh"
#include "AmpInterp3D.hh"

#define NUM_THREADS 256

CUDA_KERNEL
void interp3D_bicubic_linear(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2,
       const double* tx3, int nx3,
  double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
  int kx1, int kx2, const double* x1, int mx1,
       const double* x2, int mx2, const double* x3, int mx3,
       int num_indiv_c, int len_indiv_c)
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
    CUDA_SYNC_THREADS;

    for (int i = full_loop_start; i < mx1; i += full_loop_inc)
    {
      int x3_lo = 0;
      int x3_hi = 0;
      double alpha = 0.0;

      if (nx3 > 1)
      {
        double x3_arg = x3[i];
        if (x3_arg <= tx3[0])
        {
          x3_lo = 0;
          x3_hi = 1;
          alpha = 0.0;
        }
        else if (x3_arg >= tx3[nx3 - 1])
        {
          x3_lo = nx3 - 2;
          x3_hi = nx3 - 1;
          alpha = 1.0;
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
            alpha = (x3_arg - tx3[x3_lo]) / denom;
          }
          else
          {
            alpha = 0.0;
          }
        }
      }

      int selected_grid = grid_indices[c_i / 2];
      int selected_reim = c_i % 2;
      int full_mode_index = 2 * selected_grid + selected_reim;

      size_t base_lo = (size_t) (x3_lo * total_num_grid_modes + full_mode_index) * (size_t) len_indiv_c;
      size_t base_hi = (size_t) (x3_hi * total_num_grid_modes + full_mode_index) * (size_t) len_indiv_c;

      double z_lo;
      double z_hi;
      fpbisp(
          &z_lo,
            tx1_shared, nx1, tx2_shared, nx2, &c[base_lo],
          kx1, kx2, x1[i], 1,
          x2[i], 1);

      fpbisp(
          &z_hi,
            tx1_shared, nx1, tx2_shared, nx2, &c[base_hi],
          kx1, kx2, x1[i], 1,
          x2[i], 1);

      z[c_i * mx1 + i] = (1.0 - alpha) * z_lo + alpha * z_hi;
    }
  }

  #ifdef __CUDACC__
  #else
  delete[] shared_mem_in;
  #endif
}

void interp3D_bicubic_linear_wrap(
       double* z, const double* tx1, int nx1, const double* tx2, int nx2, 
       const double* tx3, int nx3,
  double* c,
  const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, int kx2, const double* x1, int mx1,
       const double* x2, int mx2, const double* x3, int mx3,
       int num_indiv_c, int len_indiv_c)
{
  if (mx1 != mx2 || mx1 != mx3)
  {
    throw std::invalid_argument("mx1, mx2, and mx3 must all be the same value.");
  }
  if (nx3 < 1)
  {
    throw std::invalid_argument("nx3 must be at least 1.");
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
  auto shared_memory_size = nx1 * sizeof(double) + nx2 * sizeof(double);

  gpuErrchk(cudaFuncSetAttribute(
    interp3D_bicubic_linear,
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    shared_memory_size));

  int num_blocks = std::ceil((mx1 + NUM_THREADS - 1) / NUM_THREADS);
  dim3 grid(num_blocks, num_indiv_c);
  interp3D_bicubic_linear<<<grid, NUM_THREADS, shared_memory_size>>>(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, x1, mx1, x2, mx2, x3, mx3,
    num_indiv_c, len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  #else
  interp3D_bicubic_linear(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, x1, mx1, x2, mx2, x3, mx3,
    num_indiv_c, len_indiv_c
  );
  #endif
}
