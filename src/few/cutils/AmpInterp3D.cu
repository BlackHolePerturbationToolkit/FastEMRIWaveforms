#include "AmpInterp2D.hh"
#include "AmpInterp3D.hh"

#define NUM_THREADS 256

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
    int start_idx1 = (int)floor(cx1 - (kx1 + 1.0) / 2.0);
    int start_idx2 = (int)floor(cx2 - (kx2 + 1.0) / 2.0);
    int start_idx3 = (int)floor(cx3 - (kx3 + 1.0) / 2.0);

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
    double wx1[MAX_WEIGHTS_SIZE], wx2[MAX_WEIGHTS_SIZE], wx3[MAX_WEIGHTS_SIZE];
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
       double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, int kx2, const double* x1, int mx1,
       const double* x2, int mx2, const double* x3, int mx3,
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

void interp3D_bivariate_bspline_plus_linear_wrap(
    double* z, const double* tx1, int nx1, const double* tx2, int nx2, 
    const double* tx3, int nx3, double* c,
    const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
    int kx1, int kx2, const double* x1, int mx1,
    const double* x2, int mx2, const double* x3, int mx3,
  int num_indiv_c, size_t len_indiv_c)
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

  // Layout tracks a 2D FITPACK footprint for dimensions 1 and 2
  int expected_len = (nx1 - kx1 - 1) * (nx2 - kx2 - 1);
  if (len_indiv_c != (size_t)expected_len)
  {
    throw std::invalid_argument("len_indiv_c does not match 2D FITPACK footprint layout requirements ((nx1-kx1-1) * (nx2-kx2-1)).");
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
    interp3D_bivariate_bspline_plus_linear,
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    shared_memory_size));

  int num_blocks = std::ceil((mx1 + NUM_THREADS - 1) / NUM_THREADS);
  dim3 grid(num_blocks, num_indiv_c);
  interp3D_bivariate_bspline_plus_linear<<<grid, NUM_THREADS, shared_memory_size>>>(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, x1, mx1, x2, mx2, x3, mx3,
    num_indiv_c, len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  #else
  interp3D_bivariate_bspline_plus_linear(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, x1, mx1, x2, mx2, x3, mx3,
    num_indiv_c, len_indiv_c
  );
  #endif
}

// ===========================================================================
// EVALUATION METHOD TRIVARIATE FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ===========================================================================

CUDA_KERNEL
void interp3D_trivariate_fp_bspline(
  double* z, const double* tx1, int nx1, const double* tx2, int nx2,
  const double* tx3, int nx3,
  double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
  int kx1, int kx2, int kx3, const double* x1, int mx1,
  const double* x2, int mx2, const double* x3, int mx3,
  int num_indiv_c, size_t len_indiv_c)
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
  // num_indiv_c number of individual modes to compute (must be exactly 2 * num_grid_indices)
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

void interp3D_trivariate_fp_bspline_wrap(
  double* z, const double* tx1, int nx1, const double* tx2, int nx2,
  const double* tx3, int nx3,
  double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
  int kx1, int kx2, int kx3, const double* x1, int mx1,
  const double* x2, int mx2, const double* x3, int mx3,
  int num_indiv_c, size_t len_indiv_c)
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

  // FITPACK layout uses edge-padded knots: (n - k - 1) coefficients per dimension
  int expected_fp_len = (nx1 - kx1 - 1) * (nx2 - kx2 - 1) * (nx3 - kx3 - 1);
  if (len_indiv_c != (size_t)expected_fp_len)
  {
    throw std::invalid_argument("len_indiv_c does not match FITPACK boundary knot layout requirements ((nx-kx-1) product).");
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
  auto shared_memory_size = (nx1 + nx2 + nx3) * sizeof(double);

  gpuErrchk(cudaFuncSetAttribute(
    interp3D_trivariate_fp_bspline,
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    shared_memory_size));

  int num_blocks = std::ceil((mx1 + NUM_THREADS - 1) / NUM_THREADS);
  dim3 grid(num_blocks, num_indiv_c);
  interp3D_trivariate_fp_bspline<<<grid, NUM_THREADS, shared_memory_size>>>(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3,
    num_indiv_c, len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  #else
  interp3D_trivariate_fp_bspline(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3,
    num_indiv_c, len_indiv_c
  );
  #endif
}

// ===========================================================================
// EVALUATION METHOD FOR TRIVARIATE UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE_FILTER STYLE)
// ===========================================================================

CUDA_KERNEL
void interp3D_uniform_trivariate_bspline(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       int num_indiv_c, size_t len_indiv_c,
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

// Wrapper function matching your structural conventions
void interp3D_uniform_trivariate_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices, int total_num_grid_modes,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       int num_indiv_c, size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3)
{
  if (mx1 != mx2 || mx1 != mx3)
  {
    throw std::invalid_argument("mx1, mx2, and mx3 must all be the same value.");
  }
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
  }
  if (num_indiv_c != 2 * num_grid_indices)
  {
    throw std::invalid_argument("num_indiv_c must be exactly 2 * num_grid_indices.");
  }

  // For uniform spline_filter style, coefficients map 1:1 to grid points
  size_t expected_dense_len = (size_t)nx1 * nx2 * nx3;
  if (len_indiv_c != expected_dense_len)
  {
    throw std::invalid_argument("len_indiv_c does not match dense uniform coefficient dimensions (nx1 * nx2 * nx3).");
  }

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_indiv_c);

  // No dynamic shared memory initialization needed
  interp3D_uniform_trivariate_bspline<<<grid, num_threads, 0>>>(
    z, nx1, nx2, nx3, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, kx3,
    x1, mx1, x2, mx2, x3, mx3,
    num_indiv_c, len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  #else
  interp3D_uniform_trivariate_bspline(
    z, nx1, nx2, nx3, c,
    grid_indices, num_grid_indices, total_num_grid_modes,
    kx1, kx2, kx3,
    x1, mx1, x2, mx2, x3, mx3,
    num_indiv_c, len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3
  );
  #endif
}