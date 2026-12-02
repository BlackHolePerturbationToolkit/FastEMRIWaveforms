#include "AmpInterpWrappers.hh"

#ifdef __CUDACC__
#include <mutex>
#endif

#define NUM_THREADS 256

#ifdef __CUDACC__
// Make sure `kernel` may be launched with `bytes` of dynamic shared memory. The limit is only
// ever raised: host threads may launch the same kernel concurrently with different sizes (e.g.
// models with different numbers of knots), and lowering it between another thread's setting and
// that thread's launch would make the launch fail.
template <typename Kernel>
static void raise_dynamic_shared_memory_limit(Kernel kernel, size_t bytes)
{
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  cudaFuncAttributes attributes;
  gpuErrchk(cudaFuncGetAttributes(&attributes, kernel));
  if ((size_t)attributes.maxDynamicSharedSizeBytes < bytes)
  {
    gpuErrchk(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
  }
}
#endif

// ========================================================
// ========================================================
// ========================================================
// 1D WRAPPER FUNCTIONS
// ========================================================
// ========================================================
// ========================================================

// ============================================================================
// 1. EVALUATION METHOD FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ============================================================================

void interp1D_univariate_fp_bspline_wrap(
       double* z, const double* tx1, int nx1,
       double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c, void *stream)
{
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
  }

  // Layout validation: 1D FITPACK footprint equals (n - k - 1)
  int expected_fp_len = nx1 - kx1 - 1;
  if (len_indiv_c != (size_t)expected_fp_len)
  {
    throw std::invalid_argument("len_indiv_c does not match 1D FITPACK layout requirements.");
  }

  #ifdef __CUDACC__
  auto shared_memory_size = nx1 * sizeof(double);
  raise_dynamic_shared_memory_limit(interp1D_univariate_fp_bspline, shared_memory_size);

  int num_blocks = (mx1 + NUM_THREADS - 1) / NUM_THREADS;
  dim3 grid(num_blocks, num_grid_indices);
  interp1D_univariate_fp_bspline<<<grid, NUM_THREADS, shared_memory_size, (cudaStream_t)stream>>>(
    z, tx1, nx1, c, grid_indices, num_grid_indices,
    kx1, x1, mx1, len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp1D_univariate_fp_bspline(
    z, tx1, nx1, c, grid_indices, num_grid_indices,
    kx1, x1, mx1, len_indiv_c
  );
  #endif
}

// ============================================================================
// 2. EVALUATION METHOD FOR UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE FILTER STYLE)
// ============================================================================

void interp1D_mirror_uniform_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1, void *stream)
{
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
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
  dim3 grid(num_blocks, num_grid_indices);

  interp1D_mirror_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, c, grid_indices, num_grid_indices,
    kx1, x1, mx1, len_indiv_c, x1_min, dx1
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp1D_mirror_uniform_bspline(
    z, nx1, c, grid_indices, num_grid_indices,
    kx1, x1, mx1, len_indiv_c, x1_min, dx1
  );
  #endif
}

// ========================================================
// ========================================================
// ========================================================
// 2D WRAPPER FUNCTIONS
// ========================================================
// ========================================================
// ========================================================

// ========================================================
// EVALUATION METHOD FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ========================================================

void interp2D_bivariate_fp_bspline_wrap(
  double* z, const double* tx1, int nx1, const double* tx2, int nx2,
  double* c, const int* grid_indices, int num_grid_indices,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  size_t len_indiv_c, void *stream)
{
  if (mx1 != mx2)
  {
    throw std::invalid_argument("mx1 and mx2 must be the same value.");
  }
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
  }

  // Layout validation: FITPACK layout enforces (n - k - 1) sizing footprints
  int expected_fp_len = (nx1 - kx1 - 1) * (nx2 - kx2 - 1);
  if (len_indiv_c != (size_t)expected_fp_len)
  {
    throw std::invalid_argument("len_indiv_c does not match 2D FITPACK layout requirements.");
  }

  #ifdef __CUDACC__
  auto shared_memory_size = (nx1 + nx2) * sizeof(double);
  raise_dynamic_shared_memory_limit(interp2D_bivariate_fp_bspline, shared_memory_size);

  int num_blocks = (mx1 + NUM_THREADS - 1) / NUM_THREADS;
  dim3 grid(num_blocks, num_grid_indices);
  interp2D_bivariate_fp_bspline<<<grid, NUM_THREADS, shared_memory_size, (cudaStream_t)stream>>>(
    z, tx1, nx1, tx2, nx2, c, grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp2D_bivariate_fp_bspline(
    z, tx1, nx1, tx2, nx2, c, grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, len_indiv_c
  );
  #endif
}

// ==============================================================================
// EVALUATION METHOD FOR UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE_FILTER STYLE)
// ==============================================================================

void interp2D_mirror_uniform_bspline_wrap(
  double* z, int nx1, int nx2,
  const double* c, const int* grid_indices, int num_grid_indices,
  int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
  size_t len_indiv_c,
  double x1_min, double dx1, double x2_min, double dx2, void *stream)
{
  if (mx1 != mx2)
  {
    throw std::invalid_argument("mx1 and mx2 must be the same value.");
  }
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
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
  dim3 grid(num_blocks, num_grid_indices);

  interp2D_mirror_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, nx2, c, grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, len_indiv_c,
    x1_min, dx1, x2_min, dx2
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp2D_mirror_uniform_bspline(
    z, nx1, nx2, c, grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, len_indiv_c,
    x1_min, dx1, x2_min, dx2
  );
  #endif
}

// ========================================================
// ========================================================
// ========================================================
// 3D WRAPPER FUNCTIONS
// ========================================================
// ========================================================
// ========================================================

// ===========================================================================
// EVALUATION METHOD BIVARIATE + LINEAR FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ===========================================================================

void interp3D_bivariate_bspline_plus_linear_wrap(
    double* z, const double* tx1, int nx1, const double* tx2, int nx2,
    const double* tx3, int nx3, double* c,
    const int* grid_indices, int num_grid_indices,
    int kx1, int kx2, const double* x1, int mx1,
    const double* x2, int mx2, const double* x3, int mx3,
    int total_num_grid_modes, size_t len_indiv_c, void *stream)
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

  // Layout tracks a 2D FITPACK footprint for dimensions 1 and 2
  int expected_len = (nx1 - kx1 - 1) * (nx2 - kx2 - 1);
  if (len_indiv_c != (size_t)expected_len)
  {
    throw std::invalid_argument("len_indiv_c does not match 2D FITPACK footprint layout requirements ((nx1-kx1-1) * (nx2-kx2-1)).");
  }

  #ifdef __CUDACC__
  auto shared_memory_size = nx1 * sizeof(double) + nx2 * sizeof(double);

  raise_dynamic_shared_memory_limit(interp3D_bivariate_bspline_plus_linear, shared_memory_size);

  int num_blocks = std::ceil((mx1 + NUM_THREADS - 1) / NUM_THREADS);
  dim3 grid(num_blocks, num_grid_indices);
  interp3D_bivariate_bspline_plus_linear<<<grid, NUM_THREADS, shared_memory_size, (cudaStream_t)stream>>>(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, x3, mx3,
    total_num_grid_modes, len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp3D_bivariate_bspline_plus_linear(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, x3, mx3,
    total_num_grid_modes, len_indiv_c
  );
  #endif
}

// ===========================================================================
// EVALUATION METHOD TRIVARIATE FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ===========================================================================

void interp3D_trivariate_fp_bspline_wrap(
  double* z, const double* tx1, int nx1, const double* tx2, int nx2,
  const double* tx3, int nx3,
  double* c, const int* grid_indices, int num_grid_indices,
  int kx1, int kx2, int kx3, const double* x1, int mx1,
  const double* x2, int mx2, const double* x3, int mx3,
  size_t len_indiv_c, void *stream)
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

  // FITPACK layout uses edge-padded knots: (n - k - 1) coefficients per dimension
  int expected_fp_len = (nx1 - kx1 - 1) * (nx2 - kx2 - 1) * (nx3 - kx3 - 1);
  if (len_indiv_c != (size_t)expected_fp_len)
  {
    throw std::invalid_argument("len_indiv_c does not match FITPACK boundary knot layout requirements ((nx-kx-1) product).");
  }

  #ifdef __CUDACC__
  auto shared_memory_size = (nx1 + nx2 + nx3) * sizeof(double);

  raise_dynamic_shared_memory_limit(interp3D_trivariate_fp_bspline, shared_memory_size);

  int num_blocks = std::ceil((mx1 + NUM_THREADS - 1) / NUM_THREADS);
  dim3 grid(num_blocks, num_grid_indices);
  interp3D_trivariate_fp_bspline<<<grid, NUM_THREADS, shared_memory_size, (cudaStream_t)stream>>>(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices,
    kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3,
    len_indiv_c
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp3D_trivariate_fp_bspline(
    z,
    tx1, nx1, tx2, nx2, tx3, nx3, c,
    grid_indices, num_grid_indices,
    kx1, kx2, kx3, x1, mx1, x2, mx2, x3, mx3,
    len_indiv_c
  );
  #endif
}

// ===========================================================================
// EVALUATION METHOD FOR TRIVARIATE UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE_FILTER STYLE)
// ===========================================================================

// Wrapper function matching your structural conventions
void interp3D_mirror_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3, void *stream)
{
  if (mx1 != mx2 || mx1 != mx3)
  {
    throw std::invalid_argument("mx1, mx2, and mx3 must all be the same value.");
  }
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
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
  dim3 grid(num_blocks, num_grid_indices);

  // No dynamic shared memory initialization needed
  interp3D_mirror_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, nx2, nx3, c,
    grid_indices, num_grid_indices,
    kx1, kx2, kx3,
    x1, mx1, x2, mx2, x3, mx3,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp3D_mirror_uniform_bspline(
    z, nx1, nx2, nx3, c,
    grid_indices, num_grid_indices,
    kx1, kx2, kx3,
    x1, mx1, x2, mx2, x3, mx3,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3
  );
  #endif
}

// ===========================================================================
// EVALUATION METHOD QUADVARIATE FOR FITPACK/VARIABLE-KNOT COEFFICIENTS
// ===========================================================================

void interp4D_quadvariate_fp_bspline_wrap(
    double* z,
    const double* tx1, int nx1, const double* tx2, int nx2,
    const double* tx3, int nx3, const double* tx4, int nx4,
    double* c, const int* grid_indices, int num_grid_indices,
    int kx1, int kx2, int kx3, int kx4,
    const double* x1, int mx1, const double* x2, int mx2,
    const double* x3, int mx3, const double* x4, int mx4,
    size_t len_indiv_c, void *stream)
  {
    if (mx1 != mx2 || mx1 != mx3 || mx1 != mx4)
    {
      throw std::invalid_argument("mx1, mx2, mx3, and mx4 must all be the same value.");
    }
    if (nx3 < 1 || nx4 < 1)
    {
      throw std::invalid_argument("nx3 and nx4 must be at least 1.");
    }
    if (num_grid_indices < 1)
    {
      throw std::invalid_argument("num_grid_indices must be at least 1.");
    }

    // FITPACK layout: (n - k - 1) coefficients per dimension
    int expected_fp_len = (nx1 - kx1 - 1) * (nx2 - kx2 - 1) * (nx3 - kx3 - 1) * (nx4 - kx4 - 1);
    if (len_indiv_c != (size_t)expected_fp_len)
    {
      throw std::invalid_argument("len_indiv_c does not match FITPACK boundary knot layout requirements ((nx-kx-1) product).");
    }

    #ifdef __CUDACC__
    auto shared_memory_size = (nx1 + nx2 + nx3 + nx4) * sizeof(double);

    raise_dynamic_shared_memory_limit(interp4D_quadvariate_fp_bspline, shared_memory_size);

     int num_blocks = std::ceil((mx1 + NUM_THREADS - 1) / NUM_THREADS);
    dim3 grid(num_blocks, num_grid_indices);
    interp4D_quadvariate_fp_bspline<<<grid, NUM_THREADS, shared_memory_size, (cudaStream_t)stream>>>(
      z,
      tx1, nx1, tx2, nx2, tx3, nx3, tx4, nx4, c,
      grid_indices, num_grid_indices,
      kx1, kx2, kx3, kx4, x1, mx1, x2, mx2, x3, mx3, x4, mx4,
      len_indiv_c
    );
    gpuErrchk(cudaPeekAtLastError());
    gpuDebugSync();
    #else
    interp4D_quadvariate_fp_bspline(
      z,
      tx1, nx1, tx2, nx2, tx3, nx3, tx4, nx4, c,
      grid_indices, num_grid_indices,
      kx1, kx2, kx3, kx4, x1, mx1, x2, mx2, x3, mx3, x4, mx4,
      len_indiv_c
    );
    #endif
}

// ===========================================================================
// EVALUATION METHOD FOR QUADVARIATE UNIFORM SPACING COEFFICIENTS (SCIPY SPLINE_FILTER STYLE)
// ===========================================================================


void interp4D_mirror_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3, int nx4, 
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4, 
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4, 
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4, void *stream)
{
  if (mx1 != mx2 || mx1 != mx3 || mx1 != mx4)
  {
    throw std::invalid_argument("mx1, mx2, mx3, and mx4 must all be the same value.");
  }
  if (num_grid_indices < 1)
  {
    throw std::invalid_argument("num_grid_indices must be at least 1.");
  }

  // For uniform spline_filter style, coefficients map 1:1 to grid points
  size_t expected_dense_len = (size_t)nx1 * nx2 * nx3 * nx4;
  if (len_indiv_c != expected_dense_len)
  {
    throw std::invalid_argument("len_indiv_c does not match dense uniform coefficient dimensions (nx1 * nx2 * nx3 * nx4).");
  }

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_grid_indices);

  // No dynamic shared memory initialization needed
  interp4D_mirror_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, nx2, nx3, nx4, c,
    grid_indices, num_grid_indices,
    kx1, kx2, kx3, kx4, 
    x1, mx1, x2, mx2, x3, mx3, x4, mx4,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp4D_mirror_uniform_bspline(
    z, nx1, nx2, nx3, nx4, c,
    grid_indices, num_grid_indices,
    kx1, kx2, kx3, kx4, 
    x1, mx1, x2, mx2, x3, mx3, x4, mx4,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4
  );
  #endif
}

// ========================================================
// ========================================================
// ========================================================
// NOT-A-KNOT UNIFORM B-SPLINE WRAPPERS
// ========================================================
// ========================================================
// ========================================================

void interp1D_nak_uniform_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bool extrapolate, void *stream)
{
  if (num_grid_indices < 1)
    throw std::invalid_argument("num_grid_indices must be at least 1.");

  if (len_indiv_c != (size_t)nx1)
    throw std::invalid_argument("len_indiv_c does not match NAK 1D layout (nx1).");

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_grid_indices);
  interp1D_nak_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, c, grid_indices, num_grid_indices,
    kx1, x1, mx1, len_indiv_c, x1_min, dx1, extrapolate
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp1D_nak_uniform_bspline(
    z, nx1, c, grid_indices, num_grid_indices,
    kx1, x1, mx1, len_indiv_c, x1_min, dx1, extrapolate
  );
  #endif
}

void interp2D_nak_uniform_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2,
       bool extrapolate, void *stream)
{
  if (mx1 != mx2)
    throw std::invalid_argument("mx1 and mx2 must be the same value.");
  if (num_grid_indices < 1)
    throw std::invalid_argument("num_grid_indices must be at least 1.");

  if (len_indiv_c != (size_t)nx1 * nx2)
    throw std::invalid_argument("len_indiv_c does not match NAK 2D layout (nx1 * nx2).");

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_grid_indices);
  interp2D_nak_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, nx2, c, grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, len_indiv_c,
    x1_min, dx1, x2_min, dx2, extrapolate
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp2D_nak_uniform_bspline(
    z, nx1, nx2, c, grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, len_indiv_c,
    x1_min, dx1, x2_min, dx2, extrapolate
  );
  #endif
}

void interp3D_nak_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bool extrapolate, void *stream)
{
  if (mx1 != mx2 || mx1 != mx3)
    throw std::invalid_argument("mx1, mx2, and mx3 must all be the same value.");
  if (num_grid_indices < 1)
    throw std::invalid_argument("num_grid_indices must be at least 1.");

  if (len_indiv_c != (size_t)nx1 * nx2 * nx3)
    throw std::invalid_argument("len_indiv_c does not match NAK 3D layout (nx1 * nx2 * nx3).");

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_grid_indices);
  interp3D_nak_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, nx2, nx3, c, grid_indices, num_grid_indices,
    kx1, kx2, kx3,
    x1, mx1, x2, mx2, x3, mx3,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, extrapolate
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp3D_nak_uniform_bspline(
    z, nx1, nx2, nx3, c, grid_indices, num_grid_indices,
    kx1, kx2, kx3,
    x1, mx1, x2, mx2, x3, mx3,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, extrapolate
  );
  #endif
}

void interp4D_nak_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4, 
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4,
       bool extrapolate, void *stream)
{
  if (mx1 != mx2 || mx1 != mx3 || mx1 != mx4)
    throw std::invalid_argument("mx1, mx2, mx3, and mx4 must all be the same value.");
  if (num_grid_indices < 1)
    throw std::invalid_argument("num_grid_indices must be at least 1.");

  if (len_indiv_c != (size_t)nx1 * nx2 * nx3 * nx4)
    throw std::invalid_argument("len_indiv_c does not match NAK 4D layout (nx1 * nx2 * nx3 * nx4).");

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_grid_indices);
  interp4D_nak_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, nx2, nx3, nx4, c, grid_indices, num_grid_indices,
    kx1, kx2, kx3, kx4,
    x1, mx1, x2, mx2, x3, mx3, x4, mx4,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4, extrapolate
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp4D_nak_uniform_bspline(
    z, nx1, nx2, nx3, nx4, c, grid_indices, num_grid_indices,
    kx1, kx2, kx3, kx4, 
    x1, mx1, x2, mx2, x3, mx3, x4, mx4,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4, extrapolate
  );
  #endif
}

// ========================================================
// ========================================================
// ========================================================
// CLAMPED UNIFORM B-SPLINE WRAPPERS
// ========================================================
// ========================================================
// ========================================================

void interp1D_clamped_uniform_bspline_wrap(
       double* z, int nx1,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, const double* x1, int mx1,
       size_t len_indiv_c,
       double x1_min, double dx1,
       bool extrapolate, void *stream)
{
  if (num_grid_indices < 1)
    throw std::invalid_argument("num_grid_indices must be at least 1.");

  if (len_indiv_c != (size_t)(nx1 + kx1 - 1))
    throw std::invalid_argument("len_indiv_c does not match clamped 1D layout (nx1 + kx1 - 1).");

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_grid_indices);
  interp1D_clamped_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, c, grid_indices, num_grid_indices,
    kx1, x1, mx1, len_indiv_c, x1_min, dx1, extrapolate
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp1D_clamped_uniform_bspline(
    z, nx1, c, grid_indices, num_grid_indices,
    kx1, x1, mx1, len_indiv_c, x1_min, dx1, extrapolate
  );
  #endif
}

void interp2D_clamped_uniform_bspline_wrap(
       double* z, int nx1, int nx2,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, const double* x1, int mx1, const double* x2, int mx2,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2,
       bool extrapolate, void *stream)
{
  if (mx1 != mx2)
    throw std::invalid_argument("mx1 and mx2 must be the same value.");
  if (num_grid_indices < 1)
    throw std::invalid_argument("num_grid_indices must be at least 1.");

  if (len_indiv_c != (size_t)(nx1 + kx1 - 1) * (nx2 + kx2 - 1))
    throw std::invalid_argument("len_indiv_c does not match clamped 2D layout ((nx1+kx1-1) * (nx2+kx2-1)).");

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_grid_indices);
  interp2D_clamped_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, nx2, c, grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, len_indiv_c,
    x1_min, dx1, x2_min, dx2, extrapolate
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp2D_clamped_uniform_bspline(
    z, nx1, nx2, c, grid_indices, num_grid_indices,
    kx1, kx2, x1, mx1, x2, mx2, len_indiv_c,
    x1_min, dx1, x2_min, dx2, extrapolate
  );
  #endif
}

void interp3D_clamped_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3,
       const double* x1, int mx1, const double* x2, int mx2, const double* x3, int mx3,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, double x3_min, double dx3,
       bool extrapolate, void *stream)
{
  if (mx1 != mx2 || mx1 != mx3)
    throw std::invalid_argument("mx1, mx2, and mx3 must all be the same value.");
  if (num_grid_indices < 1)
    throw std::invalid_argument("num_grid_indices must be at least 1.");

  if (len_indiv_c != (size_t)(nx1 + kx1 - 1) * (nx2 + kx2 - 1) * (nx3 + kx3 - 1))
    throw std::invalid_argument("len_indiv_c does not match clamped 3D layout ((nx1+kx1-1)*(nx2+kx2-1)*(nx3+kx3-1)).");

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_grid_indices);
  interp3D_clamped_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, nx2, nx3, c, grid_indices, num_grid_indices,
    kx1, kx2, kx3,
    x1, mx1, x2, mx2, x3, mx3,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, extrapolate
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp3D_clamped_uniform_bspline(
    z, nx1, nx2, nx3, c, grid_indices, num_grid_indices,
    kx1, kx2, kx3,
    x1, mx1, x2, mx2, x3, mx3,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, extrapolate
  );
  #endif
}

void interp4D_clamped_uniform_bspline_wrap(
       double* z, int nx1, int nx2, int nx3, int nx4,
       const double* c, const int* grid_indices, int num_grid_indices,
       int kx1, int kx2, int kx3, int kx4,
       const double* x1, int mx1, const double* x2, int mx2, 
       const double* x3, int mx3, const double* x4, int mx4,
       size_t len_indiv_c,
       double x1_min, double dx1, double x2_min, double dx2, 
       double x3_min, double dx3, double x4_min, double dx4,
       bool extrapolate, void *stream)
{
  if (mx1 != mx2 || mx1 != mx3 || mx1 != mx4)
    throw std::invalid_argument("mx1, mx2, mx3, and mx4 must all be the same value.");
  if (num_grid_indices < 1)
    throw std::invalid_argument("num_grid_indices must be at least 1.");

  if (len_indiv_c != (size_t)(nx1 + kx1 - 1) * (nx2 + kx2 - 1) * (nx3 + kx3 - 1) *(nx4 + kx4 - 1))
    throw std::invalid_argument("len_indiv_c does not match clamped 4D layout ((nx1+kx1-1)*(nx2+kx2-1)*(nx3+kx3-1)*(nx4+kx4-1)).");

  #ifdef __CUDACC__
  int num_threads = NUM_THREADS;
  int num_blocks = (mx1 + num_threads - 1) / num_threads;
  dim3 grid(num_blocks, num_grid_indices);
  interp4D_clamped_uniform_bspline<<<grid, num_threads, 0, (cudaStream_t)stream>>>(
    z, nx1, nx2, nx3, nx4, c, grid_indices, num_grid_indices,
    kx1, kx2, kx3, kx4,
    x1, mx1, x2, mx2, x3, mx3, x4, mx4,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4, extrapolate
  );
  gpuErrchk(cudaPeekAtLastError());
  gpuDebugSync();
  #else
  interp4D_clamped_uniform_bspline(
    z, nx1, nx2, nx3, nx4, c, grid_indices, num_grid_indices,
    kx1, kx2, kx3, kx4,
    x1, mx1, x2, mx2, x3, mx3, x4, mx4,
    len_indiv_c,
    x1_min, dx1, x2_min, dx2, x3_min, dx3, x4_min, dx4, extrapolate
  );
  #endif
}

// 1 if this translation unit was compiled for the GPU backend; the Cython wrappers use it to
// decide whether to look up the caller's CUDA stream
int amp_interp_gpu_build()
{
#ifdef __CUDACC__
  return 1;
#else
  return 0;
#endif
}
