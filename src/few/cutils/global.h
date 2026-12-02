#ifndef _GLOBAL_HEADER_
#define _GLOBAL_HEADER_

#if defined(_MSC_VER)
    #define _USE_MATH_DEFINES
    #define FEW_INLINE __inline
#else
    #define FEW_INLINE __inline__
#endif

#include <stdlib.h>
#include <stdio.h>
#include <complex>
#include "cuda_complex.hpp"
#include <cmath>
#include <map>
#include <mutex>

// Definitions needed for Mathematicas CForm output
#define Power(x, y)     (pow((double)(x), (double)(y)))
#define Sqrt(x)         (sqrt((double)(x)))


// Constants below from lisaconstants -- all in units of seconds
#define YRSID_SI 31558149.763545595
#define MTSUN_SI 4.9254909491978065e-06

#define  GPCINSEC 1.02927125054339e+17
#define AUsec 499.00478383615643

typedef double fod;
typedef gcmplx::complex<double> cmplx;

#ifdef __CUDACC__
#define CUDA_CALLABLE_MEMBER __host__ __device__
#define CUDA_KERNEL __global__
#define CUDA_SHARED __shared__
#define CUDA_SYNC_THREADS __syncthreads();
#else
#define CUDA_CALLABLE_MEMBER
#define CUDA_KERNEL
#define CUDA_SHARED
#define CUDA_SYNC_THREADS
#endif

#ifdef __CUDACC__
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess)
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

// Host-device synchronisation after a kernel launch, for debugging only. Define
// FEW_SYNC_AFTER_KERNELS when compiling to restore it, so that a failing kernel is reported at
// its own launch site rather than at the next CUDA call.
#ifdef FEW_SYNC_AFTER_KERNELS
#define gpuDebugSync() gpuErrchk(cudaDeviceSynchronize())
#else
#define gpuDebugSync()
#endif

// Stream-ordered memory pool for the per-call scratch space of the compiled functions, one per
// device (allocate with cudaMallocFromPoolAsync on the caller's stream). It keeps up to
// FEW_SCRATCH_POOL_KEEP bytes reserved between calls: the device's default pool returns its
// memory to the driver at every synchronisation, so each allocation from it would pay for a
// fresh driver allocation (~0.5 ms). Each extension module has its own pool.
#define FEW_SCRATCH_POOL_KEEP (256ull << 20)
inline cudaMemPool_t few_scratch_pool(int dev)
{
  static std::mutex mutex;
  static std::map<int, cudaMemPool_t> pools;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = pools.find(dev);
  if (it != pools.end())
    return it->second;
  cudaMemPoolProps props = {};
  props.allocType = cudaMemAllocationTypePinned;
  props.location.type = cudaMemLocationTypeDevice;
  props.location.id = dev;
  cudaMemPool_t pool;
  gpuErrchk(cudaMemPoolCreate(&pool, &props));
  unsigned long long keep = FEW_SCRATCH_POOL_KEEP;
  gpuErrchk(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
  pools[dev] = pool;
  return pool;
}

#endif

typedef struct tagInterpContainer{
  fod *y;
  fod *c1;
  fod *c2;
  fod *c3;
  int length;

} InterpContainer;

typedef struct tagFilterContainer {

    int *d_mode_keep_inds;
    int *d_filter_modes_buffer;
    fod *working_modes_all;
    int *ind_working_modes_all;
    int *d_num_modes_kept;
    int num_modes_kept;
    fod tol;

} FilterContainer;

typedef struct tagModeReImContainer {
    fod *re_y;
    fod *re_c1;
    fod *re_c2;
    fod *re_c3;

    fod *im_y;
    fod *im_c1;
    fod *im_c2;
    fod *im_c3;

} ModeReImContainer;


typedef void (*fptr)(double *, double *, double *, double *, double *, double *, double, double, double, double, double);

#endif  // _GLOBAL_HEADER_
