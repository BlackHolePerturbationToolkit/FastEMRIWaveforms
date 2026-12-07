// Interpolate and sum modes for an EMRI waveform

#include "global.h"
#include "interpolate.hh"


// adjust imports based on CUDA or not
#include <vector>
#include <algorithm>
#include <map>
#include <mutex>
#include <utility>
#include <cfloat>
#include <stdexcept>
#include <string>

#ifdef __CUDACC__
#include "cusparse.h"
#else
#include <cmath>
#endif


#define NUM_TERMS 4

// Computes sin and cos of the same angle together (more efficient than gcmplx::exp)
CUDA_CALLABLE_MEMBER
inline void few_sincos(double x, double *s, double *c)
{
#ifdef __CUDACC__
  sincos(x, s, c);
#else
  *s = std::sin(x);
  *c = std::cos(x);
#endif
}

// Not-a-knot cubic spline fit (as scipy's CubicSpline), for many interpolants at once.
//
// The fit is templated on its compute type T: the knot spacings and value differences are formed in
// double and rounded to T, and the tridiagonal system for the knot derivatives is assembled and solved
// in T. The knots, the values and the output coefficients are double in both cases, so the summation
// kernels read the same layout.
//
// With T = float the values must be of order unity. StackedCubicSplineInterpolant
// normalises each interpolant by a power of two before a single-precision fit and rescales after.

// fills the coefficients of the cubic spline of interval i
template <typename T>
CUDA_CALLABLE_MEMBER
void fill_coefficients(int i, int length, const T *dydx, T dx, const double *y, double *coeff1, double *coeff2, double *coeff3)
{
  T slope, t, dydx_i;

  slope = (T)(y[i + 1] - y[i]) / dx;

  dydx_i = dydx[i];

  t = (dydx_i + dydx[i + 1] - 2 * slope) / dx;

  coeff1[i] = (double)dydx_i;
  coeff2[i] = (double)((slope - dydx_i) / dx - t);
  coeff3[i] = (double)(t / dx);
}

// fills the banded matrix that will be solved for spline coefficients
// according to scipy Cubic Spline
// this performs a not-a-knot spline
template <typename T>
CUDA_CALLABLE_MEMBER
void prep_splines(int i, int length, T *b, T *ud, T *diag, T *ld, const double *x, const double *y)
{
  T dx1, dx2, d, slope1, slope2;

  // this performs a not-a-knot spline
  // need to adjust for ends of the splines
  if (i == length - 1)
  {
    dx1 = (T)(x[length - 2] - x[length - 3]);
    dx2 = (T)(x[length - 1] - x[length - 2]);
    d = (T)(x[length - 1] - x[length - 3]);

    slope1 = (T)(y[length - 2] - y[length - 3]) / dx1;
    slope2 = (T)(y[length - 1] - y[length - 2]) / dx2;

    b[length - 1] = ((dx2 * dx2 * slope1 +
                      (2 * d + dx2) * dx1 * slope2) /
                     d);
    diag[length - 1] = dx1;
    ld[length - 1] = d;
    ud[length - 1] = 0.0;
  }

  else if (i == 0)
  {
    dx1 = (T)(x[1] - x[0]);
    dx2 = (T)(x[2] - x[1]);
    d = (T)(x[2] - x[0]);

    slope1 = (T)(y[1] - y[0]) / dx1;
    slope2 = (T)(y[2] - y[1]) / dx2;

    b[0] = ((dx1 + 2 * d) * dx2 * slope1 +
            dx1 * dx1 * slope2) /
           d;
    diag[0] = dx2;
    ud[0] = d;
    ld[0] = 0.0;
  }

  else
  {
    dx1 = (T)(x[i] - x[i - 1]);
    dx2 = (T)(x[i + 1] - x[i]);

    slope1 = (T)(y[i] - y[i - 1]) / dx1;
    slope2 = (T)(y[i + 1] - y[i]) / dx2;

    b[i] = 3 * (dx2 * slope1 + dx1 * slope2);
    diag[i] = 2 * (dx1 + dx2);
    ud[i] = dx1;
    ld[i] = dx2;
  }
}

// wrapper to fill the banded matrix that will be solved for spline coefficients
// according to scipy Cubic Spline
template <typename T>
CUDA_KERNEL
void fill_B(const double *t_arr, const double *y_all, T *B, T *upper_diag, T *diag, T *lower_diag,
            int ninterps, int length)
{

#ifdef __CUDACC__

  int start1 = blockIdx.y * blockDim.y + threadIdx.y;
  int end1 = ninterps;
  int diff1 = blockDim.y * gridDim.y;

  int start2 = blockIdx.x * blockDim.x + threadIdx.x;
  int end2 = length;
  int diff2 = blockDim.x * gridDim.x;
#else

  int start1 = 0;
  int end1 = ninterps;
  int diff1 = 1;

  int start2 = 0;
  int end2 = length;
  int diff2 = 1;

#endif // __CUDACC__
for (int interp_i = start1;
       interp_i < end1; // 2 for re and im
       interp_i += diff1)
  {

    for (int i = start2;
         i < end2;
         i += diff2)
    {

      int lead_ind = interp_i * length;
      prep_splines<T>(i, length, &B[lead_ind], &upper_diag[lead_ind], &diag[lead_ind], &lower_diag[lead_ind], &t_arr[lead_ind], &y_all[interp_i * length]);
    }
  }
}

// wrapper to set spline coefficients
// according to scipy Cubic Spline
template <typename T>
CUDA_KERNEL
void set_spline_constants(const double *t_arr, double *interp_array, const T *B,
                          int ninterps, int length)
{

  T dt;

#ifdef __CUDACC__
  int start1 = blockIdx.y * blockDim.y + threadIdx.y;
  int end1 = ninterps;
  int diff1 = blockDim.y * gridDim.y;

  int start2 = blockIdx.x * blockDim.x + threadIdx.x;
  int end2 = length - 1;
  int diff2 = blockDim.x * gridDim.x;
#else

  int start1 = 0;
  int end1 = ninterps;
  int diff1 = 1;

  int start2 = 0;
  int end2 = length - 1;
  int diff2 = 1;


#endif // __CUDACC__

  for (int interp_i = start1;
       interp_i < end1; // 2 for re and im
       interp_i += diff1)
  {

    for (int i = start2;
         i < end2;
         i += diff2)
    {

      dt = (T)(t_arr[interp_i * length + i + 1] - t_arr[interp_i * length + i]);

      int lead_ind = interp_i * length;
      fill_coefficients<T>(i, length, &B[lead_ind], dt,
                           &interp_array[0 * ninterps * length + lead_ind],
                           &interp_array[1 * ninterps * length + lead_ind],
                           &interp_array[2 * ninterps * length + lead_ind],
                           &interp_array[3 * ninterps * length + lead_ind]);
    }
  }
}

#ifndef __CUDACC__

// Solve a single tridiagonal system A x = rhs by Gaussian elimination with
// partial pivoting.
//
//   n   : system size
//   dl  : sub-diagonal,   dl[i]  = A(i+1, i), i <= n-2
//   d   : diagonal,       d[i]   = A(i, i),   i <= n-1
//   du  : super-diagonal, du[i]  = A(i, i+1), i <= n-2
//   rhs : right-hand side
//   du2 : scratch space of at least n-2 elements, holding the second
//         super-diagonal fill-in generated by row interchanges
//
// dl, d and du and rhs are overwritten in-place.
template <typename T>
int tridiagonal_solve(int n, T *dl, T *d, T *du, T *rhs, T *du2)
{
  if (n <= 0)
    return 0;

  // forward elimination
  for (int i = 0; i < n - 1; i += 1)
  {
    if (std::fabs(d[i]) >= std::fabs(dl[i]))
    {
      // pivot is already the largest entry: no row interchange needed
      if (d[i] == 0)
        return i + 1;

      T fact = dl[i] / d[i];
      d[i + 1] -= fact * du[i];
      rhs[i + 1] -= fact * rhs[i];
      if (i < n - 2)
        du2[i] = 0;
    }
    else
    {
      // interchange rows i and i+1, which fills in the second super-diagonal
      T fact = d[i] / dl[i];
      d[i] = dl[i];

      T temp = d[i + 1];
      d[i + 1] = du[i] - fact * temp;
      if (i < n - 2)
      {
        du2[i] = du[i + 1];
        du[i + 1] = -fact * du[i + 1];
      }
      du[i] = temp;

      temp = rhs[i];
      rhs[i] = rhs[i + 1];
      rhs[i + 1] = temp - fact * rhs[i + 1];
    }
  }

  if (d[n - 1] == 0)
    return n;

  // back substitution
  rhs[n - 1] /= d[n - 1];
  if (n > 1)
    rhs[n - 2] = (rhs[n - 2] - du[n - 2] * rhs[n - 1]) / d[n - 2];
  for (int i = n - 3; i >= 0; i -= 1)
    rhs[i] = (rhs[i] - du[i] * rhs[i + 1] - du2[i] * rhs[i + 2]) / d[i];

  return 0;
}

#else

// cuSPARSE batched tridiagonal solver, by precision
static cusparseStatus_t gtsv_buffer_size(cusparseHandle_t h, int m, const double *a, const double *b, const double *c,
                                         const double *x, int n, int stride, size_t *size)
{
  return cusparseDgtsv2StridedBatch_bufferSizeExt(h, m, a, b, c, x, n, stride, size);
}
static cusparseStatus_t gtsv_buffer_size(cusparseHandle_t h, int m, const float *a, const float *b, const float *c,
                                         const float *x, int n, int stride, size_t *size)
{
  return cusparseSgtsv2StridedBatch_bufferSizeExt(h, m, a, b, c, x, n, stride, size);
}
static cusparseStatus_t gtsv_solve(cusparseHandle_t h, int m, const double *a, const double *b, const double *c,
                                   double *x, int n, int stride, void *buffer)
{
  return cusparseDgtsv2StridedBatch(h, m, a, b, c, x, n, stride, buffer);
}
static cusparseStatus_t gtsv_solve(cusparseHandle_t h, int m, const float *a, const float *b, const float *c,
                                   float *x, int n, int stride, void *buffer)
{
  return cusparseSgtsv2StridedBatch(h, m, a, b, c, x, n, stride, buffer);
}

#endif // __CUDACC__

// wrapper for cusparse solution for coefficients from banded matrix
template <typename T>
void fit_wrap(int m, int n, T *a, T *b, T *c, T *d_in, void *stream)
{
#ifdef __CUDACC__
  cudaStream_t s = (cudaStream_t)stream;
  size_t bufferSizeInBytes;
  void *pBuffer;

  // one cuSPARSE handle per host thread and device (a handle is tied to the device it was
  // created on), created on first use
  static thread_local std::map<int, cusparseHandle_t> handles;
  int dev;
  gpuErrchk(cudaGetDevice(&dev));
  auto it = handles.find(dev);
  if (it == handles.end())
  {
    cusparseHandle_t new_handle;
    CUSPARSE_CALL(cusparseCreate(&new_handle));
    it = handles.emplace(dev, new_handle).first;
  }
  cusparseHandle_t handle = it->second;
  CUSPARSE_CALL(cusparseSetStream(handle, s));

  CUSPARSE_CALL(gtsv_buffer_size(handle, m, a, b, c, d_in, n, m, &bufferSizeInBytes));
  // stream-ordered allocation (cudaMalloc/cudaFree would synchronise the whole device), from a
  // pool that keeps its memory between calls
  gpuErrchk(cudaMallocFromPoolAsync(&pBuffer, bufferSizeInBytes, few_scratch_pool(dev), s));

  // solve banded matrix problem
  CUSPARSE_CALL(gtsv_solve(handle,
                           m,
                           a, // dl
                           b, // diag
                           c, // du
                           d_in,
                           n,
                           m,
                           pBuffer));

  gpuErrchk(cudaFreeAsync(pBuffer, s));

#else

// solve each system in turn on CPU

  // scratch for the second super-diagonal fill-in, reused across systems
  std::vector<T> du2(m > 2 ? m - 2 : 0);

  for (int j = 0;
       j < n;
       j += 1)
  {
    int info = tridiagonal_solve<T>(m, &a[j * m + 1], &b[j * m], &c[j * m], &d_in[j * m], du2.data());
    if (info != 0)
      throw std::runtime_error("Spline fit failed: the tridiagonal system of interpolant " + std::to_string(j) +
                               " is singular (zero pivot at row " + std::to_string(info) + ").");
  }

#endif // __CUDACC__
}

CUDA_KERNEL
void fill_final_derivs(double *t_arr, double *interp_array,
                      int ninterps, int length)
{
    #ifdef __CUDACC__
    int start1 = blockIdx.x*blockDim.x + threadIdx.x;
    int end1 = ninterps;
    int diff1 = blockDim.x * gridDim.x;
    #else

    int start1 = 0;
    int end1 = ninterps;
    int diff1 = 1;

    #endif

    for (int interp_i= start1;
         interp_i<end1; // 2 for re and im
         interp_i+= diff1)
         {

             int lead_ind = interp_i*length;
            double c1 = interp_array[(1 * ninterps +  interp_i) * length + length - 2];
            double c2 = interp_array[(2 * ninterps +  interp_i) * length + length - 2];
            double c3 = interp_array[(3 * ninterps +  interp_i) * length + length - 2];

            double t_begin = t_arr[interp_i * length + length - 2];
            double t_end = t_arr[interp_i * length + length - 1];
            double x = t_end - t_begin;
            double x2 = x * x;
            double final_c1 = c1 + 2 * c2 * x + 3 * c3 * x2;
            double final_c2 = (2. * c2 + 6. * c3 * x)/2.;
            double final_c3 = c3;

            interp_array[(1 * ninterps +  interp_i) * length + length - 1] = final_c1;
            interp_array[(2 * ninterps +  interp_i) * length + length - 1] = final_c2;
            interp_array[(3 * ninterps +  interp_i) * length + length - 1] = final_c3;

        }
}

template <typename T>
static void interpolate_arrays_impl(double *t_arr, double *interp_array, int ninterps, int length, T *B, T *upper_diag,
                                    T *diag, T *lower_diag, void *stream)
{

  // need to fill the banded matrix
  // solve it
  // fill the coefficient arrays
  // do that below on GPU or CPU

  // nothing to fit (invalid launch)
  if (ninterps <= 0 || length <= 0)
    return;

#ifdef __CUDACC__
  int NUM_THREADS = 64;
  // fill_B and set_spline_constants: x over knots (contiguous in memory, so a warp's accesses
  // are coalesced), y over interpolants. Both kernels grid-stride in each dimension, so the
  // grid is capped at the y-dimension limit for very many interpolants.
  // (A 1D launch over knots alone left each thread looping over every interpolant in turn.)
  const int KNOT_THREADS = 32;
  const int INTERP_THREADS = 8;
  dim3 fit_block(KNOT_THREADS, INTERP_THREADS);
  dim3 fit_grid((length + KNOT_THREADS - 1) / KNOT_THREADS,
                std::min((ninterps + INTERP_THREADS - 1) / INTERP_THREADS, 65535));
  // all launches go on the caller's stream
  cudaStream_t s = (cudaStream_t)stream;
  fill_B<T><<<fit_grid, fit_block, 0, s>>>(t_arr, interp_array, B, upper_diag, diag, lower_diag, ninterps, length);
  gpuErrchk(cudaGetLastError());

  fit_wrap<T>(length, ninterps, lower_diag, diag, upper_diag, B, stream);

  set_spline_constants<T><<<fit_grid, fit_block, 0, s>>>(t_arr, interp_array, B,
                                                         ninterps, length);
  gpuErrchk(cudaGetLastError());

  int num_blocks_fill_derivs = std::ceil((ninterps + NUM_THREADS -1)/NUM_THREADS);

  fill_final_derivs<<<num_blocks_fill_derivs, NUM_THREADS, 0, s>>>(t_arr, interp_array, ninterps, length);
  gpuErrchk(cudaGetLastError());
  gpuErrchk(cudaStreamSynchronize(s));

#else

  fill_B<T>(t_arr, interp_array, B, upper_diag, diag, lower_diag, ninterps, length);

  fit_wrap<T>(length, ninterps, lower_diag, diag, upper_diag, B, stream);

  set_spline_constants<T>(t_arr, interp_array, B,
                          ninterps, length);

  fill_final_derivs(t_arr, interp_array, ninterps, length);

#endif
}

// interpolate many y arrays (interp_array) with a singular x array (t_arr)
// see python documentation for shape necessary for this to be done.
// B and the diagonals are scratch space of ninterps * length elements, of type float if
// single_precision is set and double otherwise.
void interpolate_arrays(double *t_arr, double *interp_array, int ninterps, int length, void *B, void *upper_diag,
                        void *diag, void *lower_diag, bool single_precision, void *stream)
{
  if (single_precision)
    interpolate_arrays_impl<float>(t_arr, interp_array, ninterps, length, (float *)B, (float *)upper_diag,
                                   (float *)diag, (float *)lower_diag, stream);
  else
    interpolate_arrays_impl<double>(t_arr, interp_array, ninterps, length, (double *)B, (double *)upper_diag,
                                    (double *)diag, (double *)lower_diag, stream);
}

/////////////////////////////////
/////////
/////////  MODE SUMMATION
/////////
/////////////////////////////////

// Add functionality for proper summation in the kernel
#ifdef __CUDACC__
__device__ double atomicAddDouble(double *address, double val)
{
#if __CUDA_ARCH__ >= 600
  // compute capability 6.0+ has a native double-precision atomicAdd
  return atomicAdd(address, val);
#else
  unsigned long long *address_as_ull =
      (unsigned long long *)address;
  unsigned long long old = *address_as_ull, assumed;

  do
  {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed,
                    __double_as_longlong(val +
                                         __longlong_as_double(assumed)));

    // Note: uses integer comparison to avoid hang in case of NaN (since NaN != NaN)
  } while (assumed != old);

  return __longlong_as_double(old);
#endif
}

// Add functionality for proper summation in the kernel
__device__ void atomicAddComplex(cmplx *a, cmplx b)
{
  // transform the addresses of real and imag. parts to double pointers
  double *x = (double *)a;
  double *y = x + 1;
  // use atomicAdd for double variables
  atomicAddDouble(x, b.real());
  atomicAddDouble(y, b.imag());
}

#endif

// Time-domain mode summation (shared by the CPU and GPU implementations).
//
// The summation is limited by floating-point throughput, so it is organised to minimise the
// arithmetic per (mode, time point):
//  * The three base phases are evaluated in double precision at each point and reduced modulo 2 pi.
//    Mode phases m Phi_phi + k Phi_theta + n Phi_r are integer combinations of the base phases, so
//    the same combinations of the reduced phases give them modulo 2 pi, with arguments of at most a
//    few hundred radians instead of ~1e7.
//  * The phasor exp(-i phase) is advanced from the previous mode by multiplying by exp(-i Phi_r) (or
//    its square) when the two modes share (m, k) and n increases by 1 (or 2), as the radial harmonics
//    are the most significant bottleneck for generic waveforms, and reused unchanged when the two
//    modes share (m, k, n).
//  * Modes are processed in chunks of TD_SUM_CHUNK. The GPU stages each chunk in shared memory;
//    the CPU stages all modes of a knot interval at once but then processes them in the same chunks,
//    so both build the same partial sums.
//  * On the GPU, each block handles TD_SUM_THREADS points of one knot interval (blockIdx.y). The
//    grid is sized by the busiest interval, so blocks past the end of their own interval exit
//    straight away.
//
// ``Real`` sets the precision of everything after the base phase reduction: the phasors, amplitude
// cubics (in the normalised knot coordinate s), harmonics and products, and the partial sums of each
// chunk of modes, which are added into double-precision totals. With ``Real = float`` the summation
// has relative errors of ~1e-6 (mismatches ~1e-13) against ``Real = double``.

#define TD_SUM_THREADS 256
// modes staged (on the GPU, in shared memory) at a time
#define TD_SUM_CHUNK 256

// phasor update codes: how the phasor of a mode follows from that of the previous mode
#define PHASOR_RESTART 0
#define PHASOR_STEP1 1
#define PHASOR_STEP2 2
#define PHASOR_SAME 3 // same (m, k, n) as the previous mode, e.g. another l

// Defining a bunch of structs to try and better break up the logic of the summation

template <typename Real>
struct alignas(16) TDSumQuad
{
  Real x, y, z, w;
};

struct alignas(16) TDSumIndex
{
  int m, k, n, update; // update: phasor update code
};

// the modes of one chunk (GPU) or knot interval (CPU), ready for summation
template <typename Real>
struct TDSumModes
{
  TDSumQuad<Real> *re; // real-part amplitude cubic in s
  TDSumQuad<Real> *im; // imaginary-part amplitude cubic in s
  TDSumQuad<Real> *y;  // for grouped sum: (Y+, Y-); otherwise (Y+ + Y-, i (Y+ - Y-))
  TDSumIndex *idx;
  int *grp; // output group of each mode (grouped summation only)
};

// per-point quantities shared by all modes
template <typename Real>
struct TDSumPoint
{
  Real s;                                // normalised knot coordinate
  Real Phi_phi, Phi_theta, Phi_r;        // base phases mod 2 pi
  Real er1_c, er1_s, er2_c, er2_s;       // exp(-i Phi_r) and exp(-2i Phi_r)
  // time-derivative summation only:
  Real inv_h;                            // 1 / (knot interval width), converting d/ds to d/dt
  Real dPhi_phi, dPhi_theta, dPhi_r;     // base phase time derivatives
};

CUDA_CALLABLE_MEMBER inline void td_sum_sincos(double x, double *s, double *c)
{
#ifdef __CUDACC__
  sincos(x, s, c);
#else
  *s = std::sin(x);
  *c = std::cos(x);
#endif
}

CUDA_CALLABLE_MEMBER inline void td_sum_sincos(float x, float *s, float *c)
{
#ifdef __CUDACC__
  sincosf(x, s, c);
#else
  *s = std::sin(x);
  *c = std::cos(x);
#endif
}

// 8-coefficient phase spline of one knot interval, in the normalised coordinate s (s1 = 1 - s)
CUDA_CALLABLE_MEMBER inline double td_sum_eval_phase(const double *c, double s, double s1)
{
  return c[0] + s * (c[1] + s1 * (c[2] + s * (c[3] + s1 * (c[4] + s * (c[5] + s1 * (c[6] + s * c[7]))))));
}

// derivative of td_sum_eval_phase with respect to s (as in fd_mode_state)
CUDA_CALLABLE_MEMBER inline double td_sum_eval_phase_deriv(const double *c, double s)
{
  const double s2 = s * s, s3 = s2 * s, s4 = s3 * s, s5 = s4 * s, s6 = s5 * s;
  return c[1] + c[2] * (1. - 2. * s) + c[3] * (2. * s - 3. * s2) + c[4] * (2. * s - 6. * s2 + 4. * s3) +
         c[5] * (3. * s2 - 8. * s3 + 5. * s4) + c[6] * (3. * s2 - 12. * s3 + 15. * s4 - 6. * s5) +
         c[7] * (4. * s3 - 15. * s4 + 18. * s5 - 7. * s6);
}

// phase modulo 2 pi, in [-pi, pi]
// The fused multiply-add is essential: k * 2 pi must not be rounded before the subtraction
CUDA_CALLABLE_MEMBER inline double td_sum_reduce_2pi(double phase)
{
#ifdef __CUDACC__
  const double k = rint(phase * 0.15915494309189533577);
  return fma(-k, 6.28318530717958623200, phase) - k * 2.44929359829470635445e-16;
#else
  const double k = std::rint(phase * 0.15915494309189533577);
  return std::fma(-k, 6.28318530717958623200, phase) - k * 2.44929359829470635445e-16;
#endif
}

// phase (Phi_phi, Phi_theta, Phi_r) spline coefficients of one knot interval, as 3 x 8 values
CUDA_CALLABLE_MEMBER inline double td_sum_phase_coeff(const double *phase_interp_array, int n_knots, int knot, int which)
{
  const int coeff = which & 7;
  const int phase = which >> 3;
  return phase_interp_array[coeff * (n_knots * 3) + knot * 3 + phase];
}

template <bool DERIV, typename Real>
CUDA_CALLABLE_MEMBER inline void td_sum_setup_point(TDSumPoint<Real> &pt, const double *phase_coeffs, double s, double delta_t_knot)
{
  const double s1 = 1.0 - s;
  if (DERIV)
  {
    const double inv_h = 1.0 / delta_t_knot;
    pt.inv_h = (Real)inv_h;
    pt.dPhi_phi = (Real)(td_sum_eval_phase_deriv(phase_coeffs, s) * inv_h);
    pt.dPhi_theta = (Real)(td_sum_eval_phase_deriv(phase_coeffs + 8, s) * inv_h);
    pt.dPhi_r = (Real)(td_sum_eval_phase_deriv(phase_coeffs + 16, s) * inv_h);
  }
  pt.s = (Real)s;
  pt.Phi_phi = (Real)td_sum_reduce_2pi(td_sum_eval_phase(phase_coeffs, s, s1));
  pt.Phi_theta = (Real)td_sum_reduce_2pi(td_sum_eval_phase(phase_coeffs + 8, s, s1));
  pt.Phi_r = (Real)td_sum_reduce_2pi(td_sum_eval_phase(phase_coeffs + 16, s, s1));
  Real sin_r, cos_r;
  td_sum_sincos(pt.Phi_r, &sin_r, &cos_r);
  pt.er1_c = cos_r;
  pt.er1_s = -sin_r;
  pt.er2_c = cos_r * cos_r - sin_r * sin_r;
  pt.er2_s = Real(-2) * sin_r * cos_r;
}

// stage mode g of knot interval `knot` at position j
template <bool GROUP, typename Real>
CUDA_CALLABLE_MEMBER inline void td_sum_stage_mode(const TDSumModes<Real> &modes, int j, int g, int knot,
                                                   const double *interp_array, const cmplx *Ylms_in, const int *mode_inds,
                                                   const int *group_inds, int n_knots, int num_teuk_modes, double delta_t_knot)
{
  // the amplitude splines are cubics in x = t - t_knots[knot] = s * delta_t_knot
  const int num_base = n_knots * (2 * num_teuk_modes);
  const double dt_knot2 = delta_t_knot * delta_t_knot;
  const double dt_knot3 = dt_knot2 * delta_t_knot;
  const int ind_re = knot * (2 * num_teuk_modes) + g;
  const int ind_im = ind_re + num_teuk_modes;
  modes.re[j] = {(Real)interp_array[ind_re], (Real)(interp_array[num_base + ind_re] * delta_t_knot),
                 (Real)(interp_array[2 * num_base + ind_re] * dt_knot2), (Real)(interp_array[3 * num_base + ind_re] * dt_knot3)};
  modes.im[j] = {(Real)interp_array[ind_im], (Real)(interp_array[num_base + ind_im] * delta_t_knot),
                 (Real)(interp_array[2 * num_base + ind_im] * dt_knot2), (Real)(interp_array[3 * num_base + ind_im] * dt_knot3)};

  const int el = mode_inds[g];
  const int em = mode_inds[num_teuk_modes + g];
  const int k = mode_inds[2 * num_teuk_modes + g];
  const int en = mode_inds[3 * num_teuk_modes + g];

  const cmplx yp = Ylms_in[g];
  double ym_re = 0.0, ym_im = 0.0;
  if (em != 0)
  {
    // minus-m harmonic with the conjugate mode symmetry factor; m = 0 has no conjugate term
    const double sign = ((el + k) & 1) ? -1.0 : 1.0;
    const cmplx ym = Ylms_in[num_teuk_modes + g];
    ym_re = sign * ym.real();
    ym_im = sign * ym.imag();
  }
  if (GROUP)
  {
    modes.y[j] = {(Real)yp.real(), (Real)yp.imag(), (Real)ym_re, (Real)ym_im};
    modes.grp[j] = group_inds[g];
  }
  else
  {
    modes.y[j] = {(Real)(yp.real() + ym_re), (Real)(yp.imag() + ym_im),
                  (Real)(-(yp.imag() - ym_im)), (Real)(yp.real() - ym_re)};
  }

  int update = PHASOR_RESTART;
  if (g > 0)
  {
    const int dn = en - mode_inds[3 * num_teuk_modes + g - 1];
    if (mode_inds[num_teuk_modes + g - 1] == em && mode_inds[2 * num_teuk_modes + g - 1] == k &&
        (dn >= 0 && dn <= 2))
      update = (dn == 0) ? PHASOR_SAME : dn; // or PHASOR_STEP1, PHASOR_STEP2
  }
  modes.idx[j] = {em, k, en, update};
}

// sum the staged modes [first, first + count) at one point. The phasor (pc, ps) carries over between
// calls. Ungrouped contributions are summed in Real and added to (acc_re, acc_im); grouped ones are
// added to their output rows at point i (if write is set).
template <bool GROUP, bool DERIV, typename Real>
CUDA_CALLABLE_MEMBER inline void td_sum_modes(const TDSumModes<Real> &modes, int first, int count, const TDSumPoint<Real> &pt,
                                              Real &pc, Real &ps, double &acc_re, double &acc_im,
                                              cmplx *waveform, int i, bool write, int n_out_array, int num_groups)
{
  Real part_re = 0, part_im = 0;
  for (int j = first; j < first + count; j++)
  {
    const TDSumIndex id = modes.idx[j];
    // amplitudes first: on the GPU, this ordering lets the compiler overlap the
    // shared-memory loads with the phasor update branch below
    const TDSumQuad<Real> re = modes.re[j];
    const TDSumQuad<Real> im = modes.im[j];
    const TDSumQuad<Real> y = modes.y[j];
    Real amp_re = re.x + pt.s * (re.y + pt.s * (re.z + pt.s * re.w));
    Real amp_im = im.x + pt.s * (im.y + pt.s * (im.z + pt.s * im.w));

    if (DERIV)
    {
      // replace A by dA/dt - i A dPhi/dt
      const Real damp_re = (re.y + pt.s * (Real(2) * re.z + Real(3) * pt.s * re.w)) * pt.inv_h;
      const Real damp_im = (im.y + pt.s * (Real(2) * im.z + Real(3) * pt.s * im.w)) * pt.inv_h;
      const Real dphase = (Real)id.m * pt.dPhi_phi + (Real)id.k * pt.dPhi_theta + (Real)id.n * pt.dPhi_r;
      const Real d_re = damp_re + dphase * amp_im;
      amp_im = damp_im - dphase * amp_re;
      amp_re = d_re;
    }

    if (id.update == PHASOR_RESTART)
    {
      Real sin_phase, cos_phase;
      td_sum_sincos((Real)id.m * pt.Phi_phi + (Real)id.k * pt.Phi_theta + (Real)id.n * pt.Phi_r, &sin_phase, &cos_phase);
      pc = cos_phase;
      ps = -sin_phase;
    }
    else if (id.update != PHASOR_SAME)
    {
      const Real ec = (id.update == PHASOR_STEP1) ? pt.er1_c : pt.er2_c;
      const Real es = (id.update == PHASOR_STEP1) ? pt.er1_s : pt.er2_s;
      const Real c = pc * ec - ps * es;
      ps = pc * es + ps * ec;
      pc = c;
    }

    // P = exp(-i phase) * amplitude
    const Real a = pc * amp_re - ps * amp_im;
    const Real b = pc * amp_im + ps * amp_re;

    if (GROUP)
    {
      const int group_idx = modes.grp[j];
      if (write && group_idx >= 0) // modes with a negative group index are not output
      {
        // 64-bit offsets: row * n_out_array exceeds INT_MAX for large grouped outputs
        cmplx *w = waveform + (size_t)group_idx * n_out_array + i;
        *w = cmplx(w->real() + (double)(a * y.x - b * y.y), w->imag() + (double)(a * y.y + b * y.x)); // P Y+
        if (id.m != 0)
        {
          cmplx *w2 = waveform + (size_t)(group_idx + num_groups) * n_out_array + i;
          *w2 = cmplx(w2->real() + (double)(a * y.z + b * y.w), w2->imag() + (double)(a * y.w - b * y.z)); // conj(P) Y-
        }
      }
    }
    else
    {
      part_re += a * y.x + b * y.z;
      part_im += a * y.y + b * y.w;
    }
  }
  acc_re += (double)part_re;
  acc_im += (double)part_im;
}

// sum all modes at point i (time t) of the knot interval starting at start_t, and add the result to
// the waveform if write is set. stage_chunk(base, count) makes modes [base, base + count) available
// in `modes` and returns the position of mode `base` there: the GPU stages each chunk into shared
// memory, while the CPU has staged the whole interval beforehand.
template <bool GROUP, bool DERIV, typename Real, typename StageChunk>
CUDA_CALLABLE_MEMBER inline void td_sum_point(const TDSumModes<Real> &modes, StageChunk stage_chunk, const double *phase_coeffs,
                                              double start_t, double delta_t_knot, double t, int i, bool write,
                                              int num_teuk_modes, cmplx *waveform, int n_out_array, int num_groups)
{
  TDSumPoint<Real> pt;
  td_sum_setup_point<DERIV, Real>(pt, phase_coeffs, (t - start_t) / delta_t_knot, delta_t_knot);

  // phasor of the current mode; it carries over between chunks
  Real pc = 1, ps = 0;
  double acc_re = 0.0, acc_im = 0.0;
  for (int base = 0; base < num_teuk_modes; base += TD_SUM_CHUNK)
  {
    const int count = (num_teuk_modes - base < TD_SUM_CHUNK) ? num_teuk_modes - base : TD_SUM_CHUNK;
    const int first = stage_chunk(base, count);
    td_sum_modes<GROUP, DERIV, Real>(modes, first, count, pt, pc, ps, acc_re, acc_im, waveform, i, write, n_out_array, num_groups);
  }

  if (!GROUP && write)
    waveform[i] = cmplx(waveform[i].real() + acc_re, waveform[i].imag() + acc_im);
}

#ifdef __CUDACC__

template <bool GROUP, bool DERIV, typename Real>
__global__ void __launch_bounds__(TD_SUM_THREADS)
make_waveform_gpu(cmplx *waveform, const double *__restrict__ interp_array, const double *__restrict__ phase_interp_array,
                  const cmplx *__restrict__ Ylms_in, const int *__restrict__ mode_inds, const double *__restrict__ t_knots,
                  const int *__restrict__ dense_knot_boundary_inds, int n_knots, int num_teuk_modes, int n_out_array,
                  double t0, double delta_t, bool use_custom_t_grid, const double *__restrict__ custom_t_grid, int num_groups,
                  const int *__restrict__ group_inds)
{
  const int knot = blockIdx.y;
  const int start_ind = dense_knot_boundary_inds[knot];
  const int end_ind = dense_knot_boundary_inds[knot + 1];
  const int block_first = start_ind + blockIdx.x * blockDim.x;
  if (block_first >= end_ind)
    return; // uniform across the block, before any barrier

  __shared__ TDSumQuad<Real> s_re[TD_SUM_CHUNK];
  __shared__ TDSumQuad<Real> s_im[TD_SUM_CHUNK];
  __shared__ TDSumQuad<Real> s_y[TD_SUM_CHUNK];
  __shared__ TDSumIndex s_idx[TD_SUM_CHUNK];
  __shared__ int s_grp[GROUP ? TD_SUM_CHUNK : 1];
  __shared__ double s_phase[24];
  const TDSumModes<Real> modes = {s_re, s_im, s_y, s_idx, s_grp};

  if (threadIdx.x < 24)
    s_phase[threadIdx.x] = td_sum_phase_coeff(phase_interp_array, n_knots, knot, threadIdx.x);
  const double start_t = t_knots[knot];
  const double delta_t_knot = t_knots[knot + 1] - start_t;
  __syncthreads();

  // threads past the end of the interval follow the last point and do not write. Every thread
  // takes part in staging, so all of them reach the barriers.
  const int i = block_first + threadIdx.x;
  const bool active = i < end_ind;
  const int i_eval = active ? i : end_ind - 1;
  const double t = use_custom_t_grid ? custom_t_grid[i_eval] : t0 + delta_t * i_eval;

  auto stage_chunk = [&](int base, int count)
  {
    if (base > 0)
      __syncthreads(); // the previous chunk has been consumed by every thread
    for (int j = threadIdx.x; j < count; j += blockDim.x)
      td_sum_stage_mode<GROUP, Real>(modes, j, base + j, knot, interp_array, Ylms_in, mode_inds, group_inds, n_knots,
                                     num_teuk_modes, delta_t_knot);
    __syncthreads();
    return 0;
  };
  td_sum_point<GROUP, DERIV, Real>(modes, stage_chunk, s_phase, start_t, delta_t_knot, t, i, active, num_teuk_modes, waveform,
                            n_out_array, num_groups);
}

template <bool GROUP, bool DERIV, typename Real>
static void make_waveform_impl(cmplx *d_waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                               cmplx *d_Ylms, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes,
                               int n_out_array, bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t,
                               int num_groups, int *group_inds, void *stream)
{
  // dense_knot_bounds lives on the device; we only need it on the host here to
  // size the grid (how many blocks are needed to cover the busiest knot
  // interval), so copy it down once rather than dereferencing the device
  // pointer from host code.
  // The copy must be ordered after the (CuPy) work that filled dense_knot_bounds, which ran on the
  // caller's stream: a plain cudaMemcpy runs on the legacy default stream, which does not wait for
  // work on a non-blocking stream.
  cudaStream_t s = (cudaStream_t)stream;
  std::vector<int> host_dense_knot_bounds(n_knots);
  gpuErrchk(cudaMemcpyAsync(host_dense_knot_bounds.data(), dense_knot_bounds, n_knots * sizeof(int), cudaMemcpyDeviceToHost, s));
  gpuErrchk(cudaStreamSynchronize(s));

  int max_blocks_x = 1;
  for (int i = 0; i < n_knots - 1; i++)
  {
    int npts = host_dense_knot_bounds[i + 1] - host_dense_knot_bounds[i];
    int nb = (npts + TD_SUM_THREADS - 1) / TD_SUM_THREADS;
    if (nb > max_blocks_x) max_blocks_x = nb;
  }

  // Single fused launch over every knot interval: blockIdx.y selects the knot
  // (see make_waveform_gpu), so the per-block shared-memory prologue that loads
  // mode/phase coefficients is amortized across one grid instead of being
  // repeated (and re-synchronized) on a separate launch per knot.
  dim3 gridDim(max_blocks_x, n_knots - 1);
  make_waveform_gpu<GROUP, DERIV, Real><<<gridDim, TD_SUM_THREADS, 0, s>>>(d_waveform, interp_array, phase_interp_array, d_Ylms, mode_inds,
                                                              t_knots, dense_knot_bounds, n_knots, num_teuk_modes, n_out_array,
                                                              t0, delta_t, use_custom_t_grid, custom_t_grid, num_groups, group_inds);
  gpuErrchk(cudaGetLastError());
  gpuErrchk(cudaStreamSynchronize(s));
}

#else // CPU

template <bool GROUP, bool DERIV, typename Real>
static void make_waveform_impl(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                               cmplx *Ylms_in, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes,
                               int n_out_array, bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t,
                               int num_groups, int *group_inds, void *stream)
{
  // all modes of a knot interval are staged at once, and summed in chunks of TD_SUM_CHUNK as on the GPU
  std::vector<TDSumQuad<Real>> re(num_teuk_modes), im(num_teuk_modes), y(num_teuk_modes);
  std::vector<TDSumIndex> idx(num_teuk_modes);
  std::vector<int> grp(GROUP ? num_teuk_modes : 0);
  const TDSumModes<Real> modes = {re.data(), im.data(), y.data(), idx.data(), grp.data()};

  for (int knot = 0; knot < n_knots - 1; knot++)
  {
    const int start_ind = dense_knot_bounds[knot];
    const int end_ind = dense_knot_bounds[knot + 1];
    if (end_ind <= start_ind)
      continue; // no points in this interval

    double phase_coeffs[24];
    for (int c = 0; c < 24; c++)
      phase_coeffs[c] = td_sum_phase_coeff(phase_interp_array, n_knots, knot, c);
    const double start_t = t_knots[knot];
    const double delta_t_knot = t_knots[knot + 1] - start_t;

    for (int g = 0; g < num_teuk_modes; g++)
      td_sum_stage_mode<GROUP, Real>(modes, g, g, knot, interp_array, Ylms_in, mode_inds, group_inds, n_knots,
                                     num_teuk_modes, delta_t_knot);

    const auto staged = [](int base, int) { return base; };
    for (int i = start_ind; i < end_ind; i++)
    {
      const double t = use_custom_t_grid ? custom_t_grid[i] : t0 + delta_t * i;
      td_sum_point<GROUP, DERIV, Real>(modes, staged, phase_coeffs, start_t, delta_t_knot, t, i, true, num_teuk_modes, waveform,
                                n_out_array, num_groups);
    }
  }
}

#endif // __CUDACC__

// function for building interpolated EMRI waveform from python
void get_waveform(cmplx *d_waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                  cmplx *d_Ylms, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes, int n_out_array,
                  bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t, bool group_modes, int num_groups, int *group_inds,
                  bool single_precision, bool time_derivative, int dev, void *stream)
{
  // single_precision selects Real = float for the summation after the base phase reduction
  // on both the CPU and the GPU.
#ifdef __CUDACC__
  cudaSetDevice(dev);
#endif

  if (n_knots < 2)
    return; // no knot intervals to sum over

  // dispatch according to the requested precision, summation type and derivative order
  using ImplFn = void (*)(cmplx *, double *, double *, double *, cmplx *, int *, int *, int, int, int, bool, double *,
                          double, double, int, int *, void *);
  // indexed by [group_modes][time_derivative][single_precision]
  static const ImplFn impls[2][2][2] = {
      {{make_waveform_impl<false, false, double>, make_waveform_impl<false, false, float>},
       {make_waveform_impl<false, true, double>, make_waveform_impl<false, true, float>}},
      {{make_waveform_impl<true, false, double>, make_waveform_impl<true, false, float>},
       {make_waveform_impl<true, true, double>, make_waveform_impl<true, true, float>}}};
  const ImplFn impl = impls[group_modes ? 1 : 0][time_derivative ? 1 : 0][single_precision ? 1 : 0];
  impl(d_waveform, t_knots, interp_array, phase_interp_array, d_Ylms, mode_inds, dense_knot_bounds, n_knots, num_teuk_modes,
       n_out_array, use_custom_t_grid, custom_t_grid, t0, delta_t, num_groups, group_inds, stream);
}

// Half-precision (tensor-core) time-domain mode sum, GPU only (compute capability 8.0+).
// Merging the modes over l turns the sum at each point into a matrix product suitable for tensor cores:
//   h(t) = sum_q F2[t, q] (F1 C)[t, q]
//   F1[t, (n', p)] = s^p exp(-i n' Phi_r)                  (s: normalised knot coordinate)
//   C[(n', p), q]  = sum over modes of a_p Y+ (at n' = n, q = (m, k)) and conj(a_p) Y- (at n' = -n, q = (-m, -k))
//   F2[t, q]       = exp(-i (m' Phi_phi + k' Phi_theta))
// with a_p the amplitude cubic coefficients of the knot interval in s. C has one column q per distinct
// (m', k') and one row per (n', p), scaled per column by a power of two so its entries fit in fp16, and 
// rearranged into mma.sync B fragments by td_half_prep_frag. td_half_sum then constructs F1 
// (in fp32, by recurrence in n', rounded to fp16), runs the product with m16n8k16 fp16 mma (fp32 accumulation), 
// and contracts with F2 in fp32.

// The fp16 rounding of F1 and C gives relative errors of ~5e-4 per term, i.e. mismatches of ~3e-8
// against double precision. C is dense over the (n', q) grid, so the cost scales with the n' range
// times the number of (m', k') columns rather than with the number of modes: this pays off for
// waveforms with many radial harmonics (eccentric orbits), not for (near-)circular ones.

// m-tiles of 16 points per warp, warps per block, and k-steps of B staged in shared memory at a time
#define TD_HALF_MT 2
#define TD_HALF_WARPS 4
#define TD_HALF_KC 8
// maximum n-tiles (8 real output columns = 4 complex columns q each) per block; wider C matrices are
// split across blockIdx.z
#define TD_HALF_MAX_NT 8
#define TD_HALF_PREP_THREADS 256

#ifdef __CUDACC__

// Compilation guard for unsupported hardware
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define TD_HALF_ENABLED 1
#endif

__device__ __forceinline__ unsigned int td_half_pack(float lo, float hi)
{
  unsigned int r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ unsigned short td_half_from_double(double x)
{
  unsigned short h;
  asm("cvt.rn.f16.f64 %0, %1;" : "=h"(h) : "d"(x));
  return h;
}

// C[seg][n'][p][q] (complex) = sum over the scatter entries of cell (n', q). Entry kind 0 adds a_p Y+_j,
// kind +-1 adds kind * conj(a_p) Y-_j (the sign is the conjugate mode symmetry factor). Also records the
// largest |Re|, |Im| of each column as the bits of a positive double, which order like integers.
//
// With DERIV, a_p are instead the coefficients of the cubic Hermite interpolant (in s) of the derivative
// amplitude B_j = dA_j/dt - i omega_j A_j, omega_j = m dPhi_phi/dt + k dPhi_theta/dt + n dPhi_r/dt.
template <bool DERIV>
__global__ void td_half_prep_c(double2 *C, unsigned long long *cmax, const double *__restrict__ interp_array,
                               const double *__restrict__ t_knots, const double *__restrict__ phase_interp_array,
                               const cmplx *__restrict__ Ylms, const int *__restrict__ cell_offsets,
                               const int *__restrict__ entry_mode, const int *__restrict__ entry_kind,
                               const int *__restrict__ col_m, const int *__restrict__ col_k, int n_min, int n_knots,
                               int num_teuk_modes, int n_cells, int n_cols)
{
  const int n_segs = n_knots - 1;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; // (seg, cell, p)
  if (idx >= (long long)n_segs * n_cells * 4)
    return;
  const int p = idx & 3;
  const int cell = (idx >> 2) % n_cells;
  const int seg = (idx >> 2) / n_cells;
  const int n_idx = cell / n_cols, q = cell % n_cols;

  // amplitude splines are cubics in t - t_knots[seg]; rescale to the normalised coordinate s
  const double delta_t_knot = t_knots[seg + 1] - t_knots[seg];
  const size_t p_stride = (size_t)n_knots * 2 * num_teuk_modes;
  const double *seg_row = interp_array + (size_t)seg * 2 * num_teuk_modes;
  double pw = 1.0;
  for (int i = 0; i < p; i++)
    pw *= delta_t_knot;

  // DERIV: the cell's frequency m' dPhi_phi/ds + k' dPhi_theta/ds + n' dPhi_r/ds and its s-derivative at
  // s = 0 and s = 1 (derivatives of td_sum_eval_phase at the ends of the interval)
  double W0 = 0.0, W1 = 0.0, dW0 = 0.0, dW1 = 0.0;
  if (DERIV)
  {
    const double mkn[3] = {(double)col_m[q], (double)col_k[q], (double)(n_min + n_idx)};
    for (int ph = 0; ph < 3; ph++)
    {
      double c[6];
      for (int i = 1; i < 6; i++)
        c[i] = phase_interp_array[(size_t)i * n_knots * 3 + (size_t)seg * 3 + ph];
      W0 += mkn[ph] * (c[1] + c[2]);
      W1 += mkn[ph] * (c[1] - c[2] - c[3]);
      dW0 += mkn[ph] * 2.0 * (c[4] + c[3] - c[2]);
      dW1 += mkn[ph] * 2.0 * (c[4] + c[5] - c[2] - 2.0 * c[3]);
    }
  }

  double re = 0.0, im = 0.0;
  for (int e = cell_offsets[cell]; e < cell_offsets[cell + 1]; e++)
  {
    const int j = entry_mode[e];
    const int kind = entry_kind[e];
    double ar, ai;
    if (!DERIV)
    {
      ar = seg_row[p * p_stride + j] * pw;
      ai = seg_row[p * p_stride + num_teuk_modes + j] * pw;
    }
    else
    {
      // amplitude cubic in s
      double xr[4], xi[4], hp = 1.0;
      for (int i = 0; i < 4; i++)
      {
        xr[i] = seg_row[i * p_stride + j] * hp;
        xi[i] = seg_row[i * p_stride + num_teuk_modes + j] * hp;
        hp *= delta_t_knot;
      }
      // the mode's own frequency: the cell's, negated for conjugate entries
      const double sg = kind == 0 ? 1.0 : -1.0;
      const double w0 = sg * W0, w1 = sg * W1, dw0 = sg * dW0, dw1 = sg * dW1;
      // A, dA/ds, d2A/ds2 at s = 0 and s = 1
      const double A0r = xr[0], A0i = xi[0], dA0r = xr[1], dA0i = xi[1], ddA0r = 2.0 * xr[2], ddA0i = 2.0 * xi[2];
      const double A1r = xr[0] + xr[1] + xr[2] + xr[3], A1i = xi[0] + xi[1] + xi[2] + xi[3];
      const double dA1r = xr[1] + 2.0 * xr[2] + 3.0 * xr[3], dA1i = xi[1] + 2.0 * xi[2] + 3.0 * xi[3];
      const double ddA1r = 2.0 * xr[2] + 6.0 * xr[3], ddA1i = 2.0 * xi[2] + 6.0 * xi[3];
      // h B = dA/ds - i w A and its s-derivative d2A/ds2 - i (dw A + w dA/ds), at both ends
      const double B0r = dA0r + w0 * A0i, B0i = dA0i - w0 * A0r;
      const double B1r = dA1r + w1 * A1i, B1i = dA1i - w1 * A1r;
      const double D0r = ddA0r + dw0 * A0i + w0 * dA0i, D0i = ddA0i - dw0 * A0r - w0 * dA0r;
      const double D1r = ddA1r + dw1 * A1i + w1 * dA1i, D1i = ddA1i - dw1 * A1r - w1 * dA1r;
      // cubic Hermite coefficient of power p in s, divided by h to give B in time units
      switch (p)
      {
      case 0:
        ar = B0r, ai = B0i;
        break;
      case 1:
        ar = D0r, ai = D0i;
        break;
      case 2:
        ar = 3.0 * (B1r - B0r) - 2.0 * D0r - D1r, ai = 3.0 * (B1i - B0i) - 2.0 * D0i - D1i;
        break;
      default:
        ar = 2.0 * (B0r - B1r) + D0r + D1r, ai = 2.0 * (B0i - B1i) + D0i + D1i;
        break;
      }
      ar /= delta_t_knot;
      ai /= delta_t_knot;
    }
    if (kind == 0)
    {
      const cmplx y = Ylms[j];
      re += ar * y.real() - ai * y.imag();
      im += ar * y.imag() + ai * y.real();
    }
    else
    {
      const cmplx y = Ylms[num_teuk_modes + j];
      const double yr = kind * y.real(), yi = kind * y.imag();
      re += ar * yr + ai * yi;
      im += ar * yi - ai * yr;
    }
  }
  C[(((size_t)seg * (n_cells / n_cols) + n_idx) * 4 + p) * n_cols + q] = make_double2(re, im);
  const double m = fmax(fabs(re), fabs(im));
  if (m > 0)
    atomicMax(cmax + (size_t)seg * n_cols + q, (unsigned long long)__double_as_longlong(m));
}

// Scale each column of C by a power of two (so its largest entry is in (1/2, 1]) and write the real
// embedding [[Re, Im], [-Im, Re]] of C in fp16, in m16n8k16 B-fragment order:
// B_frag[seg][column block][k-step][n-tile][lane] = 4 halves at k rows 2t + (e & 1) + 8 (e >> 1) (e = 0..3)
// and real column 8 n-tile + g, for lane = 4 g + t. Within a k-step, k row 8 jn + 2 p + ri holds
// power p of n' = n_min + 2 k-step + jn, real (ri = 0) or imaginary (ri = 1) part; real column 2 q + ro
// holds the real (ro = 0) or imaginary (ro = 1) part of column q. Also writes 1 / scale per column.
__global__ void td_half_prep_frag(uint2 *B_frag, float *inv_scale, const double2 *__restrict__ C,
                                  const unsigned long long *__restrict__ cmax, int n_segs, int n_ksteps,
                                  int nt_block, int n_col_blocks, int n_cols_used)
{
  const int n_cols = nt_block * n_col_blocks * 4;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)n_segs * n_col_blocks * n_ksteps * nt_block * 32)
    return;
  const int lane = idx & 31;
  long long rest = idx >> 5;
  const int nt = rest % nt_block;
  rest /= nt_block;
  const int ks = rest % n_ksteps;
  rest /= n_ksteps;
  const int cb = rest % n_col_blocks;
  const int seg = rest / n_col_blocks;
  const int g = lane >> 2, t = lane & 3;
  const int col = 8 * nt + g;
  const int q = cb * nt_block * 4 + (col >> 1), ro = col & 1;

  const double m = __longlong_as_double((long long)cmax[(size_t)seg * n_cols + q]);
  const double scale = m > 0 ? exp2(-ceil(log2(m))) : 1.0;
  if (ks == 0 && t == 0 && ro == 0)
    inv_scale[(size_t)seg * n_cols + q] = q < n_cols_used ? (float)(1.0 / scale) : 0.f;

  unsigned short h[4];
  for (int e = 0; e < 4; e++)
  {
    const int krow = 2 * t + (e & 1) + 8 * (e >> 1);
    const int jn = krow >> 3, p = (krow >> 1) & 3, ri = krow & 1;
    const double2 c = C[(((size_t)seg * 2 * n_ksteps + 2 * ks + jn) * 4 + p) * n_cols + q];
    const double v = ri == 0 ? (ro == 0 ? c.x : c.y) : (ro == 0 ? -c.y : c.x);
    h[e] = td_half_from_double(scale * v);
  }
  B_frag[idx] = make_uint2(h[0] | ((unsigned int)h[1] << 16), h[2] | ((unsigned int)h[3] << 16));
}

// Each block sums TD_HALF_WARPS * TD_HALF_MT * 16 points of one knot interval (blockIdx.y) over the NT
// n-tiles of column block blockIdx.z. B is streamed through a shared-memory double buffer with cp.async,
// TD_HALF_KC k-steps at a time; each lane then reads its own fragment words (conflict-free).
//
// A fragments: k-step ks covers n' = n_min + 2 ks + jn (jn = 0, 1). Lane (g, t) holds power p = t of
// n'_0 (a0: row g, a1: row g + 8) and of n'_1 (a2, a3), as s^t exp(-i n' Phi_r) with s^t carried inside
// its own fp32 phasors, which advance by exp(-2 i Phi_r) per k-step.
template <int NT>
__global__ void __launch_bounds__(TD_HALF_WARPS * 32)
td_half_sum(cmplx *waveform, const double *__restrict__ t_knots, const double *__restrict__ phase_interp_array,
            const uint2 *__restrict__ B_frag, const float *__restrict__ inv_scale, const int *__restrict__ col_m,
            const int *__restrict__ col_k, const int *__restrict__ dense_knot_bounds, int n_knots, int n_ksteps,
            int n_min, double t0, double delta_t, bool use_custom_t_grid, const double *__restrict__ custom_t_grid)
{
#ifdef TD_HALF_ENABLED
  constexpr int PTS = TD_HALF_WARPS * TD_HALF_MT * 16;
  constexpr int CHUNK = TD_HALF_KC * NT * 32; // uint2 words per staged chunk
  const int knot = blockIdx.y;
  const int start_ind = dense_knot_bounds[knot], end_ind = dense_knot_bounds[knot + 1];
  const int block_first = start_ind + blockIdx.x * PTS;
  if (block_first >= end_ind)
    return; // uniform across the block, before any barrier

  __shared__ __align__(16) uint2 s_B[2][CHUNK];
  __shared__ float4 s_pt[PTS];    // (s, Phi_phi, Phi_theta, -), phases reduced mod 2 pi
  __shared__ float4 s_start[PTS]; // exp(-i n_min Phi_r), exp(-i (n_min + 1) Phi_r)
  __shared__ float2 s_step[PTS];  // exp(-2 i Phi_r)
  __shared__ double s_phase[24];

  const int n_cols = NT * 4 * gridDim.z;
  const int col0 = blockIdx.z * NT * 4;
  const uint2 *gB = B_frag + ((size_t)knot * gridDim.z + blockIdx.z) * n_ksteps * NT * 32;
  const int n_chunks = (n_ksteps + TD_HALF_KC - 1) / TD_HALF_KC;
  auto issue = [&](int c)
  {
    const int n16 = min(TD_HALF_KC, n_ksteps - c * TD_HALF_KC) * NT * 16; // 16-byte units
    uint2 *dst = s_B[c & 1];
    const uint2 *src = gB + (size_t)c * CHUNK;
    for (int j = threadIdx.x; j < n16; j += blockDim.x)
    {
      const unsigned int s = (unsigned int)__cvta_generic_to_shared(dst + 2 * j);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src + 2 * j));
    }
    asm volatile("cp.async.commit_group;");
  };
  issue(0); // overlaps the prologue

  if (threadIdx.x < 24)
    s_phase[threadIdx.x] = td_sum_phase_coeff(phase_interp_array, n_knots, knot, threadIdx.x);
  const double start_t = t_knots[knot];
  const double delta_t_knot = t_knots[knot + 1] - start_t;
  __syncthreads();
  for (int p = threadIdx.x; p < PTS; p += blockDim.x)
  {
    // points past the end of the interval follow the last point and are not written
    const int i = min(block_first + p, end_ind - 1);
    const double t = use_custom_t_grid ? custom_t_grid[i] : t0 + delta_t * i;
    const double s = (t - start_t) / delta_t_knot, s1 = 1.0 - s;
    const double phi_r = td_sum_reduce_2pi(td_sum_eval_phase(s_phase + 16, s, s1));
    s_pt[p] = make_float4((float)s, (float)td_sum_reduce_2pi(td_sum_eval_phase(s_phase, s, s1)),
                          (float)td_sum_reduce_2pi(td_sum_eval_phase(s_phase + 8, s, s1)), 0.f);
    float sn0, cs0, sn1, cs1, sn2, cs2;
    sincosf((float)td_sum_reduce_2pi(n_min * phi_r), &sn0, &cs0);
    sincosf((float)td_sum_reduce_2pi((n_min + 1) * phi_r), &sn1, &cs1);
    sincosf((float)td_sum_reduce_2pi(2.0 * phi_r), &sn2, &cs2);
    s_start[p] = make_float4(cs0, -sn0, cs1, -sn1);
    s_step[p] = make_float2(cs2, -sn2);
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
  const int row_base = warp * TD_HALF_MT * 16 + g;

  float ph_c[TD_HALF_MT][2][2], ph_s[TD_HALF_MT][2][2], st_c[TD_HALF_MT][2], st_s[TD_HALF_MT][2];
#pragma unroll
  for (int mt = 0; mt < TD_HALF_MT; mt++)
#pragma unroll
    for (int r = 0; r < 2; r++)
    {
      const int row = row_base + mt * 16 + r * 8;
      const float sv = s_pt[row].x;
      float sp = 1.f;
      for (int p = 0; p < tq; p++)
        sp *= sv;
      const float4 v = s_start[row];
      ph_c[mt][r][0] = sp * v.x;
      ph_s[mt][r][0] = sp * v.y;
      ph_c[mt][r][1] = sp * v.z;
      ph_s[mt][r][1] = sp * v.w;
      const float2 st = s_step[row];
      st_c[mt][r] = st.x;
      st_s[mt][r] = st.y;
    }

  float acc[TD_HALF_MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < TD_HALF_MT; mt++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++)
        acc[mt][nt][e] = 0.f;

  for (int c = 0; c < n_chunks; c++)
  {
    if (c + 1 < n_chunks)
    {
      issue(c + 1);
      asm volatile("cp.async.wait_group 1;");
    }
    else
      asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    const uint2 *bs = s_B[c & 1] + lane;
    const int ksn = min(TD_HALF_KC, n_ksteps - c * TD_HALF_KC);
    for (int kk = 0; kk < ksn; kk++)
    {
      unsigned int a[TD_HALF_MT][4];
#pragma unroll
      for (int mt = 0; mt < TD_HALF_MT; mt++)
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
          for (int jn = 0; jn < 2; jn++)
          {
            const float pc = ph_c[mt][r][jn], ps = ph_s[mt][r][jn];
            a[mt][jn * 2 + r] = td_half_pack(pc, ps);
            ph_c[mt][r][jn] = pc * st_c[mt][r] - ps * st_s[mt][r];
            ph_s[mt][r][jn] = pc * st_s[mt][r] + ps * st_c[mt][r];
          }
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
      {
        const uint2 b = bs[(kk * NT + nt) * 32];
#pragma unroll
        for (int mt = 0; mt < TD_HALF_MT; mt++)
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                       "{%0,%1,%2,%3};"
                       : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                       : "r"(a[mt][0]), "r"(a[mt][1]), "r"(a[mt][2]), "r"(a[mt][3]), "r"(b.x), "r"(b.y));
      }
    }
    __syncthreads(); // buffer (c & 1) is refilled by issue(c + 2)
  }

  // lane (g, tq) holds (Re, Im) of (F1 C)[row, q] for q = col0 + 4 nt + tq at rows g and g + 8 of each m-tile
  const float *isc = inv_scale + (size_t)knot * n_cols + col0;
#pragma unroll
  for (int mt = 0; mt < TD_HALF_MT; mt++)
#pragma unroll
    for (int r = 0; r < 2; r++)
    {
      const int row = row_base + mt * 16 + r * 8;
      const float4 v = s_pt[row];
      float hr = 0.f, hi = 0.f;
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
      {
        const int q = nt * 4 + tq;
        const float gr = acc[mt][nt][2 * r], gi = acc[mt][nt][2 * r + 1];
        float x = (float)col_m[col0 + q] * v.y + (float)col_k[col0 + q] * v.z;
        x = fmaf(-rintf(x * 0.159154943f), 6.28318531f, x); // |x| <= pi for the fast intrinsic
        float sn, cs;
        __sincosf(x, &sn, &cs);
        const float fc = cs * isc[q], fs = -sn * isc[q];
        hr += fc * gr - fs * gi;
        hi += fc * gi + fs * gr;
      }
      hr += __shfl_xor_sync(0xffffffff, hr, 1);
      hi += __shfl_xor_sync(0xffffffff, hi, 1);
      hr += __shfl_xor_sync(0xffffffff, hr, 2);
      hi += __shfl_xor_sync(0xffffffff, hi, 2);
      const int i = block_first + row;
      if (tq == 0 && i < end_ind)
      {
        if (gridDim.z == 1)
          waveform[i] = cmplx(waveform[i].real() + (double)hr, waveform[i].imag() + (double)hi);
        else
          atomicAddComplex(&waveform[i], cmplx((double)hr, (double)hi));
      }
    }
#else
  __trap(); // not compiled for this architecture; get_waveform_half checks the device first
#endif
}

template <int NT>
static void td_half_launch(dim3 grid, cmplx *waveform, double *t_knots, double *phase_interp_array, uint2 *B_frag,
                           float *inv_scale, const int *col_m, const int *col_k, int *dense_knot_bounds, int n_knots,
                           int n_ksteps, int n_min, double t0, double delta_t, bool use_custom_t_grid,
                           double *custom_t_grid, cudaStream_t stream)
{
  td_half_sum<NT><<<grid, TD_HALF_WARPS * 32, 0, stream>>>(waveform, t_knots, phase_interp_array, B_frag, inv_scale, col_m, col_k,
                                                dense_knot_bounds, n_knots, n_ksteps, n_min, t0, delta_t,
                                                use_custom_t_grid, custom_t_grid);
}

#endif // __CUDACC__

#ifdef __CUDACC__

// Host-side plan for the half-precision sum
//
// The kernel evaluates sum_q F2[t, q] (F1 C)[t, q], with one column q of C per distinct (m', k') (the
// modes' (m, k) and, for m != 0, their conjugates (-m, -k), in lexicographic order) and one pair of rows
// per n' in [n_min, n_max], symmetric so that the conjugate -n is included. Each mode is scattered into
// cell (n, (m, k)) with its Y+ term and, for m != 0, into (-n, (-m, -k)) with its conjugate Y- term.
struct TDHalfPlan
{
  // cell_offsets[n_cells + 1], entry_mode[n_entries], entry_kind[n_entries], col_m[n_cols], col_k[n_cols]
  std::vector<int> data;
  int n_entries, n_min, n_ksteps, nt_block, n_col_blocks, n_cols, n_cols_used;
};

static TDHalfPlan td_half_build_plan(const std::vector<int> &mode_inds, int num_modes)
{
  const int *l = mode_inds.data(), *m = l + num_modes, *k = m + num_modes, *n = k + num_modes;
  TDHalfPlan plan;

  std::vector<std::pair<int, int>> cols;
  cols.reserve(2 * num_modes);
  int n_lo = n[0], n_hi = n[0], n_entries = 0;
  for (int j = 0; j < num_modes; j++)
  {
    cols.emplace_back(m[j], k[j]);
    n_entries++;
    if (m[j] != 0)
    {
      cols.emplace_back(-m[j], -k[j]);
      n_entries++;
    }
    n_lo = std::min(n_lo, n[j]);
    n_hi = std::max(n_hi, n[j]);
  }
  std::sort(cols.begin(), cols.end());
  cols.erase(std::unique(cols.begin(), cols.end()), cols.end());

  const int n_cols_used = (int)cols.size();
  const int nt_total = (2 * n_cols_used + 7) / 8;
  const int n_col_blocks = (nt_total + TD_HALF_MAX_NT - 1) / TD_HALF_MAX_NT;
  const int nt_block = (nt_total + n_col_blocks - 1) / n_col_blocks;
  const int n_cols = nt_block * n_col_blocks * 4;
  const int n_min = std::min(n_lo, -n_hi);
  const int n_range = std::max(n_hi, -n_lo) - n_min + 1;
  const int n_ksteps = (n_range + 1) / 2; // each k-step covers two values of n'
  const int n_cells = 2 * n_ksteps * n_cols;

  auto col_of = [&](int mm, int kk)
  { return (int)(std::lower_bound(cols.begin(), cols.end(), std::make_pair(mm, kk)) - cols.begin()); };

  // entries in mode order (Y+ then the conjugate of each mode), so that a counting sort by cell leaves
  // each cell sorted by mode
  std::vector<int> cell(n_entries), kind(n_entries), mode(n_entries);
  for (int j = 0, e = 0; j < num_modes; j++)
  {
    cell[e] = (n[j] - n_min) * n_cols + col_of(m[j], k[j]);
    kind[e] = 0;
    mode[e++] = j;
    if (m[j] != 0)
    {
      cell[e] = (-n[j] - n_min) * n_cols + col_of(-m[j], -k[j]);
      kind[e] = ((l[j] + k[j]) & 1) ? -1 : 1; // conjugate mode symmetry factor (-1)^(l + k)
      mode[e++] = j;
    }
  }

  plan.data.assign((size_t)n_cells + 1 + 2 * (size_t)n_entries + 2 * (size_t)n_cols, 0);
  int *offsets = plan.data.data();
  int *entry_mode = offsets + n_cells + 1;
  int *entry_kind = entry_mode + n_entries;
  int *col_m = entry_kind + n_entries;
  int *col_k = col_m + n_cols;
  for (int e = 0; e < n_entries; e++)
    offsets[cell[e] + 1]++;
  for (int c = 0; c < n_cells; c++)
    offsets[c + 1] += offsets[c];
  std::vector<int> fill(offsets, offsets + n_cells);
  for (int e = 0; e < n_entries; e++)
  {
    const int pos = fill[cell[e]]++;
    entry_mode[pos] = mode[e];
    entry_kind[pos] = kind[e];
  }
  for (int q = 0; q < n_cols_used; q++)
  {
    col_m[q] = cols[q].first;
    col_k[q] = cols[q].second;
  }

  plan.n_entries = n_entries;
  plan.n_min = n_min;
  plan.n_ksteps = n_ksteps;
  plan.nt_block = nt_block;
  plan.n_col_blocks = n_col_blocks;
  plan.n_cols = n_cols;
  plan.n_cols_used = n_cols_used;
  return plan;
}

static size_t td_half_align(size_t bytes) { return (bytes + 255) & ~(size_t)255; }
#endif

void get_waveform_half(cmplx *d_waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                       cmplx *d_Ylms, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes,
                       bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t, bool time_derivative,
                       int dev, void *stream)
{
#ifdef __CUDACC__
  cudaSetDevice(dev);
  // all work goes on the caller's stream (see make_waveform_impl)
  cudaStream_t s = (cudaStream_t)stream;
  int cc_major = 0;
  gpuErrchk(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
  if (cc_major < 8)
    throw std::invalid_argument("precision='half' needs a GPU of compute capability 8.0 or newer (tensor-core fp16 mma).");
  if (n_knots < 2 || num_teuk_modes == 0)
    return;
  const int n_segs = n_knots - 1;

  // the plan needs the mode indices on the host; the grid needs the knot bounds
  std::vector<int> host_modes((size_t)4 * num_teuk_modes), bounds(n_knots);
  gpuErrchk(cudaMemcpyAsync(host_modes.data(), mode_inds, host_modes.size() * sizeof(int), cudaMemcpyDeviceToHost, s));
  gpuErrchk(cudaMemcpyAsync(bounds.data(), dense_knot_bounds, n_knots * sizeof(int), cudaMemcpyDeviceToHost, s));
  gpuErrchk(cudaStreamSynchronize(s));
  const TDHalfPlan plan = td_half_build_plan(host_modes, num_teuk_modes);
  const int n_cols = plan.n_cols, n_ksteps = plan.n_ksteps, n_entries = plan.n_entries;
  const int n_cells = 2 * n_ksteps * n_cols;

  // one scratch allocation: plan, C (complex, per segment), per-column maxima, fp16 B fragments and 1 / scale
  const size_t plan_bytes = td_half_align(plan.data.size() * sizeof(int));
  const size_t C_bytes = td_half_align((size_t)n_segs * n_cells * 4 * sizeof(double2));
  const size_t cmax_bytes = td_half_align((size_t)n_segs * n_cols * sizeof(unsigned long long));
  const size_t B_bytes = td_half_align((size_t)n_segs * n_ksteps * 16 * n_cols * sizeof(unsigned int));
  const size_t scale_bytes = td_half_align((size_t)n_segs * n_cols * sizeof(float));
  char *scratch = nullptr;
  gpuErrchk(cudaMallocFromPoolAsync((void **)&scratch, plan_bytes + C_bytes + cmax_bytes + B_bytes + scale_bytes,
                                    few_scratch_pool(dev), s));
  int *d_plan = (int *)scratch;
  double2 *C_work = (double2 *)(scratch + plan_bytes);
  unsigned long long *cmax_work = (unsigned long long *)(scratch + plan_bytes + C_bytes);
  uint2 *B_frag = (uint2 *)(scratch + plan_bytes + C_bytes + cmax_bytes);
  float *inv_scale = (float *)(scratch + plan_bytes + C_bytes + cmax_bytes + B_bytes);

  const int *cell_offsets = d_plan;
  const int *entry_mode = cell_offsets + n_cells + 1;
  const int *entry_kind = entry_mode + n_entries;
  const int *col_m = entry_kind + n_entries;
  const int *col_k = col_m + n_cols;

  gpuErrchk(cudaMemcpyAsync(d_plan, plan.data.data(), plan.data.size() * sizeof(int), cudaMemcpyHostToDevice, s));
  gpuErrchk(cudaMemsetAsync(cmax_work, 0, (size_t)n_segs * n_cols * sizeof(unsigned long long), s));
  const long long n_c = (long long)n_segs * n_cells * 4;
  const unsigned int c_blocks = (unsigned int)((n_c + TD_HALF_PREP_THREADS - 1) / TD_HALF_PREP_THREADS);
  if (time_derivative)
    td_half_prep_c<true><<<c_blocks, TD_HALF_PREP_THREADS, 0, s>>>(
        C_work, cmax_work, interp_array, t_knots, phase_interp_array, d_Ylms, cell_offsets, entry_mode, entry_kind,
        col_m, col_k, plan.n_min, n_knots, num_teuk_modes, n_cells, n_cols);
  else
    td_half_prep_c<false><<<c_blocks, TD_HALF_PREP_THREADS, 0, s>>>(
        C_work, cmax_work, interp_array, t_knots, phase_interp_array, d_Ylms, cell_offsets, entry_mode, entry_kind,
        col_m, col_k, plan.n_min, n_knots, num_teuk_modes, n_cells, n_cols);
  gpuErrchk(cudaGetLastError());
  const long long n_w = (long long)n_segs * plan.n_col_blocks * n_ksteps * plan.nt_block * 32;
  td_half_prep_frag<<<(unsigned int)((n_w + TD_HALF_PREP_THREADS - 1) / TD_HALF_PREP_THREADS), TD_HALF_PREP_THREADS, 0, s>>>(
      B_frag, inv_scale, C_work, cmax_work, n_segs, n_ksteps, plan.nt_block, plan.n_col_blocks, plan.n_cols_used);
  gpuErrchk(cudaGetLastError());

  // grid sized by the busiest knot interval, as in make_waveform_impl
  constexpr int PTS = TD_HALF_WARPS * TD_HALF_MT * 16;
  int max_blocks_x = 1;
  for (int i = 0; i < n_segs; i++)
    max_blocks_x = std::max(max_blocks_x, (bounds[i + 1] - bounds[i] + PTS - 1) / PTS);
  const dim3 grid(max_blocks_x, n_segs, plan.n_col_blocks);

  using Launch = void (*)(dim3, cmplx *, double *, double *, uint2 *, float *, const int *, const int *, int *, int, int,
                          int, double, double, bool, double *, cudaStream_t);
  static const Launch launches[TD_HALF_MAX_NT] = {td_half_launch<1>, td_half_launch<2>, td_half_launch<3>,
                                                  td_half_launch<4>, td_half_launch<5>, td_half_launch<6>,
                                                  td_half_launch<7>, td_half_launch<8>};
  launches[plan.nt_block - 1](grid, d_waveform, t_knots, phase_interp_array, B_frag, inv_scale, col_m, col_k,
                              dense_knot_bounds, n_knots, n_ksteps, plan.n_min, t0, delta_t, use_custom_t_grid,
                              custom_t_grid, s);
  gpuErrchk(cudaGetLastError());
  gpuErrchk(cudaFreeAsync(scratch, s));
  gpuErrchk(cudaStreamSynchronize(s));
#else
  throw std::invalid_argument("precision='half' is only available on GPU backends.");
#endif
}

// make a frequency domain waveform in parallel
// this uses an efficient summation by loading mode information into shared memory
// shared memory is leveraged heavily

//  Copyright (c) 2006 Xiaogang Zhang
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Modified Bessel functions of the first and second kind of fractional order

const double epsilon = 2.2204460492503131e-016;
const int max_series_iterations = 1;
const double log_max_value = 709.0;
const double max_value = 1.79769e+308;
const int max_factorial = 170;
const double euler = 0.577215664901532860606;


CUDA_CALLABLE_MEMBER
int iround(double x)
{
    double remain = fmod(x, 1.0);
    double temp;
    if (remain >= 0.5)
    {
        temp = ceil(x);
    }
    else
    {
        temp = floor(x);
    }
   return int(temp);
}

CUDA_CALLABLE_MEMBER
double tgamma1pm1(double dz)
{
  return tgamma(dz + 1.) - 1.;
}


// Calculate K(v, x) and K(v+1, x) by method analogous to
// Temme, Journal of Computational Physics, vol 21, 343 (1976)
CUDA_CALLABLE_MEMBER
int temme_ik(double v, cmplx x, cmplx* K, cmplx* K1)
{
    cmplx f, h, p, q, coef, sum, sum1;
    cmplx a, b, c, d, sigma, gamma1, gamma2;
    unsigned long kk;
    double k, tolerance;

    // |x| <= 2, Temme series converge rapidly
    // |x| > 2, the larger the |x|, the slower the convergence
    //BOOST_ASSERT(abs(x) <= 2);
    //BOOST_ASSERT(abs(v) <= 0.5f);

    double gp = tgamma1pm1(v);
    double gm = tgamma1pm1(-v);

    a = log(x / 2.);
    b = exp(v * a);
    sigma = -a * v;

    c = abs(v) < epsilon ?
       1.0 : sin(M_PI * v) / (v * M_PI);
    d = abs(sigma) < epsilon ?
        1.0 : sinh(sigma) / sigma;
    gamma1 = abs(cmplx(v, 0.0)) < epsilon ?
        -euler : (0.5 / v) * (gp - gm) * c;
    gamma2 = (2. + gp + gm) * c / 2.;

    // initial values
    p = (gp + 1.) / (2. * b);
    q = (1. + gm) * b / 2.;
    f = (cosh(sigma) * gamma1 + d * (-a) * gamma2) / c;
    h = p;
    coef = 1.;
    sum = coef * f;
    sum1 = coef * h;

    // series summation
    tolerance = epsilon;
    for (kk = 1; kk < max_series_iterations; kk++)
    {
        k = double(kk);

        f = (k * f + p + q) / (k*k - v*v);
        p /= k - v;
        q /= k + v;
        h = p - k * f;
        coef *= x * x / (4. * k);
        sum += coef * f;
        sum1 += coef * h;
        if (abs(coef * f) < abs(sum) * tolerance)
        {
           break;
        }
    }

    *K = sum;
    *K1 = 2. * sum1 / x;

    return 0;
}



// Calculate K(v, x) and K(v+1, x) by evaluating continued fraction
// z1 / z0 = U(v+1.5, 2v+1, 2x) / U(v+0.5, 2v+1, 2x), see
// Thompson and Barnett, Computer Physics Communications, vol 47, 245 (1987)
CUDA_CALLABLE_MEMBER
int CF2_ik(double v, cmplx x, cmplx* Kv, cmplx* Kv1)
{
    double tolerance;
    cmplx S, C, Q, D, f, a, b, q, delta, current, prev;
    unsigned long k;

    // |x| >= |v|, CF2_ik converges rapidly
    // |x| -> 0, CF2_ik fails to converge

    // TODO: deal with this line
    //assert(abs(x) > 1);

    // Steed's algorithm, see Thompson and Barnett,
    // Journal of Computational Physics, vol 64, 490 (1986)
    tolerance = epsilon;
    a = v * v - 0.25f;
    b = 2. * (x + 1.);                              // b1
    D = 1. / b;                                    // D1 = 1 / b1
    f = delta = D;                                // f1 = delta1 = D1, coincidence
    prev = 0;                                     // q0
    current = 1;                                  // q1
    Q = C = -a;                                   // Q1 = C1 because q1 = 1
    S = 1. + Q * delta;                            // S1

    for (k = 2; k < max_series_iterations; k++)     // starting from 2
    {
        // continued fraction f = z1 / z0
        a -= 2 * (k - 1);
        b += 2;
        D = 1. / (b + a * D);
        delta *= b * D - 1.;
        f += delta;

        // series summation S = 1 + \sum_{n=1}^{\infty} C_n * z_n / z_0
        q = (prev - (b - 2.) * current) / a;
        prev = current;
        current = q;                        // forward recurrence for q
        C *= -a / double(k);
        Q += C * q;
        S += Q * delta;
        //
        // Under some circumstances q can grow very small and C very
        // large, leading to under/overflow.  This is particularly an
        // issue for types which have many digits precision but a narrow
        // exponent range.  A typical example being a "double double" type.
        // To avoid this situation we can normalise q (and related prev/current)
        // and C.  All other variables remain unchanged in value.  A typical
        // test case occurs when x is close to 2, for example cyl_bessel_k(9.125, 2.125).
        //
        if(abs(q) < epsilon)
        {
           C *= q;
           prev /= q;
           current /= q;
           q = 1;
        }

        // S converges slower than f
        if (abs(Q * delta) < abs(S) * tolerance)
        {
           break;
        }
    }

    if(abs(x) >= log_max_value)
       *Kv = gcmplx::exp(0.5 * log(M_PI / (2. * x)) - x - log(S));
    else
      *Kv = sqrt(M_PI / (2. * x)) * gcmplx::exp(-x) / S;
    *Kv1 = *Kv * (0.5 + v + x + (v * v - 0.25) * f) / x;
    return 0;
}


// Compute I(v, x) and K(v, x) simultaneously by Temme's method, see
// Temme, Journal of Computational Physics, vol 19, 324 (1975)
CUDA_CALLABLE_MEMBER
int bessel_ik(double v, cmplx x, cmplx* K)
{
    // Kv1 = K_(v+1), fv = I_(v+1) / I_v
    // Ku1 = K_(u+1), fu = I_(u+1) / I_u
    double u;
    cmplx Iv, Kv, Kv1, Ku, Ku1, fv;
    cmplx W, current, prev, next;
    bool reflect = false;
    unsigned n, k;

    if (v < 0)
    {
        reflect = true;
        v = -v;                             // v is non-negative from here
    }
    n = iround(v);
    u = v - n;                              // -1/2 <= u < 1/2

    // x is positive until reflection
    //W = 1 / x;                                 // Wronskian
    if (abs(x) <= 2)                                // x in (0, 2]
    {
       temme_ik(u, x, &Ku, &Ku1);             // Temme series
    }
    else                                       // x in (2, \infty)
    {
        CF2_ik(u, x, &Ku, &Ku1);           // continued fraction CF2_ik
    }


    prev = Ku;
    current = Ku1;

    cmplx scale = 1.0;

    Kv = prev;
    Kv1 = current;

    *K = Kv / scale;

    return 0;
}

CUDA_CALLABLE_MEMBER
cmplx kve(double v, cmplx x)
{
    cmplx K;
    bessel_ik(v, x, &K);
    return K * gcmplx::exp(x);
}

#define MAX_SEGMENTS_BLOCK 400

CUDA_CALLABLE_MEMBER
cmplx SPAFunc(const double x)
{

    // $x = (2\pi/3)\dot f^3/\ddot f^2$. Returns $-(i \sqrt{x} e^{-i x} K_{1/3}(-i x))$, the negative
    // of the usual SPA function (checked against scipy's kv in both branches below). Callers
    // account for the sign: make_waveform_fd omits the leading minus of the uniform approximation.
  cmplx II(0.0, 1.0);
  cmplx ans;
  const double Gamp13 = 2.67893853470774763;  // Gamma(1/3)
  const double Gamm13 = -4.06235381827920125; // Gamma(-1/3);
  if (abs(x) <= 7.) {
    const cmplx xx = ((cmplx)x);
    const cmplx tmp_p = pow(xx,1./6.);//cbrt(sqrt(x));//
    const cmplx pref1 = gcmplx::exp(-2.*M_PI*II/3.)*tmp_p*tmp_p*tmp_p*tmp_p*tmp_p*Gamm13/1.2599210498948732; //pow(2., 1./3.);
    const cmplx pref2 = gcmplx::exp(-M_PI*II/3.)*tmp_p*Gamp13/1.5874010519681994748;//pow(2., 2./3.);
    const double x2 = x*x;

    const double c1_0 = 0.5, c1_2 = -0.09375, c1_4 = 0.0050223214285714285714;
    const double c1_6 = -0.00012555803571428571429, c1_8 = 1.8109332074175824176e-6;
    const double c1_10 = -1.6977498819539835165e-8, c1_12 = 1.1169407118118312608e-10;
    const double c1_14 = -5.4396463237589184781e-13, c1_16 = 2.0398673714095944293e-15;
    const double c1_18 = -6.0710338434809358015e-18, c1_20 = 1.4687985105195812423e-20;
    const double c1_22 = -2.9454515585285720100e-23, c1_24 = 4.9754249299469121790e-26;
    const double c1_26 = -7.1760936489618925658e-29;

    const double ser1 = c1_0 + x2*(c1_2 + x2*(c1_4 + x2*(c1_6 + x2*(c1_8 + x2*(c1_10 + x2*(c1_12 + x2*(c1_14 + x2*(c1_16 + x2*(c1_18 + x2*(c1_20 + x2*(c1_22 + x2*(c1_24 + x2*c1_26))))))))))));

    const double c2_0 = 1., c2_2 = -0.375, c2_4 = 0.028125, c2_6 = -0.00087890625;
    const double c2_8 = 0.000014981356534090909091, c2_10 = -1.6051453429383116883e-7;
    const double c2_12 = 1.1802539286311115355e-9, c2_14 = -6.3227889033809546546e-12;
    const double c2_16 = 2.5772237377911499951e-14, c2_18 = -8.2603324929203525483e-17;
    const double c2_20 = 2.1362928861000911763e-19, c2_22 = -4.5517604107246260858e-22;
    const double c2_24 = 8.1281435905796894390e-25, c2_26 = -1.2340298973552160079e-27;

    const double ser2 = c2_0 + x2*(c2_2 + x2*(c2_4 + x2*(c2_6 + x2*(c2_8 + x2*(c2_10 + x2*(c2_12 + x2*(c2_14 + x2*(c2_16 + x2*(c2_18 + x2*(c2_20 + x2*(c2_22 + x2*(c2_24 + x2*c2_26))))))))))));

    ans = gcmplx::exp(-II*x)*(pref1*ser1 + pref2*ser2);
  } else {
    const cmplx y = 1./x;
    const cmplx pref = gcmplx::exp(-0.75*II*M_PI)*sqrt(0.5*M_PI);

    const cmplx c_0 = II, c_1 = 0.069444444444444444444, c_2 = -0.037133487654320987654*II;
    const cmplx c_3 = -0.037993059127800640146, c_4 = 0.057649190412669721333*II;
    const cmplx c_5 = 0.11609906402551541102, c_6 = -0.29159139923075051147*II;
    const cmplx c_7 = -0.87766696951001691647, c_8 = 3.0794530301731669934*II;

    cmplx ser = c_0+y*(c_1+y*(c_2+y*(c_3+y*(c_4+y*(c_5+y*(c_6+y*(c_7+y*c_8)))))));

    ans = pref*ser;
  }
  return(ans);
}


/////////////////////////////////
/////////
/////////  FREQUENCY-DOMAIN (STATIONARY-PHASE) SUMMATION
/////////
/////////////////////////////////

#define FD_NUM_THREADS 256
// Newton polishing on the exact phase-spline frequency is skipped when |Fdot| is below this
// fraction of |Fddot| * (segment width), i.e. close to a frequency turnover.
#define FD_TURNOVER_EPS 1e-8
// Relative width (in units of the segment width, or of its frequency span) of the window around
// a knot inside which a stationary point is assigned to a segment by comparing frequencies with
// the knot frequency, instead of comparing its round-off-affected root time with the knot time.
#define FD_KNOT_EPS 1.4901161193847656e-08 // sqrt(DBL_EPSILON)

// Phase and mode-frequency derivatives of one (m, k, n) mode at x = t - t_knot.
// F = d(phase)/dt / 2 pi, Fdot = dF/dt, Fddot = d^2F/dt^2.
typedef struct
{
  double phase;
  double F;
  double Fdot;
  double Fddot;
} FDModeState;

// Evaluates the 8-coefficient phase splines (layout shared with make_waveform:
// phase_interp_array[c * 3 * n_knots + 3 * knot + phase]) and their first three
// derivatives, and combines them into the (m, k, n) mode.
CUDA_CALLABLE_MEMBER
FDModeState fd_mode_state(const double *phase_interp_array, int n_knots, int knot, double h, double x, int m, int k, int n)
{
  const int stride = 3 * n_knots;
  const int mkn[3] = {m, k, n};
  const double s = x / h;
  const double s1 = 1.0 - s;
  const double s2 = s * s, s3 = s2 * s, s4 = s3 * s, s5 = s4 * s, s6 = s5 * s;

  FDModeState out = {0.0, 0.0, 0.0, 0.0};
  for (int p = 0; p < 3; p++)
  {
    if (mkn[p] == 0)
      continue;
    const double *c = phase_interp_array + 3 * knot + p;
    const double c0 = c[0], c1 = c[stride], c2 = c[2 * stride], c3 = c[3 * stride];
    const double c4 = c[4 * stride], c5 = c[5 * stride], c6 = c[6 * stride], c7 = c[7 * stride];

    const double val = c0 + s * (c1 + s1 * (c2 + s * (c3 + s1 * (c4 + s * (c5 + s1 * (c6 + s * c7))))));
    const double d1 = c1 + c2 * (1. - 2. * s) + c3 * (2. * s - 3. * s2) + c4 * (2. * s - 6. * s2 + 4. * s3) + c5 * (3. * s2 - 8. * s3 + 5. * s4) + c6 * (3. * s2 - 12. * s3 + 15. * s4 - 6. * s5) + c7 * (4. * s3 - 15. * s4 + 18. * s5 - 7. * s6);
    const double d2 = -2. * c2 + c3 * (2. - 6. * s) + c4 * (2. - 12. * s + 12. * s2) + c5 * (6. * s - 24. * s2 + 20. * s3) + c6 * (6. * s - 36. * s2 + 60. * s3 - 30. * s4) + c7 * (12. * s2 - 60. * s3 + 90. * s4 - 42. * s5);
    const double d3 = -6. * c3 + c4 * (-12. + 24. * s) + c5 * (6. - 48. * s + 60. * s2) + c6 * (6. - 72. * s + 180. * s2 - 120. * s3) + c7 * (24. * s - 180. * s2 + 360. * s3 - 210. * s4);

    out.phase += mkn[p] * val;
    out.F += mkn[p] * d1;
    out.Fdot += mkn[p] * d2;
    out.Fddot += mkn[p] * d3;
  }
  out.F /= (2. * M_PI * h);
  out.Fdot /= (2. * M_PI * h * h);
  out.Fddot /= (2. * M_PI * h * h * h);
  return out;
}

CUDA_CALLABLE_MEMBER
inline double fd_cubic(const double *c, double x)
{
  return c[0] + x * (c[1] + x * (c[2] + x * c[3]));
}

// Cubic Hermite model of the mode frequency on knot interval seg, in x = t - t_knots[seg],
// matching the exact frequency and its derivative at both ends. c[0..3] are the monomial
// coefficients; *h_out is the interval width.
CUDA_CALLABLE_MEMBER
void fd_segment_hermite(const double *phase_interp_array, const double *t_knots, int n_knots, int seg, int m, int k, int n, double *c, double *h_out)
{
  const double h = t_knots[seg + 1] - t_knots[seg];
  const FDModeState a = fd_mode_state(phase_interp_array, n_knots, seg, h, 0.0, m, k, n);
  const FDModeState b = fd_mode_state(phase_interp_array, n_knots, seg, h, h, m, k, n);
  const double slope = (b.F - a.F) / h;
  c[0] = a.F;
  c[1] = a.Fdot;
  c[2] = (3. * slope - 2. * a.Fdot - b.Fdot) / h;
  c[3] = (a.Fdot + b.Fdot - 2. * slope) / (h * h);
  *h_out = h;
}

// Critical points of the cubic strictly inside (0, h), sorted ascending; returns how many (0-2).
// Uses the cancellation-free form of the quadratic formula, so a vanishing leading
// coefficient is harmless.
CUDA_CALLABLE_MEMBER
int fd_cubic_critical_points(const double *c, double h, double *xc)
{
  const double a = 3. * c[3], b = 2. * c[2], cc = c[1];
  double r[2];
  int nr = 0;
  if (a == 0.0)
  {
    if (b != 0.0)
      r[nr++] = -cc / b;
  }
  else
  {
    const double disc = b * b - 4. * a * cc;
    if (disc >= 0.0)
    {
      const double q = -0.5 * (b + copysign(sqrt(disc), b));
      if (q != 0.0)
      {
        r[nr++] = q / a;
        r[nr++] = cc / q;
      }
      else
      {
        r[nr++] = 0.0;
      }
    }
  }
  int count = 0;
  for (int i = 0; i < nr; i++)
  {
    if (r[i] > 0.0 && r[i] < h)
      xc[count++] = r[i];
  }
  if (count == 2 && xc[0] > xc[1])
  {
    const double tmp = xc[0];
    xc[0] = xc[1];
    xc[1] = tmp;
  }
  return count;
}

CUDA_CALLABLE_MEMBER
inline int fd_lower_bound(const double *f, int n_f, double v)
{
  int lo = 0, hi = n_f;
  while (lo < hi)
  {
    const int mid = lo + (hi - lo) / 2;
    if (f[mid] < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

CUDA_CALLABLE_MEMBER
inline int fd_upper_bound(const double *f, int n_f, double v)
{
  int lo = 0, hi = n_f;
  while (lo < hi)
  {
    const int mid = lo + (hi - lo) / 2;
    if (f[mid] <= v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// Part [xa, xb] of knot interval seg, in x = t - t_knots[seg], that lies inside the time window
// [t_lo, t_hi]. Empty when xa > xb. Computed as differences from the knot time, so a window equal
// to the trajectory span reproduces [0, h] exactly.
CUDA_CALLABLE_MEMBER
inline void fd_segment_window(const double *t_knots, int seg, double h, double t_lo, double t_hi, double *xa, double *xb)
{
  *xa = fmax(0.0, t_lo - t_knots[seg]);
  *xb = fmin(h, t_hi - t_knots[seg]);
}

// For every (mode, knot interval), the inclusive index range [bin_start, bin_end] of sorted grid
// frequencies f with sign * f inside the range of the mode's Hermite frequency model on the part
// of that interval inside the time window [t_lo, t_hi]. Output arrays have shape
// (num_modes, n_knots - 1); an empty range has end < start.
CUDA_KERNEL
void fd_bin_ranges(int *bin_start, int *bin_end, const double *t_knots, const double *phase_interp_array, const int *mode_inds,
                   int n_knots, int num_modes, const double *f_grid, int n_f, double sign, double t_lo, double t_hi)
{
  const int n_seg = n_knots - 1;
  const int total = num_modes * n_seg;
#ifdef __CUDACC__
  const int start = blockIdx.x * blockDim.x + threadIdx.x;
  const int diff = blockDim.x * gridDim.x;
#else
  const int start = 0;
  const int diff = 1;
#endif
  for (int idx = start; idx < total; idx += diff)
  {
    const int mode = idx / n_seg;
    const int seg = idx % n_seg;
    const int m = mode_inds[num_modes + mode];
    const int k = mode_inds[2 * num_modes + mode];
    const int n = mode_inds[3 * num_modes + mode];
    if (m == 0 && k == 0 && n == 0)
    {
      bin_start[idx] = 0;
      bin_end[idx] = -1;
      continue;
    }

    double c[4], h, xa, xb;
    fd_segment_hermite(phase_interp_array, t_knots, n_knots, seg, m, k, n, c, &h);
    fd_segment_window(t_knots, seg, h, t_lo, t_hi, &xa, &xb);
    if (!(xa <= xb))
    {
      bin_start[idx] = 0;
      bin_end[idx] = -1;
      continue;
    }
    double Fmin = fmin(fd_cubic(c, xa), fd_cubic(c, xb));
    double Fmax = fmax(fd_cubic(c, xa), fd_cubic(c, xb));
    double xc[2];
    const int nc = fd_cubic_critical_points(c, h, xc);
    for (int i = 0; i < nc; i++)
    {
      if (xc[i] <= xa || xc[i] >= xb)
        continue;
      const double v = fd_cubic(c, xc[i]);
      Fmin = fmin(Fmin, v);
      Fmax = fmax(Fmax, v);
    }
    // widen by the knot window plus a few ulps, so bins whose stationary point sits at a knot are
    // visited by both neighbouring segments whatever the round-off; make_waveform_fd then assigns
    // each such stationary point to exactly one of them
    const double pad = FD_KNOT_EPS * (Fmax - Fmin) + 4.0 * DBL_EPSILON * fmax(fabs(Fmin), fabs(Fmax));
    Fmin -= pad;
    Fmax += pad;
    const double lo = (sign > 0.0) ? Fmin : -Fmax;
    const double hi = (sign > 0.0) ? Fmax : -Fmin;
    bin_start[idx] = fd_lower_bound(f_grid, n_f, lo);
    bin_end[idx] = fd_upper_bound(f_grid, n_f, hi) - 1;
  }
}

void get_fd_bin_ranges(int *bin_start, int *bin_end, double *t_knots, double *phase_interp_array, int *mode_inds,
                       int n_knots, int num_modes, double *f_grid, int n_f, double sign, double t_lo, double t_hi, int dev,
                       void *stream)
{
#ifdef __CUDACC__
  cudaSetDevice(dev);
  // on the caller's stream, as in make_waveform_impl
  cudaStream_t s = (cudaStream_t)stream;
  const int total = num_modes * (n_knots - 1);
  int num_blocks = (total + FD_NUM_THREADS - 1) / FD_NUM_THREADS;
  if (num_blocks < 1)
    num_blocks = 1;
  fd_bin_ranges<<<num_blocks, FD_NUM_THREADS, 0, s>>>(bin_start, bin_end, t_knots, phase_interp_array, mode_inds,
                                                      n_knots, num_modes, f_grid, n_f, sign, t_lo, t_hi);
  gpuErrchk(cudaGetLastError());
  gpuErrchk(cudaStreamSynchronize(s));
#else
  fd_bin_ranges(bin_start, bin_end, t_knots, phase_interp_array, mode_inds, n_knots, num_modes, f_grid, n_f, sign, t_lo, t_hi);
#endif
}

// Closed-form real roots of the Hermite frequency cubic F_H(x) = F on one knot interval. Written
// in u = x / h. Everything independent of F is set up once per (mode, segment) by
// fd_cubic_prepare; per bin only the constant term changes (fd_cubic_roots).
//
// This is the legacy closed-form cubic solve in real arithmetic. A leading coefficient below
// sqrt(eps) of the largest coefficient switches to the stable quadratic (or linear) formula
// (this balances the error of dropping the cubic term against the cancellation error of the
// cubic formula), and the discriminant decides how many real roots exist, so complex roots
// never leak in as spurious stationary points.
#define FD_CUBIC_DEGENERATE_EPS 1.4901161193847656e-08 // sqrt(DBL_EPSILON)

typedef struct
{
  int order;         // 3 cubic, 2 quadratic, 1 linear, 0 constant (no roots)
  double h;          // interval width
  double a, b, c, d; // F_H = a u^3 + b u^2 + c u + d
  double shift;      // cubic: u = y + shift, y^3 + p y + q = 0
  double p;
  double q0;         // cubic: q = q0 - F / a
  double inv_a;
} FDCubicSolver;

CUDA_CALLABLE_MEMBER
FDCubicSolver fd_cubic_prepare(const double *hc, double h)
{
  FDCubicSolver sv;
  sv.h = h;
  sv.a = hc[3] * h * h * h;
  sv.b = hc[2] * h * h;
  sv.c = hc[1] * h;
  sv.d = hc[0];
  sv.shift = 0.0;
  sv.p = 0.0;
  sv.q0 = 0.0;
  sv.inv_a = 0.0;

  const double scale = fmax(fabs(sv.a), fmax(fabs(sv.b), fabs(sv.c)));
  if (scale == 0.0)
    sv.order = 0;
  else if (fabs(sv.a) > FD_CUBIC_DEGENERATE_EPS * scale)
  {
    sv.order = 3;
    sv.inv_a = 1.0 / sv.a;
    const double B = sv.b * sv.inv_a, C = sv.c * sv.inv_a, D = sv.d * sv.inv_a;
    sv.shift = -B / 3.0;
    sv.p = C - B * B / 3.0;
    sv.q0 = 2.0 * B * B * B / 27.0 - B * C / 3.0 + D;
  }
  else if (fabs(sv.b) > FD_CUBIC_DEGENERATE_EPS * scale)
    sv.order = 2;
  else
    sv.order = 1;
  return sv;
}

// Solutions x of F_H(x) = F in [-FD_KNOT_EPS h, (1 + FD_KNOT_EPS) h], clamped to [0, h]. Roots
// within the knot windows are kept on both sides of a knot; make_waveform_fd decides which of the
// two segments owns them. Exact duplicates (after clamping) count once. Returns how many (0-3).
CUDA_CALLABLE_MEMBER
int fd_cubic_roots(const FDCubicSolver *sv, double F, double *roots)
{
  double u[3];
  int nu = 0;
  const double e = sv->d - F;
  if (sv->order == 3)
  {
    const double q = sv->q0 - F * sv->inv_a;
    const double half_q = 0.5 * q;
    const double third_p = sv->p / 3.0;
    const double disc = half_q * half_q + third_p * third_p * third_p;
    if (disc > 0.0)
    {
      // one real root (Cardano), arranged so the two cube-root terms never cancel
      const double t = cbrt(fabs(half_q) + sqrt(disc));
      u[nu++] = -copysign(1.0, q) * (t - third_p / t) + sv->shift;
    }
    else if (third_p == 0.0)
    {
      u[nu++] = sv->shift; // triple root, p = q = 0
    }
    else
    {
      // three real roots (trigonometric form)
      const double r = sqrt(-third_p);
      const double cos_theta = fmax(-1.0, fmin(1.0, -half_q / (r * r * r)));
      const double theta = acos(cos_theta) / 3.0;
      for (int j = 0; j < 3; j++)
        u[nu++] = 2.0 * r * cos(theta - 2.0 * M_PI * j / 3.0) + sv->shift;
    }
  }
  else if (sv->order == 2)
  {
    const double disc = sv->c * sv->c - 4.0 * sv->b * e;
    if (disc >= 0.0)
    {
      const double qq = -0.5 * (sv->c + copysign(sqrt(disc), sv->c));
      u[nu++] = qq / sv->b;
      if (qq != 0.0)
        u[nu++] = e / qq;
    }
  }
  else if (sv->order == 1)
  {
    u[nu++] = -e / sv->c;
  }

  int count = 0;
  const double window = FD_KNOT_EPS * sv->h;
  for (int j = 0; j < nu; j++)
  {
    double x = u[j] * sv->h;
    // !(x >= -window) also rejects NaN
    if (!(x >= -window) || x > sv->h + window)
      continue;
    x = fmin(fmax(x, 0.0), sv->h);
    bool duplicate = false;
    for (int i = 0; i < count; i++)
      duplicate = duplicate || (roots[i] == x);
    if (!duplicate)
      roots[count++] = x;
  }
  return count;
}

CUDA_CALLABLE_MEMBER
inline void fd_accumulate(cmplx *target, cmplx value)
{
#ifdef __CUDA_ARCH__
  atomicAddComplex(target, value);
#else
  *target += value;
#endif
}

CUDA_CALLABLE_MEMBER
inline bool fd_isfinite(double v)
{
  return (v == v) && (fabs(v) <= 1.7976931348623157e308);
}

// Stationary-phase frequency-domain mode sum.
//
// For each (mode, knot interval) and each output bin i in [bin_start, bin_end], the target mode
// frequency is F = sign * f_grid[i]. S(F) = ∫ A e^{-iΦ} e^{2πiFt} dt is evaluated at every
// stationary point of the interval, and scattered as:
//   - sign > 0: conjugate term (-1)^(l+k) W- conj(S) to bin i (m != 0, write_conjugate), and the
//     plus term W+ S to mirror_inds[i] when write_mirror (skipped when that index is -1);
//   - sign < 0: plus term W+ S to bin i.
// Stationary points come from the closed-form Hermite cubic solve, optionally refined by
// polish_steps Newton steps on the exact phase-spline frequency (0 matches legacy).
// Output layout and grouping follow make_waveform.
CUDA_KERNEL
void make_waveform_fd(cmplx *waveform, const double *t_knots, const double *interp_array, const double *phase_interp_array,
                      const cmplx *weights, const int *mode_inds, const int *bin_start, const int *bin_end,
                      int n_knots, int num_modes, int n_out_array, const double *f_grid, const int *mirror_inds,
                      double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, const int *group_inds,
                      int polish_steps, double t_lo, double t_hi, bool time_derivative)
{
  const int n_seg = n_knots - 1;
  const int num_base = n_knots * (2 * num_modes);

#ifdef __CUDACC__
  const int seg_first = blockIdx.x, seg_diff = gridDim.x;
  const int mode_first = blockIdx.y, mode_diff = gridDim.y;
#else
  const int seg_first = 0, seg_diff = 1;
  const int mode_first = 0, mode_diff = 1;
#endif

  for (int mode = mode_first; mode < num_modes; mode += mode_diff)
  {
    const int l = mode_inds[mode];
    const int m = mode_inds[num_modes + mode];
    const int k = mode_inds[2 * num_modes + mode];
    const int n = mode_inds[3 * num_modes + mode];
    if (m == 0 && k == 0 && n == 0)
      continue;

    int group_idx = 0;
    if (group_modes)
    {
      group_idx = group_inds[mode];
      if (group_idx < 0)
        continue;
    }
    // 64-bit row offsets: row * n_out_array exceeds INT_MAX for large grouped outputs
    const size_t plus_offset = (size_t)(group_modes ? group_idx : 0) * n_out_array;
    const size_t conj_offset = (size_t)(group_modes ? group_idx + num_groups : 0) * n_out_array;
    const cmplx w_plus = weights[mode];
    const cmplx w_conj = weights[num_modes + mode] * (((l + k) & 1) ? -1.0 : 1.0); // conjugate mode symmetry factor

    for (int seg = seg_first; seg < n_seg; seg += seg_diff)
    {
      const int first_bin = bin_start[mode * n_seg + seg];
      const int last_bin = bin_end[mode * n_seg + seg];
      if (last_bin < first_bin)
        continue;

      double hc[4], h;
      fd_segment_hermite(phase_interp_array, t_knots, n_knots, seg, m, k, n, hc, &h);
      const FDCubicSolver solver = fd_cubic_prepare(hc, h);
      const bool last_seg = (seg == n_seg - 1);

      // only stationary points inside the time window [t_lo, t_hi] contribute
      double win_a, win_b;
      fd_segment_window(t_knots, seg, h, t_lo, t_hi, &win_a, &win_b);
      if (!(win_a <= win_b))
        continue;

      // A stationary point at an interior knot is found by both neighbouring intervals, with
      // root times perturbed by round-off. Inside the knot windows it is assigned by frequency
      // instead: the interval after the knot owns F on or beyond the knot frequency, in the
      // direction the frequency is moving there. Both intervals evaluate the knot state with
      // identical arguments, so they agree bit for bit. The ends of the trajectory have no
      // competing interval and are closed.
      // Known limitation: a frequency turnover lying within the window (~1e-8 h) of an interior
      // knot has both of its stationary points near the knot, and this rule assigns them to the
      // same side, so one of the two is dropped for bins just inside the turnover frequency.
      const double window = FD_KNOT_EPS * h;
      const FDModeState knot_lo = fd_mode_state(phase_interp_array, n_knots, seg, h, 0.0, m, k, n);
      FDModeState knot_hi = knot_lo;
      if (!last_seg)
        knot_hi = fd_mode_state(phase_interp_array, n_knots, seg + 1, t_knots[seg + 2] - t_knots[seg + 1], 0.0, m, k, n);

      const int ind_re = seg * (2 * num_modes) + mode;
      const int ind_im = ind_re + num_modes;
      const double re0 = interp_array[ind_re], re1 = interp_array[num_base + ind_re];
      const double re2 = interp_array[2 * num_base + ind_re], re3 = interp_array[3 * num_base + ind_re];
      const double im0 = interp_array[ind_im], im1 = interp_array[num_base + ind_im];
      const double im2 = interp_array[2 * num_base + ind_im], im3 = interp_array[3 * num_base + ind_im];

#ifdef __CUDACC__
      const int bin_first = first_bin + threadIdx.x, bin_diff = blockDim.x;
#else
      const int bin_first = first_bin, bin_diff = 1;
#endif
      for (int i = bin_first; i <= last_bin; i += bin_diff)
      {
        const double F = sign * f_grid[i];
        double roots[3];
        const int nroots = fd_cubic_roots(&solver, F, roots);
        if (nroots == 0)
          continue;

        cmplx S(0.0, 0.0);
        for (int r = 0; r < nroots; r++)
        {
          double x = roots[r];
          if (seg > 0 && x <= window && (F - knot_lo.F) * knot_lo.Fdot < 0.0)
            continue; // owned by the previous interval
          if (!last_seg && x >= h - window && !((F - knot_hi.F) * knot_hi.Fdot < 0.0))
            continue; // owned by the next interval
          FDModeState st = fd_mode_state(phase_interp_array, n_knots, seg, h, x, m, k, n);

          // optional polish on the exact phase-spline frequency; the neighbouring interval owns a root that leaves this one
          bool keep = true;
          for (int it = 0; it < polish_steps; it++)
          {
            if (fabs(st.Fdot) <= FD_TURNOVER_EPS * fabs(st.Fddot) * h)
              break;
            x -= (st.F - F) / st.Fdot;
            if (!(x >= -window) || x > h + window)
            {
              keep = false;
              break;
            }
            x = fmin(fmax(x, 0.0), h);
            st = fd_mode_state(phase_interp_array, n_knots, seg, h, x, m, k, n);
          }
          if (!keep || st.Fdot == 0.0 || x < win_a || x > win_b)
            continue;

          double amp_re = re0 + x * (re1 + x * (re2 + x * re3));
          double amp_im = im0 + x * (im1 + x * (im2 + x * im3));
          if (time_derivative)
          {
            // replace A by dA/dt - i A dPhi/dt
            const double damp_re = re1 + x * (2. * re2 + 3. * x * re3);
            const double damp_im = im1 + x * (2. * im2 + 3. * x * im3);
            const double dphase = 2. * M_PI * st.F;
            const double d_re = damp_re + dphase * amp_im;
            amp_im = damp_im - dphase * amp_re;
            amp_re = d_re;
          }

          cmplx amp_term2;
          if (st.Fddot == 0.0)
          {
            // large-x limit of the uniform approximation below
            amp_term2 = cmplx(cos(M_PI / 4.), -copysign(sin(M_PI / 4.), st.Fdot)) / sqrt(fabs(st.Fdot));
          }
          else
          {
            // x = (2 pi / 3) Fdot^3 / Fddot^2. SPAFunc(x) evaluates -i sqrt(x) e^{-ix} K_{1/3}(-ix)
            // (note the sign, checked against scipy's kv in both of its branches), so the uniform
            // approximation -(Fdot / |Fddot|) (2 / sqrt 3) [i sqrt(x) e^{-ix} K_{1/3}(-ix)] / sqrt(x)
            // carries a plus sign here. Its large-x limit is the Fddot = 0 branch above.
            const double arg = 2. * M_PI * st.Fdot * st.Fdot * st.Fdot / (3. * st.Fddot * st.Fddot);
            amp_term2 = st.Fdot / fabs(st.Fddot) * 2. / sqrt(3.) * SPAFunc(arg) / gcmplx::sqrt(cmplx(arg, 0.0));
          }

          const double t = t_knots[seg] + x;
          double sin_p, cos_p;
          few_sincos(2. * M_PI * F * t - st.phase, &sin_p, &cos_p);
          const cmplx contribution = cmplx(amp_re, amp_im) * amp_term2 * cmplx(cos_p, sin_p);
          if (fd_isfinite(contribution.real()) && fd_isfinite(contribution.imag()))
            S += contribution;
        }

        int plus_bin = -1, conj_bin = -1;
        if (sign > 0.0)
        {
          if (write_mirror)
            plus_bin = mirror_inds[i];
          if (write_conjugate && m != 0)
            conj_bin = i;
        }
        else
        {
          plus_bin = i;
        }
        if (plus_bin >= 0)
          fd_accumulate(&waveform[plus_offset + plus_bin], w_plus * S);
        if (conj_bin >= 0)
          fd_accumulate(&waveform[conj_offset + conj_bin], w_conj * gcmplx::conj(S));
      }
    }
  }
}

void get_waveform_fd(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                     cmplx *weights, int *mode_inds, int *bin_start, int *bin_end,
                     int n_knots, int num_modes, int n_out_array, double *f_grid, int *mirror_inds,
                     double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, int *group_inds, int polish_steps,
                     double t_lo, double t_hi, bool time_derivative, int dev, void *stream)
{
#ifdef __CUDACC__
  cudaSetDevice(dev);
  // on the caller's stream, as in make_waveform_impl
  cudaStream_t s = (cudaStream_t)stream;
  const int mode_blocks = num_modes < 65535 ? num_modes : 65535;
  dim3 grid(n_knots - 1, mode_blocks);
  make_waveform_fd<<<grid, FD_NUM_THREADS, 0, s>>>(waveform, t_knots, interp_array, phase_interp_array, weights, mode_inds,
                                             bin_start, bin_end, n_knots, num_modes, n_out_array, f_grid, mirror_inds,
                                             sign, write_conjugate, write_mirror, group_modes, num_groups, group_inds, polish_steps, t_lo, t_hi,
                                             time_derivative);
  gpuErrchk(cudaGetLastError());
  gpuErrchk(cudaStreamSynchronize(s));
#else
  make_waveform_fd(waveform, t_knots, interp_array, phase_interp_array, weights, mode_inds,
                   bin_start, bin_end, n_knots, num_modes, n_out_array, f_grid, mirror_inds,
                   sign, write_conjugate, write_mirror, group_modes, num_groups, group_inds, polish_steps, t_lo, t_hi,
                   time_derivative);
#endif
}

// 1 if this translation unit was compiled for the GPU backend; the Cython wrappers use it to
// decide whether to look up the caller's CUDA stream
int interpolate_gpu_build()
{
#ifdef __CUDACC__
  return 1;
#else
  return 0;
#endif
}
