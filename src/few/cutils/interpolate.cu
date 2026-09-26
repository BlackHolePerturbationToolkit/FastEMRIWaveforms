// Interpolate and sum modes for an EMRI waveform

#include "global.h"
#include "interpolate.hh"


// adjust imports based on CUDA or not
#include <vector>
#include <cfloat>

#ifdef __CUDACC__
#include "cusparse.h"
#else
#include <cmath>
#endif

#ifdef __CUDACC__
#define MAX_MODES_BLOCK 420
#else
#define MAX_MODES_BLOCK 5000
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

// fills the coefficients of the cubic spline
// according to scipy Cubic Spline
CUDA_CALLABLE_MEMBER
void fill_coefficients(int i, int length, double *dydx, double dx, double *y, double *coeff1, double *coeff2, double *coeff3)
{
  double slope, t, dydx_i;

  slope = (y[i + 1] - y[i]) / dx;

  dydx_i = dydx[i];

  t = (dydx_i + dydx[i + 1] - 2 * slope) / dx;

  coeff1[i] = dydx_i;
  coeff2[i] = (slope - dydx_i) / dx - t;
  coeff3[i] = t / dx;
}

// fills the banded matrix that will be solved for spline coefficients
// according to scipy Cubic Spline
// this performs a not-a-knot spline
CUDA_CALLABLE_MEMBER
void prep_splines(int i, int length, double *b, double *ud, double *diag, double *ld, double *x, double *y)
{
  double dx1, dx2, d, slope1, slope2;

  // this performs a not-a-knot spline
  // need to adjust for ends of the splines
  if (i == length - 1)
  {
    dx1 = x[length - 2] - x[length - 3];
    dx2 = x[length - 1] - x[length - 2];
    d = x[length - 1] - x[length - 3];

    slope1 = (y[length - 2] - y[length - 3]) / dx1;
    slope2 = (y[length - 1] - y[length - 2]) / dx2;

    b[length - 1] = ((dx2 * dx2 * slope1 +
                      (2 * d + dx2) * dx1 * slope2) /
                     d);
    diag[length - 1] = dx1;
    ld[length - 1] = d;
    ud[length - 1] = 0.0;
  }

  else if (i == 0)
  {
    dx1 = x[1] - x[0];
    dx2 = x[2] - x[1];
    d = x[2] - x[0];

    slope1 = (y[1] - y[0]) / dx1;
    slope2 = (y[2] - y[1]) / dx2;

    b[0] = ((dx1 + 2 * d) * dx2 * slope1 +
            dx1 * dx1 * slope2) /
           d;
    diag[0] = dx2;
    ud[0] = d;
    ld[0] = 0.0;
  }

  else
  {
    dx1 = x[i] - x[i - 1];
    dx2 = x[i + 1] - x[i];

    slope1 = (y[i] - y[i - 1]) / dx1;
    slope2 = (y[i + 1] - y[i]) / dx2;

    b[i] = 3.0 * (dx2 * slope1 + dx1 * slope2);
    diag[i] = 2 * (dx1 + dx2);
    ud[i] = dx1;
    ld[i] = dx2;
  }
}

// wrapper to fill the banded matrix that will be solved for spline coefficients
// according to scipy Cubic Spline
CUDA_KERNEL
void fill_B(double *t_arr, double *y_all, double *B, double *upper_diag, double *diag, double *lower_diag,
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
      prep_splines(i, length, &B[lead_ind], &upper_diag[lead_ind], &diag[lead_ind], &lower_diag[lead_ind], &t_arr[lead_ind], &y_all[interp_i * length]);
    }
  }
}

// wrapper to set spline coefficients
// according to scipy Cubic Spline
CUDA_KERNEL
void set_spline_constants(double *t_arr, double *interp_array, double *B,
                          int ninterps, int length)
{

  double dt;
  InterpContainer mode_vals;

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

      dt = t_arr[interp_i * length + i + 1] - t_arr[interp_i * length + i];

      int lead_ind = interp_i * length;
      fill_coefficients(i, length, &B[lead_ind], dt,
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
int tridiagonal_solve(int n, double *dl, double *d, double *du, double *rhs, double *du2)
{
  if (n <= 0)
    return 0;

  // forward elimination
  for (int i = 0; i < n - 1; i += 1)
  {
    if (std::fabs(d[i]) >= std::fabs(dl[i]))
    {
      // pivot is already the largest entry: no row interchange needed
      if (d[i] == 0.0)
        return i + 1;

      double fact = dl[i] / d[i];
      d[i + 1] -= fact * du[i];
      rhs[i + 1] -= fact * rhs[i];
      if (i < n - 2)
        du2[i] = 0.0;
    }
    else
    {
      // interchange rows i and i+1, which fills in the second super-diagonal
      double fact = d[i] / dl[i];
      d[i] = dl[i];

      double temp = d[i + 1];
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

  if (d[n - 1] == 0.0)
    return n;

  // back substitution
  rhs[n - 1] /= d[n - 1];
  if (n > 1)
    rhs[n - 2] = (rhs[n - 2] - du[n - 2] * rhs[n - 1]) / d[n - 2];
  for (int i = n - 3; i >= 0; i -= 1)
    rhs[i] = (rhs[i] - du[i] * rhs[i + 1] - du2[i] * rhs[i + 2]) / d[i];

  return 0;
}

#endif // __CUDACC__

// wrapper for cusparse solution for coefficients from banded matrix
void fit_wrap(int m, int n, double *a, double *b, double *c, double *d_in)
{
#ifdef __CUDACC__
  size_t bufferSizeInBytes;

  cusparseHandle_t handle;
  void *pBuffer;

  CUSPARSE_CALL(cusparseCreate(&handle));
  CUSPARSE_CALL(cusparseDgtsv2StridedBatch_bufferSizeExt(handle, m, a, b, c, d_in, n, m, &bufferSizeInBytes));
  gpuErrchk(cudaMalloc(&pBuffer, bufferSizeInBytes));

  // solve banded matrix problem
  CUSPARSE_CALL(cusparseDgtsv2StridedBatch(handle,
                                           m,
                                           a, // dl
                                           b, // diag
                                           c, // du
                                           d_in,
                                           n,
                                           m,
                                           pBuffer));

  CUSPARSE_CALL(cusparseDestroy(handle));
  gpuErrchk(cudaFree(pBuffer));

#else

// solve each system in turn on CPU

  // scratch for the second super-diagonal fill-in, reused across systems
  std::vector<double> du2(m > 2 ? m - 2 : 0);

  for (int j = 0;
       j < n;
       j += 1)
  {
    tridiagonal_solve(m, &a[j * m + 1], &b[j * m], &c[j * m], &d_in[j * m], du2.data());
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

// interpolate many y arrays (interp_array) with a singular x array (t_arr)
// see python documentation for shape necessary for this to be done
void interpolate_arrays(double *t_arr, double *interp_array, int ninterps, int length, double *B, double *upper_diag, double *diag, double *lower_diag)
{

  // need to fill the banded matrix
  // solve it
  // fill the coefficient arrays
  // do that below on GPU or CPU

#ifdef __CUDACC__
  int NUM_THREADS = 64;
  int num_blocks = std::ceil((length + NUM_THREADS - 1) / NUM_THREADS);
  dim3 gridDim(num_blocks); //, num_teuk_modes);
  fill_B<<<gridDim, NUM_THREADS>>>(t_arr, interp_array, B, upper_diag, diag, lower_diag, ninterps, length);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());

  fit_wrap(length, ninterps, lower_diag, diag, upper_diag, B);

  set_spline_constants<<<gridDim, NUM_THREADS>>>(t_arr, interp_array, B,
                                                 ninterps, length);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());

  int num_blocks_fill_derivs = std::ceil((ninterps + NUM_THREADS -1)/NUM_THREADS);

  fill_final_derivs<<<num_blocks_fill_derivs, NUM_THREADS>>>(t_arr, interp_array, ninterps, length);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());

#else

  fill_B(t_arr, interp_array, B, upper_diag, diag, lower_diag, ninterps, length);

  fit_wrap(length, ninterps, lower_diag, diag, upper_diag, B);

  set_spline_constants(t_arr, interp_array, B,
                                 ninterps, length);

  fill_final_derivs(t_arr, interp_array, ninterps, length);

#endif
}

CUDA_KERNEL
void interp_time_for_fd(double* output, double *t_arr, double *tstar, int* ind_tstar, double *interp_array, int ninterps, int length, bool* run)
{

    int num_modes = int((ninterps - 4) / 2.);
    #ifdef __CUDACC__
    int start1 = blockIdx.x*blockDim.x + threadIdx.x;
    int end1 = num_modes;
    int diff1 = blockDim.x * gridDim.x;
    #else

    int start1 = 0;
    int end1 = num_modes;
    int diff1 = 1;


    #endif

    for (int interp_i= start1;
         interp_i<end1; // 2 for re and im
         interp_i+= diff1)
    {
             bool run_here = run[interp_i];
             if (!run_here) continue;

             int ind = ind_tstar[interp_i];
            double t_segment = t_arr[ind];
            double t = tstar[interp_i];
            double x = t - t_segment;
            double x2 = x * x;
            double x3 = x * x2;


             #ifdef __CUDACC__
             #else

             #endif
             for (int i = 0; i < 2; i += 1)
             {

                 int num_base = length * ninterps;
                // fill phase values. These will be same for all modes
                 int ind_f = ind * ninterps + (ninterps - 3 - i);

                 // access the frequencies
                double y0 = interp_array[0 * num_base + ind_f];
                double c1 = interp_array[1 * num_base + ind_f];
                double c2 = interp_array[2 * num_base + ind_f];
                double c3 = interp_array[3 * num_base + ind_f];

                double temp = y0 + c1 * x + c2 * x2 + c3 * x3;

                output[(1 - i) * num_modes + interp_i] = temp;

            }
    }
}

void interp_time_for_fd_wrap(double* output, double *t_arr, double *tstar, int* ind_tstar, double *interp_array, int ninterps, int length, bool* run)
{
    int num_modes = int((ninterps - 4) / 2.);
    #ifdef __CUDACC__
    int NUM_THREADS = 64;
    int num_blocks = std::ceil((num_modes + NUM_THREADS -1)/NUM_THREADS);
    interp_time_for_fd<<<num_blocks, NUM_THREADS>>>(output, t_arr, tstar, ind_tstar, interp_array, ninterps, length,run);
    cudaDeviceSynchronize();
    gpuErrchk(cudaGetLastError());

    #else
    interp_time_for_fd(output, t_arr, tstar, ind_tstar, interp_array, ninterps, length,run);

    #endif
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

// make a waveform in parallel
// this uses an efficient summation by loading mode information into shared memory
// shared memory is leveraged heavily
CUDA_KERNEL
void make_waveform(cmplx *waveform,
                  double *interp_array, double *phase_interp_array, cmplx *Ylms_in, int *mode_inds,
                  double *t_knots, int *dense_knot_boundary_inds, int start_knot_idx_in, int n_knots, int num_teuk_modes, int n_out_array,
                  double t0, double delta_t, bool use_custom_t_grid, double *custom_t_grid, bool group_modes, int num_groups, int *group_inds
                  )
{
  // On GPU, a single kernel launch covers every knot interval at once: the knot
  // this block is responsible for comes from blockIdx.y rather than a per-launch
  // host argument (see get_waveform), so the shared-memory prologue below is paid
  // once per block across the whole grid instead of once per (formerly separate)
  // kernel launch.
#ifdef __CUDACC__
  int start_knot_idx = blockIdx.y;
#else
  int start_knot_idx = start_knot_idx_in;
#endif


  cmplx trans(0.0, 0.0);

  const cmplx complexI(0.0, 1.0);
  const cmplx minus_I(0.0, -1.0);

  cmplx mode_val;
  cmplx partial_mode;
  cmplx trans_plus_m(0.0, 0.0), trans_minus_m(0.0, 0.0);
  double Phi_phi_i, Phi_theta_i, Phi_r_i, t, x, x2, x3, s, s1;
  int num_teuk_here;
  int group_idx;
  CUDA_SHARED double pp_y, pp_c1, pp_c2, pp_c3, pp_c4, pp_c5, pp_c6, pp_c7;
  CUDA_SHARED double pt_y, pt_c1, pt_c2, pt_c3, pt_c4, pt_c5, pt_c6, pt_c7;
  CUDA_SHARED double pr_y, pr_c1, pr_c2, pr_c3, pr_c4, pr_c5, pr_c6, pr_c7;

  // declare all the shared memory
  // MAX_MODES_BLOCK is fixed based on shared memory
  CUDA_SHARED cmplx Ylms[2 * MAX_MODES_BLOCK];
  CUDA_SHARED double mode_re_y[MAX_MODES_BLOCK];
  CUDA_SHARED double mode_re_c1[MAX_MODES_BLOCK];
  CUDA_SHARED double mode_re_c2[MAX_MODES_BLOCK];
  CUDA_SHARED double mode_re_c3[MAX_MODES_BLOCK];

  CUDA_SHARED double mode_im_y[MAX_MODES_BLOCK];
  CUDA_SHARED double mode_im_c1[MAX_MODES_BLOCK];
  CUDA_SHARED double mode_im_c2[MAX_MODES_BLOCK];
  CUDA_SHARED double mode_im_c3[MAX_MODES_BLOCK];

  CUDA_SHARED int m_arr[MAX_MODES_BLOCK];
  CUDA_SHARED int k_arr[MAX_MODES_BLOCK];
  CUDA_SHARED int n_arr[MAX_MODES_BLOCK];

  CUDA_SHARED int group_inds_arr[MAX_MODES_BLOCK];

  // number of splines
  // int num_base = init_length * (2 * num_teuk_modes + num_pars);
  int num_base = n_knots * (2 * num_teuk_modes);
  int num_phase_spline = n_knots * 3;


  // get knot information for interpolation
  double start_t = t_knots[start_knot_idx];
  double end_t = t_knots[start_knot_idx + 1];
  double delta_t_knot = end_t - start_t;
  int start_ind = dense_knot_boundary_inds[start_knot_idx];
  int end_ind = dense_knot_boundary_inds[start_knot_idx + 1];

  CUDA_SYNC_THREADS;

#ifdef __CUDACC__

  if ((threadIdx.x == 0))
  {
#else
  if (true)
  {
#endif

    // fill phase values. These will be same for all modes
    int ind_Phi_phi = start_knot_idx * 3 + 0;
    int ind_Phi_theta = start_knot_idx * 3 + 1;
    int ind_Phi_r = start_knot_idx * 3 + 2;

    pp_y = phase_interp_array[0 * num_phase_spline + ind_Phi_phi];
    pp_c1 = phase_interp_array[1 * num_phase_spline + ind_Phi_phi];
    pp_c2 = phase_interp_array[2 * num_phase_spline + ind_Phi_phi];
    pp_c3 = phase_interp_array[3 * num_phase_spline + ind_Phi_phi];
    pp_c4 = phase_interp_array[4 * num_phase_spline + ind_Phi_phi];
    pp_c5 = phase_interp_array[5 * num_phase_spline + ind_Phi_phi];
    pp_c6 = phase_interp_array[6 * num_phase_spline + ind_Phi_phi];
    pp_c7 = phase_interp_array[7 * num_phase_spline + ind_Phi_phi];

    pt_y = phase_interp_array[0 * num_phase_spline + ind_Phi_theta];
    pt_c1 = phase_interp_array[1 * num_phase_spline + ind_Phi_theta];
    pt_c2 = phase_interp_array[2 * num_phase_spline + ind_Phi_theta];
    pt_c3 = phase_interp_array[3 * num_phase_spline + ind_Phi_theta];
    pt_c4 = phase_interp_array[4 * num_phase_spline + ind_Phi_theta];
    pt_c5 = phase_interp_array[5 * num_phase_spline + ind_Phi_theta];
    pt_c6 = phase_interp_array[6 * num_phase_spline + ind_Phi_theta];
    pt_c7 = phase_interp_array[7 * num_phase_spline + ind_Phi_theta];

    pr_y = phase_interp_array[0 * num_phase_spline + ind_Phi_r];
    pr_c1 = phase_interp_array[1 * num_phase_spline + ind_Phi_r];
    pr_c2 = phase_interp_array[2 * num_phase_spline + ind_Phi_r];
    pr_c3 = phase_interp_array[3 * num_phase_spline + ind_Phi_r];
    pr_c4 = phase_interp_array[4 * num_phase_spline + ind_Phi_r];
    pr_c5 = phase_interp_array[5 * num_phase_spline + ind_Phi_r];
    pr_c6 = phase_interp_array[6 * num_phase_spline + ind_Phi_r];
    pr_c7 = phase_interp_array[7 * num_phase_spline + ind_Phi_r];

  }

  CUDA_SYNC_THREADS;

  int m, k, n, actual_mode_index;
  cmplx Ylm_plus_m, Ylm_minus_m;

  int num_breaks = (num_teuk_modes + MAX_MODES_BLOCK - 1) / MAX_MODES_BLOCK;

  // this does a special loop to fill mode information into shared memory in chunks
  for (int block_y = 0; block_y < num_breaks; block_y += 1)
  {
    num_teuk_here = (((block_y + 1) * MAX_MODES_BLOCK) <= num_teuk_modes) ? MAX_MODES_BLOCK : num_teuk_modes - (block_y * MAX_MODES_BLOCK);

    int init_ind = block_y * MAX_MODES_BLOCK;

#ifdef __CUDACC__

    int start = threadIdx.x;
    int end = num_teuk_here;
    int diff = blockDim.x;

#else

    int start = 0;
    int end = num_teuk_here;
    int diff = 1;

#endif // __CUDACC__

    for (int i = start; i < end; i += diff)
    {

      // fill mode values and Ylms
      int ind_re = start_knot_idx * (2 * num_teuk_modes) + (init_ind + i);
      int ind_im = start_knot_idx * (2 * num_teuk_modes) + num_teuk_modes + (init_ind + i);

      mode_re_y[i] = interp_array[0 * num_base + ind_re];
      mode_re_c1[i] = interp_array[1 * num_base + ind_re];
      mode_re_c2[i] = interp_array[2 * num_base + ind_re];
      mode_re_c3[i] = interp_array[3 * num_base + ind_re];

      mode_im_y[i] = interp_array[0 * num_base + ind_im];
      mode_im_c1[i] = interp_array[1 * num_base + ind_im];
      mode_im_c2[i] = interp_array[2 * num_base + ind_im];
      mode_im_c3[i] = interp_array[3 * num_base + ind_im];

      if (group_modes) {
        group_inds_arr[i] = group_inds[init_ind + i];
      }

      int el = mode_inds[init_ind + i];
      int em = mode_inds[num_teuk_modes + init_ind + i];
      int k = mode_inds[2 * num_teuk_modes + init_ind + i];
      int en = mode_inds[3 * num_teuk_modes + init_ind + i];

      m_arr[i] = em;
      k_arr[i] = k;
      n_arr[i] = en;
      Ylms[2 * i] = Ylms_in[(init_ind + i)];
      Ylms[2 * i + 1] = Ylms_in[num_teuk_modes + (init_ind + i)] * (((el + k) & 1) ? -1.0 : 1.0); // handle conjugate mode symmetry factor

    }

    CUDA_SYNC_THREADS;

#ifdef __CUDACC__

    start = start_ind + blockIdx.x * blockDim.x + threadIdx.x;
    end = end_ind;
    diff = blockDim.x * gridDim.x;

#else

    start = start_ind;
    end = end_ind;
    diff = 1;

#endif

    // start and end is the start and end of points in this interpolation window
    for (int i = start;
         i < end;
         i += diff)
    {

      trans = 0.0 + 0.0 * complexI;

      // determine interpolation information
      if (use_custom_t_grid) {
        t = custom_t_grid[i];
      }
      else {
        t = t0 + delta_t * i;
      }

      x = t - start_t;
      x2 = x * x;
      x3 = x * x2;

      s = x / delta_t_knot;
      s1 = 1.0 - s;

      Phi_phi_i = pp_y + s * (pp_c1 + s1 * ( pp_c2 + s * (pp_c3 + s1 * (pp_c4 + s * (pp_c5 + s1 * (pp_c6 + s * pp_c7))))));
      Phi_theta_i = pt_y + s * (pt_c1 + s1 * ( pt_c2 + s * (pt_c3 + s1 * (pt_c4 + s * (pt_c5 + s1 * (pt_c6 + s * pt_c7))))));
      Phi_r_i = pr_y + s * (pr_c1 + s1 * ( pr_c2 + s * (pr_c3 + s1 * (pr_c4 + s * (pr_c5 + s1 * (pr_c6 + s * pr_c7))))));

      // calculate all modes at this timestep
      for (int j = 0; j < num_teuk_here; j += 1)
      {

        Ylm_plus_m = Ylms[2 * j];

        m = m_arr[j];
        k = k_arr[j];
        n = n_arr[j];

        if (group_modes) {
          group_idx = group_inds_arr[j];
          if (group_idx < 0) {
            continue; // skip modes that are not being included in any group
          }
        }

        double sin_phase, cos_phase;
        few_sincos(m * Phi_phi_i + k * Phi_theta_i + n * Phi_r_i, &sin_phase, &cos_phase);
        // exp(-i*phase) = cos(phase) - i*sin(phase)
        double amp_re = mode_re_y[j] + x * (mode_re_c1[j] + x * (mode_re_c2[j] + x * mode_re_c3[j]));
        double amp_im = mode_im_y[j] + x * (mode_im_c1[j] + x * (mode_im_c2[j] + x * mode_im_c3[j]));
        partial_mode = cmplx(cos_phase, -sin_phase) * cmplx(amp_re, amp_im);
        trans_plus_m = partial_mode * Ylm_plus_m;

        // minus m if m > 0
        // mode values for +/- m are taking care of when applying
        // specific mode selection by setting ylms to zero for the opposites
        if (m != 0)
        {

          Ylm_minus_m = Ylms[2 * j + 1];
          trans_minus_m = gcmplx::conj(partial_mode) * Ylm_minus_m;  // conjugate is distributive, so apply to the product
        }
        else
          trans_minus_m = 0.0 + 0.0 * complexI;

        if (group_modes) {
          waveform[group_idx * n_out_array + i] += trans_plus_m;
          if (m != 0) {
          waveform[(group_idx + num_groups) * n_out_array + i] += trans_minus_m;
        }
        }
        else {
        trans = trans + trans_minus_m + trans_plus_m;
        }
      }

// fill waveform
      if (!group_modes) {
      waveform[i] += trans;
      }
    }
    CUDA_SYNC_THREADS;
  }
}


// function for building interpolated EMRI waveform from python
void get_waveform(cmplx *d_waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                  cmplx *d_Ylms, int *mode_inds, int *dense_knot_bounds, int n_knots, int num_teuk_modes, int n_out_array,
                  bool use_custom_t_grid, double *custom_t_grid, double t0, double delta_t, bool group_modes, int num_groups, int *group_inds, int dev)
{

#ifdef __CUDACC__

  cudaSetDevice(dev);

  // dense_knot_bounds lives on the device; we only need it on the host here to
  // size the grid (how many blocks are needed to cover the busiest knot
  // interval), so copy it down once rather than dereferencing the device
  // pointer from host code.
  int NUM_THREADS = 256;
  std::vector<int> host_dense_knot_bounds(n_knots);
  gpuErrchk(cudaMemcpy(host_dense_knot_bounds.data(), dense_knot_bounds, n_knots * sizeof(int), cudaMemcpyDeviceToHost));

  int max_blocks_x = 1;
  for (int i = 0; i < n_knots - 1; i++)
  {
    int npts = host_dense_knot_bounds[i + 1] - host_dense_knot_bounds[i];
    int nb = (npts + NUM_THREADS - 1) / NUM_THREADS;
    if (nb > max_blocks_x) max_blocks_x = nb;
  }

  // Single fused launch over every knot interval: blockIdx.y selects the knot
  // (see make_waveform), so the per-block shared-memory prologue that loads
  // mode/phase coefficients is amortized across one grid instead of being
  // repeated (and re-synchronized) on a separate launch per knot.
  dim3 gridDim(max_blocks_x, n_knots - 1);
  make_waveform<<<gridDim, NUM_THREADS>>>(d_waveform,
                                          interp_array, phase_interp_array, d_Ylms, mode_inds, t_knots,
                                          dense_knot_bounds, 0, n_knots, num_teuk_modes, n_out_array,
                                          t0, delta_t, use_custom_t_grid, custom_t_grid, group_modes, num_groups, group_inds);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());

#else

  for (int i = 0; i < n_knots - 1; i++)
  {
    // Skip empty spline intervals
    if (dense_knot_bounds[i + 1] - dense_knot_bounds[i] == 0) {
      continue;
    }

    // CPU waveform generation
    make_waveform(d_waveform,
                  interp_array, phase_interp_array, d_Ylms, mode_inds, t_knots,
                  dense_knot_bounds, i, n_knots, num_teuk_modes, n_out_array,
                  t0, delta_t, use_custom_t_grid, custom_t_grid, group_modes, num_groups, group_inds);
  }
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


// build mode value with specific phase and amplitude values; mode indexes; and spherical harmonics
// CUDA_CALLABLE_MEMBER
// cmplx get_mode_value_fd(double t, double f, double fdot, double fddot, cmplx amp_term1, double phase_term, cmplx Ylm){
//     cmplx I(0.0, 1.0);

//     // Waveform Amplitudes
//     // $x = (2\pi/3)\dot f^3/\ddot f^2$ and spafunc is $i \sqrt{x} e^{-i x} K_{1/3}(-i x)$.
//     double arg = 2.* PI * pow(fdot, 3) / (3.* pow(fddot, 2));
//     cmplx amp_term2 = -1.0 * fdot/abs(fddot) * 2./sqrt(3.) * SPAFunc(arg) / gcmplx::sqrt(cmplx(arg, 0.0));
//     //cmplx amp_term2 = 0.0;
//     cmplx out = amp_term1 * Ylm * amp_term2
//                 * gcmplx::exp(
//                     I* (2. * PI * f * t - phase_term)
//                 );

//     return out;
// }


CUDA_CALLABLE_MEMBER
void cube_roots(cmplx *r1o, cmplx *r2o, cmplx *r3o, double a, double b, double c, double d, bool check)
{
    double b2 = b * b;
    double b3 = b2 * b;
    double a2 = a * a;

    double Delta_0 = (b2 - 3 * a * c);
    double Delta_1 = (2 * b3 - 9 * a * b * c + 27 * a2 * d);

    cmplx C = pow((Delta_1 +  sqrt(cmplx(Delta_1 * Delta_1  - 4 * ( Delta_0 * Delta_0 * Delta_0), 0.0)))/ 2. ,1./3.);

    cmplx xi = (-1. + sqrt(cmplx(-3., 0.0))) / 2.;

    cmplx r1 = - (1. / (3 * a)) * (b + C + Delta_0 / (C));
    cmplx r2 = - (1. / (3 * a)) * (b + xi * C + Delta_0 / (xi * C));
    cmplx r3 = - (1. / (3 * a)) * (b + xi * xi * C + Delta_0 / (xi * xi * C));

    *r1o = r1;
    *r2o = r2;
    *r3o = r3;

}

#define NUM_THREADS_FD 256
// make a waveform in parallel
// this uses an efficient summation by loading mode information into shared memory
// shared memory is leveraged heavily
#define MAX_SPLINE_POINTS 210
CUDA_KERNEL
void make_generic_kerr_waveform_fd(cmplx *waveform,
             double *interp_array,  double *phase_interp_coeffs, double *phase_interp_t,
              int *m_arr_in, int *k_arr_in, int *n_arr_in, int num_teuk_modes,
              double delta_t, double *old_time_arr, int init_length, int data_length,
              double *frequencies, int *seg_start_inds, int *seg_end_inds, int num_segments,
              cmplx *Ylm_all, int zero_index, bool include_minus_m, bool separate_modes)
{

    int num_pars = 3;

    const cmplx complexI(0.0, 1.0);

    // declare all the shared memory
    // MAX_MODES_BLOCK is fixed based on shared memory
    double old_time_start, old_time_end;

    double R_mode_re_y;
    double R_mode_re_c1;
    double R_mode_re_c2;
    double R_mode_re_c3;

    double R_mode_im_y;
    double R_mode_im_c1;
    double R_mode_im_c2;
    double R_mode_im_c3;

    double Phi_phi_y;
    double Phi_phi_c1;
    double Phi_phi_c2;
    double Phi_phi_c3;
    double Phi_phi_c4;
    double Phi_phi_c5;
    double Phi_phi_c6;
    double Phi_phi_c7;

    double Phi_theta_y;
    double Phi_theta_c1;
    double Phi_theta_c2;
    double Phi_theta_c3;
    double Phi_theta_c4;
    double Phi_theta_c5;
    double Phi_theta_c6;
    double Phi_theta_c7;

    double Phi_r_y;
    double Phi_r_c1;
    double Phi_r_c2;
    double Phi_r_c3;
    double Phi_r_c4;
    double Phi_r_c5;
    double Phi_r_c6;
    double Phi_r_c7;

    double f_phi_y;
    double f_phi_c1;
    double f_phi_c2;
    double f_phi_c3;

    double f_theta_y;
    double f_theta_c1;
    double f_theta_c2;
    double f_theta_c3;

    double f_r_y;
    double f_r_c1;
    double f_r_c2;
    double f_r_c3;

    double roots[3];

    // number of splines
    int num_base = (2 * num_teuk_modes + num_pars) * init_length;
    int num_phase_spline = (init_length - 1) * 3;

    #ifdef __CUDACC__

    int start2 = blockIdx.y;
    int diff2 = gridDim.y;

    #else

    int start2 = 0;
    int diff2 = 1;
    #endif
    for (int mode_i = start2; mode_i < num_teuk_modes; mode_i += diff2)
    {

        int m = m_arr_in[mode_i];
        int k = k_arr_in[mode_i];
        int n = n_arr_in[mode_i];
        cmplx Ylm_plus_m = Ylm_all[mode_i];
        cmplx Ylm_minus_m = Ylm_all[num_teuk_modes + mode_i];

        #ifdef __CUDACC__

        int start3 = blockIdx.x;
        int diff3 = gridDim.x;

        #else

        int start3 = 0;
        int diff3 = 1;
        #endif
        for (int seg_i = start3; seg_i < num_segments; seg_i += diff3)
        {

            int seg_start_ind_here = seg_start_inds[mode_i * num_segments + seg_i];
            int seg_end_ind_here = seg_end_inds[mode_i * num_segments + seg_i];

            old_time_start = old_time_arr[seg_i];
            old_time_end = old_time_arr[seg_i + 1];

            int y_ind = 0 * num_base + mode_i * init_length + seg_i;
            int c1_ind = 1 * num_base + mode_i * init_length + seg_i;
            int c2_ind = 2 * num_base + mode_i * init_length + seg_i;
            int c3_ind = 3 * num_base + mode_i * init_length + seg_i;

            R_mode_re_y = interp_array[y_ind];
            R_mode_re_c1 = interp_array[c1_ind];
            R_mode_re_c2 = interp_array[c2_ind];
            R_mode_re_c3 = interp_array[c3_ind];

            y_ind = 0 * num_base + (num_teuk_modes + mode_i) * init_length + seg_i;
            c1_ind = 1 * num_base + (num_teuk_modes + mode_i) * init_length + seg_i;
            c2_ind = 2 * num_base + (num_teuk_modes + mode_i) * init_length + seg_i;
            c3_ind = 3 * num_base + (num_teuk_modes + mode_i) * init_length + seg_i;

            R_mode_im_y = interp_array[y_ind];
            R_mode_im_c1 = interp_array[c1_ind];
            R_mode_im_c2 = interp_array[c2_ind];
            R_mode_im_c3 = interp_array[c3_ind];

            Phi_phi_y = phase_interp_coeffs[0 * num_phase_spline + seg_i];
            Phi_phi_c1 = phase_interp_coeffs[1 * num_phase_spline + seg_i];
            Phi_phi_c2 = phase_interp_coeffs[2 * num_phase_spline + seg_i];
            Phi_phi_c3 = phase_interp_coeffs[3 * num_phase_spline + seg_i];
            Phi_phi_c4 = phase_interp_coeffs[4 * num_phase_spline + seg_i];
            Phi_phi_c5 = phase_interp_coeffs[5 * num_phase_spline + seg_i];
            Phi_phi_c6 = phase_interp_coeffs[6 * num_phase_spline + seg_i];
            Phi_phi_c7 = phase_interp_coeffs[7 * num_phase_spline + seg_i];

            Phi_theta_y = phase_interp_coeffs[0 * num_phase_spline + init_length - 1 + seg_i];
            Phi_theta_c1 = phase_interp_coeffs[1 * num_phase_spline + init_length - 1 + seg_i];
            Phi_theta_c2 = phase_interp_coeffs[2 * num_phase_spline + init_length - 1 + seg_i];
            Phi_theta_c3 = phase_interp_coeffs[3 * num_phase_spline + init_length - 1 + seg_i];
            Phi_theta_c4 = phase_interp_coeffs[4 * num_phase_spline + init_length - 1 + seg_i];
            Phi_theta_c5 = phase_interp_coeffs[5 * num_phase_spline + init_length - 1 + seg_i];
            Phi_theta_c6 = phase_interp_coeffs[6 * num_phase_spline + init_length - 1 + seg_i];
            Phi_theta_c7 = phase_interp_coeffs[7 * num_phase_spline + init_length - 1 + seg_i];

            Phi_r_y = phase_interp_coeffs[0 * num_phase_spline + 2*init_length - 2 + seg_i];
            Phi_r_c1 = phase_interp_coeffs[1 * num_phase_spline + 2*init_length - 2  + seg_i];
            Phi_r_c2 = phase_interp_coeffs[2 * num_phase_spline + 2*init_length - 2 + seg_i];
            Phi_r_c3 = phase_interp_coeffs[3 * num_phase_spline + 2*init_length - 2 + seg_i];
            Phi_r_c4 = phase_interp_coeffs[4 * num_phase_spline + 2*init_length - 2 + seg_i];
            Phi_r_c5 = phase_interp_coeffs[5 * num_phase_spline + 2*init_length - 2 + seg_i];
            Phi_r_c6 = phase_interp_coeffs[6 * num_phase_spline + 2*init_length - 2 + seg_i];
            Phi_r_c7 = phase_interp_coeffs[7 * num_phase_spline + 2*init_length - 2 + seg_i];

            double seg_width_here = phase_interp_t[seg_i + 1] - phase_interp_t[seg_i];

            y_ind = 0 * num_base + (0 + 2 * num_teuk_modes) * init_length + seg_i;
            c1_ind = 1 * num_base + (0 + 2 * num_teuk_modes) * init_length + seg_i;
            c2_ind = 2 * num_base + (0 + 2 * num_teuk_modes) * init_length + seg_i;
            c3_ind = 3 * num_base + (0 + 2 * num_teuk_modes) * init_length + seg_i;

            //if ((m == 2) && (n == 0) && (seg_i == 80))
            //    printf("seg_i: %d m: %d n: %d , %d %d %d %d %d \n", seg_i, m, n, y_ind, num_base, num_teuk_modes, mode_i, init_length);

            f_phi_y = interp_array[y_ind];
            double f_phi_y2 = interp_array[y_ind + 1];
            f_phi_c1 = interp_array[c1_ind];
            f_phi_c2 = interp_array[c2_ind];
            f_phi_c3 = interp_array[c3_ind];

            y_ind = 0 * num_base + (1 + 2 * num_teuk_modes) * init_length + seg_i;
            c1_ind = 1 * num_base + (1 + 2 * num_teuk_modes) * init_length + seg_i;
            c2_ind = 2 * num_base + (1 + 2 * num_teuk_modes) * init_length + seg_i;
            c3_ind = 3 * num_base + (1 + 2 * num_teuk_modes) * init_length + seg_i;

            f_theta_y = interp_array[y_ind];
            double f_theta_y2 = interp_array[y_ind + 1];
            f_theta_c1 = interp_array[c1_ind];
            f_theta_c2 = interp_array[c2_ind];
            f_theta_c3 = interp_array[c3_ind];

            y_ind = 0 * num_base + (2 + 2 * num_teuk_modes) * init_length + seg_i;
            c1_ind = 1 * num_base + (2 + 2 * num_teuk_modes) * init_length + seg_i;
            c2_ind = 2 * num_base + (2 + 2 * num_teuk_modes) * init_length + seg_i;
            c3_ind = 3 * num_base + (2 + 2 * num_teuk_modes) * init_length + seg_i;

            f_r_y = interp_array[y_ind];
            double f_r_y2 = interp_array[y_ind + 1];
            f_r_c1 = interp_array[c1_ind];
            f_r_c2 = interp_array[c2_ind];
            f_r_c3 = interp_array[c3_ind];

            CUDA_SYNC_THREADS;
            // TODO: cleanup registers for CUDA without OMP
            #ifdef __CUDACC__

            int start = threadIdx.x;
            int diff = blockDim.x;

            #else

            int start = 0;
            int diff = 1;
            #endif
            for (int i = start + seg_start_ind_here; i <= seg_end_ind_here; i += diff)
            {
                int ind_f = i;
                double f = frequencies[ind_f];

                if ((i > data_length - 1) || (i < 0)) continue;

                int minus_m_freq_index;
                int diff = abs(zero_index - i);
                if (i < zero_index)
                {
                    minus_m_freq_index = zero_index + diff;
                }
                else
                {
                    minus_m_freq_index = zero_index - diff;
                }//= int((-f - start_freq) / df) + 1;

                //double f_y2 = m * f_phi_y[ind_i + 1] + n * f_r_y[ind_i + 1];
                double f_y = m * f_phi_y + k * f_theta_y + n * f_r_y;
                double f_y2 = m * f_phi_y2 + k * f_theta_y2 + n * f_r_y2;
                double f_c1 = m * f_phi_c1 + k * f_theta_c1 + n * f_r_c1;
                double f_c2 = m * f_phi_c2 + k * f_theta_c2 + n * f_r_c2;
                double f_c3 = m * f_phi_c3 + k * f_theta_c3 + n * f_r_c3;

                cmplx root1 = -1e300;
                cmplx root2 = -1e300;
                cmplx root3 = -1e300;

                bool check = false;
                //if ((mode_i == 0) && ((i > 100) && (i < 150))) check = true;
                double factor;

                cube_roots(&root1, &root2, &root3, f_c3, f_c2, f_c1, (f_y - f), check);
                roots[0] = root1.real();
                roots[1] = root2.real();
                roots[2] = root3.real();
                //if ((f_y - f > 0.0)) printf("roots: %.18e %.18e %.18e %.18e %.18e %.18e %.18e %.18e %.18e %.18e %.18e %.18e %d %d %d\n", root1, root2, root3, f_c3, f_c2, f_c1, f_y - f, f_y, f_y2, f, start_t, end_t, ind_i, m, n);
                //if ((f_y - f > 0.0)) printf("roots: %d %d %d %d %.12e %.12e %.12e %d %d\n", ind_i, m, n, (mode_i * max_length + i) * 2 + which, f,f_y, f_y2, mode_start_ind_here, i);

                // if ((m == 2) && (seg_i == 80) && (i == seg_start_ind_here + 10)) printf("roots: i: %d seg_i: %d m: %d n: %d root1: %.12e\n t_s= %.12e\nt_f= %.12e \nf= %.12e \nf_phi_y= %.12e \nf_r_y= %.12e \nf_phi_c1= %.12e \nf_r_c1= %.12e \nf_phi_c2= %.12e \nf_r_c2= %.12e \nf_phi_c3= %.12e \nf_r_c3= %.12e\n", i, seg_i, m, n, roots[0], old_time_start, old_time_end, f, f_phi_y, f_r_y, f_phi_c1, f_r_c1, f_phi_c2, f_r_c2, f_phi_c3, f_r_c3);
                //if ((mode_i == 0) && (seg_i == 6)) printf("roots: %d %d %d %.12e %.12e %.12e\n", i, m, n, f_phi_y, f_r_y, f_y);

                //if ((i < 10) && (mode_i < 3)) printf("root check: %d %d %.18e %.18e %.18e %.18e %.18e \n", mode_i, i, root1, root2, root3, start_t, end_t);
                //if ((i < 10) && (mode_i < 3)) printf("root check: %d %d %.18e %.18e %.18e %.18e %.18e %.18e \n", mode_i, i, f_c3, f_c2, f_c1, (f_y - f), f_y, f);


                double t;
                double x, x2, x3;
                double root_here;
                for (int root_i = 0; root_i < 3; root_i += 1)
                {
                    // TODO: check imaginary part
                    root_here = roots[root_i];
                    // if (f_y - f < 0.0) root_here *= -1;
                    t = old_time_start + root_here;

                    if ((t < old_time_end) && (t >= old_time_start))
                    {
                        x = root_here;
                        x2 = x*x;
                        x3 = x*x2;

                        // get mode values at this timestep
                        double R_mode_re = R_mode_re_y + R_mode_re_c1 * x + R_mode_re_c2 * x2  + R_mode_re_c3 * x3;
                        double R_mode_im = R_mode_im_y + R_mode_im_c1 * x + R_mode_im_c2 * x2  + R_mode_im_c3 * x3;
                        //double L_mode_re = L_mode_re_y + L_mode_re_c1 * x + L_mode_re_c2 * x2  + L_mode_re_c3 * x3;
                        //double L_mode_im = L_mode_im_y + L_mode_im_c1 * x + L_mode_im_c2 * x2  + L_mode_im_c3 * x3;

                        // get phases at this timestep
                        double s = (t - phase_interp_t[seg_i]) / seg_width_here;
                        double s1 = 1.0 - s;
                        double s2 = s*s;
                        double s3 = s*s2;
                        double s4 = s*s3;
                        double s5 = s*s4;
                        double segwidth2 = seg_width_here * seg_width_here;
                        double segwidth3 = seg_width_here * segwidth2;

                        // if ((m == 2) && (n == 0))
                        //   printf("seg_i: %d %f \n", seg_i, s);

                        // if ((m == 2) && (n == 0))
                        //   printf("seg_i: %d %f \n", seg_i, s);

                        double Phi_phi_i = Phi_phi_y + s * (Phi_phi_c1 + s1 * ( Phi_phi_c2 + s * (Phi_phi_c3 + s1 * (Phi_phi_c4 + s * (Phi_phi_c5 + s1 * (Phi_phi_c6 + s * Phi_phi_c7))))));
                        double Phi_theta_i = Phi_theta_y + s * (Phi_theta_c1 + s1 * ( Phi_theta_c2 + s * (Phi_theta_c3 + s1 * (Phi_theta_c4 + s * (Phi_theta_c5 + s1 * (Phi_theta_c6 + s * Phi_theta_c7))))));
                        double Phi_r_i = Phi_r_y + s * (Phi_r_c1 + s1 * ( Phi_r_c2 + s * (Phi_r_c3 + s1 * (Phi_r_c4 + s * (Phi_r_c5 + s1 * (Phi_r_c6 + s * Phi_r_c7))))));

                        double fdot_phi_i = (-2. * Phi_phi_c2 + Phi_phi_c3 * (2. - 6.*s) + Phi_phi_c4 * (2. - 12.*s + 12.*s2) + Phi_phi_c5 * (6.*s - 24.*s2 + 20.*s3) + Phi_phi_c6*(6.*s - 36.*s2 + 60.*s3 - 30.*s4) + Phi_phi_c7 * (12.*s2 - 60.*s3 + 90.*s4 - 42.*s5)) / (2. * M_PI * segwidth2);
                        double fdot_theta_i = (-2. * Phi_theta_c2 + Phi_theta_c3 * (2. - 6.*s) + Phi_theta_c4 * (2. - 12.*s + 12.*s2) + Phi_theta_c5 * (6.*s - 24.*s2 + 20.*s3) + Phi_theta_c6*(6.*s - 36.*s2 + 60.*s3 - 30.*s4) + Phi_theta_c7 * (12.*s2 - 60.*s3 + 90.*s4 - 42.*s5)) / (2. * M_PI * segwidth2);
                        double fdot_r_i = (-2. * Phi_r_c2 + Phi_r_c3 * (2. - 6.*s) + Phi_r_c4 * (2. - 12.*s + 12.*s2) + Phi_r_c5 * (6.*s - 24.*s2 + 20.*s3) + Phi_r_c6*(6.*s - 36.*s2 + 60.*s3 - 30.*s4) + Phi_r_c7 * (12.*s2 - 60.*s3 + 90.*s4 - 42.*s5)) / (2. * M_PI * segwidth2);

                        double fddot_phi_i = (-6. * Phi_phi_c3 +  Phi_phi_c4 * (-12. + 24.*s) + Phi_phi_c5 * (6. - 48.*s + 60.*s2) + Phi_phi_c6 * (6. - 72.*s + 180.*s2 - 120.*s3) + Phi_phi_c7 * (24.*s - 180.*s2 + 360.*s3 - 210.*s4)) / (2. * M_PI * segwidth3);
                        double fddot_theta_i = (-6. * Phi_theta_c3 +  Phi_theta_c4 * (-12. + 24.*s) + Phi_theta_c5 * (6. - 48.*s + 60.*s2) + Phi_theta_c6 * (6. - 72.*s + 180.*s2 - 120.*s3) + Phi_theta_c7 * (24.*s - 180.*s2 + 360.*s3 - 210.*s4)) / (2. * M_PI * segwidth3);
                        double fddot_r_i = (-6. * Phi_r_c3 +  Phi_r_c4 * (-12. + 24.*s) + Phi_r_c5 * (6. - 48.*s + 60.*s2) + Phi_r_c6 * (6. - 72.*s + 180.*s2 - 120.*s3) + Phi_r_c7 * (24.*s - 180.*s2 + 360.*s3 - 210.*s4)) / (2. * M_PI * segwidth3);

                        double phase_term = m * Phi_phi_i + k * Phi_theta_i + n * Phi_r_i;
                        double fdot = m * fdot_phi_i + k * fdot_theta_i + n * fdot_r_i;
                        double fddot = m * fddot_phi_i + k * fddot_theta_i + n * fddot_r_i;

                        cmplx R_amp(R_mode_re, R_mode_im);
                        // if (i == 1653451) printf("%d %d %d %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e\n", i, m, n, t, f, fdot, fddot, R_amp.real(), R_amp.imag(), phase_term, fddot_phi_i, fddot_r_i);
                        // if (i == 1653451) printf("%d %d %d %.12e %.12e %.12e %.12e %.12e %.12e %.12e\n", i, m, n, t, f, fdot, fddot, R_amp.real(), R_amp.imag(), phase_term);

                        // store some intermediate quantities to save some function evaluations

                        // commutativity of the negative signs:
                        // SPAFUNC
                        // // bessel function: ix -> -ix is conjugate
                        // // sqrt: sqrt(-x) = i sqrt(x)
                        // // e^-ix: x -> -x is conjugate
                        // then i\sqrt{-x} e^{-i -x} K_{1/3}(-i -x) -> conj(i * (-i) * \sqrt{x} e^{-i x} K_{1/3}(-i x))

                        // 1 / sqrt(-x) -> 1 / i sqrt(x) under x -> -x, which cancels with the i from the first sqrt
                        // so:
                        // amp_term2(-x) = conj(-1.0 * -fdot/abs(fddot) * 2./sqrt(3.) * i\sqrt{x} e^{-i x} K_{1/3}(-i x)) / sqrt(-x)
                        //               = conj(-1.0 * -fdot/abs(fddot) * 2./sqrt(3.) * i * (-i) * \sqrt{x} e^{-i x} K_{1/3}(-i x)) / (i sqrt(x))
                        //               = conj(-1.0 * fdot/abs(fddot) * 2./sqrt(3.) * i\sqrt{x} e^{-i x} K_{1/3}(-i x) / sqrt(x))
                        //               = conj(amp_term2(x))

                        double temp_arg = 2.* M_PI * fdot * fdot * fdot / (3.* fddot * fddot);
                        cmplx amp_term2 = -1.0 * fdot/abs(fddot) * 2./sqrt(3.) * SPAFunc(temp_arg) / gcmplx::sqrt(cmplx(temp_arg, 0.0));

                        cmplx temp_exp = R_amp * amp_term2 * gcmplx::exp(complexI* (2. * M_PI * f * t - phase_term));

                        cmplx R_tmp = Ylm_plus_m * temp_exp;  // combine with spherical harmonic

                        // TODO: improve for generic
                        cmplx L_tmp(0.0, 0.0);
                        if ((m != 0.0) && (include_minus_m))
                        {

                            L_tmp = Ylm_minus_m * gcmplx::conj(temp_exp);  // as above, take the conjugate and we're done
                        }

                        //if (m + k + n != 0)
                        //{
                        //cmplx L_tmp = get_mode_value_generic(L_amp, Phi_phi_i, Phi_r_i, Phi_theta_i, -m, -k, -n);
                        //}
                        //cmplx wave_mode_out = R_tmp + L_tmp;
                        if (!separate_modes)
                        {
                            // fill waveform
                            #ifdef __CUDACC__
                            atomicAddComplex(&waveform[i], R_tmp);
                            #else
                            waveform[i] += R_tmp;
                            #endif

                            if ((m != 0.0) && (include_minus_m))
                            {
                                #ifdef __CUDACC__
                                atomicAddComplex(&waveform[minus_m_freq_index], L_tmp);
                                #else
                                waveform[minus_m_freq_index] += L_tmp;
                                #endif
                            }
                        }
                        else
                        {
                            waveform[mode_i * data_length + i] = R_tmp;
                        }
                        //cmplx L_amp(L_mode_re, L_mode_im);

                        //cmplx R_tmp = get_mode_value_generic(R_amp, Phi_phi_i, Phi_r_i, Phi_theta_i, m, k, n);
                    }
                }
            }
        }
    }
}


// function for building interpolated EMRI waveform from python
void get_waveform_generic_fd(cmplx *waveform,
             double *interp_array, double *phase_interp_t, double *phase_interp_coeffs,
              int *m_arr_in, int *k_arr_in, int *n_arr_in, int num_teuk_modes,
              double delta_t, double *old_time_arr, int init_length, int data_length,
              double *frequencies, int *seg_start_inds, int *seg_end_inds, int num_segments,
              cmplx *Ylm_all, int zero_index, bool include_minus_m, bool separate_modes)
{

     //int NUM_THREADS = 256;
     #ifdef __CUDACC__

      //int num_blocks = num_segments;

      dim3 gridDim(num_segments, num_teuk_modes);

      // launch one worker kernel per stream
      make_generic_kerr_waveform_fd<<<gridDim, NUM_THREADS_FD>>>(waveform,
             interp_array, phase_interp_coeffs, phase_interp_t,
              m_arr_in, k_arr_in, n_arr_in, num_teuk_modes,
              delta_t, old_time_arr, init_length, data_length,
              frequencies, seg_start_inds, seg_end_inds, num_segments,
              Ylm_all, zero_index, include_minus_m, separate_modes);
      cudaDeviceSynchronize();
      gpuErrchk(cudaGetLastError());

      #else

         // CPU waveform generation
         make_generic_kerr_waveform_fd(waveform,
             interp_array, phase_interp_coeffs, phase_interp_t,
              m_arr_in, k_arr_in, n_arr_in, num_teuk_modes,
              delta_t, old_time_arr, init_length, data_length,
              frequencies, seg_start_inds, seg_end_inds, num_segments,
              Ylm_all, zero_index, include_minus_m, separate_modes);

        #endif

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

// For every (mode, knot interval), the inclusive index range [bin_start, bin_end] of sorted grid
// frequencies f with sign * f inside the range of the mode's Hermite frequency model on that
// interval. Output arrays have shape (num_modes, n_knots - 1); an empty range has end < start.
CUDA_KERNEL
void fd_bin_ranges(int *bin_start, int *bin_end, const double *t_knots, const double *phase_interp_array, const int *mode_inds,
                   int n_knots, int num_modes, const double *f_grid, int n_f, double sign)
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

    double c[4], h;
    fd_segment_hermite(phase_interp_array, t_knots, n_knots, seg, m, k, n, c, &h);
    double Fmin = fmin(c[0], fd_cubic(c, h));
    double Fmax = fmax(c[0], fd_cubic(c, h));
    double xc[2];
    const int nc = fd_cubic_critical_points(c, h, xc);
    for (int i = 0; i < nc; i++)
    {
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
                       int n_knots, int num_modes, double *f_grid, int n_f, double sign, int dev)
{
#ifdef __CUDACC__
  cudaSetDevice(dev);
  const int total = num_modes * (n_knots - 1);
  int num_blocks = (total + FD_NUM_THREADS - 1) / FD_NUM_THREADS;
  if (num_blocks < 1)
    num_blocks = 1;
  fd_bin_ranges<<<num_blocks, FD_NUM_THREADS>>>(bin_start, bin_end, t_knots, phase_interp_array, mode_inds,
                                                n_knots, num_modes, f_grid, n_f, sign);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());
#else
  fd_bin_ranges(bin_start, bin_end, t_knots, phase_interp_array, mode_inds, n_knots, num_modes, f_grid, n_f, sign);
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
                      int polish_steps)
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
    const int plus_row = group_modes ? group_idx : 0;
    const int conj_row = group_modes ? group_idx + num_groups : 0;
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

      // A stationary point at an interior knot is found by both neighbouring intervals, with
      // root times perturbed by round-off. Inside the knot windows it is assigned by frequency
      // instead: the interval after the knot owns F on or beyond the knot frequency, in the
      // direction the frequency is moving there. Both intervals evaluate the knot state with
      // identical arguments, so they agree bit for bit. The ends of the trajectory have no
      // competing interval and are closed.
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
          if (!keep || st.Fdot == 0.0)
            continue;

          const double amp_re = re0 + x * (re1 + x * (re2 + x * re3));
          const double amp_im = im0 + x * (im1 + x * (im2 + x * im3));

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
          fd_accumulate(&waveform[plus_row * n_out_array + plus_bin], w_plus * S);
        if (conj_bin >= 0)
          fd_accumulate(&waveform[conj_row * n_out_array + conj_bin], w_conj * gcmplx::conj(S));
      }
    }
  }
}

void get_waveform_fd(cmplx *waveform, double *t_knots, double *interp_array, double *phase_interp_array,
                     cmplx *weights, int *mode_inds, int *bin_start, int *bin_end,
                     int n_knots, int num_modes, int n_out_array, double *f_grid, int *mirror_inds,
                     double sign, bool write_conjugate, bool write_mirror, bool group_modes, int num_groups, int *group_inds, int polish_steps, int dev)
{
#ifdef __CUDACC__
  cudaSetDevice(dev);
  const int mode_blocks = num_modes < 65535 ? num_modes : 65535;
  dim3 grid(n_knots - 1, mode_blocks);
  make_waveform_fd<<<grid, FD_NUM_THREADS>>>(waveform, t_knots, interp_array, phase_interp_array, weights, mode_inds,
                                             bin_start, bin_end, n_knots, num_modes, n_out_array, f_grid, mirror_inds,
                                             sign, write_conjugate, write_mirror, group_modes, num_groups, group_inds, polish_steps);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());
#else
  make_waveform_fd(waveform, t_knots, interp_array, phase_interp_array, weights, mode_inds,
                   bin_start, bin_end, n_knots, num_modes, n_out_array, f_grid, mirror_inds,
                   sign, write_conjugate, write_mirror, group_modes, num_groups, group_inds, polish_steps);
#endif
}
