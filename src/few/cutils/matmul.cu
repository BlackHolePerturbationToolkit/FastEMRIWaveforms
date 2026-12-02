// Code for matrix operations for roman neural network in Fast EMRI Waveforms

#include "global.h"
#include "matmul.hh"
#include "cuda_complex.hpp"
#include <chrono>
#include <map>
#include <stdexcept>
#include <string>

using namespace std;

using namespace std::chrono;

// adjust imports for CUDA
#ifdef __CUDACC__
#include "cublas_v2.h"

static void cublas_check(cublasStatus_t stat, const char *what)
{
    if (stat != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed: " + _cudaGetErrorEnum(stat));
}

// cuBLAS handle of the calling host thread for the current device, created on first use and
// bound to `stream`. A handle must not be used from two threads at once, hence one per (thread, device).
static cublasHandle_t cublas_handle(cudaStream_t stream)
{
    static thread_local std::map<int, cublasHandle_t> handles;
    int dev;
    gpuErrchk(cudaGetDevice(&dev));
    auto it = handles.find(dev);
    if (it == handles.end())
    {
        cublasHandle_t handle;
        cublas_check(cublasCreate(&handle), "cublasCreate");
        it = handles.emplace(dev, handle).first;
    }
    cublas_check(cublasSetStream(it->second, stream), "cublasSetStream");
    return it->second;
}
#endif

#define NUM_THREADS 256

// matmul sub for cblas for backward compatibility
// FORTRAN STYLE COLUMN MAJOR (UGH)
template <typename T>
CUDA_CALLABLE_MEMBER void our_cblas_gemm(
    int m,
    int n,
    int k,
    T *a,
    T *b,
    T *c)
{
    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < n; j++)
        {
            c[j * m + i] = 0.0;
            for (int l = 0; l < k; l++)
            {
                c[j * m + i] += a[l * m + i] * b[j * k + l];
            }
        }
    }
}

// activation function
// fixed 0.2 in leaky end
CUDA_CALLABLE_MEMBER double LeakyReLU(double x)
{
    double out = (x >= 0.0) ? x : 0.2 * x;
    return out;
}

// funciton for adding bias and then passing through activation
CUDA_KERNEL
void add_bias_relu(double *C, double *bias, int input_len, int dim2)
{

// adjust loop boundaries in CUDA
#ifdef __CUDACC__
    int start1 = blockIdx.x * blockDim.x + threadIdx.x;
    int end1 = input_len;
    int diff1 = blockDim.x * gridDim.x;

    int start2 = blockIdx.y * blockDim.y + threadIdx.y;
    int end2 = dim2;
    int diff2 = blockDim.y * gridDim.y;

#else

    int start1 = 0;
    int end1 = input_len;
    int diff1 = 1;

    int start2 = 0;
    int end2 = dim2;
    int diff2 = 1;

#endif
    for (int i = start1;
         i < end1;
         i += diff1)
    {

        for (int j = start2;
             j < end2;
             j += diff2)
        {

            C[input_len * j + i] = LeakyReLU(C[input_len * j + i] + bias[j]);
        }
    }
}

// funciton for adding bias and WITHOUT passing through activation
CUDA_KERNEL
void add_bias(double *C, double *bias, int input_len, int dim2)
{

#ifdef __CUDACC__
    int start1 = blockIdx.x * blockDim.x + threadIdx.x;
    int end1 = input_len;
    int diff1 = blockDim.x * gridDim.x;

    int start2 = blockIdx.y * blockDim.y + threadIdx.y;
    int end2 = dim2;
    int diff2 = blockDim.y * gridDim.y;

#else

    int start1 = 0;
    int end1 = input_len;
    int diff1 = 1;

    int start2 = 0;
    int end2 = dim2;
    int diff2 = 1;

#endif
    for (int i = start1;
         i < end1;
         i += diff1)
    {

        for (int j = start2;
             j < end2;
             j += diff2)
        {

            C[input_len * j + i] = C[input_len * j + i] + bias[j];
        }
    }
}

// perform matrix calculations in blas for a neural network layer
void neural_layer(double *mat_out, double *mat_in, double *weight, double *bias, int m, int k, int n, int run_relu,
                  void *stream)
{
#ifdef __CUDACC__
    cudaStream_t s = (cudaStream_t)stream;
    double alpha = 1.0;
    double beta = 0.0;

    // matrix multiplication
    cublas_check(cublasDgemm(cublas_handle(s),
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             m, n, k,
                             &alpha,
                             mat_in, m,
                             weight, k,
                             &beta,
                             mat_out, m),
                 "cublasDgemm");

    // Add the bias and activate, except in last layer do not activate
    int num_threads = 256;
    int num_blocks = std::ceil((m + num_threads - 1) / num_threads);
    dim3 gridDim(num_blocks, n);

    if (run_relu)
    {
        add_bias_relu<<<gridDim, num_threads, 0, s>>>(mat_out, bias, m, n);
    }
    else
    {
        add_bias<<<gridDim, num_threads, 0, s>>>(mat_out, bias, m, n);
    }
    gpuErrchk(cudaGetLastError());
    gpuDebugSync();

#else

    // perform calculations in cblas
    our_cblas_gemm<double>(m, n, k,
                           mat_in, weight, mat_out);

    if (run_relu)
    {
        add_bias_relu(mat_out, bias, m, n);
    }
    else
    {
        add_bias(mat_out, bias, m, n);
    }

#endif
}

// take the output of the neural net and conver it from (re_1,..,re_n, im_1, ..., im_n)
// to imaginary
CUDA_KERNEL
void form_complex_output(cmplx *complex_output, double *nn_output, int input_len, int break_index,
                         double transform_factor_inv)
{

    cmplx temp(0.0, 0.0);

#ifdef __CUDACC__
    int start1 = blockIdx.x * blockDim.x + threadIdx.x;
    int end1 = input_len;
    int diff1 = blockDim.x * gridDim.x;

    int start2 = blockIdx.y * blockDim.y + threadIdx.y;
    int end2 = break_index;
    int diff2 = blockDim.y * gridDim.y;

#else

    int start1 = 0;
    int end1 = input_len;
    int diff1 = 1;

    int start2 = 0;
    int end2 = break_index;
    int diff2 = 1;

#endif
    for (int i = start1;
         i < end1;
         i += diff1)
    {

        for (int ind = start2;
             ind < end2;
             ind += diff2)
        {

            // break index tells how many real entries or imaginary entries
            temp = cmplx(nn_output[ind * input_len + i], nn_output[(break_index + ind) * input_len + i]);
            complex_output[ind * input_len + i] = temp * transform_factor_inv;
        }
    }
}

// post neural net transform from reduced basis back to full amplitude basis
void transform_output(cmplx *teuk_modes, cmplx *transform_matrix, cmplx *nn_output_mat, double *C,
                      int input_len, int break_index, double transform_factor_inv,
                      int num_teuk_modes, void *stream)
{

    int m = input_len, k = break_index, n = num_teuk_modes;
#ifdef __CUDACC__
    int num_blocks = std::ceil((input_len + NUM_THREADS - 1) / NUM_THREADS);
    dim3 gridDim(num_blocks, break_index);

    // form the complex array of neural net outputs
    cudaStream_t s = (cudaStream_t)stream;
    form_complex_output<<<gridDim, NUM_THREADS, 0, s>>>(nn_output_mat, C, input_len, break_index, transform_factor_inv);
    gpuErrchk(cudaGetLastError());

    cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
    cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);

    // project back onto amplitude basis
    cublas_check(cublasZgemm(cublas_handle(s),
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             m, n, k,
                             &alpha,
                             (cuDoubleComplex *)nn_output_mat, m,
                             (cuDoubleComplex *)transform_matrix, k,
                             &beta,
                             (cuDoubleComplex *)teuk_modes, m),
                 "cublasZgemm");
    gpuDebugSync();

#else

    const cmplx alpha(1.0, 0.0);
    const cmplx beta(0.0, 0.0);

    // form the complex array of neural net outputs
    form_complex_output(nn_output_mat, C, input_len, break_index, transform_factor_inv);

    // transform to amplitude basis
    our_cblas_gemm<cmplx>(m, n, k, nn_output_mat, transform_matrix, teuk_modes);
    // cblas_zgemm(CblasColMajor,
    //             CblasNoTrans, CblasNoTrans, m, n, k,
    //             (void *)&alpha, (void *)nn_output_mat, m, (void *)transform_matrix, k, (void *)&beta, (void *)teuk_modes, m);

#endif
}

// 1 if this translation unit was compiled for the GPU backend; the Cython wrappers use it to
// decide whether to look up the caller's CUDA stream
int matmul_gpu_build()
{
#ifdef __CUDACC__
    return 1;
#else
    return 0;
#endif
}
