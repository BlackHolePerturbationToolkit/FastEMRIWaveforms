import numpy as np
cimport numpy as np

from few.cutils.wrappers import wrapper, current_stream_ptr

assert sizeof(int) == sizeof(np.int32_t)

cdef extern from "matmul.hh" nogil:
    ctypedef void* cmplx 'cmplx'
    void neural_layer(double *mat_out, double *mat_in, double *layer_weight, double *bias, int m, int k, int n, int run_relu,
                      void *stream) except+
    void transform_output(cmplx *teuk_modes, cmplx *transform_matrix, cmplx *nn_output_mat, double *C,
                          int input_len, int break_index, double transform_factor_inv,
                          int num_teuk_modes, void *stream) except+

    int matmul_gpu_build()


cdef size_t _stream():
    # the caller's CuPy stream on the GPU backend; ignored (0) on the CPU backend
    return current_stream_ptr() if matmul_gpu_build() else 0


def neural_layer_wrap(*args, **kwargs):
    # this is a special structure for converting pointers
    targs, tkwargs = wrapper(*args, **kwargs)

    mat_out, mat_in, weight, bias, m, k, n, run_relu = targs

    cdef size_t mat_out_in = mat_out
    cdef size_t mat_in_in = mat_in
    cdef size_t weight_in = weight
    cdef size_t bias_in = bias
    cdef int m_in = m, k_in = k, n_in = n, run_relu_in = run_relu
    cdef size_t stream_in = _stream()

    with nogil:
        neural_layer(<double*> mat_out_in,
                     <double*> mat_in_in,
                     <double*> weight_in,
                     <double*> bias_in,
                     m_in, k_in, n_in, run_relu_in, <void*> stream_in)

    return

def transform_output_wrap(*args, **kwargs):
    targs, tkwargs = wrapper(*args, **kwargs)
    (teuk_modes, transform_matrix, nn_output_mat, C,
                          input_len, break_index, transform_factor_inv,
                          num_teuk_modes) = targs

    cdef size_t teuk_modes_in = teuk_modes
    cdef size_t transform_matrix_in = transform_matrix
    cdef size_t nn_output_mat_in = nn_output_mat
    cdef size_t C_in = C
    cdef int input_len_in = input_len, break_index_in = break_index, num_teuk_modes_in = num_teuk_modes
    cdef double transform_factor_inv_in = transform_factor_inv
    cdef size_t stream_in = _stream()

    with nogil:
        transform_output(<cmplx*>teuk_modes_in, <cmplx*>transform_matrix_in, <cmplx*>nn_output_mat_in, <double *>C_in,
                         input_len_in, break_index_in, transform_factor_inv_in,
                         num_teuk_modes_in, <void*> stream_in)
