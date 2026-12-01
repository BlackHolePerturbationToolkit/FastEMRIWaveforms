import numpy as np
cimport numpy as np
from libcpp.string cimport string
from libcpp cimport bool
from few.cutils.wrappers import wrapper, current_stream_ptr

assert sizeof(int) == sizeof(np.int32_t)

cdef extern from "gpuAAK.hh" nogil:
    ctypedef void* cmplx 'cmplx'
    void get_waveform(cmplx* waveform, double* interp_array,
                  double M_phys, double S_phys, double mu, double qS, double phiS, double qK, double phiK, double dist,
                  int nmodes, bool mich,
                  int init_len, double *h_t, int *knot_boundary_inds,
                  double t0, double delta_t, double *t_grid, bool use_custom_t_grid, void *stream) except+

    int aak_gpu_build()


cdef size_t _stream():
    # the caller's CuPy stream on the GPU backend; ignored (0) on the CPU backend
    return current_stream_ptr() if aak_gpu_build() else 0


def pyWaveform(*args, **kwargs):

    targs, tkwargs = wrapper(*args, **kwargs)

    (waveform, interp_array,
              M_phys, S_phys, mu, qS, phiS, qK, phiK, dist,
              nmodes, mich,
              init_len, h_t, knot_boundary_inds,
              t0, delta_t, t_grid, use_custom_t_grid), tmp = targs, tkwargs

    cdef size_t waveform_in = waveform
    cdef size_t interp_array_in = interp_array
    cdef size_t h_t_in = h_t
    cdef size_t knot_boundary_inds_in = knot_boundary_inds
    cdef size_t t_grid_in = t_grid

    cdef double M_phys_in = M_phys, S_phys_in = S_phys, mu_in = mu
    cdef double qS_in = qS, phiS_in = phiS, qK_in = qK, phiK_in = phiK, dist_in = dist
    cdef int nmodes_in = nmodes, init_len_in = init_len
    cdef bool mich_in = mich, use_custom_t_grid_in = use_custom_t_grid
    cdef double t0_in = t0, delta_t_in = delta_t
    cdef size_t stream_in = _stream()

    with nogil:
        get_waveform(<cmplx*> waveform_in, <double*> interp_array_in,
                      M_phys_in, S_phys_in, mu_in, qS_in, phiS_in, qK_in, phiK_in, dist_in,
                      nmodes_in, mich_in,
                      init_len_in, <double *>h_t_in, <int *>knot_boundary_inds_in,
                      t0_in, delta_t_in, <double *>t_grid_in, use_custom_t_grid_in, <void *>stream_in)
