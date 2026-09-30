import numpy as np
cimport numpy as np
from libcpp.string cimport string
from libcpp cimport bool
from few.cutils.wrappers import wrapper

assert sizeof(int) == sizeof(np.int32_t)

cdef extern from "gpuAAK.hh":
    ctypedef void* cmplx 'cmplx'
    void get_waveform(cmplx* waveform, double* interp_array,
                  double M_phys, double S_phys, double mu, double qS, double phiS, double qK, double phiK, double dist,
                  int nmodes, bool mich,
                  int init_len, double *h_t, int *knot_boundary_inds,
                  double t0, double delta_t, double *t_grid, bool use_custom_t_grid) except+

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

    get_waveform(<cmplx*> waveform_in, <double*> interp_array_in,
                  M_phys, S_phys, mu, qS, phiS, qK, phiK, dist,
                  nmodes, mich,
                  init_len, <double *>h_t_in, <int *>knot_boundary_inds_in,
                  t0, delta_t, <double *>t_grid_in, use_custom_t_grid)
