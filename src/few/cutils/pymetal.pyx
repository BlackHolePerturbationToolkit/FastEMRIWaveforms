"""Cython binding for the Apple Metal time-domain mode sum."""

from libc.stddef cimport size_t

import numpy as np
from operator import index


def _buffer(array, dtype, size, name):
    if not isinstance(array, np.ndarray) or array.dtype != dtype:
        raise TypeError(f"{name} must be a NumPy array of dtype {np.dtype(dtype)}")
    if array.size < size:
        raise ValueError(f"{name} needs {size} elements, got {array.size}")
    return np.require(array, requirements=["C", "A"])


cdef extern from "metal_sum.hh":
    const char *few_metal_sum_last_error()
    void *few_metal_sum_context_create()
    void few_metal_sum_context_destroy(void *context)
    int few_metal_sum_evaluate(
        void *context,
        double *waveform,
        const double *t_knots,
        const double *interp_array,
        const double *phase_interp_array,
        const double *ylms,
        const int *mode_inds,
        const int *dense_knot_bounds,
        int n_knots,
        int num_modes,
        int n_out,
        int use_custom_t_grid,
        const double *custom_t_grid,
        double t0,
        double delta_t,
        int single_precision,
        int time_derivative,
        double *gpu_seconds,
    ) nogil


cdef class MetalSummation:
    """Owns the Metal device, command queue and runtime-compiled summation pipelines."""

    cdef void *_context
    cdef double _last_gpu_seconds

    def __cinit__(self):
        self._context = few_metal_sum_context_create()
        self._last_gpu_seconds = 0.0
        if self._context == NULL:
            self._raise_last_error("Metal context creation failed")

    cdef void _raise_last_error(self, str fallback) except *:
        cdef const char *message = few_metal_sum_last_error()
        if message == NULL or message[0] == 0:
            raise RuntimeError(fallback)
        raise RuntimeError((<bytes>message).decode("utf-8", "replace") or fallback)

    def close(self):
        """Release the native Metal queue and runtime-compiled pipelines."""
        if self._context != NULL:
            few_metal_sum_context_destroy(self._context)
            self._context = NULL

    def __dealloc__(self):
        if self._context != NULL:
            few_metal_sum_context_destroy(self._context)
            self._context = NULL

    @property
    def closed(self):
        return self._context == NULL

    @property
    def last_gpu_seconds(self):
        """GPU execution time of the most recent summation."""
        return self._last_gpu_seconds

    def get_waveform_wrap(
        self,
        waveform,
        t_knots,
        interp_array,
        phase_interp_array,
        ylms,
        mode_inds,
        dense_knot_bounds,
        init_len,
        num_teuk_modes,
        n_out_array,
        use_custom_t_grid,
        custom_t_grid,
        t0,
        delta_t,
        group_modes,
        num_groups,
        group_inds,
        single_precision,
        device,
        time_derivative=False,
    ):
        """Time-domain mode sum, with the arguments of the CPU and CUDA ``get_waveform_wrap``.

        With ``time_derivative=True``, sums the time derivative of the waveform instead (each
        mode amplitude A replaced by dA/dt - i A dPhi/dt). Mode grouping is not implemented on
        Metal: the 'metal' backend sends that to the CPU kernel instead of calling this method.
        """
        cdef int knots = index(init_len)
        cdef int modes = index(num_teuk_modes)
        cdef int samples = index(n_out_array)
        cdef bint custom_grid = bool(use_custom_t_grid)
        cdef bint single = bool(single_precision)
        cdef bint derivative = bool(time_derivative)
        cdef double t0_in = t0
        cdef double dt = delta_t
        cdef double gpu_seconds = 0.0
        cdef int status
        cdef size_t out_ptr, t_knots_ptr, interp_ptr, phase_ptr, ylms_ptr, mode_inds_ptr, bounds_ptr
        cdef size_t grid_ptr = 0
        cdef void *context = self._context

        if group_modes:
            raise NotImplementedError("The Metal summation does not support mode grouping.")
        if context == NULL:
            raise RuntimeError("Metal summation context is closed")
        if knots < 2 or modes < 1 or samples < 1:
            return  # no knot intervals, modes or output samples to sum over
        if not custom_grid and not (np.isfinite(t0_in) and np.isfinite(dt)):
            raise ValueError("Metal summation needs a finite t0 and delta_t")
        if not isinstance(waveform, np.ndarray) or waveform.ndim != 1 or not waveform.flags.writeable:
            raise ValueError("waveform must be a writable one-dimensional NumPy array")

        out = _buffer(waveform[:samples], np.complex128, samples, "waveform")
        t_knots = _buffer(t_knots, np.float64, knots, "t_knots")
        interp_array = _buffer(interp_array, np.float64, 8 * knots * modes, "interp_array")
        phase_interp_array = _buffer(phase_interp_array, np.float64, 24 * knots, "phase_interp_array")
        ylms = _buffer(ylms, np.complex128, 2 * modes, "ylms")
        mode_inds = _buffer(mode_inds, np.int32, 4 * modes, "mode_inds")
        dense_knot_bounds = _buffer(dense_knot_bounds, np.int32, knots, "dense_knot_bounds")
        if custom_grid:
            custom_t_grid = _buffer(custom_t_grid, np.float64, samples, "custom_t_grid")
            grid_ptr = custom_t_grid.ctypes.data

        out_ptr = out.ctypes.data
        t_knots_ptr = t_knots.ctypes.data
        interp_ptr = interp_array.ctypes.data
        phase_ptr = phase_interp_array.ctypes.data
        ylms_ptr = ylms.ctypes.data
        mode_inds_ptr = mode_inds.ctypes.data
        bounds_ptr = dense_knot_bounds.ctypes.data
        with nogil:
            status = few_metal_sum_evaluate(
                context,
                <double *>out_ptr,
                <const double *>t_knots_ptr,
                <const double *>interp_ptr,
                <const double *>phase_ptr,
                <const double *>ylms_ptr,
                <const int *>mode_inds_ptr,
                <const int *>bounds_ptr,
                knots,
                modes,
                samples,
                custom_grid,
                <const double *>grid_ptr,
                t0_in,
                dt,
                single,
                derivative,
                &gpu_seconds,
            )
        if status != 0:
            # the error message is per thread: read it before anything else runs on this one
            self._raise_last_error("Metal summation failed")
        self._last_gpu_seconds = gpu_seconds
        if not (waveform.flags.c_contiguous and waveform.flags.aligned):
            waveform[:samples] = out
