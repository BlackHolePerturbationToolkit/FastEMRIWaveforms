#ifndef SPLINE_UTILS_HH
#define SPLINE_UTILS_HH

#include "global.h"

#define MAX_SPLINE_DEGREE 5
#define MAX_WEIGHTS_SIZE (MAX_SPLINE_DEGREE + 1)

// Stable recurrence relation of de Boor and Cox for arbitrary variable knots
FEW_INLINE CUDA_CALLABLE_MEMBER void fpbspl(const double* t, int k, double x, int l, double* h)
{
    int i, j, li, lj;
    double f;
    double hh[MAX_SPLINE_DEGREE] = {0};
    h[0] = 1;
    for (j = 1; j <= k; j++) {
        for (i = 0; i < k; i++) {
            hh[i] = h[i];
        }
        h[0] = 0;
        for (i = 0; i < j; i++) {
            li = l + i;
            lj = li - j;
            f = hh[i] / (t[li] - t[lj]);
            h[i] += f * (t[li] - x);
            h[i + 1] = f * (x - t[lj]);
        }
    }
}

// Cox-De Boor recurrence specialized for uniform grids
FEW_INLINE CUDA_CALLABLE_MEMBER void uniform_weights(double t, int k, double* w)
{
    w[0] = 1.0;
    for (int j = 1; j <= k; j++) {
        double prev = 0.0;
        for (int i = 0; i <= j; i++) {
            double t_left = t + (j - i);
            double t_right = (i + 1) - t;
            double saved = w[i];
            w[i] = (t_left * prev + t_right * saved) / j;
            prev = saved;
        }
    }
}

// Boundary mirror index wrapping for uniform grid execution
FEW_INLINE CUDA_CALLABLE_MEMBER int mirror_boundary(int idx, int max_idx)
{
    if (idx < 0) idx = -idx;
    if (idx >= max_idx) idx = 2 * (max_idx - 1) - idx;
    if (idx < 0) return 0;
    if (idx >= max_idx) return max_idx - 1;
    return idx;
}

// Locates domain knot interval indices and handles boundary clipping for FITPACK evaluations
FEW_INLINE CUDA_CALLABLE_MEMBER void precompute_domain_idx_and_basis_values_subroutine(
    const double* tx, int nx, int kx, double x, int* domain_idx, double* basis_values)
{
    int l;
    int kx1 = kx + 1;
    int nkx1 = nx - kx1;
    double arg = x;
    double tb = tx[kx1 - 1];
    double te = tx[nkx1];

    if (arg < tb) arg = tb;
    if (arg > te) arg = te;

    l = kx1;
    while (!(arg < tx[l] || l == nkx1)) {
        l++;
    }

    fpbspl(tx, kx, arg, l, basis_values);
    *domain_idx = l - kx1;
}

FEW_INLINE CUDA_CALLABLE_MEMBER int floor_int(double x)
{
#ifdef __CUDA_ARCH__
    return __double2int_rd(x);   // GPU: single-instruction floor+cast
#else
    return (int)floor(x);        // CPU: standard math library
#endif
}

// -----------------------------------------------------------------------------
// AmpInterp layout helpers (mode indexing and per-mode pointer arithmetic)
// These are small, AmpInterp-specific helpers; colocating them with other
// spline utilities is convenient and keeps includes minimal.
// -----------------------------------------------------------------------------
FEW_INLINE CUDA_CALLABLE_MEMBER int compute_full_mode_index_from_ci(const int* grid_indices, int ci)
{
    int selected_grid = grid_indices[ci / 2];
    int selected_reim = ci % 2;
    return 2 * selected_grid + selected_reim;
}

FEW_INLINE CUDA_CALLABLE_MEMBER const double* compute_mode_ptr(const double* c, int full_mode_index, size_t len_indiv_c)
{
    return &c[(size_t)full_mode_index * len_indiv_c];
}

FEW_INLINE CUDA_CALLABLE_MEMBER double* compute_mode_ptr_mutable(double* c, int full_mode_index, size_t len_indiv_c)
{
    return &c[(size_t)full_mode_index * len_indiv_c];
}

#endif // SPLINE_UTILS_HH