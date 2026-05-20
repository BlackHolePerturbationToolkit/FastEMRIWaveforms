#include <cmath>
#include <cstdio>
#include <vector>
#include <cassert>

#include "global.h"
#include "AmpInterp3D.hh"
#include "splutils.hh"

int main()
{
    // small uniform-grid smoke test for interp3D_uniform_trivariate_bspline_wrap
    int nx1 = 4, nx2 = 4, nx3 = 4;
    int kx1 = 3, kx2 = 3, kx3 = 3;

    int mx = 5; // number of query points per dimension (must be equal for wrapper)

    double x1_min = 0.0, dx1 = 1.0;
    double x2_min = 0.0, dx2 = 1.0;
    double x3_min = 0.0, dx3 = 1.0;

    size_t len_indiv_c = (size_t)nx1 * nx2 * nx3;
    int total_num_grid_modes = 2; // one grid, real+imag
    int num_grid_indices = 1;
    int num_indiv_c = 2 * num_grid_indices;

    std::vector<int> grid_indices = {0};

    // build coefficient array: total_num_grid_modes * len_indiv_c
    std::vector<double> c((size_t)total_num_grid_modes * len_indiv_c);
    for (size_t m = 0; m < (size_t)total_num_grid_modes; ++m) {
        for (size_t i = 0; i < len_indiv_c; ++i) {
            c[m * len_indiv_c + i] = (double)(i + 1); // simple ramp
        }
    }

    // evaluation points (same in each dim)
    std::vector<double> x(mx);
    for (int i = 0; i < mx; ++i) x[i] = 0.0 + (double)i * 0.75; // fractional positions

    std::vector<double> z((size_t)num_indiv_c * mx, 0.0);

    // call wrapper
    interp3D_uniform_trivariate_bspline_wrap(
        z.data(), nx1, nx2, nx3,
        c.data(), grid_indices.data(), num_grid_indices, total_num_grid_modes,
        kx1, kx2, kx3,
        x.data(), mx, x.data(), mx, x.data(), mx,
        num_indiv_c, len_indiv_c,
        x1_min, dx1, x2_min, dx2, x3_min, dx3
    );

    // reference evaluation for the first individual (c_i = 0)
    int ci = 0;
    int full_mode_index = 2 * grid_indices[ci/2] + (ci % 2);
    const double* c_mode = &c[(size_t)full_mode_index * len_indiv_c];

    double tol = 1e-12;
    for (int iq = 0; iq < mx; ++iq) {
        double xq = x[iq];
        double yq = x[iq];
        double zq = x[iq];

        // compute continuous indices
        double cx1 = (xq - x1_min) / dx1;
        double cx2 = (yq - x2_min) / dx2;
        double cx3 = (zq - x3_min) / dx3;

        int start1 = (int)floor(cx1 - (kx1 + 1.0) / 2.0);
        int start2 = (int)floor(cx2 - (kx2 + 1.0) / 2.0);
        int start3 = (int)floor(cx3 - (kx3 + 1.0) / 2.0);

        double tx1 = cx1 - (start1 + 1);
        double tx2 = cx2 - (start2 + 1);
        double tx3 = cx3 - (start3 + 1);

        double wx1[MAX_WEIGHTS_SIZE]; double wx2[MAX_WEIGHTS_SIZE]; double wx3[MAX_WEIGHTS_SIZE];
        uniform_weights(tx1, kx1, wx1);
        uniform_weights(tx2, kx2, wx2);
        uniform_weights(tx3, kx3, wx3);

        double ref = 0.0;
        for (int i1 = 0; i1 <= kx1; ++i1) {
            int sx1 = mirror_boundary(start1 + i1, nx1);
            double w1 = wx1[i1];
            for (int i2 = 0; i2 <= kx2; ++i2) {
                int sx2 = mirror_boundary(start2 + i2, nx2);
                double w2 = wx2[i2];
                size_t slice = ((size_t)sx1 * nx2 + sx2) * nx3;
                for (int i3 = 0; i3 <= kx3; ++i3) {
                    int sx3 = mirror_boundary(start3 + i3, nx3);
                    double w3 = wx3[i3];
                    ref += c_mode[slice + sx3] * w1 * w2 * w3;
                }
            }
        }

        double got = z[(size_t)ci * mx + iq];
        if (std::abs(ref - got) > tol) {
            std::printf("Mismatch at q=%d: ref=%.17g got=%.17g\n", iq, ref, got);
            return 2;
        }
    }

    std::printf("interp3D uniform smoke test passed\n");
    return 0;
}
