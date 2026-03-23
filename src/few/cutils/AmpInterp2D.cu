#include "global.h"

#include "AmpInterp2D.hh"

#define NUM_THREADS 256

FEW_INLINE CUDA_CALLABLE_MEMBER void fpbspl(const double* t, int k, double x, int l, double* h)
{
/*  subroutine fpbspl evaluates the (k+1) non-zero b-splines of
    degree k at t(l) <= x < t(l+1) using the stable recurrence
    relation of de boor and cox. */
  int i, j, li, lj;
  double f;
  double hh[5] = {0};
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

CUDA_CALLABLE_MEMBER
void fpbisp(
             double* z,
             const double* tx, int nx, const double* ty, int ny, double *c,
             int kx, int ky, const double x, int mx,
             const double y, int my)
{
    // subroutine fpbisp evaluates the b-spline surface at (x,y) using the
    // stable recurrence relation of de boor and cox. The b-spline surface is
    // defined by the coefficients c and the knot sequences tx and ty. The
    // number of coefficients in the x and y directions are given by nx-kx-1 and
    // ny-ky-1, respectively. The degree of the b-spline surface in the x and y directions are given by kx and ky, respectively. The output
    // z is the value of the b-spline surface at (x,y).

    // Arguments:
    // z output value of b-spline surface at (x,y)
    // tx positions of xknots
    // nx number of xknots
    // ty positions of yknots
    // ny number of yknots
    // c coefficients
    // kx degree of b-spline surface in x direction
    // ky degree of b-spline surface in y direction
    // x input x coordinate
    // mx number of input x coordinates (should be 1 for this function)
    // y input y coordinate
    // my number of input y coordinates (should be 1 for this function)

    int i, i1, j, j1, kx1, ky1, l, l1, l2, m, nkx1, nky1;
    double arg, sp, tb, te;

    double wx[6] = {0.};
    double wy[6] = {0.};
    int lx, ly;

    kx1 = kx + 1;
    nkx1 = nx - kx1;
    tb = tx[kx1 - 1];
    te = tx[nkx1];
    l = kx1;
    arg = x;
    if (arg < tb) {
        arg = tb;
    }
    if (arg > te) {
        arg = te;
    }
    while (!(arg < tx[l] || l == nkx1)) {
        l++;
    }
    fpbspl(tx, kx, arg, l, wx);
    lx = l - kx1;

    ky1 = ky + 1;
    nky1 = ny - ky1;
    tb = ty[ky1 - 1];
    te = ty[nky1];
    l = ky1;
    arg = y;
    if (arg < tb) {
      arg = tb;
    }
    if (arg > te) {
      arg = te;
    }
    while (!(arg < ty[l] || l == nky1)) {
      l++;
    }
    fpbspl(ty, ky, arg, l, wy);
    ly = l - ky1;

    l = lx * nky1;
      l1 = l + ly;
      sp = 0;
      for (i1 = 0; i1 < kx1; i1++) {
        l2 = l1;
        for (j1 = 0; j1 < ky1; j1++) {
          sp += c[l2++] * wx[i1] * wy[j1];
        }
        l1 += nky1;
      }
      *z = sp;
}

CUDA_KERNEL
void interp2D(double* z, const double* tx, int nx, const double* ty, int ny,
             double* c, int kx, int ky, const double* x, int mx,
             const double* y, int my, int num_indiv_c, int len_indiv_c)

    // x, y input coordinates
    // mx, my number of input coordinates
    // kx, ky = 3
    // c coefficients
    //  tx, ty positions of xknots, yknots
    //  nx, ny number of xknots, yknots
    //  z output array
    // num_indiv_c is number of modes
    // len_indiv_c is number of coefficients per xy grid

{
    #ifdef __CUDACC__
    extern __shared__  unsigned char shared_mem[];
    double *shared_mem_in = (double*) shared_mem;
    #else
    double* shared_mem_in = new double[nx * ny * len_indiv_c];
    #endif

    double *tx_shared = &shared_mem_in[0];
    double *ty_shared = &shared_mem_in[nx];
    double *c_indiv = &ty_shared[ny];

    double z_temp;

    #ifdef __CUDACC__
    int start_block = blockIdx.y;
    int block_inc = gridDim.y;

    int start_thread = threadIdx.x;
    int thread_inc = blockDim.x;

    int full_loop_start = threadIdx.x + blockDim.x * blockIdx.x;
    int full_loop_inc = blockDim.x * gridDim.x;

    #else
    int start_block = 0;
    int block_inc = 1;

    int start_thread = 0;
    int thread_inc = 1;

    int full_loop_start = 0;
    int full_loop_inc = 1;
    #endif


    //double h[6] = {0.};
    // TODO: add omp?
    for (int c_i = start_block; c_i < num_indiv_c; c_i += block_inc)
    {
        for (int i = start_thread; i < nx; i += thread_inc)
        {
            tx_shared[i] = tx[i];
        }
        for (int i = start_thread; i < ny; i += thread_inc)
        {
            ty_shared[i] = ty[i];
        }
        for (int i = start_thread; i < len_indiv_c; i+= thread_inc)
        {
            c_indiv[i] = c[c_i * len_indiv_c + i];
        }
        CUDA_SYNC_THREADS;

        for (int i = full_loop_start; i < mx; i += full_loop_inc)
        {
            fpbisp(
                    &z_temp,
                    tx_shared, nx, ty_shared, ny, c_indiv,
                    kx, ky, x[i], 1,
                    y[i], 1);

            z[c_i * mx + i] = z_temp;

        }
    }
    #ifdef __CUDACC__
    #else
    delete[] shared_mem_in;
    #endif
}

void interp2D_wrap(double* z, const double* tx, int nx, const double* ty, int ny, double* c,
             int kx, int ky, const double* x, int mx,
             const double* y, int my, int num_indiv_c, int len_indiv_c)
{

    if (mx != my)
    {
        throw std::invalid_argument("mx and my must be the same value.");
    }

    #ifdef __CUDACC__
    auto shared_memory_size = nx * sizeof(double) + ny * sizeof(double) + len_indiv_c * sizeof(double);

    gpuErrchk(cudaFuncSetAttribute(
        interp2D,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        shared_memory_size));

    int num_blocks = std::ceil((mx + NUM_THREADS -1)/NUM_THREADS);
    dim3 grid(num_blocks, num_indiv_c);
    interp2D<<<grid, NUM_THREADS, shared_memory_size>>>(
        z,
        tx, nx, ty, ny, c,
        kx, ky, x, mx, y, my,
        num_indiv_c, len_indiv_c
    );
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaDeviceSynchronize());
    #else
    interp2D(
        z,
        tx, nx, ty, ny, c,
        kx, ky, x, mx, y, my,
        num_indiv_c, len_indiv_c
    );

    #endif

}
