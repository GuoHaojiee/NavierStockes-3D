// NavierStokes_periodic_cufftmp_multinode.cu
// =============================================================================
// Pseudo-spectral Navier-Stokes solver (periodic domain) with cuFFTMp.
// Distributed across multiple GPUs/nodes via MPI + cuFFTMp.
//
// Discretisation:
//   - Spatial: Fourier spectral (D2Z / Z2D via cuFFTMp)
//   - Temporal: explicit RK4
//
// Buffer layout:
//   ALL FFT buffers allocated as CUFFT_XT_FORMAT_INPLACE (X-slab, larger).
//   subFormat is set explicitly via force_d2z_format / force_z2d_format,
//   embedded in the FFT_FORWARD / FFT_INVERSE macros and at kernel write sites,
//   so cuFFTMp always receives the correct layout descriptor before each call.
//
// Options (after the positional arguments, in any order; "--opt value" or "--opt=value"):
//   --nyquist zero|keep   zero (default): every Fourier mode with kx = NX/2, ky = NY/2 or kz = NZ/2
//                         (even N only) is set to 0 in the projected initial condition and in every RK
//                         stage update (V and the accumulator), as NS_NYQ0=1 in the CPU FFTW solver.
//                         keep: the earlier behaviour (Nyquist modes differentiated with k = +N/2).
//   --ic poly|tg          initial condition: poly = manufactured solution (default); tg = Taylor-Green
//                         (bench only, f = 0), as NS_IC in the CPU solver
//   --nu <nu>             viscosity (default 1; --ic tg without --nu: 1/1600); the verify forcing
//                         scales its Laplacian by nu, so the analytic solution holds for any nu
//   --print-every <K>     every K steps (and the last step) print a "DT" line; E = 0.5<|u|^2> and
//                         eps = nu<|w|^2> are taken in RK stage 1 from u^n, w^n (start of the step),
//                         as the CPU solver's DT lines. Their time is excluded from the step time.
// Any of --ic/--nu/--print-every (or --nyquist given explicitly) also prints the GPU_CONFIG line and
// "FINAL t E eps" at the end.
//
// CFL time step (defaults keep the fixed-step behaviour):
//   --cfl-mode off|measure|adaptive
//        off (default): fixed dt from the command line, no maximum computed.
//        measure : every step computes S = max_x sum_i |v_i|/h_i of u^n (RK stage 1, real space) and
//                  tau_cfl = C/S, but steps with the fixed dt: same steps and work as off, the time
//                  difference is the pure cost of the maximum.
//        adaptive: tau_n = min(C/S, Cv/(nu*k2max), T_END - t_n) (k2max = (NX/2)^2+(NY/2)^2+(NZ/2)^2,
//                  as the CPU solver); the last step lands on T_END; NSTEPS is a step cap; argv dt unused.
//   --cfl <C> (0.9)   --cfl-visc <Cv> (1.0, as NS_CFL_VISC of the CPU solver: 2.785 is the RK4 stability
//                  bound on the negative real axis, 1.0 a conservative safety factor)   --t-end <T> (adaptive only)
//   --reduce-impl fused|cub|host (default fused)
//        fused: the stage-1 cross-product kernel also reduces S (warp shuffles, one atomicMax per block
//               on the bit pattern: non-negative doubles order like their bits); cleared every step.
//        cub  : a separate cub::DeviceReduce::Max over a transform iterator (no temporary array).
//        host : the three real velocity slabs are copied to pinned host memory and reduced on the CPU
//               (one thread); measure mode only (the reference case for "copy the data off the card").
//        Then 8 bytes device-to-host (fused, cub) and MPI_Allreduce(MAX) of one double.
//        S is formed with __dmul_rn/__dadd_rn on the device (no FMA contraction), so all three agree bitwise.
//   --warmup <W>       the first W steps are run but not timed (default 0)
//   --step-stats 0|1   per-step timings (cudaEvent / MPI_Wtime) and the CFL_STATS line (on when cfl-mode != off)
//   --microbench 0|1   bench mode only: after the run, kernel and MPI micro-benchmarks (CFL_MICRO line)
// With --print-every K the DT line is "DT step t tau maxS tau_cfl E eps lim" ("-" where not computed).
// Spectral layout (INPLACE_SHUFFLED, Y-slab): [gx 0..NX-1][local_y][kz 0..NZ/2], gy = y_offset + local_y,
// kx = gx <= NX/2 ? gx : gx - NX (likewise ky), kz = 0..NZ/2: the Nyquist index is gx = NX/2,
// gy = NY/2, kz = NZ/2 -- the same planes as in the CPU solver ([y_local][x][z] there).
// =============================================================================

#include <iostream>
#include <vector>
#include <string>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cmath>
#include <iomanip>
#include <cstring>
#include <algorithm>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <nvshmem.h>
#include <cufftMp.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include "common_mode.h"

using namespace std;
typedef cufftDoubleComplex GCplx;

// Run mode / phase timing (see common_mode.h).
//   g_with_force = true  (verify): analytic forcing f every RHS (original behaviour)
//   g_with_force = false (bench) : f = 0; forcing fill and its 3 FFTs are skipped;
//                                  work*_buf are not allocated.
static bool g_with_force = true;
static nsmode::GpuPhaseTimer g_timer;
using nsmode::PH_FFT; using nsmode::PH_SPEC; using nsmode::PH_PHYS; using nsmode::PH_FORCE;

static int    NX, NY, NZ, NZC, NT_RUN;
static double LX, LY, LZ, DX, DY, DZ, TAU;
__device__ __constant__ int    d_NX, d_NY, d_NZ, d_NZC;
__device__ __constant__ double d_DX, d_DY, d_DZ;
__device__ __constant__ double d_NU = 1.0;
constexpr int BLOCK = 256;

// Options (see the header)
enum { IC_POLY = 0, IC_TG = 1 };
enum { CFL_OFF = 0, CFL_MEASURE = 1, CFL_ADAPTIVE = 2 };
enum { RED_FUSED = 0, RED_CUB = 1, RED_HOST = 2 };
static const char* cfl_mode_name(int m) { return m == CFL_OFF ? "off" : m == CFL_MEASURE ? "measure" : "adaptive"; }
static const char* red_name(int r) { return r == RED_FUSED ? "fused" : r == RED_CUB ? "cub" : "host"; }
struct Opts {
    bool nyq0 = true;         // --nyquist zero (default) | keep
    int  ic = IC_POLY;        // --ic
    double nu = 1.0;          // --nu
    long print_every = 0;     // --print-every
    bool ext_out = false;     // any new option given: GPU_CONFIG and FINAL lines
    int  cfl_mode = CFL_OFF;  // --cfl-mode
    int  red = RED_FUSED;     // --reduce-impl
    double C = 0.9;           // --cfl
    double Cv = 1.0;          // --cfl-visc (RK4 real-axis bound 2.785; 1.0 as the CPU solver)
    double t_end = 0.0;       // --t-end
    bool t_end_given = false;
    long warmup = 0;          // --warmup
    bool step_stats = false;  // --step-stats
    bool microbench = false;  // --microbench
};
static Opts g_opt;

// Spectral point on a Nyquist plane (odd N has none)
__host__ __device__ inline bool on_nyquist(int gx, int gy, int kz, int nx, int ny, int nz) {
    return 2*gx == nx || 2*gy == ny || 2*kz == nz;
}

#define CUDA_CHECK(e) do { cudaError_t _e=(e); if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); \
    fflush(stderr); MPI_Abort(MPI_COMM_WORLD,1);} } while(0)
#define CUFFT_CHECK(e) do { cufftResult _e=(e); if(_e!=CUFFT_SUCCESS){ \
    fprintf(stderr,"cuFFT error %s:%d: code %d\n",__FILE__,__LINE__,(int)_e); \
    fflush(stderr); MPI_Abort(MPI_COMM_WORLD,1);} } while(0)

static inline void* gpu_ptr(cudaLibXtDesc* d) { return d->descriptor->data[0]; }
static inline size_t gpu_size_bytes(cudaLibXtDesc* d) { return d->descriptor->size[0]; }

// =============================================================================
// subFormat helpers.
//   CUFFT_XT_FORMAT_INPLACE          = 2  -> real X-slab   (D2Z input)
//   CUFFT_XT_FORMAT_INPLACE_SHUFFLED = 3  -> complex Y-slab (Z2D input)
//
// Called inside FFT_FORWARD / FFT_INVERSE macros and at kernel write sites
// to keep the descriptor consistent with the data actually present in the buffer.
// =============================================================================
static inline void force_d2z_format(cudaLibXtDesc* d) {
    d->subFormat = CUFFT_XT_FORMAT_INPLACE;          // real X-slab
}
static inline void force_z2d_format(cudaLibXtDesc* d) {
    d->subFormat = CUFFT_XT_FORMAT_INPLACE_SHUFFLED; // complex Y-slab
}

// FFT execution macros.
//   FFT_FORWARD: INPLACE (X-slab real)      -> INPLACE_SHUFFLED (Y-slab complex)
//   FFT_INVERSE: INPLACE_SHUFFLED (Y-slab)  -> INPLACE (X-slab real)
#define FFT_FORWARD(plan, buf) do {                                           \
    force_d2z_format(buf);                                                    \
    CUFFT_CHECK(cufftXtExecDescriptor((plan),(buf),(buf),CUFFT_FORWARD));     \
} while(0)
#define FFT_INVERSE(plan, buf) do {                                           \
    force_z2d_format(buf);                                                    \
    CUFFT_CHECK(cufftXtExecDescriptor((plan),(buf),(buf),CUFFT_INVERSE));     \
} while(0)

// =============================================================================
// Manufactured-solution functions
// =============================================================================
__host__ __device__ double func_V1(double x,double y,double z,double t){return (t*t+1.)*exp(sin(3.*x+3.*y))*cos(6.*z);}
__host__ __device__ double func_V2(double x,double y,double z,double t){return (t*t+1.)*exp(sin(3.*x+3.*y))*cos(6.*z);}
__host__ __device__ double func_V3(double x,double y,double z,double t){return -(t*t+1.)*exp(sin(3.*x+3.*y))*cos(3.*x+3.*y)*sin(6.*z);}
__host__ __device__ double func_dV1_dt(double x,double y,double z,double t){return 2.*t*exp(sin(3.*x+3.*y))*cos(6.*z);}
__host__ __device__ double func_dV2_dt(double x,double y,double z,double t){return 2.*t*exp(sin(3.*x+3.*y))*cos(6.*z);}
__host__ __device__ double func_dV3_dt(double x,double y,double z,double t){return -2.*t*exp(sin(3.*x+3.*y))*cos(3.*x+3.*y)*sin(6.*z);}
__host__ __device__ double func_laplace_V1(double x,double y,double z,double t){double s=sin(3.*x+3.*y),c=cos(3.*x+3.*y);return (t*t+1.)*exp(s)*(18.*(c*c-s)-36.)*cos(6.*z);}
__host__ __device__ double func_laplace_V2(double x,double y,double z,double t){return func_laplace_V1(x,y,z,t);}
__host__ __device__ double func_laplace_V3(double x,double y,double z,double t){double s=sin(3.*x+3.*y),c=cos(3.*x+3.*y);return (t*t+1.)*exp(s)*c*((-18.)*((c*c-s)-(2.*s+1.))+36.)*sin(6.*z);}
__host__ __device__ double func_rot1(double x,double y,double z,double t){double s=sin(3.*x+3.*y),c=cos(3.*x+3.*y);return -(t*t+1.)*exp(s)*(3.*(c*c-s)-6.)*sin(6.*z);}
__host__ __device__ double func_rot2(double x,double y,double z,double t){double s=sin(3.*x+3.*y),c=cos(3.*x+3.*y);return -(t*t+1.)*exp(s)*(6.-3.*(c*c-s))*sin(6.*z);}
__host__ __device__ double func_rot3(double,double,double,double){return 0.;}
__host__ __device__ double func_vcr1(double x,double y,double z,double t){return func_V2(x,y,z,t)*func_rot3(x,y,z,t)-func_V3(x,y,z,t)*func_rot2(x,y,z,t);}
__host__ __device__ double func_vcr2(double x,double y,double z,double t){return func_V3(x,y,z,t)*func_rot1(x,y,z,t)-func_V1(x,y,z,t)*func_rot3(x,y,z,t);}
__host__ __device__ double func_vcr3(double x,double y,double z,double t){return func_V1(x,y,z,t)*func_rot2(x,y,z,t)-func_V2(x,y,z,t)*func_rot1(x,y,z,t);}
__host__ __device__ double func_grad_p1(double x,double y,double z,double t){return -(t*t+1.)*sin(x)*cos(y)*cos(z);}
__host__ __device__ double func_grad_p2(double x,double y,double z,double t){return -(t*t+1.)*cos(x)*sin(y)*cos(z);}
__host__ __device__ double func_grad_p3(double x,double y,double z,double t){return -(t*t+1.)*cos(x)*cos(y)*sin(z);}
// Forcing (device only). nu = 1 keeps the original expression: writing d_NU*lap changes how nvcc
// contracts the expression into FMAs and so the last bit of f (1e-16 in max|div V| after 60 verify steps).
__device__ double func_f1_nu1(double x,double y,double z,double t){return func_dV1_dt(x,y,z,t)-func_laplace_V1(x,y,z,t)-func_vcr1(x,y,z,t)+func_grad_p1(x,y,z,t);}
__device__ double func_f2_nu1(double x,double y,double z,double t){return func_dV2_dt(x,y,z,t)-func_laplace_V2(x,y,z,t)-func_vcr2(x,y,z,t)+func_grad_p2(x,y,z,t);}
__device__ double func_f3_nu1(double x,double y,double z,double t){return func_dV3_dt(x,y,z,t)-func_laplace_V3(x,y,z,t)-func_vcr3(x,y,z,t)+func_grad_p3(x,y,z,t);}
__device__ double func_f1(double x,double y,double z,double t){
    if (d_NU == 1.0) return func_f1_nu1(x,y,z,t);
    return func_dV1_dt(x,y,z,t)-d_NU*func_laplace_V1(x,y,z,t)-func_vcr1(x,y,z,t)+func_grad_p1(x,y,z,t);}
__device__ double func_f2(double x,double y,double z,double t){
    if (d_NU == 1.0) return func_f2_nu1(x,y,z,t);
    return func_dV2_dt(x,y,z,t)-d_NU*func_laplace_V2(x,y,z,t)-func_vcr2(x,y,z,t)+func_grad_p2(x,y,z,t);}
__device__ double func_f3(double x,double y,double z,double t){
    if (d_NU == 1.0) return func_f3_nu1(x,y,z,t);
    return func_dV3_dt(x,y,z,t)-d_NU*func_laplace_V3(x,y,z,t)-func_vcr3(x,y,z,t)+func_grad_p3(x,y,z,t);}

// =============================================================================
// Real-space kernels (X-slab, padded stride 2*NZC)
// =============================================================================
__global__ void kernel_fill_velocity(double* V1, double* V2, double* V3,
                                      int nx_local, int x_offset, double t, int ic) {
    long long nr_local = (long long)nx_local * d_NY * d_NZ;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nr_local) return;
    int k = (int)(idx % d_NZ);
    int j = (int)((idx / d_NZ) % d_NY);
    int lx = (int)(idx / ((long long)d_NY * d_NZ));
    int gi = x_offset + lx;
    double x = gi * d_DX, y = j * d_DY, z = k * d_DZ;
    long long pidx = (long long)lx * d_NY * 2*d_NZC + (long long)j * 2*d_NZC + k;
    if (ic == IC_TG) {   // Taylor-Green (U = 1, L = 1), as tg_V in the CPU solver
        V1[pidx] =  sin(x) * cos(y) * cos(z);
        V2[pidx] = -cos(x) * sin(y) * cos(z);
        V3[pidx] =  0.0;
        return;
    }
    V1[pidx] = func_V1(x, y, z, t);
    V2[pidx] = func_V2(x, y, z, t);
    V3[pidx] = func_V3(x, y, z, t);
}

__global__ void kernel_fill_forcing(double* W1, double* W2, double* W3,
                                     int nx_local, int x_offset, double t) {
    long long nr_local = (long long)nx_local * d_NY * d_NZ;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nr_local) return;
    int k = (int)(idx % d_NZ);
    int j = (int)((idx / d_NZ) % d_NY);
    int lx = (int)(idx / ((long long)d_NY * d_NZ));
    int gi = x_offset + lx;
    double x = gi * d_DX, y = j * d_DY, z = k * d_DZ;
    long long pidx = (long long)lx * d_NY * 2*d_NZC + (long long)j * 2*d_NZC + k;
    W1[pidx] = func_f1(x, y, z, t);
    W2[pidx] = func_f2(x, y, z, t);
    W3[pidx] = func_f3(x, y, z, t);
}

__global__ void kernel_cross_product(const double* V1, const double* V2, const double* V3,
                                      double* rot1, double* rot2, double* rot3,
                                      int nx_local) {
    long long nr_local = (long long)nx_local * d_NY * d_NZ;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nr_local) return;
    int k = (int)(idx % d_NZ);
    int j = (int)((idx / d_NZ) % d_NY);
    int lx = (int)(idx / ((long long)d_NY * d_NZ));
    long long pidx = (long long)lx * d_NY * 2*d_NZC + (long long)j * 2*d_NZC + k;
    double v1 = V1[pidx], v2 = V2[pidx], v3 = V3[pidx];
    double w1 = rot1[pidx], w2 = rot2[pidx], w3 = rot3[pidx];
    rot1[pidx] = v2*w3 - v3*w2;
    rot2[pidx] = v3*w1 - v1*w3;
    rot3[pidx] = v1*w2 - v2*w1;
}

// sum_i |v_i|/h_i, rounded the same way on host and device (no FMA contraction on the device;
// the host compiler targets x86-64 without FMA unless -march says otherwise).
__host__ __device__ inline double cfl_sum(double u, double v, double w, double ix, double iy, double iz) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(__dadd_rn(__dmul_rn(fabs(u), ix), __dmul_rn(fabs(v), iy)), __dmul_rn(fabs(w), iz));
#else
    return (fabs(u) * ix + fabs(v) * iy) + fabs(w) * iz;
#endif
}
// max that propagates NaN (a blow-up must not be swallowed by the reduction)
__host__ __device__ inline double max_nan(double a, double b) { return (b > a || b != b) ? b : a; }

// Stage-1 cross product with the CFL maximum (--reduce-impl fused). The cross product itself is the
// same arithmetic as kernel_cross_product; S of every point is reduced in the block (warp shuffles,
// then one warp over the per-warp results) and one atomicMax per block goes to *gmax (bit pattern
// of a non-negative double; NaN bits sort above +inf, so NaN wins).
__global__ void kernel_cross_product_cfl(const double* V1, const double* V2, const double* V3,
                                          double* rot1, double* rot2, double* rot3,
                                          int nx_local, double ix, double iy, double iz,
                                          unsigned long long* gmax) {
    long long nr_local = (long long)nx_local * d_NY * d_NZ;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double S = 0.0;
    if (idx < nr_local) {
        int k = (int)(idx % d_NZ);
        int j = (int)((idx / d_NZ) % d_NY);
        int lx = (int)(idx / ((long long)d_NY * d_NZ));
        long long pidx = (long long)lx * d_NY * 2*d_NZC + (long long)j * 2*d_NZC + k;
        double v1 = V1[pidx], v2 = V2[pidx], v3 = V3[pidx];
        double w1 = rot1[pidx], w2 = rot2[pidx], w3 = rot3[pidx];
        rot1[pidx] = v2*w3 - v3*w2;
        rot2[pidx] = v3*w1 - v1*w3;
        rot3[pidx] = v1*w2 - v2*w1;
        S = cfl_sum(v1, v2, v3, ix, iy, iz);
    }
    for (int o = 16; o > 0; o >>= 1) S = max_nan(S, __shfl_down_sync(0xffffffffu, S, o));
    __shared__ double wmax[BLOCK / 32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) wmax[wid] = S;
    __syncthreads();
    if (wid == 0) {
        S = (lane < BLOCK / 32) ? wmax[lane] : 0.0;
        for (int o = 16; o > 0; o >>= 1) S = max_nan(S, __shfl_down_sync(0xffffffffu, S, o));
        if (lane == 0) atomicMax(gmax, (unsigned long long)__double_as_longlong(S));
    }
}

__global__ void kernel_error_sq(const double* V1, const double* V2, const double* V3,
                                  double* scratch, int nx_local, int x_offset, double t) {
    long long nr_local = (long long)nx_local * d_NY * d_NZ;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nr_local) return;
    int k = (int)(idx % d_NZ);
    int j = (int)((idx / d_NZ) % d_NY);
    int lx = (int)(idx / ((long long)d_NY * d_NZ));
    int gi = x_offset + lx;
    double x = gi * d_DX, y = j * d_DY, z = k * d_DZ;
    long long pidx = (long long)lx * d_NY * 2*d_NZC + (long long)j * 2*d_NZC + k;
    double d1 = V1[pidx] - func_V1(x, y, z, t);
    double d2 = V2[pidx] - func_V2(x, y, z, t);
    double d3 = V3[pidx] - func_V3(x, y, z, t);
    scratch[idx] = d1*d1 + d2*d2 + d3*d3;
}

// |v|^2 per point (bench-mode kinetic-energy diagnostic; X-slab real, padded stride)
__global__ void kernel_energy_sq(const double* V1, const double* V2, const double* V3,
                                  double* scratch, int nx_local) {
    long long nr_local = (long long)nx_local * d_NY * d_NZ;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nr_local) return;
    int k = (int)(idx % d_NZ);
    int j = (int)((idx / d_NZ) % d_NY);
    int lx = (int)(idx / ((long long)d_NY * d_NZ));
    long long pidx = (long long)lx * d_NY * 2*d_NZC + (long long)j * 2*d_NZC + k;
    double v1 = V1[pidx], v2 = V2[pidx], v3 = V3[pidx];
    scratch[idx] = v1*v1 + v2*v2 + v3*v3;
}

// Real X-slab point idx (unpadded, 0..nx_local*NY*NZ-1) -> padded index
__device__ inline long long real_pidx(long long idx, int ny, int nz, int nzc) {
    int k = (int)(idx % nz);
    long long r = idx / nz;              // lx*ny + j
    return r * 2*nzc + k;
}
// |a|^2 at a real point, read in place (cub transform iterator: no temporary array)
struct SqNorm3 {
    const double *a, *b, *c;
    int ny, nz, nzc;
    __device__ double operator()(long long idx) const {
        long long p = real_pidx(idx, ny, nz, nzc);
        double x = a[p], y = b[p], z = c[p];
        return x*x + y*y + z*z;
    }
};
typedef thrust::transform_iterator<SqNorm3, thrust::counting_iterator<long long>> SqIter;
// S = sum_i |v_i|/h_i at a real point, read in place (--reduce-impl cub)
struct CflSum3 {
    const double *a, *b, *c;
    int ny, nz, nzc;
    double ix, iy, iz;
    __device__ double operator()(long long idx) const {
        long long p = real_pidx(idx, ny, nz, nzc);
        return cfl_sum(a[p], b[p], c[p], ix, iy, iz);
    }
};
struct MaxNaN {
    __device__ double operator()(double a, double b) const { return max_nan(a, b); }
};
typedef thrust::transform_iterator<CflSum3, thrust::counting_iterator<long long>> CflIter;

// Device-wide reductions with temporary storage allocated once (cub::DeviceReduce)
struct Reducer {
    void* tmp = nullptr;
    size_t tmp_bytes = 0;
    double* d_out = nullptr;
    void init(long long n) {
        SqNorm3 f{nullptr, nullptr, nullptr, 1, 1, 1};
        SqIter it(thrust::counting_iterator<long long>(0), f);
        size_t b = 0, bm = 0;
        CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, b, it, (double*)nullptr, n));
        CflSum3 g{nullptr, nullptr, nullptr, 1, 1, 1, 0.0, 0.0, 0.0};
        CflIter ci(thrust::counting_iterator<long long>(0), g);
        CUDA_CHECK(cub::DeviceReduce::Reduce(nullptr, bm, ci, (double*)nullptr, n, MaxNaN(), 0.0));
        tmp_bytes = std::max<size_t>(std::max(b, bm), 1);
        CUDA_CHECK(cudaMalloc(&tmp, tmp_bytes));
        CUDA_CHECK(cudaMalloc(&d_out, 4 * sizeof(double)));
    }
    void destroy() { cudaFree(tmp); cudaFree(d_out); }
    // sum over this rank's real points of |(a,b,c)|^2 (synchronous)
    double sum_sq(const double* a, const double* b, const double* c, long long n) {
        SqNorm3 f{a, b, c, NY, NZ, NZC};
        SqIter it(thrust::counting_iterator<long long>(0), f);
        size_t bytes = tmp_bytes;
        CUDA_CHECK(cub::DeviceReduce::Sum(tmp, bytes, it, d_out, n));
        double h = 0.0;
        CUDA_CHECK(cudaMemcpy(&h, d_out, sizeof(double), cudaMemcpyDeviceToHost));
        return h;
    }
    // max over this rank's real points of S into d_out[1] (asynchronous; the caller copies it back)
    void max_cfl(const double* a, const double* b, const double* c, long long n, double ix, double iy, double iz) {
        CflSum3 f{a, b, c, NY, NZ, NZC, ix, iy, iz};
        CflIter it(thrust::counting_iterator<long long>(0), f);
        size_t bytes = tmp_bytes;
        CUDA_CHECK(cub::DeviceReduce::Reduce(tmp, bytes, it, d_out + 1, n, MaxNaN(), 0.0));
    }
};
static Reducer g_red;

// =============================================================================
// Spectral-space kernels (Y-slab complex, packed stride NZC)
// =============================================================================
__global__ void kernel_scale_cplx(GCplx* A, long long nc_local, double scale) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc_local) return;
    A[idx].x *= scale; A[idx].y *= scale;
}

// Kernel A -- spectral, start of every RHS evaluation (merges curl and viscous term).
// Reads V; writes rot = i k x V and rhs = -k^2 V.
// Layout: [gx][local_y][kz]  (Y-slab, INPLACE_SHUFFLED)
__global__ void kernel_rot_and_viscous(const GCplx* V1, const GCplx* V2, const GCplx* V3,
                                        GCplx* rot1, GCplx* rot2, GCplx* rot3,
                                        GCplx* rhs1, GCplx* rhs2, GCplx* rhs3,
                                        int ny_local, int y_offset) {
    long long nc_local = (long long)d_NX * ny_local * d_NZC;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc_local) return;
    int kz      = (int)(idx % d_NZC);
    int local_y = (int)((idx / d_NZC) % ny_local);
    int gx      = (int)(idx / ((long long)ny_local * d_NZC));
    int gy = y_offset + local_y;
    double kx = (gx <= d_NX/2) ? (double)gx : (double)(gx - d_NX);
    double ky = (gy <= d_NY/2) ? (double)gy : (double)(gy - d_NY);
    double kzd = (double)kz;
    double k2 = d_NU * (kx*kx + ky*ky + kzd*kzd);   // d_NU = 1: bitwise as before
    GCplx v1 = V1[idx], v2 = V2[idx], v3 = V3[idx];
    rot1[idx].x = -(ky * v3.y - kzd * v2.y);
    rot1[idx].y =   ky * v3.x - kzd * v2.x;
    rot2[idx].x = -(kzd * v1.y - kx * v3.y);
    rot2[idx].y =   kzd * v1.x - kx * v3.x;
    rot3[idx].x = -(kx * v2.y - ky * v1.y);
    rot3[idx].y =   kx * v2.x - ky * v1.x;
    rhs1[idx].x = -k2 * v1.x;  rhs1[idx].y = -k2 * v1.y;
    rhs2[idx].x = -k2 * v2.x;  rhs2[idx].y = -k2 * v2.y;
    rhs3[idx].x = -k2 * v3.x;  rhs3[idx].y = -k2 * v3.y;
}

// What kernel_rk4_stage does with the accumulator acc.
enum { ACC_INIT = 0, ACC_ADD = 1, ACC_KEEP = 2 };

// Kernel B -- spectral, end of every RK4 stage (classic RK4, accumulated form).
//   k = P[ inv_N*rot + rhs (+ inv_N*work, verify only) ]    held in registers only
//   ACC_INIT: acc  = base + a_acc*k
//   ACC_ADD : acc += a_acc*k
//   ACC_KEEP: acc unchanged
//   V = base + a_v*k
// Stage 1: base = V_orig, ACC_INIT, a_acc = tau/6, a_v = tau/2
// Stage 2: base = V_orig, ACC_ADD,  a_acc = tau/3, a_v = tau/2
// Stage 3: base = V_orig, ACC_ADD,  a_acc = tau/3, a_v = tau
// Stage 4: base = acc,    ACC_KEEP,                a_v = tau/6
// The k^2 = 0 mode is left unprojected. Sum order nl + (visc + f) as before.
// Layout: [gx][local_y][kz]  (Y-slab, INPLACE_SHUFFLED)
__global__ void kernel_rk4_stage(GCplx* V1, GCplx* V2, GCplx* V3,
                                  const GCplx* base1, const GCplx* base2, const GCplx* base3,
                                  GCplx* acc1, GCplx* acc2, GCplx* acc3,
                                  const GCplx* rot1, const GCplx* rot2, const GCplx* rot3,
                                  const GCplx* rhs1, const GCplx* rhs2, const GCplx* rhs3,
                                  const GCplx* work1, const GCplx* work2, const GCplx* work3,
                                  double inv_N, double a_acc, double a_v, int acc_mode,
                                  int ny_local, int y_offset, int nyq0) {
    long long nc_local = (long long)d_NX * ny_local * d_NZC;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc_local) return;
    int kz      = (int)(idx % d_NZC);
    int local_y = (int)((idx / d_NZC) % ny_local);
    int gx      = (int)(idx / ((long long)ny_local * d_NZC));
    int gy = y_offset + local_y;
    // --nyquist zero: Nyquist modes stay 0 (V^n is already 0 there; V and acc are written 0),
    // as the CPU solver's rk4_stage with NS_NYQ0=1.
    if (nyq0 && on_nyquist(gx, gy, kz, d_NX, d_NY, d_NZ)) {
        const GCplx z = {0.0, 0.0};
        if (acc_mode != ACC_KEEP) { acc1[idx] = z; acc2[idx] = z; acc3[idx] = z; }
        V1[idx] = z; V2[idx] = z; V3[idx] = z;
        return;
    }
    double kx = (gx <= d_NX/2) ? (double)gx : (double)(gx - d_NX);
    double ky = (gy <= d_NY/2) ? (double)gy : (double)(gy - d_NY);
    double kzd = (double)kz;
    double k2 = kx*kx + ky*ky + kzd*kzd;

    double s1x = rhs1[idx].x, s1y = rhs1[idx].y;
    double s2x = rhs2[idx].x, s2y = rhs2[idx].y;
    double s3x = rhs3[idx].x, s3y = rhs3[idx].y;
    if (work1) {
        s1x += work1[idx].x * inv_N;  s1y += work1[idx].y * inv_N;
        s2x += work2[idx].x * inv_N;  s2y += work2[idx].y * inv_N;
        s3x += work3[idx].x * inv_N;  s3y += work3[idx].y * inv_N;
    }
    double k1x = rot1[idx].x * inv_N + s1x, k1y = rot1[idx].y * inv_N + s1y;
    double k2x = rot2[idx].x * inv_N + s2x, k2y = rot2[idx].y * inv_N + s2y;
    double k3x = rot3[idx].x * inv_N + s3x, k3y = rot3[idx].y * inv_N + s3y;

    if (k2 >= 1e-10) {
        double div_r = -(kx*k1y + ky*k2y + kzd*k3y);
        double div_i =   kx*k1x + ky*k2x + kzd*k3x;
        double phi_r = div_r / (-k2);
        double phi_i = div_i / (-k2);
        k1x -= -kx  * phi_i;  k1y -=  kx  * phi_r;
        k2x -= -ky  * phi_i;  k2y -=  ky  * phi_r;
        k3x -= -kzd * phi_i;  k3y -=  kzd * phi_r;
    }

    GCplx b1 = base1[idx], b2 = base2[idx], b3 = base3[idx];
    if (acc_mode == ACC_INIT) {
        acc1[idx].x = b1.x + a_acc*k1x;  acc1[idx].y = b1.y + a_acc*k1y;
        acc2[idx].x = b2.x + a_acc*k2x;  acc2[idx].y = b2.y + a_acc*k2y;
        acc3[idx].x = b3.x + a_acc*k3x;  acc3[idx].y = b3.y + a_acc*k3y;
    } else if (acc_mode == ACC_ADD) {
        acc1[idx].x += a_acc*k1x;  acc1[idx].y += a_acc*k1y;
        acc2[idx].x += a_acc*k2x;  acc2[idx].y += a_acc*k2y;
        acc3[idx].x += a_acc*k3x;  acc3[idx].y += a_acc*k3y;
    }
    V1[idx].x = b1.x + a_v*k1x;  V1[idx].y = b1.y + a_v*k1y;
    V2[idx].x = b2.x + a_v*k2x;  V2[idx].y = b2.y + a_v*k2y;
    V3[idx].x = b3.x + a_v*k3x;  V3[idx].y = b3.y + a_v*k3y;
}

__global__ void kernel_make_div_free(GCplx* V1, GCplx* V2, GCplx* V3,
                                      int ny_local, int y_offset) {
    long long nc_local = (long long)d_NX * ny_local * d_NZC;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc_local) return;
    // Layout: [gx][local_y][kz]
    int kz      = (int)(idx % d_NZC);
    int local_y = (int)((idx / d_NZC) % ny_local);
    int gx      = (int)(idx / ((long long)ny_local * d_NZC));
    int gy = y_offset + local_y;
    double kx = (gx <= d_NX/2) ? (double)gx : (double)(gx - d_NX);
    double ky = (gy <= d_NY/2) ? (double)gy : (double)(gy - d_NY);
    double kzd = (double)kz;
    double k2 = kx*kx + ky*ky + kzd*kzd;
    if (k2 < 1e-10) return;
    double div_r = -(kx*V1[idx].y + ky*V2[idx].y + kzd*V3[idx].y);
    double div_i =   kx*V1[idx].x + ky*V2[idx].x + kzd*V3[idx].x;
    double phi_r = div_r / (-k2);
    double phi_i = div_i / (-k2);
    V1[idx].x -= -kx  * phi_i;  V1[idx].y -=  kx  * phi_r;
    V2[idx].x -= -ky  * phi_i;  V2[idx].y -=  ky  * phi_r;
    V3[idx].x -= -kzd * phi_i;  V3[idx].y -=  kzd * phi_r;
}

// --nyquist zero: zero the three Nyquist planes in place (after the initial projection),
// as the CPU solver's zero_nyquist.  Layout: [gx][local_y][kz]
__global__ void kernel_zero_nyquist(GCplx* V1, GCplx* V2, GCplx* V3, int ny_local, int y_offset) {
    long long nc_local = (long long)d_NX * ny_local * d_NZC;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc_local) return;
    int kz      = (int)(idx % d_NZC);
    int local_y = (int)((idx / d_NZC) % ny_local);
    int gx      = (int)(idx / ((long long)ny_local * d_NZC));
    if (!on_nyquist(gx, y_offset + local_y, kz, d_NX, d_NY, d_NZ)) return;
    const GCplx z = {0.0, 0.0};
    V1[idx] = z; V2[idx] = z; V3[idx] = z;
}

__global__ void kernel_div_abs(const GCplx* V1, const GCplx* V2, const GCplx* V3,
                                 double* scratch, int ny_local, int y_offset) {
    long long nc_local = (long long)d_NX * ny_local * d_NZC;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc_local) return;
    // Layout: [gx][local_y][kz]
    int kz      = (int)(idx % d_NZC);
    int local_y = (int)((idx / d_NZC) % ny_local);
    int gx      = (int)(idx / ((long long)ny_local * d_NZC));
    int gy = y_offset + local_y;
    double kx = (gx <= d_NX/2) ? (double)gx : (double)(gx - d_NX);
    double ky = (gy <= d_NY/2) ? (double)gy : (double)(gy - d_NY);
    double kzd = (double)kz;
    double dr = -(kx*V1[idx].y + ky*V2[idx].y + kzd*V3[idx].y);
    double di =   kx*V1[idx].x + ky*V2[idx].x + kzd*V3[idx].x;
    scratch[idx] = sqrt(dr*dr + di*di);
}

__global__ void kernel_copy_cplx(const GCplx* src, GCplx* dst, long long nc_local) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc_local) return;
    dst[idx] = src[idx];
}

// =============================================================================
// Per-rank state
// =============================================================================
struct State {
    int rank, nprocs, gpu;
    int local_rank, local_size;
    int nx_local, ny_local;
    long long nc_local, nr_local;
    int x_offset, y_offset;

    // FFT-managed buffers -- ALL allocated as INPLACE (larger of the two layouts).
    // INPLACE = X-slab real padded; SHUFFLED = Y-slab complex.
    // Allocating rot/work buffers as SHUFFLED would under-size them: FFT_INVERSE
    // writes INPLACE-sized output, overflowing into adjacent allocations.
    cudaLibXtDesc *V1_buf, *V2_buf, *V3_buf;
    cudaLibXtDesc *rot1_buf, *rot2_buf, *rot3_buf;
    cudaLibXtDesc *work1_buf = nullptr, *work2_buf = nullptr, *work3_buf = nullptr;  // verify only

    // Plain cudaMalloc'd complex arrays
    GCplx *rhs1_c, *rhs2_c, *rhs3_c;        // holds -k^2 V between kernel A and kernel B
    GCplx *V1_orig, *V2_orig, *V3_orig;     // V^n
    GCplx *acc1_c, *acc2_c, *acc3_c;        // RK4 accumulator
    double *scratch;                        // diagnostics only: shares rhs1_c's memory
};

// cufftXtMalloc + immediate memset to zero.
static void alloc_and_zero(cufftHandle plan, cudaLibXtDesc** desc, cufftXtSubFormat fmt) {
    CUFFT_CHECK(cufftXtMalloc(plan, desc, fmt));
    CUDA_CHECK(cudaMemset((*desc)->descriptor->data[0], 0,
                          (*desc)->descriptor->size[0]));
}

static void alloc_state(State& s, cufftHandle plan_r2c) {
    alloc_and_zero(plan_r2c, &s.V1_buf,    CUFFT_XT_FORMAT_INPLACE);
    alloc_and_zero(plan_r2c, &s.V2_buf,    CUFFT_XT_FORMAT_INPLACE);
    alloc_and_zero(plan_r2c, &s.V3_buf,    CUFFT_XT_FORMAT_INPLACE);
    alloc_and_zero(plan_r2c, &s.rot1_buf,  CUFFT_XT_FORMAT_INPLACE);
    alloc_and_zero(plan_r2c, &s.rot2_buf,  CUFFT_XT_FORMAT_INPLACE);
    alloc_and_zero(plan_r2c, &s.rot3_buf,  CUFFT_XT_FORMAT_INPLACE);
    // Forcing-only buffers (used solely by the forcing block of compute_rhs).
    if (g_with_force) {
        alloc_and_zero(plan_r2c, &s.work1_buf, CUFFT_XT_FORMAT_INPLACE);
        alloc_and_zero(plan_r2c, &s.work2_buf, CUFFT_XT_FORMAT_INPLACE);
        alloc_and_zero(plan_r2c, &s.work3_buf, CUFFT_XT_FORMAT_INPLACE);
    }

    auto C = [&](GCplx** p){
        CUDA_CHECK(cudaMalloc(p, s.nc_local*sizeof(GCplx)));
        CUDA_CHECK(cudaMemset(*p, 0, s.nc_local*sizeof(GCplx)));
    };
    C(&s.rhs1_c);  C(&s.rhs2_c);  C(&s.rhs3_c);
    C(&s.V1_orig); C(&s.V2_orig); C(&s.V3_orig);
    C(&s.acc1_c);  C(&s.acc2_c);  C(&s.acc3_c);

    // Diagnostics run only after the timed loop, when rhs is no longer needed,
    // so they reuse rhs1's memory as scratch (one double per mode or grid point).
    const long long sc_size = std::max(s.nc_local, s.nr_local);
    if ((long long)(s.nc_local * sizeof(GCplx)) < sc_size * (long long)sizeof(double)) {
        fprintf(stderr, "Rank %d: rhs1 (%lld complex) too small for scratch (%lld double)\n",
                s.rank, s.nc_local, sc_size);
        fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    s.scratch = (double*)s.rhs1_c;
}

static void free_state(State& s) {
    CUFFT_CHECK(cufftXtFree(s.V1_buf));    CUFFT_CHECK(cufftXtFree(s.V2_buf));    CUFFT_CHECK(cufftXtFree(s.V3_buf));
    CUFFT_CHECK(cufftXtFree(s.rot1_buf));  CUFFT_CHECK(cufftXtFree(s.rot2_buf));  CUFFT_CHECK(cufftXtFree(s.rot3_buf));
    if (s.work1_buf) {
        CUFFT_CHECK(cufftXtFree(s.work1_buf)); CUFFT_CHECK(cufftXtFree(s.work2_buf)); CUFFT_CHECK(cufftXtFree(s.work3_buf));
    }
    cudaFree(s.rhs1_c);  cudaFree(s.rhs2_c);  cudaFree(s.rhs3_c);
    cudaFree(s.V1_orig); cudaFree(s.V2_orig); cudaFree(s.V3_orig);
    cudaFree(s.acc1_c);  cudaFree(s.acc2_c);  cudaFree(s.acc3_c);
}

// =============================================================================
// Warm up all FFT buffers with one zero-data FORWARD+INVERSE cycle each.
// Forces cuFFTMp to initialize per-buffer internal state (transpose plans,
// NVSHMEM symmetric heap, etc.) before any simulation FFT call that relies
// on a manually set subFormat.  Without this, virgin rot/work buffers produce
// incorrect results on the first FFT_INVERSE with a hacked subFormat.
// =============================================================================
static void warmup_buffers(cufftHandle plan_r2c, cufftHandle plan_c2r, State& s) {
    auto warm = [&](cudaLibXtDesc* buf) {
        CUDA_CHECK(cudaMemset(gpu_ptr(buf), 0, gpu_size_bytes(buf)));
        FFT_FORWARD(plan_r2c, buf);
        FFT_INVERSE(plan_c2r, buf);
        CUDA_CHECK(cudaMemset(gpu_ptr(buf), 0, gpu_size_bytes(buf)));
    };
    warm(s.V1_buf);    warm(s.V2_buf);    warm(s.V3_buf);
    warm(s.rot1_buf);  warm(s.rot2_buf);  warm(s.rot3_buf);
    if (s.work1_buf) { warm(s.work1_buf); warm(s.work2_buf); warm(s.work3_buf); }  // not allocated in bench
    CUDA_CHECK(cudaDeviceSynchronize());
}

// =============================================================================
// Physics: classic RK4 with nonlinear term V x (curl V), viscous term, forcing, projection
// =============================================================================
//
// One RK4 stage: evaluates the RHS at V_buf and advances V_buf (see kernel_rk4_stage).
// ENTRY: V_buf data is Y-slab complex (spectral), holding the stage value.
// EXIT:  V_buf data is Y-slab complex (spectral), holding the next stage value
//        (after stage 4: V^{n+1}).
// Stage-1 diagnostic (--print-every): E = 0.5<|u^n|^2>, eps = nu<|w^n|^2> on the real grid,
// as scan_stage1 in the CPU solver. Wall time kept separately and excluded from the step time.
struct StepDiag {
    bool want = false;
    double E = 0.0, eps = 0.0;
    double time = 0.0;      // this step's diagnostic wall time (s)
};

static void stage1_diag(State& s, StepDiag& d) {
    double t0 = MPI_Wtime();
    double loc[2], glob[2];
    loc[0] = g_red.sum_sq((double*)gpu_ptr(s.V1_buf), (double*)gpu_ptr(s.V2_buf), (double*)gpu_ptr(s.V3_buf), s.nr_local);
    loc[1] = g_red.sum_sq((double*)gpu_ptr(s.rot1_buf), (double*)gpu_ptr(s.rot2_buf), (double*)gpu_ptr(s.rot3_buf), s.nr_local);
    MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double N = (double)NX * NY * NZ;
    d.E   = 0.5 * glob[0] / N;
    d.eps = g_opt.nu * glob[1] / N;
    d.time += MPI_Wtime() - t0;
}

// CFL maximum and time step (--cfl-mode measure|adaptive), done in RK stage 1.
enum { LIM_CONV = 0, LIM_VISC = 1, LIM_TEND = 2, LIM_FIXED = 3, LIM_COUNT = 4 };
static const char* lim_name(int l) {
    static const char* N[LIM_COUNT] = {"conv", "visc", "tend", "fixed"};
    return N[l];
}
struct CflCtl {
    bool active = false;            // cfl_mode != off
    bool adaptive = false;
    bool timing = false;            // per-step component timings (--step-stats)
    int impl = RED_FUSED;
    double C = 0.9, Cv = 1.0, t_end = 0.0, k2max = 0.0, ix = 0.0, iy = 0.0, iz = 0.0;
    double t = 0.0;                 // start of the current step
    unsigned long long* d_max = nullptr;    // fused: bit pattern of the local maximum
    double* h_V[3] = {nullptr, nullptr, nullptr};   // host: pinned copies of the real slabs
    size_t slab_bytes = 0;
    cudaEvent_t ev[4];
    // results of this step
    double maxS = 0.0, tau_cfl = 0.0;
    int lim = LIM_FIXED;
    // timings of this step (ms): stage-1 cross-product kernel, cub kernel or host loop, D2H, Allreduce
    double xp_ms = 0.0, red_ms = 0.0, d2h_ms = 0.0, ar_ms = 0.0;
};
static CflCtl g_cfl;

// After the stage-1 cross product (V_buf still holds u^n in real space): local max -> host -> Allreduce,
// then tau_cfl and, in adaptive mode, tau. Synchronous.
static void cfl_reduce(State& s, double& tau) {
    CflCtl& c = g_cfl;
    double local = 0.0;
    c.red_ms = 0.0;
    if (c.impl == RED_CUB) {
        if (c.timing) cudaEventRecord(c.ev[2], 0);
        g_red.max_cfl((double*)gpu_ptr(s.V1_buf), (double*)gpu_ptr(s.V2_buf), (double*)gpu_ptr(s.V3_buf),
                      s.nr_local, c.ix, c.iy, c.iz);
        if (c.timing) cudaEventRecord(c.ev[3], 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (c.timing) { float ms = 0.f; cudaEventElapsedTime(&ms, c.ev[2], c.ev[3]); c.red_ms = ms; }
    }
    double t0 = MPI_Wtime();
    if (c.impl == RED_FUSED) {
        unsigned long long bits = 0;
        CUDA_CHECK(cudaMemcpy(&bits, c.d_max, sizeof(bits), cudaMemcpyDeviceToHost));
        memcpy(&local, &bits, sizeof(local));
    } else if (c.impl == RED_CUB) {
        CUDA_CHECK(cudaMemcpy(&local, g_red.d_out + 1, sizeof(double), cudaMemcpyDeviceToHost));
    } else {   // host: whole real slabs (padded rows) to pinned memory, maximum on the CPU
        CUDA_CHECK(cudaMemcpy(c.h_V[0], gpu_ptr(s.V1_buf), c.slab_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c.h_V[1], gpu_ptr(s.V2_buf), c.slab_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c.h_V[2], gpu_ptr(s.V3_buf), c.slab_bytes, cudaMemcpyDeviceToHost));
        double t1 = MPI_Wtime();
        c.d2h_ms = 1e3 * (t1 - t0);
        const long long rows = (long long)s.nx_local * NY, stride = 2LL * NZC;
        const double *a = c.h_V[0], *b = c.h_V[1], *d = c.h_V[2];
        double m = 0.0;
        for (long long r = 0; r < rows; ++r) {
            const long long o = r * stride;
            for (int k = 0; k < NZ; ++k) m = max_nan(m, cfl_sum(a[o + k], b[o + k], d[o + k], c.ix, c.iy, c.iz));
        }
        local = m;
        c.red_ms = 1e3 * (MPI_Wtime() - t1);
    }
    double t1 = MPI_Wtime();
    if (c.impl != RED_HOST) c.d2h_ms = 1e3 * (t1 - t0);
    // MPI_MAX with a NaN operand is not defined: a local NaN goes in as +inf, so every rank sees inf
    if (local != local) local = HUGE_VAL;
    double glob = 0.0;
    MPI_Allreduce(&local, &glob, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    c.ar_ms = 1e3 * (MPI_Wtime() - t1);
    c.maxS = glob;
    c.tau_cfl = (glob > 0.0) ? c.C / glob : HUGE_VAL;     // S = inf -> 0 (caught as a blow-up)
    if (c.adaptive) {
        const double dt_v = (g_opt.nu * c.k2max > 0.0) ? c.Cv / (g_opt.nu * c.k2max) : HUGE_VAL;
        double dt = c.tau_cfl; int lim = LIM_CONV;
        if (dt_v < dt) { dt = dt_v; lim = LIM_VISC; }
        if (c.t + dt >= c.t_end) { dt = c.t_end - c.t; lim = LIM_TEND; }
        tau = dt; c.lim = lim;
    } else {
        c.lim = LIM_FIXED;
    }
}

static void rk4_stage(cufftHandle plan_r2c, cufftHandle plan_c2r, State& s, double t, int stage,
                      double& tau, StepDiag& diag) {
    const double inv_N = 1.0/((double)NX*NY*NZ);
    const long long nc = s.nc_local, nr = s.nr_local;
    int gc = (int)((nc + BLOCK - 1) / BLOCK);
    int gr = (int)((nr + BLOCK - 1) / BLOCK);

    // rot_buf receives Y-slab complex data from kernel A.
    // Mark subFormat = SHUFFLED so the subsequent FFT_INVERSE interprets
    // the layout correctly.
    force_z2d_format(s.rot1_buf);
    force_z2d_format(s.rot2_buf);
    force_z2d_format(s.rot3_buf);

    kernel_rot_and_viscous<<<gc, BLOCK>>>(
        (GCplx*)gpu_ptr(s.V1_buf), (GCplx*)gpu_ptr(s.V2_buf), (GCplx*)gpu_ptr(s.V3_buf),
        (GCplx*)gpu_ptr(s.rot1_buf), (GCplx*)gpu_ptr(s.rot2_buf), (GCplx*)gpu_ptr(s.rot3_buf),
        s.rhs1_c, s.rhs2_c, s.rhs3_c,
        s.ny_local, s.y_offset);
    CUDA_CHECK(cudaDeviceSynchronize());
    g_timer.mark(PH_SPEC);

    // Nonlinear term. After this: V_buf is X-slab real, rot_buf is Y-slab complex.
    FFT_INVERSE(plan_c2r, s.V1_buf);
    FFT_INVERSE(plan_c2r, s.V2_buf);
    FFT_INVERSE(plan_c2r, s.V3_buf);
    FFT_INVERSE(plan_c2r, s.rot1_buf);
    FFT_INVERSE(plan_c2r, s.rot2_buf);
    FFT_INVERSE(plan_c2r, s.rot3_buf);
    CUDA_CHECK(cudaDeviceSynchronize());
    g_timer.mark(PH_FFT);

    // Stage 1: V_buf = u^n, rot_buf = w^n (real) until the cross product overwrites rot.
    if (stage == 1 && diag.want) {
        stage1_diag(s, diag);
        g_timer.skip();
    }

    const bool cfl1 = (stage == 1 && g_cfl.active);
    const bool xp_time = (stage == 1 && g_cfl.timing);
    if (cfl1 && g_cfl.impl == RED_FUSED) CUDA_CHECK(cudaMemsetAsync(g_cfl.d_max, 0, sizeof(unsigned long long), 0));
    if (xp_time) cudaEventRecord(g_cfl.ev[0], 0);
    if (cfl1 && g_cfl.impl == RED_FUSED)
        kernel_cross_product_cfl<<<gr, BLOCK>>>(
            (double*)gpu_ptr(s.V1_buf), (double*)gpu_ptr(s.V2_buf), (double*)gpu_ptr(s.V3_buf),
            (double*)gpu_ptr(s.rot1_buf), (double*)gpu_ptr(s.rot2_buf), (double*)gpu_ptr(s.rot3_buf),
            s.nx_local, g_cfl.ix, g_cfl.iy, g_cfl.iz, g_cfl.d_max);
    else
        kernel_cross_product<<<gr, BLOCK>>>(
            (double*)gpu_ptr(s.V1_buf), (double*)gpu_ptr(s.V2_buf), (double*)gpu_ptr(s.V3_buf),
            (double*)gpu_ptr(s.rot1_buf), (double*)gpu_ptr(s.rot2_buf), (double*)gpu_ptr(s.rot3_buf),
            s.nx_local);
    if (xp_time) cudaEventRecord(g_cfl.ev[1], 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    g_timer.mark(PH_PHYS);
    if (xp_time) { float ms = 0.f; cudaEventElapsedTime(&ms, g_cfl.ev[0], g_cfl.ev[1]); g_cfl.xp_ms = ms; }

    // CFL maximum: reduction (cub/host), D2H, Allreduce, tau -- charged to no phase
    if (cfl1) {
        cfl_reduce(s, tau);
        g_timer.skip();
    }

    FFT_FORWARD(plan_r2c, s.rot1_buf);
    FFT_FORWARD(plan_r2c, s.rot2_buf);
    FFT_FORWARD(plan_r2c, s.rot3_buf);
    CUDA_CHECK(cudaDeviceSynchronize());
    g_timer.mark(PH_FFT);

    if (g_with_force) {
        // Forcing: write real X-slab data directly into work_buf.
        force_d2z_format(s.work1_buf);
        force_d2z_format(s.work2_buf);
        force_d2z_format(s.work3_buf);
        kernel_fill_forcing<<<gr, BLOCK>>>(
            (double*)gpu_ptr(s.work1_buf), (double*)gpu_ptr(s.work2_buf), (double*)gpu_ptr(s.work3_buf),
            s.nx_local, s.x_offset, t);
        CUDA_CHECK(cudaDeviceSynchronize());

        FFT_FORWARD(plan_r2c, s.work1_buf);
        FFT_FORWARD(plan_r2c, s.work2_buf);
        FFT_FORWARD(plan_r2c, s.work3_buf);
        CUDA_CHECK(cudaDeviceSynchronize());
        g_timer.mark(PH_FORCE);
    }

    // Classic RK4 coefficients, in accumulated form (see kernel_rk4_stage).
    const GCplx *b1 = s.V1_orig, *b2 = s.V2_orig, *b3 = s.V3_orig;
    double a_acc = 0.0, a_v = 0.0;
    int acc_mode = ACC_ADD;
    switch (stage) {
        case 1:  acc_mode = ACC_INIT; a_acc = tau/6.0; a_v = 0.5*tau; break;
        case 2:                       a_acc = tau/3.0; a_v = 0.5*tau; break;
        case 3:                       a_acc = tau/3.0; a_v = tau;     break;
        default: acc_mode = ACC_KEEP;                  a_v = tau/6.0;
                 b1 = s.acc1_c; b2 = s.acc2_c; b3 = s.acc3_c;         break;
    }

    // V_buf held X-slab real data; kernel B overwrites it with Y-slab complex data.
    force_z2d_format(s.V1_buf);
    force_z2d_format(s.V2_buf);
    force_z2d_format(s.V3_buf);
    kernel_rk4_stage<<<gc, BLOCK>>>(
        (GCplx*)gpu_ptr(s.V1_buf), (GCplx*)gpu_ptr(s.V2_buf), (GCplx*)gpu_ptr(s.V3_buf),
        b1, b2, b3,
        s.acc1_c, s.acc2_c, s.acc3_c,
        (const GCplx*)gpu_ptr(s.rot1_buf), (const GCplx*)gpu_ptr(s.rot2_buf), (const GCplx*)gpu_ptr(s.rot3_buf),
        s.rhs1_c, s.rhs2_c, s.rhs3_c,
        g_with_force ? (const GCplx*)gpu_ptr(s.work1_buf) : nullptr,
        g_with_force ? (const GCplx*)gpu_ptr(s.work2_buf) : nullptr,
        g_with_force ? (const GCplx*)gpu_ptr(s.work3_buf) : nullptr,
        inv_N, a_acc, a_v, acc_mode, s.ny_local, s.y_offset, g_opt.nyq0 ? 1 : 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    g_timer.mark(PH_SPEC);
}

static void save_v_orig(State& s) {
    int gc = (int)((s.nc_local + BLOCK - 1) / BLOCK);
    kernel_copy_cplx<<<gc, BLOCK>>>((GCplx*)gpu_ptr(s.V1_buf), s.V1_orig, s.nc_local);
    kernel_copy_cplx<<<gc, BLOCK>>>((GCplx*)gpu_ptr(s.V2_buf), s.V2_orig, s.nc_local);
    kernel_copy_cplx<<<gc, BLOCK>>>((GCplx*)gpu_ptr(s.V3_buf), s.V3_orig, s.nc_local);
}

// tau: fixed dt on entry; adaptive mode replaces it in stage 1 (stages 2-4 use the new value)
static void rk4_step(cufftHandle plan_r2c, cufftHandle plan_c2r, State& s, double t, double& tau,
                     StepDiag& diag) {
    save_v_orig(s);
    CUDA_CHECK(cudaDeviceSynchronize());
    g_timer.mark(PH_SPEC);

    rk4_stage(plan_r2c, plan_c2r, s, t,           1, tau, diag);
    rk4_stage(plan_r2c, plan_c2r, s, t + 0.5*tau, 2, tau, diag);
    rk4_stage(plan_r2c, plan_c2r, s, t + 0.5*tau, 3, tau, diag);
    rk4_stage(plan_r2c, plan_c2r, s, t + tau,     4, tau, diag);
}

// "FINAL" diagnostic at the end of the run (not timed): E and eps of V at t = T, computed on the real
// grid as in stage 1 (rot = i k x V spectrally, both inverse transformed), as the CPU solver's FINAL.
// Spectral V is saved in V_orig (free after the time loop) and copied back afterwards -- no c2r/r2c
// round trip, which would change V (it drops the non-Hermitian part of the Nyquist modes with
// --nyquist keep, and rounds otherwise), so compute_diagnostics afterwards sees exactly the same V.
static void final_diag(cufftHandle plan_r2c, cufftHandle plan_c2r, State& s, double& E, double& eps) {
    (void)plan_r2c;
    const long long nc = s.nc_local;
    int gc = (int)((nc + BLOCK - 1) / BLOCK);
    save_v_orig(s);
    force_z2d_format(s.rot1_buf); force_z2d_format(s.rot2_buf); force_z2d_format(s.rot3_buf);
    kernel_rot_and_viscous<<<gc, BLOCK>>>(
        (GCplx*)gpu_ptr(s.V1_buf), (GCplx*)gpu_ptr(s.V2_buf), (GCplx*)gpu_ptr(s.V3_buf),
        (GCplx*)gpu_ptr(s.rot1_buf), (GCplx*)gpu_ptr(s.rot2_buf), (GCplx*)gpu_ptr(s.rot3_buf),
        s.rhs1_c, s.rhs2_c, s.rhs3_c, s.ny_local, s.y_offset);
    CUDA_CHECK(cudaDeviceSynchronize());
    FFT_INVERSE(plan_c2r, s.V1_buf);   FFT_INVERSE(plan_c2r, s.V2_buf);   FFT_INVERSE(plan_c2r, s.V3_buf);
    FFT_INVERSE(plan_c2r, s.rot1_buf); FFT_INVERSE(plan_c2r, s.rot2_buf); FFT_INVERSE(plan_c2r, s.rot3_buf);
    CUDA_CHECK(cudaDeviceSynchronize());
    StepDiag d;
    stage1_diag(s, d);
    E = d.E; eps = d.eps;
    kernel_copy_cplx<<<gc, BLOCK>>>(s.V1_orig, (GCplx*)gpu_ptr(s.V1_buf), nc);
    kernel_copy_cplx<<<gc, BLOCK>>>(s.V2_orig, (GCplx*)gpu_ptr(s.V2_buf), nc);
    kernel_copy_cplx<<<gc, BLOCK>>>(s.V3_orig, (GCplx*)gpu_ptr(s.V3_buf), nc);
    force_z2d_format(s.V1_buf); force_z2d_format(s.V2_buf); force_z2d_format(s.V3_buf);
    CUDA_CHECK(cudaDeviceSynchronize());
}

// verify: L2_or_energy = L2 error vs analytic V(t)
// bench : L2_or_energy = kinetic energy 0.5*sum|v|^2 (no analytic solution for f = 0)
static void compute_diagnostics(cufftHandle plan_r2c, cufftHandle plan_c2r,
                                 State& s, double t, bool verify,
                                 double& L2_or_energy, double& max_div) {
    const double inv_N = 1.0/((double)NX*NY*NZ);
    const long long nc = s.nc_local, nr = s.nr_local;
    int gc = (int)((nc + BLOCK - 1) / BLOCK);
    int gr = (int)((nr + BLOCK - 1) / BLOCK);

    // V data is Y-slab complex (spectral) on entry.
    kernel_div_abs<<<gc, BLOCK>>>(
        (GCplx*)gpu_ptr(s.V1_buf), (GCplx*)gpu_ptr(s.V2_buf), (GCplx*)gpu_ptr(s.V3_buf),
        s.scratch, s.ny_local, s.y_offset);
    CUDA_CHECK(cudaDeviceSynchronize());
    thrust::device_ptr<double> sp(s.scratch);
    double local_max = thrust::reduce(thrust::device, sp, sp + nc, 0.0, thrust::maximum<double>());
    MPI_Allreduce(&local_max, &max_div, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    FFT_INVERSE(plan_c2r, s.V1_buf);
    FFT_INVERSE(plan_c2r, s.V2_buf);
    FFT_INVERSE(plan_c2r, s.V3_buf);
    CUDA_CHECK(cudaDeviceSynchronize());

    if (verify)
        kernel_error_sq<<<gr, BLOCK>>>(
            (double*)gpu_ptr(s.V1_buf), (double*)gpu_ptr(s.V2_buf), (double*)gpu_ptr(s.V3_buf),
            s.scratch, s.nx_local, s.x_offset, t);
    else
        kernel_energy_sq<<<gr, BLOCK>>>(
            (double*)gpu_ptr(s.V1_buf), (double*)gpu_ptr(s.V2_buf), (double*)gpu_ptr(s.V3_buf),
            s.scratch, s.nx_local);
    CUDA_CHECK(cudaDeviceSynchronize());
    double local_sq = thrust::reduce(thrust::device, sp, sp + nr, 0.0);
    double global_sq = 0.0;
    MPI_Allreduce(&local_sq, &global_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    L2_or_energy = verify ? sqrt(global_sq * DX * DY * DZ) : 0.5 * global_sq;

    // Restore V back to spectral with proper normalization.
    FFT_FORWARD(plan_r2c, s.V1_buf);
    FFT_FORWARD(plan_r2c, s.V2_buf);
    FFT_FORWARD(plan_r2c, s.V3_buf);
    CUDA_CHECK(cudaDeviceSynchronize());
    kernel_scale_cplx<<<gc, BLOCK>>>((GCplx*)gpu_ptr(s.V1_buf), nc, inv_N);
    kernel_scale_cplx<<<gc, BLOCK>>>((GCplx*)gpu_ptr(s.V2_buf), nc, inv_N);
    kernel_scale_cplx<<<gc, BLOCK>>>((GCplx*)gpu_ptr(s.V3_buf), nc, inv_N);
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    double hi = v[m];
    if (v.size() % 2) return hi;
    return 0.5 * (hi + *std::max_element(v.begin(), v.begin() + m));
}
static double min_of(const std::vector<double>& v) { return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end()); }
static double max_over_ranks(double x) { double y = 0.0; MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD); return y; }

// --microbench 1 (bench mode, after the run; the field data are no longer needed):
//   stage-1 cross-product kernel without / with the fused maximum (incl. the 8-byte clear), alternating,
//   cub reduction, 8-byte D2H, and MPI_Allreduce of one double right after an MPI_Barrier (no load imbalance).
static void microbench(State& s) {
    const int R = 200, RA = 1000;
    const int gr = (int)((s.nr_local + BLOCK - 1) / BLOCK);
    std::vector<double> tp, tf, tdf, tc, td;
    cudaEvent_t a, b, c;
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); CUDA_CHECK(cudaEventCreate(&c));
    double* V[3] = {(double*)gpu_ptr(s.V1_buf), (double*)gpu_ptr(s.V2_buf), (double*)gpu_ptr(s.V3_buf)};
    double* W[3] = {(double*)gpu_ptr(s.rot1_buf), (double*)gpu_ptr(s.rot2_buf), (double*)gpu_ptr(s.rot3_buf)};
    for (int r = 0; r < R + 10; ++r) {
        float m1 = 0.f, m2 = 0.f, m3 = 0.f;
        cudaEventRecord(a, 0);
        kernel_cross_product<<<gr, BLOCK>>>(V[0], V[1], V[2], W[0], W[1], W[2], s.nx_local);
        cudaEventRecord(b, 0);
        CUDA_CHECK(cudaMemsetAsync(g_cfl.d_max, 0, sizeof(unsigned long long), 0));
        kernel_cross_product_cfl<<<gr, BLOCK>>>(V[0], V[1], V[2], W[0], W[1], W[2], s.nx_local,
                                                g_cfl.ix, g_cfl.iy, g_cfl.iz, g_cfl.d_max);
        cudaEventRecord(c, 0);
        CUDA_CHECK(cudaEventSynchronize(c));
        cudaEventElapsedTime(&m1, a, b); cudaEventElapsedTime(&m2, b, c);
        cudaEventRecord(a, 0);
        g_red.max_cfl(V[0], V[1], V[2], s.nr_local, g_cfl.ix, g_cfl.iy, g_cfl.iz);
        cudaEventRecord(b, 0);
        CUDA_CHECK(cudaEventSynchronize(b));
        cudaEventElapsedTime(&m3, a, b);
        unsigned long long bits = 0;
        double t0 = MPI_Wtime();
        CUDA_CHECK(cudaMemcpy(&bits, g_cfl.d_max, sizeof(bits), cudaMemcpyDeviceToHost));
        double t1 = MPI_Wtime();
        if (r < 10) continue;     // warm-up
        tp.push_back(m1); tf.push_back(m2); tdf.push_back(m2 - m1); tc.push_back(m3); td.push_back(1e6 * (t1 - t0));
    }
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b)); CUDA_CHECK(cudaEventDestroy(c));
    std::vector<double> tar;
    double x = (double)s.rank, y = 0.0;
    for (int r = 0; r < RA + 10; ++r) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        double t1 = MPI_Wtime();
        if (r >= 10) tar.push_back(1e6 * (t1 - t0));
    }
    const double plain = max_over_ranks(median_of(tp)), fused = max_over_ranks(median_of(tf));
    const double extra = max_over_ranks(median_of(tdf)), cubm = max_over_ranks(median_of(tc));
    const double d2h = max_over_ranks(median_of(td));
    const double ar_med = max_over_ranks(median_of(tar)), ar_min = -max_over_ranks(-min_of(tar));
    if (s.rank == 0) {
        printf("CFL_MICRO reps=%d allreduce_reps=%d xp_plain_ms=%.6f xp_fused_ms=%.6f fused_extra_ms=%.6f "
               "cub_ms=%.6f d2h8_us=%.3f allreduce_pure_us=%.3f allreduce_pure_min_us=%.3f   "
               "(medians, max over ranks; fused includes the 8-byte clear; extra = median of paired differences)\n",
               R, RA, plain, fused, extra, cubm, d2h, ar_med, ar_min);
        fflush(stdout);
    }
}

// =============================================================================
// Option parsing: "--name value" / "--name=value" for the names below are taken out of argv;
// everything else goes on to the positional / nsmode tail parsing unchanged.
// =============================================================================
static bool take_opt(int argc, char** argv, int& i, const char* name, std::string& val) {
    const size_t n = strlen(name);
    if (strncmp(argv[i], name, n) != 0) return false;
    if (argv[i][n] == '=') { val = argv[i] + n + 1; return true; }
    if (argv[i][n] != '\0') return false;
    if (i + 1 >= argc) { val = ""; return true; }
    val = argv[++i];
    return true;
}
static bool parse_double(const std::string& v, double& out, bool positive) {
    char* end = nullptr;
    out = strtod(v.c_str(), &end);
    return !v.empty() && *end == '\0' && std::isfinite(out) && (positive ? out > 0.0 : out >= 0.0);
}
static bool parse_long(const std::string& v, long& out, long minv) {
    char* end = nullptr;
    out = strtol(v.c_str(), &end, 10);
    return !v.empty() && *end == '\0' && out >= minv;
}

// Fills g_opt; returns the remaining arguments. err non-empty on invalid input.
static std::vector<char*> parse_options(int argc, char** argv, std::string& err) {
    std::vector<char*> rest;
    bool nu_given = false;
    for (int i = 0; i < argc; ++i) {
        std::string v;
        if (i == 0) { rest.push_back(argv[0]); continue; }
        if (take_opt(argc, argv, i, "--nyquist", v)) {
            if (v == "zero") g_opt.nyq0 = true; else if (v == "keep") g_opt.nyq0 = false;
            else err += "--nyquist '" + v + "' (zero|keep); ";
            g_opt.ext_out = true;
        } else if (take_opt(argc, argv, i, "--ic", v)) {
            if (v == "poly") g_opt.ic = IC_POLY; else if (v == "tg") g_opt.ic = IC_TG;
            else err += "--ic '" + v + "' (poly|tg); ";
            g_opt.ext_out = true;
        } else if (take_opt(argc, argv, i, "--nu", v)) {
            if (!parse_double(v, g_opt.nu, false)) err += "--nu '" + v + "' (number >= 0); ";
            nu_given = true; g_opt.ext_out = true;
        } else if (take_opt(argc, argv, i, "--print-every", v)) {
            if (!parse_long(v, g_opt.print_every, 0)) err += "--print-every '" + v + "' (integer >= 0); ";
            g_opt.ext_out = true;
        } else if (take_opt(argc, argv, i, "--cfl-mode", v)) {
            if (v == "off") g_opt.cfl_mode = CFL_OFF; else if (v == "measure") g_opt.cfl_mode = CFL_MEASURE;
            else if (v == "adaptive") g_opt.cfl_mode = CFL_ADAPTIVE;
            else err += "--cfl-mode '" + v + "' (off|measure|adaptive); ";
        } else if (take_opt(argc, argv, i, "--reduce-impl", v)) {
            if (v == "fused") g_opt.red = RED_FUSED; else if (v == "cub") g_opt.red = RED_CUB;
            else if (v == "host") g_opt.red = RED_HOST;
            else err += "--reduce-impl '" + v + "' (fused|cub|host); ";
        } else if (take_opt(argc, argv, i, "--cfl-visc", v)) {
            if (!parse_double(v, g_opt.Cv, true)) err += "--cfl-visc '" + v + "' (positive number); ";
        } else if (take_opt(argc, argv, i, "--cfl", v)) {
            if (!parse_double(v, g_opt.C, true)) err += "--cfl '" + v + "' (positive number); ";
        } else if (take_opt(argc, argv, i, "--t-end", v)) {
            if (!parse_double(v, g_opt.t_end, true)) err += "--t-end '" + v + "' (positive number); ";
            g_opt.t_end_given = true;
        } else if (take_opt(argc, argv, i, "--warmup", v)) {
            if (!parse_long(v, g_opt.warmup, 0)) err += "--warmup '" + v + "' (integer >= 0); ";
        } else if (take_opt(argc, argv, i, "--step-stats", v)) {
            if (v == "0" || v == "1") g_opt.step_stats = (v == "1"); else err += "--step-stats '" + v + "' (0|1); ";
        } else if (take_opt(argc, argv, i, "--microbench", v)) {
            if (v == "0" || v == "1") g_opt.microbench = (v == "1"); else err += "--microbench '" + v + "' (0|1); ";
        } else {
            rest.push_back(argv[i]);
        }
    }
    if (g_opt.ic == IC_TG && !nu_given) g_opt.nu = 1.0 / 1600.0;
    if (g_opt.cfl_mode == CFL_ADAPTIVE && !g_opt.t_end_given) err += "--cfl-mode adaptive needs --t-end; ";
    if (g_opt.cfl_mode != CFL_ADAPTIVE && g_opt.t_end_given) err += "--t-end needs --cfl-mode adaptive; ";
    if (g_opt.cfl_mode == CFL_ADAPTIVE && g_opt.red == RED_HOST) err += "--reduce-impl host is for --cfl-mode measure only; ";
    if (g_opt.cfl_mode != CFL_OFF) g_opt.step_stats = true;
    return rest;
}

// =============================================================================
// Main
// =============================================================================
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    State s;
    MPI_Comm_rank(MPI_COMM_WORLD, &s.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &s.nprocs);

    std::vector<char*> args;
    {
        std::string oerr;
        args = parse_options(argc, argv, oerr);
        if (!oerr.empty()) {
            if (s.rank == 0) fprintf(stderr, "Error: %s\n", oerr.c_str());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        argc = (int)args.size();
        args.push_back(nullptr);
        argv = args.data();
    }

    if (argc < 6) {
        if (s.rank == 0)
            fprintf(stderr, "Usage: mpirun -np <NP> %s %s\n", argv[0], nsmode::usage_tail(false));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    nsmode::RunArgs rargs;
    {
        std::string perr;
        if (!nsmode::parse_tail_args(argc, argv, 6, /*allow_threads=*/false, rargs, perr)) {
            if (s.rank == 0)
                fprintf(stderr, "Error: %s\nUsage: mpirun -np <NP> %s %s\n",
                        perr.c_str(), argv[0], nsmode::usage_tail(false));
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    const nsmode::RunMode mode = rargs.mode;
    g_with_force = (mode == nsmode::MODE_VERIFY);
    if (g_opt.ic == IC_TG && mode == nsmode::MODE_VERIFY) {
        if (s.rank == 0) fprintf(stderr, "Error: --ic tg has no analytic solution; use bench mode (f = 0)\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (g_opt.microbench && mode != nsmode::MODE_BENCH) {
        if (s.rank == 0) fprintf(stderr, "Error: --microbench 1 runs in bench mode only\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    NX = atoi(argv[1]); NY = atoi(argv[2]); NZ = atoi(argv[3]);
    TAU = atof(argv[4]); NT_RUN = atoi(argv[5]);
    NZC = NZ/2 + 1;
    LX = LY = LZ = 2.0*M_PI; DX = LX/NX; DY = LY/NY; DZ = LZ/NZ;

    // =========================================================================
    // CRITICAL: bind to the correct GPU BEFORE any cudaMemcpyToSymbol.
    // cudaMemcpyToSymbol writes to the *current* device's constant memory.
    // Without this, all ranks default to GPU 0, so ranks 1..P-1 have
    // d_NX=d_NY=d_NZC=0 on their own GPUs -- every kernel returns immediately.
    // =========================================================================
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, s.rank, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &s.local_rank);
    MPI_Comm_size(node_comm, &s.local_size);
    MPI_Comm_free(&node_comm);

    int num_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    if (s.local_rank >= num_gpus) {
        fprintf(stderr, "Rank %d: local_rank %d >= num_gpus %d\n", s.rank, s.local_rank, num_gpus);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    s.gpu = s.local_rank;
    CUDA_CHECK(cudaSetDevice(s.gpu));

    cudaMemcpyToSymbol(d_NX,  &NX,  sizeof(int));
    cudaMemcpyToSymbol(d_NY,  &NY,  sizeof(int));
    cudaMemcpyToSymbol(d_NZ,  &NZ,  sizeof(int));
    cudaMemcpyToSymbol(d_NZC, &NZC, sizeof(int));
    cudaMemcpyToSymbol(d_DX,  &DX,  sizeof(double));
    cudaMemcpyToSymbol(d_DY,  &DY,  sizeof(double));
    cudaMemcpyToSymbol(d_DZ,  &DZ,  sizeof(double));
    cudaMemcpyToSymbol(d_NU,  &g_opt.nu, sizeof(double));
    if (s.rank == 0)
        printf("Grid: %d x %d x %d, dt=%.2e, steps=%d, mode=%s%s\n", NX, NY, NZ, TAU, NT_RUN,
               nsmode::mode_name(mode),
               mode == nsmode::MODE_BENCH ? " (f = 0, 36 FFT/step)" : " (analytic f, 48 FFT/step)");
    if (s.rank == 0 && (g_opt.ext_out || g_opt.cfl_mode != CFL_OFF || g_opt.step_stats))
        printf("GPU_CONFIG nyquist=%s ic=%s nu=%.10e print_every=%ld cfl_mode=%s reduce_impl=%s cfl=%.4f "
               "cfl_visc=%.4f t_end=%.6f warmup=%ld step_stats=%d microbench=%d\n",
               g_opt.nyq0 ? "zero" : "keep", g_opt.ic == IC_TG ? "tg" : "poly", g_opt.nu, g_opt.print_every,
               cfl_mode_name(g_opt.cfl_mode), red_name(g_opt.red), g_opt.C, g_opt.Cv, g_opt.t_end,
               g_opt.warmup, g_opt.step_stats ? 1 : 0, g_opt.microbench ? 1 : 0);
    if (s.rank == 0 && g_opt.cfl_mode == CFL_ADAPTIVE)
        printf("  adaptive: argv dt (%.3e) unused; NSTEPS (%d) = step cap\n", TAU, NT_RUN);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, s.gpu));

    if (NX % s.nprocs != 0 || NY % s.nprocs != 0) {
        if (s.rank == 0)
            fprintf(stderr, "Error: nprocs=%d must divide both NX=%d and NY=%d\n", s.nprocs, NX, NY);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    s.nx_local  = NX / s.nprocs;
    s.ny_local  = NY / s.nprocs;
    s.x_offset  = s.rank * s.nx_local;
    s.y_offset  = s.rank * s.ny_local;
    s.nc_local  = (long long)NX * s.ny_local * NZC;
    s.nr_local  = (long long)s.nx_local * NY * NZ;

    printf("  Rank %d (node-local %d) -> GPU %d (%s)  X=[%d,%d)  Y=[%d,%d)\n",
           s.rank, s.local_rank, s.gpu, prop.name,
           s.x_offset, s.x_offset + s.nx_local, s.y_offset, s.y_offset + s.ny_local);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
    if (s.rank == 0) cout << "============================================================\n" << flush;

    // Memory estimate before anything is allocated (the cuFFT work area is known only after planning)
    {
        const double GB = 1024.0*1024.0*1024.0;
        const double buf = (double)s.nx_local * NY * 2.0 * NZC * sizeof(double);   // one INPLACE buffer
        const int n_buf = g_with_force ? 9 : 6, n_plain = 9;
        size_t mem_free = 0, mem_total = 0;
        CUDA_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
        double fr[2] = {(double)mem_free, (double)mem_total}, frmin[2];
        MPI_Allreduce(fr, frmin, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        const bool host = g_opt.cfl_mode != CFL_OFF && g_opt.red == RED_HOST;
        const char* nss = getenv("NVSHMEM_SYMMETRIC_SIZE");
        if (s.rank == 0) {
            printf("MEM_ESTIMATE per GPU: %d full-size arrays x %.3f GB = %.3f GB (+ cuFFT work area, CUDA/NVSHMEM context); "
                   "NVSHMEM heap needs >= %.3f GB for the %d cuFFT buffers + work area (NVSHMEM_SYMMETRIC_SIZE=%s); "
                   "free %.3f GB of %.3f GB (min over ranks)%s\n",
                   n_buf + n_plain, buf/GB, (n_buf + n_plain)*buf/GB, n_buf*buf/GB, n_buf, nss ? nss : "unset",
                   frmin[0]/GB, frmin[1]/GB, host ? "" : "");
            if (host) printf("MEM_ESTIMATE host (pinned, --reduce-impl host): 3 x %.3f GB per rank\n", buf/GB);
            fflush(stdout);
        }
    }

    cufftHandle plan_r2c, plan_c2r;
    CUFFT_CHECK(cufftCreate(&plan_r2c));
    CUFFT_CHECK(cufftCreate(&plan_c2r));
    MPI_Comm world = MPI_COMM_WORLD;
    CUFFT_CHECK(cufftMpAttachComm(plan_r2c, CUFFT_COMM_MPI, &world));
    CUFFT_CHECK(cufftMpAttachComm(plan_c2r, CUFFT_COMM_MPI, &world));

    // SetSubformatDefault MUST be called BEFORE MakePlan3d.
    CUFFT_CHECK(cufftXtSetSubformatDefault(plan_r2c,
        CUFFT_XT_FORMAT_INPLACE,
        CUFFT_XT_FORMAT_INPLACE_SHUFFLED));
    CUFFT_CHECK(cufftXtSetSubformatDefault(plan_c2r,
        CUFFT_XT_FORMAT_INPLACE_SHUFFLED,
        CUFFT_XT_FORMAT_INPLACE));

    // The two plans never execute at the same time, so they can share one cuFFT
    // work area instead of auto-allocating one each. Sequence as in NVIDIA's
    // cuFFTMp sample r2c_c2r_shared_scratch. Set NS_SHARE_WORK_AREA=0 to disable.
    int share_ws = 1;
    if (s.rank == 0) {
        const char* env = getenv("NS_SHARE_WORK_AREA");
        if (env && strcmp(env, "0") == 0) share_ws = 0;
    }
    MPI_Bcast(&share_ws, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (share_ws) {
        CUFFT_CHECK(cufftSetAutoAllocation(plan_r2c, 0));
        CUFFT_CHECK(cufftSetAutoAllocation(plan_c2r, 0));
    }

    size_t ws_r2c = 0, ws_c2r = 0;
    CUFFT_CHECK(cufftMakePlan3d(plan_r2c, NX, NY, NZ, CUFFT_D2Z, &ws_r2c));
    CUFFT_CHECK(cufftMakePlan3d(plan_c2r, NX, NY, NZ, CUFFT_Z2D, &ws_c2r));

    // nvshmem_malloc needs the same size on every rank: max over plans and ranks.
    long long ws_shared = (long long)std::max(ws_r2c, ws_c2r);
    MPI_Allreduce(MPI_IN_PLACE, &ws_shared, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    void* shared_work_area = nullptr;
    if (share_ws && ws_shared > 0) {
        shared_work_area = nvshmem_malloc((size_t)ws_shared);
        if (!shared_work_area) {
            fprintf(stderr, "Rank %d: nvshmem_malloc(%lld bytes) failed for the shared work area\n",
                    s.rank, ws_shared);
            fflush(stderr);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        CUFFT_CHECK(cufftSetWorkArea(plan_r2c, shared_work_area));
        CUFFT_CHECK(cufftSetWorkArea(plan_c2r, shared_work_area));
    }

    alloc_state(s, plan_r2c);

    // Warm up all FFT buffers before setting initial conditions.
    warmup_buffers(plan_r2c, plan_c2r, s);

    // Memory report. Taken after the warm-up, so that anything cuFFTMp allocates
    // lazily on the first transforms is included.
    {
        const double GB = 1024.0*1024.0*1024.0;
        size_t mem_free = 0, mem_total = 0;
        CUDA_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
        double in[3] = { (double)ws_r2c, (double)ws_c2r, (double)(mem_total - mem_free) }, mx[3];
        MPI_Allreduce(in, mx, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        const int n_buf = g_with_force ? 9 : 6, n_plain = 9;
        if (s.rank == 0) {
            printf("Memory report (per GPU):\n");
            printf("  cuFFT work area: ws_r2c = %.3f GB, ws_c2r = %.3f GB (%s)\n", mx[0]/GB, mx[1]/GB,
                   share_ws ? "shared by both plans" : "one per plan");
            printf("  Full-size complex arrays: %d (%d cuFFT buffers of %.3f GB, %d cudaMalloc of %.3f GB)\n",
                   n_buf + n_plain, n_buf, gpu_size_bytes(s.V1_buf)/GB,
                   n_plain, s.nc_local*sizeof(GCplx)/GB);
            printf("  GPU memory in use (max over ranks, cudaMemGetInfo): %.3f GB of %.3f GB\n",
                   mx[2]/GB, mem_total/GB);
            fflush(stdout);
        }
    }

    if (s.rank == 0) cout << "Setting initial conditions...\n" << flush;
    {
        int gr = (int)((s.nr_local + BLOCK - 1) / BLOCK);
        kernel_fill_velocity<<<gr, BLOCK>>>(
            (double*)gpu_ptr(s.V1_buf), (double*)gpu_ptr(s.V2_buf), (double*)gpu_ptr(s.V3_buf),
            s.nx_local, s.x_offset, 0.0, g_opt.ic);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    FFT_FORWARD(plan_r2c, s.V1_buf);
    FFT_FORWARD(plan_r2c, s.V2_buf);
    FFT_FORWARD(plan_r2c, s.V3_buf);
    CUDA_CHECK(cudaDeviceSynchronize());

    const double inv_N = 1.0/((double)NX*NY*NZ);
    {
        int gc = (int)((s.nc_local + BLOCK - 1) / BLOCK);
        kernel_scale_cplx<<<gc, BLOCK>>>((GCplx*)gpu_ptr(s.V1_buf), s.nc_local, inv_N);
        kernel_scale_cplx<<<gc, BLOCK>>>((GCplx*)gpu_ptr(s.V2_buf), s.nc_local, inv_N);
        kernel_scale_cplx<<<gc, BLOCK>>>((GCplx*)gpu_ptr(s.V3_buf), s.nc_local, inv_N);
        // Project the initial condition to divergence-free space (as all other versions do).
        kernel_make_div_free<<<gc, BLOCK>>>(
            (GCplx*)gpu_ptr(s.V1_buf), (GCplx*)gpu_ptr(s.V2_buf), (GCplx*)gpu_ptr(s.V3_buf),
            s.ny_local, s.y_offset);
        if (g_opt.nyq0)
            kernel_zero_nyquist<<<gc, BLOCK>>>(
                (GCplx*)gpu_ptr(s.V1_buf), (GCplx*)gpu_ptr(s.V2_buf), (GCplx*)gpu_ptr(s.V3_buf),
                s.ny_local, s.y_offset);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    g_red.init(s.nr_local);

    // CFL setup (as the CPU solver: 1/h_i with h = 2pi/N; k2max over 0..N/2 in each direction)
    g_cfl.active = g_opt.cfl_mode != CFL_OFF;
    g_cfl.adaptive = g_opt.cfl_mode == CFL_ADAPTIVE;
    g_cfl.timing = g_opt.step_stats;
    g_cfl.impl = g_opt.red;
    g_cfl.C = g_opt.C; g_cfl.Cv = g_opt.Cv; g_cfl.t_end = g_opt.t_end;
    g_cfl.ix = 1.0 / DX; g_cfl.iy = 1.0 / DY; g_cfl.iz = 1.0 / DZ;
    g_cfl.k2max = (double)((NX/2)*(NX/2) + (NY/2)*(NY/2) + (NZ/2)*(NZ/2));
    g_cfl.slab_bytes = (size_t)s.nx_local * NY * 2 * NZC * sizeof(double);
    for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaEventCreate(&g_cfl.ev[i]));
    CUDA_CHECK(cudaMalloc(&g_cfl.d_max, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(g_cfl.d_max, 0, sizeof(unsigned long long)));
    if (g_cfl.active && g_cfl.impl == RED_HOST)
        for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaMallocHost(&g_cfl.h_V[i], g_cfl.slab_bytes));
    if (s.rank == 0 && g_cfl.adaptive)
        printf("  adaptive: C=%.4f Cv=%.4f nu=%.6e k2max=%.0f dt_visc=%.6e t_end=%.6f\n", g_cfl.C, g_cfl.Cv,
               g_opt.nu, g_cfl.k2max, g_opt.nu > 0 ? g_cfl.Cv / (g_opt.nu * g_cfl.k2max) : HUGE_VAL, g_cfl.t_end);

    g_timer.init();
    double t_wall = 0.0, diag_wall = 0.0;
    const long pe = g_opt.print_every;
    const bool adaptive = g_cfl.adaptive;
    if (s.rank == 0 && pe > 0)
        printf("DT_HEADER step t tau maxS tau_cfl E eps lim   (maxS = max sum|v_i|/h_i, E = 0.5<|u|^2>, "
               "eps = nu<|w|^2>, all at the start of the step; '-' = not computed)\n");
    // per-step records of the timed steps: step time (max over ranks, s) and this rank's components (ms)
    std::vector<double> rec_step, rec_xp, rec_red, rec_d2h, rec_ar;
    long steps_done = 0, timed = 0;
    bool blowup = false, cap_hit = false;
    double dt_min = HUGE_VAL, dt_big = 0.0, tau_cfl_min = HUGE_VAL;
    long lim_count[LIM_COUNT] = {0, 0, 0, 0};
    g_cfl.t = 0.0;
    for (int it = 0; adaptive || it < NT_RUN; ++it) {
        if (adaptive) {
            if (!(g_cfl.t < g_cfl.t_end)) break;
            if (it >= NT_RUN) { cap_hit = true; break; }
        }
        double t_cur = adaptive ? g_cfl.t : it * TAU;
        double tau_step = TAU;                 // adaptive: replaced in stage 1
        StepDiag diag;
        diag.want = pe > 0 && (it % pe == 0 || (!adaptive && it == NT_RUN - 1));
        MPI_Barrier(MPI_COMM_WORLD);
        CUDA_CHECK(cudaDeviceSynchronize());
        double t0 = MPI_Wtime();
        g_timer.start();
        rk4_step(plan_r2c, plan_c2r, s, t_cur, tau_step, diag);
        CUDA_CHECK(cudaDeviceSynchronize());
        g_timer.collect();
        MPI_Barrier(MPI_COMM_WORLD);
        // the stage-1 diagnostic is not part of the step (max over ranks of step - diag)
        double dt_step = MPI_Wtime() - t0 - diag.time, dt_max = 0.0;
        MPI_Allreduce(&dt_step, &dt_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        ++steps_done;
        if (it >= g_opt.warmup) {
            t_wall += dt_max;
            ++timed;
            if (g_opt.step_stats) {
                rec_step.push_back(dt_max);
                rec_xp.push_back(g_cfl.xp_ms);
                if (g_cfl.active) {
                    rec_red.push_back(g_cfl.red_ms); rec_d2h.push_back(g_cfl.d2h_ms); rec_ar.push_back(g_cfl.ar_ms);
                }
            }
        }
        diag_wall += diag.time;
        const int lim = adaptive ? g_cfl.lim : LIM_FIXED;
        lim_count[lim]++;
        if (adaptive) {
            if (lim != LIM_TEND && tau_step < dt_min) dt_min = tau_step;   // without the cut last step
            if (tau_step > dt_big) dt_big = tau_step;
        }
        if (g_cfl.active && g_cfl.tau_cfl < tau_cfl_min) tau_cfl_min = g_cfl.tau_cfl;
        // blow-up: S not finite (NaN enters the Allreduce as inf), or a non-positive adaptive step;
        // the values are global, so every rank stops at the same step
        if (g_cfl.active && (!std::isfinite(g_cfl.maxS) || !(tau_step > 0.0))) {
            blowup = true;
            if (s.rank == 0) {
                printf("BLOWUP step=%d t=%.10e tau=%.6e maxS=%.6e\n", it, t_cur, tau_step, g_cfl.maxS);
                fflush(stdout);
            }
            break;
        }
        if (s.rank == 0 && pe > 0 && (diag.want || (adaptive && lim == LIM_TEND))) {
            char mx[32] = "-", tc[32] = "-", e[32] = "-", w[32] = "-";
            if (g_cfl.active) { snprintf(mx, sizeof mx, "%.16e", g_cfl.maxS); snprintf(tc, sizeof tc, "%.16e", g_cfl.tau_cfl); }
            if (diag.want) { snprintf(e, sizeof e, "%.15e", diag.E); snprintf(w, sizeof w, "%.15e", diag.eps); }
            printf("DT %d %.15e %.15e %s %s %s %s %s\n", it, t_cur, tau_step, mx, tc, e, w, lim_name(lim));
            fflush(stdout);
        }
        if (adaptive) g_cfl.t = (lim == LIM_TEND) ? g_cfl.t_end : g_cfl.t + tau_step;
    }
    if (cap_hit && s.rank == 0) {
        fprintf(stderr, "Error: NSTEPS cap (%d) reached at t=%.6e < t_end=%.6e\n", NT_RUN, g_cfl.t, g_cfl.t_end);
        printf("GPU_CFL_CAP_HIT steps=%ld t=%.10e t_end=%.10e\n", steps_done, g_cfl.t, g_cfl.t_end);
    }
    // default (fixed, no warm-up, no blow-up): the same step count as before
    const long nsteps_rep = timed;
    double phase_max[nsmode::PH_COUNT];
    nsmode::reduce_phases_max(g_timer.acc, phase_max);
    g_timer.destroy();

    // Diagnostics (not timed).
    {
        double t_final = adaptive ? g_cfl.t : steps_done * TAU;
        double L2_or_E, max_div;
        const bool verify = (mode == nsmode::MODE_VERIFY);
        // FINAL leaves spectral V bitwise unchanged, so compute_diagnostics is unaffected
        if (g_opt.ext_out) {
            double Ef = 0.0, epsf = 0.0;
            final_diag(plan_r2c, plan_c2r, s, Ef, epsf);
            if (s.rank == 0) {
                printf("FINAL t=%.15e E=%.15e eps=%.15e\n", t_final, Ef, epsf);
                fflush(stdout);
            }
        }
        compute_diagnostics(plan_r2c, plan_c2r, s, t_final, verify, L2_or_E, max_div);
        if (s.rank == 0) {
            if (verify)
                cout << "  L2 error   (t=" << fixed << setprecision(6) << t_final << "): "
                     << scientific << setprecision(4) << L2_or_E << "\n";
            else
                cout << "  Kinetic energy 0.5*sum|v|^2 (t=" << fixed << setprecision(6) << t_final << "): "
                     << scientific << setprecision(10) << L2_or_E << "\n";
            cout << "  max|div V| (t=" << fixed << setprecision(6) << t_final << "): "
                 << scientific << setprecision(4) << max_div << "\n";
        }
    }

    if (s.rank == 0) {
        cout << "============================================================\n";
        cout << "  Total steps:     " << nsteps_rep << "\n";
        if (g_opt.warmup > 0)
            cout << "  (plus " << steps_done - nsteps_rep << " warm-up steps, not timed)\n";
        cout << "  Total wall time: " << fixed << setprecision(4) << t_wall << " s\n";
        cout << "  Avg per step:    " << t_wall / (nsteps_rep > 0 ? nsteps_rep : 1) << " s\n" << flush;
        nsmode::print_phase_summary(phase_max, t_wall, nsteps_rep > 0 ? nsteps_rep : 1, mode);
        if (pe > 0)
            printf("  Stage-1 E/eps diagnostic (--print-every %ld): %.6f s on rank 0, not in the times above\n",
                   pe, diag_wall);
        cout << "============================================================\n" << flush;
    }

    // CFL statistics (collective)
    if (g_opt.step_stats) {
        int is_leader = (s.local_rank == 0) ? 1 : 0, n_nodes = 0;
        MPI_Allreduce(&is_leader, &n_nodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        const double step_med = median_of(rec_step), step_min = min_of(rec_step);
        const double xp = max_over_ranks(median_of(rec_xp));
        const double red = max_over_ranks(median_of(rec_red)), d2h = max_over_ranks(median_of(rec_d2h));
        const double ar = max_over_ranks(median_of(rec_ar));
        const double ar_max = max_over_ranks(rec_ar.empty() ? 0.0 : *std::max_element(rec_ar.begin(), rec_ar.end()));
        if (s.rank == 0) {
            printf("CFL_STATS cfl_mode=%s impl=%s grid=%d gpus=%d nodes=%d steps=%ld timed=%ld warmup=%ld "
                   "step_med_s=%.6e step_min_s=%.6e step_mean_s=%.6e xp1_med_ms=%.6f reduce_med_ms=%.6f "
                   "d2h_med_ms=%.6f allreduce_med_ms=%.6f allreduce_max_ms=%.6f tau_cfl_min=%.6e\n",
                   cfl_mode_name(g_opt.cfl_mode), g_cfl.active ? red_name(g_cfl.impl) : "-", NX, s.nprocs, n_nodes,
                   steps_done, timed, g_opt.warmup, step_med, step_min, timed > 0 ? t_wall / timed : 0.0,
                   xp, red, d2h, ar, ar_max, g_cfl.active ? tau_cfl_min : 0.0);
            printf("  (component medians are per rank, then the maximum over ranks; xp1 = stage-1 cross-product kernel; "
                   "reduce = cub kernel or host loop; d2h = 8 bytes or, host, the 3 slabs)\n");
            fflush(stdout);
        }
    }
    if (s.rank == 0 && (adaptive || blowup)) {
        printf("GPU_CFL_SUMMARY cfl_mode=%s cfl=%.4f cfl_visc=%.4f steps=%ld t_end=%.15e dt_min=%.10e dt_maxused=%.10e "
               "wall=%.6f lim_conv=%ld lim_visc=%ld lim_tend=%ld lim_fixed=%ld blowup=%d cap_hit=%d\n",
               cfl_mode_name(g_opt.cfl_mode), g_cfl.C, g_cfl.Cv, steps_done, adaptive ? g_cfl.t : steps_done * TAU,
               adaptive ? (dt_min < HUGE_VAL ? dt_min : dt_big) : TAU, adaptive ? dt_big : TAU, t_wall,
               lim_count[LIM_CONV], lim_count[LIM_VISC], lim_count[LIM_TEND], lim_count[LIM_FIXED],
               blowup ? 1 : 0, cap_hit ? 1 : 0);
        fflush(stdout);
    }
    if (g_opt.microbench) microbench(s);

    for (int i = 0; i < 4; ++i) cudaEventDestroy(g_cfl.ev[i]);
    cudaFree(g_cfl.d_max);
    for (int i = 0; i < 3; ++i) if (g_cfl.h_V[i]) cudaFreeHost(g_cfl.h_V[i]);
    g_red.destroy();
    free_state(s);
    // Must precede cufftDestroy, which may finalize NVSHMEM.
    if (shared_work_area) nvshmem_free(shared_work_area);
    CUFFT_CHECK(cufftDestroy(plan_r2c));
    CUFFT_CHECK(cufftDestroy(plan_c2r));
    MPI_Finalize();
    return (blowup || cap_hit) ? 2 : 0;   // never the case in a default (fixed-step) run
}
