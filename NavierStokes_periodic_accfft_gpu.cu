/**
 * NavierStokes_periodic_accfft_gpu.cu
 * Navier-Stokes solver — AccFFT GPU library (libaccfft_gpu, cuFFT inside), slab decomposition,
 * one MPI rank per GPU (several ranks may share one GPU, see below).
 *
 * Built by scripts/gpu/build_accfft_gpu.sh (library and solver). Structure, physics, RK4 in accumulated
 * form, run modes, phase timing and output lines are those of NavierStokes_periodic_heffte_multigpu.cu,
 * so scripts/gpu/gpu_final_parse.sh reads both. The differences come from AccFFT:
 *
 *   GPU binding   cudaSetDevice(local_rank % deviceCount): node-local rank modulo the visible GPUs. AccFFT GPU
 *                 moves every transpose through host memory (src/transpose_gpu.cpp: cudaMemcpy D2H -> MPI on
 *                 the host buffers -> H2D), so it needs no CUDA-aware MPI and several ranks can share one GPU
 *                 (used for the tests on a single workstation GPU). Every rank prints the GPU it uses.
 *   Decomposition slab only: c_dims = {P, 1} (AccFFT oneD path: one transpose per FFT, none when P == 1).
 *                 Needs P <= min(NX, NY). NS_DECOMP may be unset, auto or slab.
 *   Layouts       (checked against src/accfft_gpu.cpp, src/accfft_common.cpp and NavierStokes_periodic_accfft.cpp)
 *                 real space     [isize0][isize1][NZ], z fastest, x split (isize1 = NY), idx = (i*isize1 + j)*NZ + k
 *                 spectral space [osize0][osize1][osize2], z fastest, y split (osize0 = NX, osize2 = NZ/2+1),
 *                                idx = (i*osize1 + j)*osize2 + k; r2c along z
 *                 (heFFTe zslab is x fastest with r2c along x: all kernels here are written for AccFFT's layout)
 *   Wavenumbers   as the CPU AccFFT solver: kx = fold(gi) with the Nyquist plane gi = NX/2 set to 0 (same for ky),
 *                 kz = gk = 0..NZ/2 (r2c dimension, Nyquist kz = +NZ/2 kept).
 *   Normalisation AccFFT scales neither direction. Spectral arrays hold the unnormalised DFT (as in every
 *                 version); after a c2r the real values are N x physical, the kernels that read them multiply
 *                 by 1/N (cross product, diagnostics). max|div V| is divided by N before printing.
 *   c2r           accfft_execute_c2r_gpu destroys its input (in-place Z2Z and transposes on it). In the time step
 *                 V_c and rot_c are not read after their c2r (rot_c is rewritten by the forward FFT of v x rot,
 *                 V_c by the forcing FFT [verify] or by the RK4 kernel). The diagnostics compute div V from V_c
 *                 first and then transform a copy of V_c (in rhs2_c), so V_c is still valid afterwards.
 *   Arrays        complex: max(alloc_max, local complex size) bytes (the transposes copy alloc_max bytes of their
 *                 buffer D2H/H2D); real: isize0*isize1*NZ doubles (only read/written by the z-direction cuFFT).
 *   int limit     accfft_plan_gpu::alloc_max and the transpose counts are int: more than 2^31-1 bytes of FFT buffer
 *                 per rank is refused before anything is allocated (same check as fftlib/ns_fft_accfft.h).
 *   Plan          NS_ACCFFT_PLAN (unset: NS_FFTW_PLAN) = estimate | measure (default). Only ACCFFT_MEASURE makes
 *                 the library time the transpose methods (which_fast_method_gpu: 1, 2, 12, 13, and 3 with kway
 *                 for P a power of two > 7); otherwise method 2. NS_ACCFFT_TMETHOD = auto (default) | 1 | 12 |
 *                 13 | 2 | 3:<kway>:a | 3:<kway>:s overrides the method after planning (forward +m, backward -m),
 *                 as fftlib/ns_fft_accfft.h does for the CPU library. Rank 0 prints one line for scripts:
 *                   ACCFFT_GPU_PLAN decomp=slab c_dims=Px1 sel=measure|default|fixed method=.. kway=.. kway_async=.. measured=..
 *                 The plan time is printed separately and is not part of the step time.
 *   Timing        as heffte_multigpu: step = MPI_Wtime, max over ranks; phases with cudaEvents on the legacy default
 *                 stream. AccFFT issues all cuFFT calls, local-transpose kernels and cudaMemcpy on the default
 *                 stream, so the events bracket them; every execute is blocking (cudaEventSynchronize after each
 *                 cuFFT call, synchronous cudaMemcpy around the host MPI, cudaDeviceSynchronize at the end; it also
 *                 creates and destroys 4 cudaEvents per call). That host-side waiting is part of the FFT phase.
 *
 * Run: mpirun -np <P> ./ns_accfft_gpu NX NY NZ dt NSTEPS [verify|bench]
 *      (one GPU: mpirun --oversubscribe -np 4 ... shares it between the 4 ranks)
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <accfft_gpu.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include "common_mode.h"

using namespace std;

// Run mode / phase timing (see common_mode.h).
//   g_with_force = true  (verify): analytic forcing f every RHS (original behaviour)
//   g_with_force = false (bench) : f = 0; forcing fill and its 3 forward FFTs are skipped.
// Time scheme: classic RK4 in accumulated form (see kernel_rk4_stage); k is never stored.
static bool g_with_force = true;
static nsmode::GpuPhaseTimer g_timer;
using nsmode::PH_FFT; using nsmode::PH_SPEC; using nsmode::PH_PHYS; using nsmode::PH_FORCE;

typedef double             GReal;
typedef cufftDoubleComplex GCplx;

static int    NX, NY, NZ, NT_RUN;
static double LX, LY, LZ, DX, DY, DZ, TAU;

__device__ __constant__ int    d_NX, d_NY, d_NZ;
__device__ __constant__ double d_DX, d_DY, d_DZ;

constexpr int BLOCK = 256;

#define CUDA_CHECK(e) do { cudaError_t _e=(e); if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); exit(1);} } while(0)

// Error before any collective work that all ranks detect identically: rank 0 prints, all ranks leave cleanly.
static void fail_all(int rank, const std::string& msg) {
    if (rank == 0) { fprintf(stderr, "Error: %s\n", msg.c_str()); fflush(stderr); }
    MPI_Finalize();
    exit(1);
}

// ---- Analytical solution ----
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
__host__ __device__ double func_f1(double x,double y,double z,double t){return func_dV1_dt(x,y,z,t)-func_laplace_V1(x,y,z,t)-func_vcr1(x,y,z,t)+func_grad_p1(x,y,z,t);}
__host__ __device__ double func_f2(double x,double y,double z,double t){return func_dV2_dt(x,y,z,t)-func_laplace_V2(x,y,z,t)-func_vcr2(x,y,z,t)+func_grad_p2(x,y,z,t);}
__host__ __device__ double func_f3(double x,double y,double z,double t){return func_dV3_dt(x,y,z,t)-func_laplace_V3(x,y,z,t)-func_vcr3(x,y,z,t)+func_grad_p3(x,y,z,t);}

// ---- Index helpers (AccFFT layout: [s0][s1][s2], the last index fastest) ----
// Real space: s1 = isize1, s2 = NZ; spectral space: s1 = osize1, s2 = osize2.
static __device__ __forceinline__ void split3(long long idx, int s1, int s2, int& i, int& j, int& k){
    k=(int)(idx%s2); long long r=idx/s2; j=(int)(r%s1); i=(int)(r/s1);
}
// Wavenumbers as in NavierStokes_periodic_accfft.cpp: x and y folded with the Nyquist plane set to 0
// (even N; an odd N has no Nyquist plane), z = 0..NZ/2 (r2c dimension, not folded).
static __device__ __forceinline__ double kx_of(int gi){ if(!(d_NX&1) && gi==d_NX/2) return 0.; return gi<=d_NX/2?(double)gi:(double)(gi-d_NX); }
static __device__ __forceinline__ double ky_of(int gj){ if(!(d_NY&1) && gj==d_NY/2) return 0.; return gj<=d_NY/2?(double)gj:(double)(gj-d_NY); }
static __device__ __forceinline__ double kz_of(int gk){ return (double)gk; }

// ---- CUDA kernels ----
// Real-space kernels: lo0/lo1 = istart0/istart1, s1 = isize1, s2 = NZ.
__global__ void kernel_fill_velocity(GReal* V1,GReal* V2,GReal* V3,int lo0,int lo1,int s1,int s2,long long n){
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    int i,j,k; split3(idx,s1,s2,i,j,k);
    double x=(i+lo0)*d_DX,y=(j+lo1)*d_DY,z=k*d_DZ;
    V1[idx]=func_V1(x,y,z,0.);V2[idx]=func_V2(x,y,z,0.);V3[idx]=func_V3(x,y,z,0.);}
__global__ void kernel_fill_forcing(GReal* W1,GReal* W2,GReal* W3,int lo0,int lo1,int s1,int s2,long long n,double t){
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    int i,j,k; split3(idx,s1,s2,i,j,k);
    double x=(i+lo0)*d_DX,y=(j+lo1)*d_DY,z=k*d_DZ;
    W1[idx]=func_f1(x,y,z,t);W2[idx]=func_f2(x,y,z,t);W3[idx]=func_f3(x,y,z,t);}
// AccFFT c2r gives N x the physical values: scale both factors by 1/N (as the CPU AccFFT solver), then V x rot.
__global__ void kernel_cross_product(const GReal* V1,const GReal* V2,const GReal* V3,GReal* R1,GReal* R2,GReal* R3,double inv_n,long long n){
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    double v1=V1[idx]*inv_n,v2=V2[idx]*inv_n,v3=V3[idx]*inv_n,w1=R1[idx]*inv_n,w2=R2[idx]*inv_n,w3=R3[idx]*inv_n;
    R1[idx]=v2*w3-v3*w2;R2[idx]=v3*w1-v1*w3;R3[idx]=v1*w2-v2*w1;}
__global__ void kernel_error_sq(const GReal* V1,const GReal* V2,const GReal* V3,GReal* err,int lo0,int lo1,int s1,int s2,long long n,double t,double inv_n){
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    int i,j,k; split3(idx,s1,s2,i,j,k);
    double x=(i+lo0)*d_DX,y=(j+lo1)*d_DY,z=k*d_DZ;
    double d1=V1[idx]*inv_n-func_V1(x,y,z,t),d2=V2[idx]*inv_n-func_V2(x,y,z,t),d3=V3[idx]*inv_n-func_V3(x,y,z,t);
    err[idx]=d1*d1+d2*d2+d3*d3;}
// |v|^2 per point (bench-mode kinetic-energy diagnostic)
__global__ void kernel_energy_sq(const GReal* V1,const GReal* V2,const GReal* V3,GReal* out,double inv_n,long long n){
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    double v1=V1[idx]*inv_n,v2=V2[idx]*inv_n,v3=V3[idx]*inv_n;out[idx]=v1*v1+v2*v2+v3*v3;}

// Spectral kernels: lo = ostart, s1 = osize1, s2 = osize2.
// Kernel A: rot = ik × V and rhs = -k² V in one pass
__global__ void kernel_rot_and_viscous(const GCplx* V1, const GCplx* V2, const GCplx* V3,
    GCplx* R1, GCplx* R2, GCplx* R3, GCplx* H1, GCplx* H2, GCplx* H3,
    int lo0, int lo1, int lo2, int s1, int s2, long long n)
{
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=n)return;
    int i,j,k; split3(idx,s1,s2,i,j,k);
    double kx=kx_of(i+lo0),ky=ky_of(j+lo1),kz=kz_of(k+lo2);
    double k2=kx*kx+ky*ky+kz*kz;
    GCplx v1=V1[idx],v2=V2[idx],v3=V3[idx];
    R1[idx].x=-(ky*v3.y-kz*v2.y); R1[idx].y=ky*v3.x-kz*v2.x;
    R2[idx].x=-(kz*v1.y-kx*v3.y); R2[idx].y=kz*v1.x-kx*v3.x;
    R3[idx].x=-(kx*v2.y-ky*v1.y); R3[idx].y=kx*v2.x-ky*v1.x;
    H1[idx].x=-k2*v1.x; H1[idx].y=-k2*v1.y;
    H2[idx].x=-k2*v2.x; H2[idx].y=-k2*v2.y;
    H3[idx].x=-k2*v3.x; H3[idx].y=-k2*v3.y;
}

enum { ACC_INIT = 0, ACC_ADD = 1, ACC_KEEP = 2 };

// Kernel B: end of every RK4 stage (classic RK4, accumulated form), k in registers only.
// All spectral data are non-normalised DFTs.
//   k = P[ nl + (-k^2 V + f) ]     (f only in verify, aliases V; sum order as in heffte_multigpu)
//   ACC_INIT: acc = base + a_acc*k;  ACC_ADD: acc += a_acc*k;  ACC_KEEP: acc unchanged
//   V = base + a_v*k
// Stage 1: base=V_orig INIT tau/6, a_v=tau/2 | 2: V_orig ADD tau/3, tau/2 |
// Stage 3: V_orig ADD tau/3, tau | 4: base=acc KEEP, a_v=tau/6.  k²=0 is left unprojected.
__global__ void kernel_rk4_stage(GCplx* V1, GCplx* V2, GCplx* V3,
    const GCplx* b1, const GCplx* b2, const GCplx* b3,
    GCplx* acc1, GCplx* acc2, GCplx* acc3,
    const GCplx* nl1, const GCplx* nl2, const GCplx* nl3,
    const GCplx* h1, const GCplx* h2, const GCplx* h3,
    const GCplx* f1, const GCplx* f2, const GCplx* f3,
    double a_acc, double a_v, int acc_mode,
    int lo0, int lo1, int lo2, int s1, int s2, long long n)
{
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=n)return;
    int i,j,k; split3(idx,s1,s2,i,j,k);
    double kx=kx_of(i+lo0),ky=ky_of(j+lo1),kz=kz_of(k+lo2);
    double k2=kx*kx+ky*ky+kz*kz;
    double s1x=h1[idx].x, s1y=h1[idx].y, s2x=h2[idx].x, s2y=h2[idx].y, s3x=h3[idx].x, s3y=h3[idx].y;
    if(f1){ s1x+=f1[idx].x; s1y+=f1[idx].y; s2x+=f2[idx].x; s2y+=f2[idx].y; s3x+=f3[idx].x; s3y+=f3[idx].y; }
    double k1x=nl1[idx].x+s1x, k1y=nl1[idx].y+s1y;
    double k2x=nl2[idx].x+s2x, k2y=nl2[idx].y+s2y;
    double k3x=nl3[idx].x+s3x, k3y=nl3[idx].y+s3y;
    if(k2>=1e-10){
        double dr=-(kx*k1y+ky*k2y+kz*k3y), di=kx*k1x+ky*k2x+kz*k3x;
        double pr=dr/(-k2), pi=di/(-k2);
        k1x-=-kx*pi; k1y-=kx*pr;
        k2x-=-ky*pi; k2y-=ky*pr;
        k3x-=-kz*pi; k3y-=kz*pr;
    }
    GCplx c1=b1[idx],c2=b2[idx],c3=b3[idx];
    if(acc_mode==ACC_INIT){
        acc1[idx].x=c1.x+a_acc*k1x; acc1[idx].y=c1.y+a_acc*k1y;
        acc2[idx].x=c2.x+a_acc*k2x; acc2[idx].y=c2.y+a_acc*k2y;
        acc3[idx].x=c3.x+a_acc*k3x; acc3[idx].y=c3.y+a_acc*k3y;
    }else if(acc_mode==ACC_ADD){
        acc1[idx].x+=a_acc*k1x; acc1[idx].y+=a_acc*k1y;
        acc2[idx].x+=a_acc*k2x; acc2[idx].y+=a_acc*k2y;
        acc3[idx].x+=a_acc*k3x; acc3[idx].y+=a_acc*k3y;
    }
    V1[idx].x=c1.x+a_v*k1x; V1[idx].y=c1.y+a_v*k1y;
    V2[idx].x=c2.x+a_v*k2x; V2[idx].y=c2.y+a_v*k2y;
    V3[idx].x=c3.x+a_v*k3x; V3[idx].y=c3.y+a_v*k3y;
}

__global__ void kernel_make_div_free(GCplx* V1,GCplx* V2,GCplx* V3,int lo0,int lo1,int lo2,int s1,int s2,long long n){
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    int i,j,k; split3(idx,s1,s2,i,j,k);
    double kx=kx_of(i+lo0),ky=ky_of(j+lo1),kz=kz_of(k+lo2);
    double k2=kx*kx+ky*ky+kz*kz;if(k2<1e-10)return;
    double dr=-(kx*V1[idx].y+ky*V2[idx].y+kz*V3[idx].y),di=kx*V1[idx].x+ky*V2[idx].x+kz*V3[idx].x;
    double pr=dr/(-k2),pi=di/(-k2);
    V1[idx].x-=-kx*pi;V1[idx].y-=kx*pr;V2[idx].x-=-ky*pi;V2[idx].y-=ky*pr;V3[idx].x-=-kz*pi;V3[idx].y-=kz*pr;}
__global__ void kernel_div_abs(const GCplx* V1,const GCplx* V2,const GCplx* V3,GReal* out,int lo0,int lo1,int lo2,int s1,int s2,long long n){
    long long idx=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(idx>=n)return;
    int i,j,k; split3(idx,s1,s2,i,j,k);
    double kx=kx_of(i+lo0),ky=ky_of(j+lo1),kz=kz_of(k+lo2);
    double dr=-(kx*V1[idx].y+ky*V2[idx].y+kz*V3[idx].y),di=kx*V1[idx].x+ky*V2[idx].x+kz*V3[idx].x;
    out[idx]=sqrt(dr*dr+di*di);}

// ---- Local boxes (AccFFT isize/istart, osize/ostart) ----
struct BoxGPU{int lo[3],sz[3];long long n()const{return(long long)sz[0]*sz[1]*sz[2];}int grid(int b)const{long long g=(n()+b-1)/b;return (int)(g>0?g:1);}};

struct GPUArrays {
    GReal *V1_r, *V2_r, *V3_r;          // real velocity (N x physical after c2r); also holds the forcing f in verify mode
    GReal *rot1_r, *rot2_r, *rot3_r;    // real vorticity, overwritten by the cross product
    GCplx *V1_c, *V2_c, *V3_c;          // stage value (spectral)
    GCplx *rot1_c, *rot2_c, *rot3_c;    // vorticity; after the forward FFT: nl
    GCplx *rhs1_c, *rhs2_c, *rhs3_c;    // -k^2 V (viscous term)
    GCplx *orig1_c, *orig2_c, *orig3_c; // V^n
    GCplx *acc1_c, *acc2_c, *acc3_c;    // RK4 accumulator
    GReal *scratch;                     // diagnostics only; shares rhs1_c's memory when it fits
    GCplx *tmp_c;                       // diagnostics only: c2r input copy of V_c (rhs2_c's memory)
    bool scratch_own = false;
    size_t bytes_r = 0, bytes_c = 0;    // allocation size of one real / one complex array
};

static void* gmb(size_t bytes){ void* p=nullptr; CUDA_CHECK(cudaMalloc(&p, bytes)); return p; }

// Complex arrays: bc bytes (>= alloc_max: AccFFT's transposes copy alloc_max bytes of the buffer);
// real arrays: br bytes (isize0*isize1*NZ doubles).
static void alloc_arrays(GPUArrays& g, size_t br, size_t bc, long long nr, long long nc){
    g.bytes_r=br; g.bytes_c=bc;
    g.V1_r=(GReal*)gmb(br);   g.V2_r=(GReal*)gmb(br);   g.V3_r=(GReal*)gmb(br);
    g.rot1_r=(GReal*)gmb(br); g.rot2_r=(GReal*)gmb(br); g.rot3_r=(GReal*)gmb(br);
    GCplx** c[15]={&g.V1_c,&g.V2_c,&g.V3_c,&g.rot1_c,&g.rot2_c,&g.rot3_c,&g.rhs1_c,&g.rhs2_c,&g.rhs3_c,
                   &g.orig1_c,&g.orig2_c,&g.orig3_c,&g.acc1_c,&g.acc2_c,&g.acc3_c};
    for(int q=0;q<15;q++) *c[q]=(GCplx*)gmb(bc);
    // Zero everything once: the ACCFFT_MEASURE planning runs the transposes on V1_c before it holds data
    // (compute-sanitizer initcheck), and the transposes copy whole alloc_max buffers.
    GReal* r[6]={g.V1_r,g.V2_r,g.V3_r,g.rot1_r,g.rot2_r,g.rot3_r};
    for(int q=0;q<6;q++)  CUDA_CHECK(cudaMemset(r[q],0,br));
    for(int q=0;q<15;q++) CUDA_CHECK(cudaMemset(*c[q],0,bc));
    // Diagnostics run after the timed loop, when rhs is no longer needed: rhs1 as scratch for the
    // reductions if it holds max(nr,nc) doubles, otherwise a separate scratch; rhs2 as the c2r input copy.
    const size_t need=(size_t)std::max(std::max(nr,nc),1LL)*sizeof(GReal);
    if (bc >= need) g.scratch = (GReal*)g.rhs1_c;
    else { g.scratch=(GReal*)gmb(need); g.scratch_own = true; }
    g.tmp_c = g.rhs2_c;
}

static void free_arrays(GPUArrays& g){
    cudaFree(g.V1_r);   cudaFree(g.V2_r);   cudaFree(g.V3_r);
    cudaFree(g.rot1_r); cudaFree(g.rot2_r); cudaFree(g.rot3_r);
    cudaFree(g.V1_c);   cudaFree(g.V2_c);   cudaFree(g.V3_c);
    cudaFree(g.rot1_c); cudaFree(g.rot2_c); cudaFree(g.rot3_c);
    cudaFree(g.rhs1_c); cudaFree(g.rhs2_c); cudaFree(g.rhs3_c);
    cudaFree(g.orig1_c);cudaFree(g.orig2_c);cudaFree(g.orig3_c);
    cudaFree(g.acc1_c); cudaFree(g.acc2_c); cudaFree(g.acc3_c);
    if (g.scratch_own) cudaFree(g.scratch);
}

// AccFFT transforms (blocking; unnormalised both ways; c2r destroys its input)
static void acc_fwd(accfft_plan_gpu* p,GReal* r,GCplx* c){accfft_execute_r2c_gpu(p,r,reinterpret_cast<Complex*>(c));}
static void acc_bwd(accfft_plan_gpu* p,GCplx* c,GReal* r){accfft_execute_c2r_gpu(p,reinterpret_cast<Complex*>(c),r);}

// One RK4 stage (9 FFTs, +3 for the forcing in verify mode).
// V_c and rot_c are destroyed by their c2r and are not read again before they are rewritten:
// rot_c by the forward FFT of the cross product, V_c by the forcing FFT (verify) or by Kernel B.
static void rk4_stage(accfft_plan_gpu* p, GPUArrays& g, const BoxGPU& br, const BoxGPU& bc,
    double t, int stage, double inv_n)
{
    int gc=bc.grid(BLOCK), gr=br.grid(BLOCK);
    // 1. Kernel A: rot = ik × V, rhs = -k² V
    if (bc.n()>0)
    kernel_rot_and_viscous<<<gc,BLOCK>>>(g.V1_c,g.V2_c,g.V3_c, g.rot1_c,g.rot2_c,g.rot3_c,
        g.rhs1_c,g.rhs2_c,g.rhs3_c, bc.lo[0],bc.lo[1],bc.lo[2], bc.sz[1],bc.sz[2], bc.n());
    g_timer.mark(PH_SPEC);
    // 2. Inverse FFT: V, rot → real space (N x physical values; inputs destroyed)
    acc_bwd(p,g.V1_c,g.V1_r);     acc_bwd(p,g.V2_c,g.V2_r);     acc_bwd(p,g.V3_c,g.V3_r);
    acc_bwd(p,g.rot1_c,g.rot1_r); acc_bwd(p,g.rot2_c,g.rot2_r); acc_bwd(p,g.rot3_c,g.rot3_r);
    g_timer.mark(PH_FFT);
    // 3. 1/N scaling + cross product V × rot → rot_r
    if (br.n()>0)
    kernel_cross_product<<<gr,BLOCK>>>(g.V1_r,g.V2_r,g.V3_r, g.rot1_r,g.rot2_r,g.rot3_r, inv_n, br.n());
    g_timer.mark(PH_PHYS);
    // 4. Forward FFT: rot_r → rot_c (nl, unnormalised)
    acc_fwd(p,g.rot1_r,g.rot1_c); acc_fwd(p,g.rot2_r,g.rot2_c); acc_fwd(p,g.rot3_r,g.rot3_c);
    g_timer.mark(PH_FFT);
    // 5. Forcing [verify only]: fill the free V_r, forward FFT into V_c
    if (g_with_force) {
        if (br.n()>0)
        kernel_fill_forcing<<<gr,BLOCK>>>(g.V1_r,g.V2_r,g.V3_r, br.lo[0],br.lo[1], br.sz[1],br.sz[2], br.n(), t);
        acc_fwd(p,g.V1_r,g.V1_c); acc_fwd(p,g.V2_r,g.V2_c); acc_fwd(p,g.V3_r,g.V3_c);
        g_timer.mark(PH_FORCE);
    }
    // 6. Kernel B: sum + projection + RK4 update → V_c (next stage value)
    const GCplx *b1=g.orig1_c, *b2=g.orig2_c, *b3=g.orig3_c;
    double a_acc=0., a_v=0.; int acc_mode=ACC_ADD;
    switch (stage) {
        case 1:  acc_mode=ACC_INIT; a_acc=TAU/6.; a_v=0.5*TAU; break;
        case 2:                     a_acc=TAU/3.; a_v=0.5*TAU; break;
        case 3:                     a_acc=TAU/3.; a_v=TAU;     break;
        default: acc_mode=ACC_KEEP;               a_v=TAU/6.;
                 b1=g.acc1_c; b2=g.acc2_c; b3=g.acc3_c;        break;
    }
    if (bc.n()>0)
    kernel_rk4_stage<<<gc,BLOCK>>>(g.V1_c,g.V2_c,g.V3_c, b1,b2,b3, g.acc1_c,g.acc2_c,g.acc3_c,
        g.rot1_c,g.rot2_c,g.rot3_c, g.rhs1_c,g.rhs2_c,g.rhs3_c,
        g_with_force ? g.V1_c : nullptr, g_with_force ? g.V2_c : nullptr, g_with_force ? g.V3_c : nullptr,
        a_acc, a_v, acc_mode, bc.lo[0],bc.lo[1],bc.lo[2], bc.sz[1],bc.sz[2], bc.n());
    g_timer.mark(PH_SPEC);
}

// RK4 time step (spectral space, non-normalized convention)
static void rk4_step(accfft_plan_gpu* p, GPUArrays& g, const BoxGPU& br, const BoxGPU& bc, double t, double inv_n)
{
    size_t nb=(size_t)bc.n()*sizeof(GCplx);
    CUDA_CHECK(cudaMemcpy(g.orig1_c,g.V1_c,nb,cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(g.orig2_c,g.V2_c,nb,cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(g.orig3_c,g.V3_c,nb,cudaMemcpyDeviceToDevice));
    g_timer.mark(PH_SPEC);
    rk4_stage(p,g,br,bc,t,         1,inv_n);
    rk4_stage(p,g,br,bc,t+0.5*TAU, 2,inv_n);
    rk4_stage(p,g,br,bc,t+0.5*TAU, 3,inv_n);
    rk4_stage(p,g,br,bc,t+TAU,     4,inv_n);
}

// Diagnostics (not timed). div V is taken from V_c first; the c2r then runs on a copy of V_c (tmp_c),
// because accfft_execute_c2r_gpu destroys its input, so V_c stays valid.
static pair<double,double> compute_diagnostics(accfft_plan_gpu* p,GPUArrays& g,const BoxGPU& br,const BoxGPU& bc,double t,bool verify,double inv_n){
    int gc=bc.grid(BLOCK),gr=br.grid(BLOCK);
    thrust::device_ptr<double> sp(g.scratch);
    double ld=0.,gd=0.,le=0.,ge=0.;
    if (bc.n()>0) {
        kernel_div_abs<<<gc,BLOCK>>>(g.V1_c,g.V2_c,g.V3_c,g.scratch,bc.lo[0],bc.lo[1],bc.lo[2],bc.sz[1],bc.sz[2],bc.n());
        ld=thrust::reduce(thrust::device,sp,sp+bc.n(),0.,thrust::maximum<double>());
    }
    MPI_Reduce(&ld,&gd,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    GCplx* Vc[3]={g.V1_c,g.V2_c,g.V3_c}; GReal* Vr[3]={g.V1_r,g.V2_r,g.V3_r};
    for(int c=0;c<3;c++){
        if (bc.n()>0) CUDA_CHECK(cudaMemcpy(g.tmp_c,Vc[c],(size_t)bc.n()*sizeof(GCplx),cudaMemcpyDeviceToDevice));
        acc_bwd(p,g.tmp_c,Vr[c]);
    }
    if (br.n()>0) {
        if(verify) kernel_error_sq<<<gr,BLOCK>>>(g.V1_r,g.V2_r,g.V3_r,g.scratch,br.lo[0],br.lo[1],br.sz[1],br.sz[2],br.n(),t,inv_n);
        else       kernel_energy_sq<<<gr,BLOCK>>>(g.V1_r,g.V2_r,g.V3_r,g.scratch,inv_n,br.n());
        le=thrust::reduce(thrust::device,sp,sp+br.n());
    }
    MPI_Reduce(&le,&ge,1,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
    CUDA_CHECK(cudaGetLastError());
    // V_c is a non-normalised DFT (= N x normalised coefficient): divide by N so max|div V| is comparable
    return{verify?sqrt(ge*DX*DY*DZ):0.5*ge,gd*inv_n};}

// ---- AccFFT transpose method (NS_ACCFFT_TMETHOD), see the header comment and fftlib/ns_fft_accfft.h ----
// par::Mpi_Alltoallv_dense (method 3): assert((np_new / kway) * kway == np_new), p = c * kway^n with c < kway
static bool kway_splits(int np, int k) {
    if (k < 2) return false;
    for (int q = np; q > 1;) { int kk = std::min(k, q); if (q % kk) return false; q /= kk; }
    return true;
}
// false = auto (the library's choice); invalid values end the run on all ranks
static bool tmethod_from_env(int nprocs, int rank, int& m, int& k, int& a) {
    const char* s = std::getenv("NS_ACCFFT_TMETHOD");
    if (!s || !*s || !std::strcmp(s, "auto")) return false;
    m = 0; k = 0; a = 1;
    char c = 0; int n1 = 0, kk = 0;
    if      (!std::strcmp(s, "1")  || !std::strcmp(s, "m1"))  m = 1;
    else if (!std::strcmp(s, "12") || !std::strcmp(s, "m12")) m = 12;
    else if (!std::strcmp(s, "13") || !std::strcmp(s, "m13")) m = 13;
    else if (!std::strcmp(s, "2")  || !std::strcmp(s, "m2"))  m = 2;
    else if ((std::sscanf(s, "3:%d:%c%n", &kk, &c, &n1) == 2 && s[n1] == 0) ||
             (std::sscanf(s, "m3k%d%c%n", &kk, &c, &n1) == 2 && s[n1] == 0)) {
        if (c == 'a' || c == 's') { m = 3; k = kk; a = (c == 'a'); }
    }
    if (!m) fail_all(rank, std::string("NS_ACCFFT_TMETHOD=") + s +
                     " (auto | 1 | 12 | 13 | 2 | 3:<kway>:a | 3:<kway>:s, or m1 m12 m13 m2 m3k<kway>a m3k<kway>s)");
    if (m == 3 && !kway_splits(nprocs, k)) {
        char b[200]; snprintf(b, sizeof b, "NS_ACCFFT_TMETHOD=%s: kway=%d does not split %d ranks (p = c * kway^n, c < kway)", s, k, nprocs);
        fail_all(rank, b);
    }
    // kway / kway_async as which_fast_method_gpu sets them for the other methods
    if (m == 1 || m == 12 || m == 13) { k = nprocs; a = 1; }
    if (m == 2) { k = 2; a = 0; }
    return true;
}
// forward plans +m, backward plans -m (src/accfft_gpu.cpp: T_plan_2i->method = -T_plan_2->method;
// T_plan_x / T_plan_xi copy T_plan_2 the same way)
static void set_tmethod(accfft_plan_gpu* p, int m, int k, int a) {
    T_Plan_gpu<double>* fw[] = { p->T_plan_1, p->T_plan_2, p->T_plan_x };
    T_Plan_gpu<double>* bw[] = { p->T_plan_1i, p->T_plan_2i, p->T_plan_xi };
    for (T_Plan_gpu<double>* t : fw) if (t) { t->method =  m; t->kway = k; t->kway_async = (a != 0); }
    for (T_Plan_gpu<double>* t : bw) if (t) { t->method = -m; t->kway = k; t->kway_async = (a != 0); }
}
// Candidate labels of which_fast_method_gpu's pwhich_f_time (src/transpose_gpu.cpp): key nprocs = method 1,
// 2 = method 2, nprocs+2 = 12, nprocs+3 = 13, any other key = method 3 with that kway (the library pushes the
// async and the sync kway timings with the same positive key). With 2 ranks methods 1 and 2 share key 2.
static std::string cand_label(int key, int np) {
    if (np == 2 && key == 2) return "m1|m2";
    if (key == np) return "m1";
    if (key == 2) return "m2";
    if (key == np + 2) return "m12";
    if (key == np + 3) return "m13";
    return "m3k" + std::to_string(key);
}

// ============================================================
// Main
// ============================================================
int main(int argc, char** argv) {
    MPI_Init(&argc,&argv);
    int rank,nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);

    if (argc < 6) {
        if (rank==0) fprintf(stderr,"Usage: %s %s\n",argv[0],nsmode::usage_tail(false));
        MPI_Finalize(); return 1;
    }
    nsmode::RunArgs rargs;
    {
        std::string perr;
        if (!nsmode::parse_tail_args(argc, argv, 6, /*allow_threads=*/false, rargs, perr))
            fail_all(rank, perr + "\nUsage: " + argv[0] + " " + nsmode::usage_tail(false));
    }
    const nsmode::RunMode mode = rargs.mode;
    g_with_force = (mode == nsmode::MODE_VERIFY);
    NX=atoi(argv[1]); NY=atoi(argv[2]); NZ=atoi(argv[3]);
    TAU=atof(argv[4]); NT_RUN=atoi(argv[5]);
    if (NX<2 || NY<2 || NZ<2 || NT_RUN<1) fail_all(rank, "NX, NY, NZ must be >= 2 and NSTEPS >= 1");
    LX=LY=LZ=2.0*M_PI; DX=LX/NX; DY=LY/NY; DZ=LZ/NZ;
    const double inv_n = 1.0/((double)NX*NY*NZ);
    if (rank==0) printf("Grid: %d x %d x %d, dt=%.2e, steps=%d\n",NX,NY,NZ,TAU,NT_RUN);

    // ---- Settings that every rank reads from the environment: check them before any GPU work ----
    {
        const char* d = std::getenv("NS_DECOMP");
        if (d && *d && std::strcmp(d,"auto") && std::strcmp(d,"slab"))
            fail_all(rank, std::string("NS_DECOMP=") + d + " (AccFFT GPU solver: slab only; unset, auto or slab)");
    }
    const char* pvar = std::getenv("NS_ACCFFT_PLAN") && *std::getenv("NS_ACCFFT_PLAN") ? "NS_ACCFFT_PLAN" : "NS_FFTW_PLAN";
    const int rigor = nsmode::plan_rigor_from_env(nsmode::PLAN_MEASURE, pvar);
    if (rigor != nsmode::PLAN_ESTIMATE && rigor != nsmode::PLAN_MEASURE)
        fail_all(rank, std::string(pvar) + "=" + std::getenv(pvar) + " (AccFFT GPU: estimate | measure)");
    const unsigned acc_flags = (rigor == nsmode::PLAN_MEASURE) ? ACCFFT_MEASURE : ACCFFT_ESTIMATE;
    int tm = 0, tk = 0, ta = 0;
    const bool tfixed = tmethod_from_env(nprocs, rank, tm, tk, ta);

    // ---- Slab decomposition and AccFFT local sizes (arithmetic only: nothing is allocated yet) ----
    if (nprocs > std::min(NX, NY)) {
        char b[200]; snprintf(b, sizeof b, "slab needs nprocs <= min(NX, NY) = %d, got %d (AccFFT GPU solver: slab only)",
                              std::min(NX, NY), nprocs);
        fail_all(rank, b);
    }
    int c_dims[2] = { nprocs, 1 };
    MPI_Comm c_comm;
    accfft_create_comm(MPI_COMM_WORLD, c_dims, &c_comm);
    int n[3] = { NX, NY, NZ };
    int isize[3], istart[3], osize[3], ostart[3];
    const int alloc_max = accfft_local_size_dft_r2c_gpu(n, isize, istart, osize, ostart, c_comm);
    const long long nr = (long long)isize[0] * isize[1] * NZ;
    const long long nc = (long long)osize[0] * osize[1] * osize[2];
    // AccFFT keeps buffer byte counts (alloc_max, the transpose counts and offsets) in int: more than
    // 2^31-1 bytes of FFT buffer per rank overflows (a library limit). Refuse before any allocation.
    {
        const long long avg_bytes = (long long)NX * NY * (NZ / 2 + 1) * (long long)sizeof(GCplx) / nprocs;
        int bad_local = (avg_bytes >= 2147483647LL || (long long)alloc_max < nc * (long long)sizeof(GCplx)) ? 1 : 0, bad = 0;
        MPI_Allreduce(&bad_local, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (bad) {
            char b[300];
            snprintf(b, sizeof b, "AccFFT stores buffer sizes in int; this grid needs about %lld MB of FFT buffer per rank "
                     "(limit 2048 MB). Use more MPI ranks. (AccFFT int limit)", avg_bytes / 1048576LL);
            MPI_Comm_free(&c_comm);
            fail_all(rank, b);
        }
    }

    // ---- GPU assignment: node-local rank modulo the visible GPUs ----
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node_comm);
    int local_rank, local_size;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_size(node_comm, &local_size);
    MPI_Comm_free(&node_comm);
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    const int dev = local_rank % ndev;
    // Bind to the GPU BEFORE any cudaMemcpyToSymbol: it writes the current device's constant memory.
    CUDA_CHECK(cudaSetDevice(dev));
    CUDA_CHECK(cudaMemcpyToSymbol(d_NX,&NX,sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_NY,&NY,sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_NZ,&NZ,sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_DX,&DX,sizeof(double)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_DY,&DY,sizeof(double)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_DZ,&DZ,sizeof(double)));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const int shared_gpu_local = (local_size > ndev) ? 1 : 0;
    int shared_gpu = 0;
    MPI_Allreduce(&shared_gpu_local, &shared_gpu, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (rank==0) {
        cout << "============================================================\n";
        cout << "  Navier-Stokes — AccFFT GPU (slab), one MPI rank per GPU\n";
        cout << "============================================================\n";
        cout << "Total MPI ranks: " << nprocs << "  GPUs per node: " << std::min(local_size, ndev)
             << "  (ranks on node 0: " << local_size << ", visible GPUs: " << ndev << ")\n";
        cout << "Run mode: " << nsmode::mode_name(mode)
             << (mode == nsmode::MODE_BENCH ? "  (f = 0, 36 FFT/step)" : "  (analytic f, 48 FFT/step)") << "\n";
    }
    {   // one line per rank, in rank order
        char line[512], host[MPI_MAX_PROCESSOR_NAME] = {0}; int hl = 0;
        MPI_Get_processor_name(host, &hl);
        char bus[32] = {0}; cudaDeviceGetPCIBusId(bus, sizeof bus, dev);
        int crank = 0; MPI_Comm_rank(c_comm, &crank);
        snprintf(line, sizeof line, "  Rank %d (node %s, local rank %d, AccFFT c_comm rank %d) -> GPU %d of %d (%s, %s)",
                 rank, host, local_rank, crank, dev, ndev, prop.name, bus);
        std::vector<char> all(rank == 0 ? (size_t)nprocs * sizeof line : 1);
        MPI_Gather(line, sizeof line, MPI_CHAR, all.data(), sizeof line, MPI_CHAR, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            for (int r = 0; r < nprocs; ++r) cout << &all[(size_t)r * sizeof line] << "\n";
            if (shared_gpu) cout << "  (more ranks than GPUs on a node: GPUs are shared; AccFFT GPU needs no CUDA-aware MPI)\n";
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank==0) cout << "============================================================\n";

    {
    char grid[64]; snprintf(grid, sizeof grid, "%dx%d (c_dims)", c_dims[0], c_dims[1]);
    if (rank == 0) {
        nsmode::print_decomp(nsmode::DECOMP_SLAB, grid);
        printf("Real space local:     [%d+%d] x [%d+%d] x [0+%d]   (rank 0; [isize0][isize1][NZ], z fastest)\n",
               istart[0], isize[0], istart[1], isize[1], NZ);
        printf("Spectral space local: [%d+%d] x [%d+%d] x [%d+%d]   (rank 0; [osize0][osize1][osize2], z fastest, r2c along z)\n",
               ostart[0], osize[0], ostart[1], osize[1], ostart[2], osize[2]);
        fflush(stdout);
    }
    BoxGPU br, bc;
    for (int d = 0; d < 3; d++) { br.lo[d] = istart[d]; br.sz[d] = isize[d]; bc.lo[d] = ostart[d]; bc.sz[d] = osize[d]; }
    br.lo[2] = 0; br.sz[2] = NZ;
    const size_t bytes_r = (size_t)std::max(nr, 1LL) * sizeof(GReal);
    const size_t bytes_c = std::max((size_t)alloc_max, (size_t)std::max(nc, 1LL) * sizeof(GCplx));
    GPUArrays g; alloc_arrays(g, bytes_r, bytes_c, nr, nc);

    // ---- Plan (one plan for all transforms; the plan time is not part of the step time) ----
    if (rank == 0) {
        printf("AccFFT GPU planner flag: ACCFFT_%s (%s)\n", nsmode::plan_rigor_name(rigor), pvar);
        printf("Creating AccFFT GPU plan...\n"); fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double tp = MPI_Wtime();
    accfft_plan_gpu* plan = accfft_plan_dft_3d_r2c_gpu(n, g.V1_r, (double*)g.V1_c, c_comm, acc_flags);
    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    tp = MPI_Wtime() - tp;
    {   // the library returns NULL on a cuFFT plan error and does not check its cudaMalloc of the Mem_Mgr buffers
        cudaError_t e = cudaGetLastError();
        int bad_local = (plan == nullptr || e != cudaSuccess) ? 1 : 0, bad = 0;
        if (bad_local) fprintf(stderr, "Error: rank %d: AccFFT GPU plan creation failed (%s; %s)\n", rank,
                               plan ? "plan created" : "plan is NULL (cuFFT plan error)", cudaGetErrorString(e));
        MPI_Allreduce(&bad_local, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (bad) MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (rank == 0) printf("AccFFT GPU plan time: %.4f s\n", tp);
    {
        T_Plan_gpu<double>* t = plan->T_plan_2;            // slab: the measured forward plan
        std::string meas;
        if (acc_flags == ACCFFT_MEASURE && t->pwhich_f_time) {   // max over ranks, sorted by time (library)
            for (const auto& e : *t->pwhich_f_time) {
                char b[64]; snprintf(b, sizeof b, "%s%s:%.3e", meas.empty() ? "" : ";", cand_label(e.first, nprocs).c_str(), e.second);
                meas += b;
            }
        }
        if (tfixed) set_tmethod(plan, tm, tk, ta);
        const char* sel = tfixed ? "fixed" : (acc_flags == ACCFFT_MEASURE ? "measure" : "default");
        if (rank == 0) {
            printf("ACCFFT_GPU_PLAN decomp=slab c_dims=%dx%d sel=%s method=%d kway=%d kway_async=%d measured=%s\n",
                   c_dims[0], c_dims[1], sel, t->method, t->kway, t->kway_async ? 1 : 0, meas.empty() ? "-" : meas.c_str());
            printf("  (backward plan: method=%d; transposes per FFT: %d%s)\n", plan->T_plan_2i->method, nprocs > 1 ? 1 : 0,
                   nprocs > 1 ? ", through host memory" : ", none on one rank");
            fflush(stdout);
        }
    }
    {   // Memory report (per rank, max over ranks)
        const double GB=1024.*1024.*1024.;
        size_t mf=0, mt=0; CUDA_CHECK(cudaMemGetInfo(&mf,&mt));
        Mem_Mgr_gpu<double>* mm = plan->Mem_mgr;
        const double am = (double)mm->alloc_local;
        double in[5]={ (double)g.bytes_c, (double)g.bytes_r, 3.*am, 2.*am, (double)(mt-mf) }, mx[5];
        MPI_Allreduce(in,mx,5,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        int pin[2] = { mm->PINNED ? 1 : 0, mm->PINNED ? 0 : 1 }, pins[2];
        MPI_Allreduce(pin,pins,2,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
        if (rank==0) {
            printf("Memory report (per GPU, max over ranks):\n");
            printf("  Full-size arrays: 15 complex of %.3f GB, 6 real of %.3f GB%s\n", mx[0]/GB, mx[1]/GB,
                   g.scratch_own ? " (+ separate diagnostics scratch)" : "");
            printf("  AccFFT internal buffers (Mem_Mgr, alloc_max = %d B): device 3 x alloc_max = %.3f GB, host 2 x alloc_max = %.3f GB (%s)\n",
                   alloc_max, mx[2]/GB, mx[3]/GB, pins[1] == 0 ? "pinned" : pins[0] == 0 ? "pageable" : "mixed pinned/pageable");
            printf("  GPU memory in use (max over ranks, cudaMemGetInfo): %.3f GB of %.3f GB\n", mx[4]/GB, mt/GB);
            if (shared_gpu) printf("  (GPUs shared by several ranks: cudaMemGetInfo counts all processes on the GPU)\n");
            fflush(stdout);
        }
    }

    kernel_fill_velocity<<<br.grid(BLOCK),BLOCK>>>(g.V1_r,g.V2_r,g.V3_r,br.lo[0],br.lo[1],br.sz[1],br.sz[2],nr);
    acc_fwd(plan,g.V1_r,g.V1_c); acc_fwd(plan,g.V2_r,g.V2_c); acc_fwd(plan,g.V3_r,g.V3_c);
    if (nc > 0)
    kernel_make_div_free<<<bc.grid(BLOCK),BLOCK>>>(g.V1_c,g.V2_c,g.V3_c,bc.lo[0],bc.lo[1],bc.lo[2],bc.sz[1],bc.sz[2],nc);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    g_timer.init();
    double t_wall=0.;
    for(int it=0;it<NT_RUN;++it){
        double tc=it*TAU;
        double t0=MPI_Wtime();
        g_timer.start();
        rk4_step(plan,g,br,bc,tc,inv_n);
        CUDA_CHECK(cudaDeviceSynchronize());
        g_timer.collect();
        double dt=MPI_Wtime()-t0,dtmax;
        MPI_Allreduce(&dt,&dtmax,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        t_wall+=dtmax;
    }
    CUDA_CHECK(cudaGetLastError());
    double phase_max[nsmode::PH_COUNT];
    nsmode::reduce_phases_max(g_timer.acc, phase_max);
    g_timer.destroy();
    {   // diagnostics (not timed)
        double t_final=NT_RUN*TAU;
        const bool verify=(mode==nsmode::MODE_VERIFY);
        auto [e,d]=compute_diagnostics(plan,g,br,bc,t_final,verify,inv_n);
        if(rank==0){
            if(verify)
                cout<<"  L2 error (t="<<fixed<<setprecision(6)<<t_final<<"): "
                    <<scientific<<setprecision(4)<<e<<"\n";
            else
                cout<<"  Kinetic energy 0.5*sum|v|^2 (t="<<fixed<<setprecision(6)<<t_final<<"): "
                    <<scientific<<setprecision(10)<<e<<"\n";
            cout<<"  max|div V| (t="<<fixed<<setprecision(6)<<t_final<<"): "
                <<scientific<<setprecision(4)<<d<<"\n";
        }
    }
    if(rank==0){cout<<"============================================================\n"
                    <<"  Total steps:     "<<NT_RUN<<"\n"
                    <<"  Total wall time: "<<fixed<<setprecision(4)<<t_wall<<" s\n"
                    <<"  Avg per step:    "<<t_wall/NT_RUN<<" s\n"<<flush;
                nsmode::print_phase_summary(phase_max,t_wall,NT_RUN,mode);
                cout<<"============================================================\n";}
    accfft_destroy_plan_gpu(plan);
    free_arrays(g);
    }
    MPI_Comm_free(&c_comm);
    MPI_Finalize();
    return 0;
}
