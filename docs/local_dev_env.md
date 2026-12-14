# 本地开发环境（笔记本）：cuFFTMp 求解器

记录时间：2026-12-14/15。笔记本只用来编译、运行和调试 cuFFTMp 求解器（`NavierStokes_periodic_cufftmp_multinode.cu`），
**1 个进程、1 张卡**。多卡、多节点运行和所有性能测量都在超算上做（见 `docs/cluster_runbook.md`）。
笔记本上的计时数据不代表超算性能。

## 版本

| 项目 | 值 |
|---|---|
| 系统 | Ubuntu 22.04.5 LTS，x86_64，内核 6.8.0-149-generic |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU，计算能力 8.6（sm_86），4 GB（桌面占用后约 3.4 GB 可用）；双精度很慢 |
| 驱动 | 535.230.02（最高支持 CUDA 12.2） |
| CUDA 工具包 | 12.5.82，在 `~/opt/cuda-12.5`（`/usr/bin` 里的系统 `nvcc` 是 11.5，不要用） |
| NVIDIA HPC SDK | **没有安装** |
| cuFFTMp | 11.4.0.6，独立包 `libcufftmp-linux-x86_64-11.4.0.6_cuda12-archive`，解压到 `~/opt/libcufftmp-linux-x86_64-11.4.0.6_cuda12-archive`（编译时用的是 NVSHMEM 3.1.7，要求 NVSHMEM ≥ 3.1.7） |
| NVSHMEM | 3.2.5，独立包 `libnvshmem-linux-x86_64-3.2.5_cuda12-archive`，解压到 `~/opt/libnvshmem-linux-x86_64-3.2.5_cuda12-archive`（用 CUDA 12.8 编译；运行时报告 "CUDA Driver 12020"） |
| MPI | Open MPI 4.1.2（Ubuntu 软件包；与 NVSHMEM 的 `nvshmem_bootstrap_mpi.so` 所需的 `libmpi.so.40` 一致） |
| 主机编译器 | gcc 11.4.0 |
| CPU 对照求解器 | FFTW 3.3.10，自行编译，`--enable-mpi --enable-openmp`（Ubuntu 自带的 FFTW 3.3.8 没有 `fftw_planner_nthreads`） |
| Python | matplotlib 3.9.3（`scripts/gpu_cfl/gpu_cfl_parse.py` 用） |

超算上用的是 NVHPC 24.7：cuFFTMp 11.2.6（`math_libs/12.5`）、NVSHMEM 3.0.6（`comm_libs/12.5/nvshmem`）、HPC-X 2.19。
这两个版本没有单独的下载包（NVIDIA 的 redist 目录从 cuFFTMp 11.4.0 和 NVSHMEM 3.1.7 开始），所以笔记本上用的是能下载到的最老的一对。
求解器用到的 cuFFTMp API 在两个版本里相同。

下载地址（sha256 已与 NVIDIA 的 `redistrib_*.json` 核对）：
```
https://developer.download.nvidia.com/compute/cufftmp/redist/libcufftmp/linux-x86_64/libcufftmp-linux-x86_64-11.4.0.6_cuda12-archive.tar.xz
  sha256 6a0597e10e698ab46ea9a607efe06f681ba6e2bf0d8eddd8a72a09c18a8f7253
https://developer.download.nvidia.com/compute/nvshmem/redist/libnvshmem/linux-x86_64/libnvshmem-linux-x86_64-3.2.5_cuda12-archive.tar.xz
  sha256 07e484139a0ddddf6b62b757f9ea32ad6caf128acfa83c8e137a5512f0c97875
```
两个包都原样解压在 `~/opt` 下，没有往系统目录里安装任何东西。

## 环境变量和编译

```bash
export NV=$HOME/opt/libnvshmem-linux-x86_64-3.2.5_cuda12-archive
export CM=$HOME/opt/libcufftmp-linux-x86_64-11.4.0.6_cuda12-archive
export MPIDIR=/usr/lib/x86_64-linux-gnu/openmpi
export PATH=$HOME/opt/cuda-12.5/bin:$PATH
export LD_LIBRARY_PATH=$NV/lib:$CM/lib:$HOME/opt/cuda-12.5/lib64:$LD_LIBRARY_PATH
# 本机的 NVSHMEM 运行设置（原因见下面的"环境检查结论"）
export NVSHMEM_BOOTSTRAP=MPI NVSHMEM_REMOTE_TRANSPORT=none NVSHMEM_DISABLE_CUDA_VMM=1

nvcc -O3 -std=c++17 -arch=sm_86 NavierStokes_periodic_cufftmp_multinode.cu \
     -I$CM/include -I$NV/include -I$MPIDIR/include -L$CM/lib -L$NV/lib -L$MPIDIR/lib \
     -lcufftMp -lnvshmem_host -lmpi -lm -Xlinker -rpath,$CM/lib -Xlinker -rpath,$NV/lib -o ns_cufftmp_cfl
mpirun -n 1 ./ns_cufftmp_cfl 64 64 64 5e-5 10 verify        # L2 error 6.0041e-10
```
超算上的编译只差 `-arch=sm_80` 和 NVHPC 的路径（`scripts/gpu_cfl/build_cufftmp_cfl.sh`）。

## 环境检查结论（A 节）

1. **官方 cuFFTMp 示例**（NVIDIA CUDALibrarySamples 的 `cuFFTMp/samples`，提交 4fc267c，按示例自己的链接参数编译，sm_86），
   1 个进程，`NVSHMEM_REMOTE_TRANSPORT=none`（示例 README 对没有 InfiniBand 的机器的建议）：
   - `c2c`：8³（默认大小，L2 1.46e-7）和 64³（L2 3.58e-7）都 **PASSED**。
   - `r2c_c2r` 在 `cufftMakePlan3d` 处失败，`CUFFT_CHECK: 8`（CUFFT_INVALID_DEVICE）。这个示例按进程数取网格
     （`nx = ny = size`，`nz = 2*size`），1 个进程时就是 1×1×2 的变换。这不是显卡的问题：同一个库在求解器里做 64³ 的
     R2C/C2R 没有任何错误。与 cuFFTMp 11.4 对应的示例版本里，这个文件的代码也完全一样。
2. **这张卡上 NVSHMEM 需要 `NVSHMEM_DISABLE_CUDA_VMM=1`。** 不设时，NVSHMEM 建对称堆失败：`cuMemCreate failed`
   （状态 101 = CUDA_ERROR_INVALID_DEVICE），随后在 `nvshmem_malloc` 里段错误。设了以后，NVSHMEM 用普通显存建静态堆。
   `NVSHMEM_DISABLE_CUDA_VMM` 是 NVSHMEM 文档里的变量，没有为此改任何代码。可能的原因是消费级显卡和/或 R535 驱动：
   NVIDIA 的 cuFFTMp 硬件要求写的是"计算能力 7.5 及以上的 NVIDIA 数据中心 GPU"，这张卡不在支持范围内。
   超算上（A100，支持 VMM）**不需要也不要设**这个变量，那里的对称堆是动态增长的。
3. 静态堆时，cuFFTMp 分配的所有东西（`cufftXtMalloc` 的缓冲区和共享工作区）都必须放进 `NVSHMEM_SYMMETRIC_SIZE`（默认 1 GB）。
   求解器在分配之前打印 `MEM_ESTIMATE`。64³ 和 128³ 都很宽裕（128³ bench：数组共 0.24 GB，其中 0.10 GB 在 NVSHMEM 堆上）。
   256³ 总共约需 2.4 GB，在 4 GB 的卡上没有在本地运行。
4. **未修改的求解器**：能编译，1 个进程跑 64³（verify，dt=1e-3，5 步：L2 1.2170e-09，max|div V| 6.9e-17）。
   参考值都能复现：64³ verify dt=5e-5 ×10 步 L2 6.0041e-10，dt=5e-4 ×60 步 L2 6.5826e-10；
   bench 128³ dt=1e-6 ×10 步能量 2.8047265727e+06，与 `scripts/gpu/README.md` 里 CPU FFTW 的值相同。
5. 只有一张卡，本地不能跑多进程（cuFFTMp 每个进程要一张卡）。所有多进程的检查都在超算上做（`gpu_cfl.sbatch dry` 和 `nyq`）。
