# 超算操作手册：cuFFTMp 的 Nyquist 修正与自适应 CFL 步长

分支 `gpu-adaptive-cfl`。程序 `ns_cufftmp_cfl`（源文件 `NavierStokes_periodic_cufftmp_multinode.cu`，新参数见文件开头的说明）。
作业脚本 `scripts/gpu_cfl/gpu_cfl.sbatch`，分析脚本 `scripts/gpu_cfl/gpu_cfl_parse.py`（在本地运行）。

所有约定照搬现有的 GPU 作业 `scripts/gpu/gpu_final.sbatch`：
- `batch` 分区，`--exclude=cn34,cn18,cn25`，每节点 8 张 A100；
- GCC/NVHPC 24.7 容器 `$M`（由 `~/guohaojie/runs/common.sh` 定义）；
- `srun --mpi=pmix`，每卡一个进程，`-c 16`，进程内 `source /work/build/run_env.sh`，跨节点时用 `/work/build/bind_hca.sh`；
- `mn_lib.sh` 的 `mn_run` 负责超时和启动失败时的一次重试。

## 0. 环境：不加载模块

现有脚本都不用 `module load`，编译和运行都在容器里，环境由容器里的 `/etc/profile.d/ns3d_env.sh` 设置：
NVHPC 24.7、`CUFFTMP_HOME`、`NVSHMEM_HOME`、HPC-X 2.19 的 `MPI_HOME`，以及 `NVSHMEM_BOOTSTRAP=MPI`、`NVSHMEM_SYMMETRIC_SIZE` 等。
本手册也照此办理。**不要**设置 `NVSHMEM_DISABLE_CUDA_VMM`：这是笔记本才需要的，见 `docs/local_dev_env.md`。

## 1. 取代码、编译（登录节点 + 1 个计算节点，约 5 分钟）

先在本地把分支推上去（`git push -u origin gpu-adaptive-cfl`），然后在超算上：

```bash
cd ~/guohaojie/src/NavierStockes-3D
git fetch origin && git checkout gpu-adaptive-cfl && git pull --ff-only
git log --oneline -3          # 最上面两个提交：CFL（--cfl-mode）和 Nyquist（--nyquist）
source ~/guohaojie/runs/common.sh
srun -N1 -n1 -c16 --gres=gpu:1 --time=20 --exclude=cn34,cn18,cn25 $M \
     bash /work/src/NavierStockes-3D/scripts/gpu_cfl/build_cufftmp_cfl.sh
```
正常结果：最后一行是 `OK   ns_cufftmp_cfl`，接着是 `/work/build/bin_gpu_new/ns_cufftmp_cfl` 的 `ls -l`。
新程序写到 `bin_gpu_new`，**不会**覆盖 `bin_gcc/ns_cufftmp_multinode`（`gpu_final.sbatch` 还在用它）。

| 症状 | 原因 / 处理 |
|---|---|
| `FAIL ns_cufftmp_cfl (see …/ns_cufftmp_cfl.log)` | 看日志末尾。`cub/cub.cuh` 找不到：nvcc 不是 NVHPC 24.7 的（`nvcc --version` 应为 12.5）。 |
| `built, but without --cfl-mode/--nyquist` | `/work/src` 不在 `gpu-adaptive-cfl` 分支上，重新 checkout 后再编译。 |
| `undefined reference to nvshmem…` | 链接行被改过：只能有 `-lnvshmem_host`，不能有 `libnvshmem.a`（`compiler1.md` 的 error 5 一条）。 |

## 2. 推荐的手动调试流程：先用交互式分配跑通 64³

```bash
salloc -p batch -N 1 --ntasks-per-node=4 -c 16 --gres=gpu:4 -t 00:30:00 --exclude=cn34,cn18,cn25
# 拿到分配后（仍在登录节点的 shell 里，srun 会用这个分配）：
cd ~/guohaojie/src/NavierStockes-3D/scripts/gpu_cfl
bash gpu_cfl.sbatch dry 2>&1 | tee ~/guohaojie/logs/gpu_cfl_dry_manual.out
```
`dry` 组在 1 卡和 4 卡上各跑 5 次，每次几十秒，总共约 5–10 分钟（含容器创建）。正常输出（每张卡数各一组）：
```
<<< dry_N64_g4_n1_verify_off_r1 exit=0 status=OK retries=0
  L2 6.0041e-10 OK
<<< dry_N64_g4_n1_measure_fused_r1 exit=0 status=OK ...（cub、host 同样）
  maxS bitwise equal: dry_N64_g4_n1_measure_fused_r1 = dry_N64_g4_n1_measure_cub_r1 (10 steps)
  maxS bitwise equal: dry_N64_g4_n1_measure_fused_r1 = dry_N64_g4_n1_measure_host_r1 (10 steps)
<<< dry_N64_g4_n1_adaptive_fused_r1 exit=0 status=OK ...
  adaptive to t=1: steps 12 (CPU and 1-GPU laptop run: 12)
gpu_cfl: all OK
```
单独调试一次运行时，可以在同一个分配里直接用 srun（这就是 `gc_launch` 做的事）：
```bash
srun --mpi=pmix -N 1 --ntasks-per-node=4 --cpus-per-task=16 $M bash -c \
  'source /work/build/run_env.sh; exec /work/build/bin_gpu_new/ns_cufftmp_cfl 64 64 64 0.005 20 bench \
   --ic tg --cfl-mode measure --reduce-impl fused --print-every 1'
```
没问题以后再 `exit` 释放分配，然后提交大作业。

## 3. 运行顺序与提交命令

结果目录：`$SCR/results/gpu_cfl/<jobid>/`，每次运行一个文件 `<label>.txt`，加上 `status.txt`。
作业日志：`/scratch/pr0208/guohaojie/logs/gpu_cfl_<作业名>_<jobid>.out`。
退出码：0 全部 OK，2 程序缺失，3 有运行或检查没通过（日志里的 `<<<` 行和 `maxS DIFFERENT`、`L2 … != …`）。

```bash
cd ~/guohaojie/src/NavierStockes-3D/scripts/gpu_cfl
# ① Nyquist 验证（64³，4 卡，另有 1 卡对照）+ 4 卡上三种归约按位一致        约 20–30 分钟
NQ=$(sbatch --parsable -N 1 -J gc_nyq -t 00:45:00 gpu_cfl.sbatch nyq)
# ② 256³ 复现实验（4 卡，单节点），①通过后才开始                            估计 20–60 分钟
TG=$(sbatch --parsable -d afterok:$NQ -N 1 -J gc_tg -t 01:30:00 gpu_cfl.sbatch tg)
# ③ 开销矩阵，每个网格一个作业（重复 3 次；repetition 最外层）
O1=$(sbatch --parsable -d afterok:$NQ -N 1 -J gc_ovh256  -t 01:00:00 gpu_cfl.sbatch overhead 256)
O2=$(sbatch --parsable -d afterok:$NQ -N 1 -J gc_ovh512  -t 01:45:00 gpu_cfl.sbatch overhead 512)
O3=$(sbatch --parsable -d afterok:$NQ -N 2 -J gc_ovh1024 -t 02:00:00 gpu_cfl.sbatch overhead 1024)
O4=$(sbatch --parsable -d afterok:$NQ -N 4 -J gc_ovh2048 -t 02:30:00 gpu_cfl.sbatch overhead 2048)   # 机时允许时
# ④ 可选：1024³，16 卡（2 节点），自适应 C=0.9 到 t=10，再跑同 dt_min 的固定步长基线
LG=$(sbatch --parsable -d afterok:$TG -N 2 -J gc_large -t 02:00:00 gpu_cfl.sbatch large)
echo $NQ $TG $O1 $O2 $O3 $O4 $LG
```
时间上限是估计值（每次启动含容器和 plan 约 1–2 分钟）。如果 `TIMEOUT` 了，单独补跑那一组即可：
`GC_NGPU="16"` 只跑一种卡数，`GC_REP=1` 只跑一次。用 8 卡跑 large：`--export=ALL,GC_LARGE_GPUS=8` 加 `-N 1`。

### ① nyq：Nyquist 验证

内容：64³ TG，ν=1/1600，dt=0.01，`--nyquist zero|keep`，4 卡和 1 卡；
50 步，每步输出 E、ε；1000 步（t=10），每 50 步输出一次；
自动与仓库里的 CPU FFTW 结果（`scripts/gpu_cfl/ref/`，`NS_NYQ0=1/0`）比较。

正常输出（最后一段）：
```
-- 4 GPU(s), --nyquist zero, 50 steps vs cpu_N64_tg_nyq1_s50.txt:
steps compared: 50 + FINAL; max relative difference E ~4e-11, eps ~1e-11; tolerance 1e-10: OK
-- 4 GPU(s), --nyquist zero, 1000 steps vs cpu_N64_tg_nyq1_s1000.txt:
steps compared: 20 + FINAL; max relative difference E ~3e-11, eps ~4e-11; tolerance 1e-09: OK
```
笔记本 1 卡的结果：50 步 E 3.8e-11、ε 1.0e-11；1000 步 zero 3.5e-11，keep 5.1e-10。
CPU 只打印 11 位有效数字，所以 ~5e-11 就是比较精度的下限。zero 时 E(10) 应为 0.05232086187，keep 时为 0.00259078829。

| 症状 | 可能的原因 |
|---|---|
| zero 在 50 步内就差 1e-8 以上，4 卡差而 1 卡好 | 多卡时 Nyquist 下标没对上：在 cuFFTMp 的 Y-slab 布局里，下标是 `gy = y_offset + local_y`。检查 `kernel_rk4_stage`/`kernel_zero_nyquist` 的 `y_offset`。 |
| zero 时 E(10) ≈ 0.0026（等于 keep 的值） | Nyquist 修正没有生效（程序太旧？看 `GPU_CONFIG nyquist=zero`）。 |
| keep 1000 步超过 1e-9 | keep 本身就对舍入很敏感（Nyquist 模态在 FFTW 和 cuFFT 的 c2r 里处理不同），只作参考，不影响判定。 |
| `maxS DIFFERENT` | 三种归约在多卡上的最大值不一致，把两个文件的 DT 行发给我。 |

### ② tg：256³ 复现实验

7 次运行，全部 4 卡、`--nyquist zero --ic tg --nu 0.000625 --cfl-visc 1.0`
（`--cfl-visc 1.0` 与 CPU dtcfl 一致：CPU 的 `NS_CFL_VISC` 默认是 1.0；求解器默认值 2.785 是按任务说明设的。
在 256³ 上粘性界 dt_v = 1/(ν·k²max) = 0.0326 比实际步长大，`lim_visc` 应为 0，所以两者结果相同）：

| 运行 | 设置 | CPU 步数 |
|---|---|---|
| ref | 固定 dt=0.00125，16000 步，每 80 步一行 DT（Δt=0.1） | 16000 |
| fixed C=0.5 / 0.75 / 0.9 | dt = 20/4054、20/2703、20/2252 | 4054 / 2703 / 2252 |
| adaptive C=0.5 / 0.75 / 0.9 | fused，T=20，每步一行 DT | 2236 / 1491 / 1242 |

正常输出：作业最后打印每个运行的步数、墙钟时间和 FINAL 行。
- 自适应运行的 `GPU_CFL_SUMMARY` 中：步数与 CPU 相差几步以内；`lim_visc=0 blowup=0 cap_hit=0`；
  `dt_min` 与 CPU 的 20/4054 = 4.93e-3、20/2703 = 7.40e-3、20/2252 = 8.88e-3 接近（CPU 的固定基线就是用 dt_min 定的）。
- ref 的 `FINAL` 应与 CPU 参考解 E=0.02160165、ε=0.001890447 几乎一致。
- 笔记本 64³ 上 C=0.9：CPU 和 GPU 都是 249 步，dt_min 一致，E(20) 相差 2e-11。

| 症状 | 可能的原因 |
|---|---|
| 自适应步数和 CPU 差几十步以上 | `--cfl-visc` 或 ν 不同（看 `  adaptive: C=… Cv=… nu=…` 那一行）；或 Nyquist 没置零。 |
| ref 的 E(20) 与 CPU 差 1e-3 以上 | 先看 nyq 组是否通过；再看 `GPU_CONFIG` 里的 nu、nyquist。 |
| `BLOWUP` | 对 C ≤ 0.9 不应出现，把整个运行文件发给我。 |
| `TIMEOUT` | 单步比估计的慢：把 `-t` 加大，或用 `GC_TIMEOUT_FACTOR=6`。 |

### ③ overhead <grid>：开销矩阵

每个 (卡数, 模式) 跑 110 步：前 10 步预热不计时，后 100 步计时。
每次运行最后做微基准（`CFL_MICRO`）：kernel 带不带最大值各 200 次、cub、8 字节 D2H，以及 MPI_Barrier 之后 1000 次单个 double 的 MPI_Allreduce。
模式：off、measure+fused、measure+cub，256³ 和 512³ 另有 measure+host。
卡数：256: 1 4；512: 1 4 8；1024: 4 8 16（2 节点）；2048: 16 32（4 节点）。

正常输出：每次运行都有一行 `CFL_STATS`，作业最后列出所有运行的 step_med / step_min / 各部分时间。可以对照的数量级：
- fused 和 cub 的 `d2h_med_ms` 约 0.01–0.03 ms；
- 节点内的 `allreduce_med_ms` 在几 µs 到几十 µs，跨节点更大；
- host 的 `d2h_med_ms` 随网格增大：512³ 单卡要拷 3 GB，约 0.1–0.3 s。

| 症状 | 可能的原因 |
|---|---|
| `OOM`（2048³ 16 卡，或 host 在 512³ 1 卡） | 显存或主机内存不够，记录下来即可，不必重跑。 |
| 同一配置 3 次重复的 off 时间相差 >5% | 节点状态有波动，开销百分比要和这个波动一起看（summary.md 里会提示）。 |
| `allreduce_max_ms` 远大于 `allreduce_med_ms` | Allreduce 吸收了各进程的负载不均衡，看 `allreduce_pure_us` 对比。 |

### ④ large（可选）：1024³，16 卡

先跑 adaptive C=0.9 到 t=10，从它的 `GPU_CFL_SUMMARY` 读出 dt_min，
再跑固定步长基线：NSTEPS = ceil(10/dt_min)，dt = 10/NSTEPS。
步数估计：自适应约 2000–3000 步，固定约 4000–5000 步。

## 4. 跑完以后发回来的文件

1. 结果目录（每个作业一个）：`$SCR/results/gpu_cfl/<jobid>/`，包括所有 `*.txt` 和 `status.txt`。打包：
   `cd $SCR/results && tar czf ~/gpu_cfl_results.tgz gpu_cfl/<NQ> gpu_cfl/<TG> gpu_cfl/<O1> …`
2. 作业日志：`/scratch/pr0208/guohaojie/logs/gpu_cfl_gc_*_<jobid>.out`（全部）。
3. 编译日志：`$SCR/build/bin_gpu_new/ns_cufftmp_cfl.log`，以及编译时打印的那一行（提交号、nvcc 版本）。
4. CPU 对照数据（填 CPU 列和画 τ(t) 对比图用）：
   `~/guohaojie/results/dtcfl/pptx_303646/summary.csv` 和 `~/guohaojie/results/dtcfl/dtcfl_series_303646.csv`。

拿到之后在本地运行：
```bash
python3 scripts/gpu_cfl/gpu_cfl_parse.py <解压后的各个结果目录> --out gpu_cfl_analysis \
    --cpu-summary summary.csv --cpu-series dtcfl_series_303646.csv
```
输出：`gpu_cfl_overhead.csv`、`gpu_tg_speedup.csv`、`fig_overhead.png`、`fig_tau.png`、`summary.md`。
