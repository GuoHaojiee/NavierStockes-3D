# scripts/gpu_cfl — cuFFTMp：Nyquist 修正与自适应 CFL 步长

求解器参数见 `NavierStokes_periodic_cufftmp_multinode.cu` 开头的说明（`--nyquist`、`--ic`、`--nu`、`--print-every`、
`--cfl-mode`、`--reduce-impl`、`--cfl`、`--cfl-visc`、`--t-end`、`--warmup`、`--step-stats`、`--microbench`）。
超算上的操作步骤见 `docs/cluster_runbook.md`，本地环境见 `docs/local_dev_env.md`。

**粘性界的系数 `--cfl-visc`（默认 1.0）。** 自适应步长取 τ = min(C / max Σ|v_i|/h_i, Cv/(ν·|k|²max), T − t)。
2.785 是 RK4 在负实轴上的理论稳定界；代码取 Cv = 1.0 作为保守的安全系数，与 CPU 版 `NS_CFL_VISC` 的默认值一致。

| 文件 | 内容 |
|---|---|
| `build_cufftmp_cfl.sh` | 在容器里编译 `ns_cufftmp_cfl` 到 `/work/build/bin_gpu_new`（参数同 `scripts/compile_all.sh` 的 cuFFTMp 一行） |
| `gpu_cfl.sbatch <dry\|nyq\|tg\|overhead <grid>\|large>` | 作业脚本，每次运行一个输出文件 `$SCR/results/gpu_cfl/<jobid>/<label>.txt` |
| `compare_dt.py <cpu log> <gpu log> [--tol]` | 逐步比较 CPU 与 GPU 的 E、ε（DT 行和 FINAL 行） |
| `gpu_cfl_parse.py <dirs> [--cpu-summary] [--cpu-series] [--cpu-dt-log C=log]` | 生成 `gpu_cfl_overhead.csv`、`gpu_tg_speedup.csv`、两张图和 `summary.md` |
| `ref/` | CPU FFTW 求解器在笔记本上的输出（64³ TG，ν=1/1600，dt=0.01）：`NS_NYQ0=1/0` 的 50 步和 1000 步，`NS_DT_MODE=cfl C=0.9` 到 t=20；生成命令见 `ref/README.md` |

## 输出行（求解器）

| 行 | 什么时候有 | 内容 |
|---|---|---|
| `GPU_CONFIG` | 给了任何新参数 | 全部新参数的取值 |
| `MEM_ESTIMATE` | 总是 | 分配之前估算的每卡显存、NVSHMEM 堆的需求、当前空闲显存 |
| `DT step t tau maxS tau_cfl E eps lim` | `--print-every K` | 每 K 步一行；E、ε、maxS 都取自该步开始时的 uⁿ；没算的写 `-` |
| `FINAL t= E= eps=` | 给了任何新参数 | t=T 时的 E、ε |
| `CFL_STATS` | cfl-mode ≠ off 或 `--step-stats 1` | 计时步的中位数/最小值，各部分（交叉积 kernel、归约、D2H、Allreduce）的中位数（各进程取最大） |
| `CFL_MICRO` | `--microbench 1` | kernel 带/不带最大值、cub、8 字节 D2H、纯 Allreduce（Barrier 之后，1000 次的中位数） |
| `GPU_CFL_SUMMARY` | adaptive 或 BLOWUP | 步数、dt_min（不含截短的最后一步）、各限制项的步数 |
