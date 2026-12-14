# CPU FFTW 对照输出（笔记本，1 个进程，4 线程，FFTW 3.3.10，NS_FFTW_PLAN=estimate）

`NavierStokes_periodic_fftw.cpp`（提交 77eb3c1）。共同设置：`NS_IC=tg NS_NU=0.000625`，bench，64³。

| 文件 | 环境变量 | 参数 |
|---|---|---|
| `cpu_N64_tg_nyq1_s50.txt` | `NS_NYQ0=1 NS_DT_PRINT=1` | `64 64 64 0.01 50 4 bench` |
| `cpu_N64_tg_nyq0_s50.txt` | `NS_NYQ0=0 NS_DT_PRINT=1` | `64 64 64 0.01 50 4 bench` |
| `cpu_N64_tg_nyq1_s1000.txt` | `NS_NYQ0=1 NS_DT_PRINT=50` | `64 64 64 0.01 1000 4 bench` |
| `cpu_N64_tg_nyq0_s1000.txt` | `NS_NYQ0=0 NS_DT_PRINT=50` | `64 64 64 0.01 1000 4 bench` |
| `cpu_N64_tg_cfl0.9_T20.txt` | `NS_NYQ0=1 NS_DT_MODE=cfl NS_CFL=0.9 NS_T_END=20 NS_DT_PRINT=1` | `64 64 64 0 20000 4 bench` |

DT 行里的 E、ε 打印 11 位有效数字，dt 打印 7 位；FINAL 行打印 13 位。
