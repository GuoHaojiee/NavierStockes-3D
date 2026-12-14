#!/usr/bin/env python3
"""Analysis of the gpu_cfl.sbatch runs (cuFFTMp solver, --cfl-mode / --nyquist). Runs locally.

usage: gpu_cfl_parse.py <result dir or run file> [...] [--out DIR]
                        [--cpu-summary summary.csv] [--cpu-series dtcfl_series_<job>.csv]
                        [--cpu-dt-log C=<CPU solver log with DT lines>] ...

Inputs: the per-run files <label>.txt written by gpu_cfl.sbatch (label =
<group>_N<grid>_g<gpus>_n<nodes>_<mode>_<impl>[_<extra>]_r<rep>); directories are searched for *.txt.
CPU data for the comparison (optional): the dtcfl pptx summary.csv (C,steps_cfl,steps_fixed,speedup,E20_dev_...),
the dtcfl series CSV (run,C,step,t,dt,umax,E,eps,Ceff,lim), or CPU solver logs with DT lines.

Outputs in --out (default ./gpu_cfl_analysis):
  gpu_cfl_overhead.csv   grid,n_gpus,n_nodes,mode,impl,step_med_s,step_min_s,overhead_pct,reduce_kernel_ms,
                         d2h_ms,allreduce_ms,allreduce_pure_us (+ n_reps, overhead_min_pct, xp1_extra_ms)
  gpu_tg_speedup.csv     the 256^3 table in the CPU summary.csv format, plus times and the CPU values
  fig_overhead.png       overhead % vs GPU count, one line per grid, line style per implementation
  fig_tau.png            adaptive tau(t), GPU (solid) and CPU (dashed) per C
  summary.md             results, time breakdown, CPU comparison, method notes
"""
import csv
import glob
import math
import os
import re
import statistics as st
import sys

# CPU dtcfl results (scripts/dtcfl/README.md; jobs 303646-303649; 256^3, Intel FFTW 64x2)
CPU_STEPS = {"0.5": (2236, 4054), "0.75": (1491, 2703), "0.9": (1242, 2252)}   # (adaptive, fixed)
CPU_REF = {"E20": 0.02160165, "eps20": 0.001890447, "eps_peak": 0.012932, "t_peak": 8.87}
CPU_TIME_SPEEDUP = 1.81
LABEL = re.compile(r"^(?P<group>[a-z]+)_N(?P<grid>\d+)_g(?P<gpus>\d+)_n(?P<nodes>\d+)_(?P<mode>[a-z0-9]+)_(?P<impl>[a-z]+)"
                   r"(?:_(?P<extra>.+?))?_r(?P<rep>\d+)$")
# colours: reference categorical palette, fixed order, validated (light surface)
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def kv_line(line):
    return dict(x.split("=", 1) for x in line.split() if "=" in x)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_run(path):
    m = LABEL.match(os.path.basename(path)[:-4])
    if not m:
        return None
    r = dict(m.groupdict())
    r.update(path=path, grid=int(r["grid"]), gpus=int(r["gpus"]), nodes=int(r["nodes"]), rep=int(r["rep"]),
             dt=[], stats=None, micro=None, final=None, summary=None, steps=None, wall=None, cpu_dt=False)
    for line in open(path, errors="replace"):
        f = line.split()
        if not f:
            continue
        if f[0] == "DT" and len(f) >= 9 and f[1].isdigit():
            r["dt"].append(dict(step=int(f[1]), t=float(f[2]), tau=float(f[3]), maxS=fnum(f[4]),
                                tau_cfl=fnum(f[5]), E=fnum(f[6]), eps=fnum(f[7]), lim=f[8]))
        elif f[0] == "CFL_STATS":
            r["stats"] = kv_line(line)
        elif f[0] == "CFL_MICRO":
            r["micro"] = kv_line(line)
        elif f[0] == "FINAL":
            r["final"] = {k: float(v) for k, v in kv_line(line).items()}
        elif f[0] == "GPU_CFL_SUMMARY":
            r["summary"] = kv_line(line)
        elif line.startswith("  Total steps:"):
            r["steps"] = int(f[-1])
        elif line.startswith("  Total wall time:"):
            r["wall"] = float(f[-2])
    return r


def read_cpu_log(path):
    """CPU solver log: DT step t dt umax E eps Ceff lim"""
    out = []
    for line in open(path, errors="replace"):
        f = line.split()
        if f and f[0] == "DT" and len(f) >= 9 and f[1].isdigit():
            out.append(dict(step=int(f[1]), t=float(f[2]), tau=float(f[3]), E=float(f[5]), eps=float(f[6]), lim=f[8]))
    return out


def med(v):
    v = [x for x in v if x is not None]
    return st.median(v) if v else None


def fmt(x, p=6):
    return "" if x is None else (f"{x:.{p}g}" if isinstance(x, float) else str(x))


def pct(x, p=3):
    return "—" if x is None else f"{x:.{p}g} %"


# ------------------------------------------------------------------ overhead
def overhead(runs):
    cfg = {}
    for r in runs:
        if r["group"] != "ovh" or not r["stats"] or r["stats"]["cfl_mode"] == "adaptive":
            continue
        s = r["stats"]
        mode = s["cfl_mode"]
        impl = s["impl"] if mode != "off" else "-"
        key = (r["grid"], r["gpus"], r["nodes"], mode, impl)
        c = cfg.setdefault(key, dict(med=[], mn=[], red=[], d2h=[], ar=[], xp=[], extra=[], pure=[]))
        c["med"].append(fnum(s["step_med_s"]))
        c["mn"].append(fnum(s["step_min_s"]))
        c["red"].append(fnum(s.get("reduce_med_ms")))
        c["d2h"].append(fnum(s.get("d2h_med_ms")))
        c["ar"].append(fnum(s.get("allreduce_med_ms")))
        c["xp"].append(fnum(s.get("xp1_med_ms")))
        if r["micro"]:
            c["extra"].append(fnum(r["micro"].get("fused_extra_ms")))
            c["pure"].append(fnum(r["micro"].get("allreduce_pure_us")))
    rows = []
    for key in sorted(cfg, key=lambda k: (k[0], k[1], ["off", "measure", "adaptive"].index(k[3]), k[4])):
        grid, g, n, mode, impl = key
        c = cfg[key]
        base = cfg.get((grid, g, n, "off", "-"))
        sm, smin = med(c["med"]), min(x for x in c["mn"] if x is not None)
        ovh = ovh_min = xp_extra = None
        if base and mode != "off":
            ovh = 100.0 * (sm / med(base["med"]) - 1.0)
            ovh_min = 100.0 * (smin / min(base["mn"]) - 1.0)
            if impl == "fused":
                xp_extra = med(c["xp"]) - med(base["xp"])
        red = None
        if mode != "off":
            red = med(c["extra"]) if impl == "fused" else med(c["red"])
        rows.append(dict(grid=grid, n_gpus=g, n_nodes=n, mode=mode, impl=impl, step_med_s=sm, step_min_s=smin,
                         overhead_pct=ovh, reduce_kernel_ms=red,
                         d2h_ms=med(c["d2h"]) if mode != "off" else None,
                         allreduce_ms=med(c["ar"]) if mode != "off" else None,
                         allreduce_pure_us=med(c["pure"]), n_reps=len(c["med"]),
                         overhead_min_pct=ovh_min, xp1_extra_ms=xp_extra))
    return rows


OVH_COLS = ["grid", "n_gpus", "n_nodes", "mode", "impl", "step_med_s", "step_min_s", "overhead_pct", "reduce_kernel_ms",
            "d2h_ms", "allreduce_ms", "allreduce_pure_us", "n_reps", "overhead_min_pct", "xp1_extra_ms"]


def write_csv(path, cols, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])


# ------------------------------------------------------------------ 256^3 TG
def tg_table(runs, cpu_summary):
    tg = [r for r in runs if r["group"] == "tg"]
    ref = next((r for r in tg if r["mode"] == "ref"), None)
    by = {}
    for r in tg:
        m = re.search(r"C([0-9.]+)", r.get("extra") or "")
        if m:
            by[(r["mode"], m.group(1))] = r
    cpu = {}
    if cpu_summary:
        for row in csv.DictReader(open(cpu_summary)):
            cpu[row["C"]] = row

    def dev(r, k):
        if not (r and ref and r["final"] and ref["final"]):
            return None
        return 100.0 * (r["final"][k] / ref["final"][k] - 1.0)

    rows = []
    pairs = [(c, c) for c in ("0.5", "0.75", "0.9")] + [("0.75", "0.9")]   # (adaptive C, fixed C); last = strict
    for ca, cf in pairs:
        a, f = by.get(("adaptive", ca)), by.get(("fixed", cf))
        if not (a or f):
            continue
        cs = cpu.get(ca, {})
        cpu_sa, cpu_sf = CPU_STEPS.get(ca, (None, None))[0], CPU_STEPS.get(cf, (None, None))[1]
        row = dict(C=ca if ca == cf else f"{ca}/{cf}",
                   steps_cfl=a and a["steps"], steps_fixed=f and f["steps"],
                   speedup=(f["steps"] / a["steps"]) if a and f and a["steps"] else None,
                   E20_dev_cfl_pct=dev(a, "E"), eps20_dev_cfl_pct=dev(a, "eps"),
                   E20_dev_fixed_pct=dev(f, "E"), eps20_dev_fixed_pct=dev(f, "eps"),
                   wall_cfl_s=a and a["wall"], wall_fixed_s=f and f["wall"],
                   time_speedup=(f["wall"] / a["wall"]) if a and f and a["wall"] else None,
                   step_avg_cfl_s=(a["wall"] / a["steps"]) if a and a["steps"] else None,
                   step_avg_fixed_s=(f["wall"] / f["steps"]) if f and f["steps"] else None,
                   cpu_steps_cfl=cpu_sa, cpu_steps_fixed=cpu_sf,
                   cpu_speedup=(cpu_sf / cpu_sa) if cpu_sa and cpu_sf else None,
                   cpu_E20_dev_cfl_pct=fnum(cs.get("E20_dev_cfl_pct")) if ca == cf else None,
                   cpu_eps20_dev_cfl_pct=fnum(cs.get("eps20_dev_cfl_pct")) if ca == cf else None,
                   cpu_E20_dev_fixed_pct=fnum(cs.get("E20_dev_fixed_pct")) if ca == cf else None,
                   cpu_eps20_dev_fixed_pct=fnum(cs.get("eps20_dev_fixed_pct")) if ca == cf else None)
        rows.append(row)
    return rows, ref, by


TG_COLS = ["C", "steps_cfl", "steps_fixed", "speedup", "E20_dev_cfl_pct", "eps20_dev_cfl_pct", "E20_dev_fixed_pct",
           "eps20_dev_fixed_pct", "wall_cfl_s", "wall_fixed_s", "time_speedup", "step_avg_cfl_s", "step_avg_fixed_s",
           "cpu_steps_cfl", "cpu_steps_fixed", "cpu_speedup", "cpu_E20_dev_cfl_pct", "cpu_eps20_dev_cfl_pct",
           "cpu_E20_dev_fixed_pct", "cpu_eps20_dev_fixed_pct"]


def eps_peak(series):
    pts = [(d["t"], d["eps"]) for d in series if d.get("eps") is not None]
    if len(pts) < 3:
        return None
    i = max(range(len(pts)), key=lambda j: pts[j][1])
    if 0 < i < len(pts) - 1:   # parabola through the three points around the maximum
        (x0, y0), (x1, y1), (x2, y2) = pts[i - 1], pts[i], pts[i + 1]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
        c = y0 - a * x0 * x0 - b * x0
        if a < 0:
            xv = -b / (2 * a)
            return xv, c - b * b / (4 * a)
    return pts[i]


# ------------------------------------------------------------------ figures
def setup_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)


def fig_overhead(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = [r for r in rows if r["mode"] == "measure" and r["overhead_pct"] is not None]
    if not data:
        return False
    grids = sorted({r["grid"] for r in data})
    styles = {"fused": ("-", "o"), "cub": ("--", "s"), "host": (":", "^")}
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    setup_axes(ax)
    for gi, grid in enumerate(grids):
        col = COL[gi % len(COL)]
        for impl, (ls, mk) in styles.items():
            pts = sorted((r["n_gpus"], r["overhead_pct"]) for r in data if r["grid"] == grid and r["impl"] == impl)
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, ls, marker=mk, color=col, linewidth=2, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"{grid}³ {impl}")
            if impl == "fused":   # direct label at the last point of each grid's main line
                ax.annotate(f"{grid}³", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", color=INK, fontsize=9)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xscale("log", base=2)
    gp = sorted({r["n_gpus"] for r in data})
    ax.set_xticks(gp)
    ax.set_xticklabels([str(g) for g in gp])
    ax.set_xlabel("GPUs", color=INK)
    ax.set_ylabel("overhead of the CFL maximum, % of step (median)", color=INK)
    ax.set_title("measure vs off: (step_med(measure) / step_med(off) − 1) × 100", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_tau(gpu_series, cpu_series, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cs = sorted(set(gpu_series) | set(cpu_series), key=float)
    if not cs:
        return False
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    setup_axes(ax)
    for i, C in enumerate(cs):
        col = COL[i % len(COL)]
        g = [d for d in gpu_series.get(C, []) if d["lim"] != "tend"]
        c = [d for d in cpu_series.get(C, []) if d["lim"] != "tend"]
        if g:
            ax.plot([d["t"] for d in g], [d["tau"] for d in g], "-", color=col, linewidth=2, label=f"GPU C={C}")
            ax.annotate(f"C={C}", (g[-1]["t"], g[-1]["tau"]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=9)
        if c:
            # on top, thin and dark, so it stays visible where it coincides with the GPU line
            ax.plot([d["t"] for d in c], [d["tau"] for d in c], "--", color=INK, linewidth=1.0,
                    dashes=(4, 3), zorder=3, label=f"CPU C={C}")
    ax.set_xlabel("t", color=INK)
    ax.set_ylabel("τ (adaptive time step)", color=INK)
    ax.set_title("adaptive τ(t): GPU solid (colour), CPU dashed (dark); last cut step omitted", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


# ------------------------------------------------------------------ main
def main():
    args = sys.argv[1:]
    out, cpu_summary, cpu_series_csv, cpu_logs, inputs = "gpu_cfl_analysis", None, None, {}, []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--out":
            out = args[i + 1]; i += 2
        elif a == "--cpu-summary":
            cpu_summary = args[i + 1]; i += 2
        elif a == "--cpu-series":
            cpu_series_csv = args[i + 1]; i += 2
        elif a == "--cpu-dt-log":
            C, p = args[i + 1].split("=", 1); cpu_logs[C] = p; i += 2
        elif a in ("-h", "--help"):
            sys.exit(__doc__)
        else:
            inputs.append(a); i += 1
    if not inputs:
        sys.exit(__doc__)
    files = []
    for p in inputs:
        files += sorted(glob.glob(os.path.join(p, "*.txt"))) if os.path.isdir(p) else [p]
    runs = [r for r in (read_run(f) for f in files) if r]
    os.makedirs(out, exist_ok=True)
    print(f"{len(runs)} runs read from {len(files)} files")

    orows = overhead(runs)
    if orows:
        write_csv(os.path.join(out, "gpu_cfl_overhead.csv"), OVH_COLS, orows)
    trows, ref, by = tg_table(runs, cpu_summary)
    if trows:
        write_csv(os.path.join(out, "gpu_tg_speedup.csv"), TG_COLS, trows)

    # tau(t): GPU adaptive runs (tg group; else any adaptive run with a C in its label) and CPU series
    gpu_series = {}
    for r in runs:
        m = re.search(r"C([0-9.]+)", r.get("extra") or "")
        if r["mode"] == "adaptive" and m and r["dt"]:
            if r["group"] == "tg" or m.group(1) not in gpu_series:
                gpu_series[m.group(1)] = r["dt"]
    cpu_series = {C: read_cpu_log(p) for C, p in cpu_logs.items()}
    if cpu_series_csv:
        for row in csv.DictReader(open(cpu_series_csv)):
            if row.get("run", "").startswith("cfl"):
                cpu_series.setdefault(row["C"], []).append(dict(t=float(row["t"]), tau=float(row["dt"]), lim=row["lim"]))
    have_fig = {}
    try:
        have_fig["overhead"] = fig_overhead(orows, os.path.join(out, "fig_overhead.png"))
        have_fig["tau"] = fig_tau(gpu_series, cpu_series, os.path.join(out, "fig_tau.png"))
    except ImportError:
        print("matplotlib not available: no figures")

    # ------------------------------------------------------------ summary.md
    L = ["# GPU (cuFFTMp) CFL maximum and adaptive time step — summary", ""]
    L.append(f"Generated by scripts/gpu_cfl/gpu_cfl_parse.py from {len(runs)} runs "
             f"({', '.join(sorted({r['group'] for r in runs}))}).")
    L.append("")
    if orows:
        L += ["## 1. Overhead of the CFL maximum (`--cfl-mode measure` vs `off`)", "",
              "| grid | GPUs | nodes | impl | step med (s) | overhead (median) | overhead (min) | reduce / fused extra (ms) "
              "| D2H (ms) | Allreduce in step (ms) | pure Allreduce (µs) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in orows:
            if r["mode"] == "off":
                L.append(f"| {r['grid']} | {r['n_gpus']} | {r['n_nodes']} | off | {fmt(r['step_med_s'], 4)} | — | — | — | — | — "
                         f"| {fmt(r['allreduce_pure_us'], 3)} |")
            else:
                L.append(f"| {r['grid']} | {r['n_gpus']} | {r['n_nodes']} | {r['impl']} | {fmt(r['step_med_s'], 4)} "
                         f"| {pct(r['overhead_pct'])} | {pct(r['overhead_min_pct'])} | {fmt(r['reduce_kernel_ms'], 3)} "
                         f"| {fmt(r['d2h_ms'], 3)} | {fmt(r['allreduce_ms'], 3)} | {fmt(r['allreduce_pure_us'], 3)} |")
        L.append("")
        fused = [r for r in orows if r["impl"] == "fused" and r["overhead_pct"] is not None]
        host = [r for r in orows if r["impl"] == "host" and r["overhead_pct"] is not None]
        if fused:
            w = max(fused, key=lambda r: r["overhead_pct"])
            parts = [f"fused costs at most {w['overhead_pct']:.3g} % of a step (median; {w['grid']}³ on {w['n_gpus']} GPUs)"]
            if host:
                h = max(host, key=lambda r: r["overhead_pct"])
                parts.append(f"copying the field to the host (host) up to {h['overhead_pct']:.3g} % "
                             f"({h['grid']}³ on {h['n_gpus']} GPUs)")
            L += ["**Result:** " + "; ".join(parts) + ".", ""]
        L += ["The time per step is the median (and minimum) of 100 steps after 10 warm-up steps, max over ranks, "
              "MPI_Wtime with the device synchronised before and after; plan creation is not included. "
              "Repetitions: medians of the per-run medians. Overhead differences below the run-to-run spread of `off` "
              "(compare the `off` rows of the repetitions) are not significant.", ""]
    if trows:
        L += ["## 2. 256³ Taylor–Green, T = 20: adaptive vs fixed step (GPU) and the CPU result", "",
              "| C (adaptive / fixed) | steps adaptive | steps fixed | step ratio | time ratio | CPU steps (a/f) | CPU ratio "
              "| E(20) dev. adaptive | ε(20) dev. adaptive | E(20) dev. fixed | ε(20) dev. fixed |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in trows:
            L.append(f"| {r['C']} | {fmt(r['steps_cfl'])} | {fmt(r['steps_fixed'])} | {fmt(r['speedup'], 4)} "
                     f"| {fmt(r['time_speedup'], 4)} | {fmt(r['cpu_steps_cfl'])} / {fmt(r['cpu_steps_fixed'])} "
                     f"| {fmt(r['cpu_speedup'], 4)} | {pct(r['E20_dev_cfl_pct'])} | {pct(r['eps20_dev_cfl_pct'])} "
                     f"| {pct(r['E20_dev_fixed_pct'])} | {pct(r['eps20_dev_fixed_pct'])} |")
        L.append("")
        L.append(f"Deviations are relative to the GPU reference (dt = 0.00125). CPU time speed-up: {CPU_TIME_SPEEDUP}×; "
                 "the strict comparison (adaptive C = 0.75 vs fixed C = 0.9) is 2252/1491 = 1.51 on the CPU.")
        L.append("")
    if ref and ref["final"]:
        e, w = ref["final"]["E"], ref["final"]["eps"]
        L += ["## 3. GPU reference vs CPU reference (t = 20)", "",
              f"- E(20): GPU {e:.10g}, CPU {CPU_REF['E20']}, relative difference {e / CPU_REF['E20'] - 1:.2e}",
              f"- ε(20): GPU {w:.10g}, CPU {CPU_REF['eps20']}, relative difference {w / CPU_REF['eps20'] - 1:.2e}",
              "  (the CPU values have 7 digits)"]
        pk = eps_peak(ref["dt"])
        if pk:
            L.append(f"- ε peak (reference run, DT every 0.1, parabola through the 3 points around the maximum): "
                     f"{pk[1]:.6g} at t = {pk[0]:.3f}; CPU 256³ validation: {CPU_REF['eps_peak']} at t ≈ {CPU_REF['t_peak']}")
        L.append("")
    if gpu_series:
        L += ["## 4. Adaptive τ(t)", ""]
        for C in sorted(gpu_series, key=float):
            g = [d for d in gpu_series[C] if d["lim"] != "tend"]
            line = f"- C = {C}: GPU {len(gpu_series[C])} steps, τ_min {min(d['tau'] for d in g):.6g}" if g else f"- C = {C}"
            c = cpu_series.get(C)
            if c:
                cc = [d for d in c if d["lim"] != "tend"]
                line += f"; CPU {len(c)} steps, τ_min {min(d['tau'] for d in cc):.6g}"
                if len(c) == len(gpu_series[C]):
                    rel = max(abs(a["tau"] / b["tau"] - 1) for a, b in zip(gpu_series[C], c)
                              if b["tau"] > 0 and b["lim"] != "tend")
                    line += (f"; max relative τ difference at equal step index {rel:.2e} (cut last step excluded; "
                             "CPU DT lines print τ with 7 digits)")
            L.append(line)
        L.append("")
    L += ["## Method notes", "",
          "- `measure` does the same steps as `off` plus the maximum, so the time difference is the cost of the maximum: "
          "the fused reduction inside the stage-1 cross-product kernel (or the cub kernel / host copy), the 8-byte D2H with "
          "its synchronisation, and MPI_Allreduce of one double.",
          "- The Allreduce inside the step also absorbs load imbalance between ranks (the first rank to arrive waits for the "
          "last one). The pure Allreduce (`CFL_MICRO`, after MPI_Barrier, median of 1000) is its cost without that.",
          "- `fused` extra time: median of paired differences between the stage-1 cross-product kernel with and without the "
          "maximum, measured back to back in the micro-benchmark (includes the 8-byte clear). The `xp1_extra_ms` column is the "
          "same difference from the in-run kernel timings of separate runs (noisier).",
          "- The solver already synchronises the device after every kernel, so the D2H copy does not add a new "
          "synchronisation point; on a solver with an asynchronous step it would.",
          "- `host` copies the three real velocity slabs to pinned host memory and reduces them on one CPU thread. It is the "
          "case of the original concern (\"copy the data off the card\") and is measured only to quantify it.",
          ""]
    if have_fig.get("overhead"):
        L.append("![overhead](fig_overhead.png)")
    if have_fig.get("tau"):
        L.append("![tau](fig_tau.png)")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print(f"written to {out}: " + ", ".join(sorted(os.listdir(out))))


if __name__ == "__main__":
    main()
