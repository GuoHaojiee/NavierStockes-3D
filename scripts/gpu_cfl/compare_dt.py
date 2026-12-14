#!/usr/bin/env python3
"""Step-by-step comparison of E and eps between a CPU FFTW run and a GPU cuFFTMp run.

CPU lines (NS_DT_PRINT=K):  DT step t dt umax E eps Ceff lim      (E, eps printed with %.10e)
GPU lines (--print-every K): DT step t tau E eps                    (cfl build: DT step t tau maxS tau_cfl E eps lim)
Both take E = 0.5<|u|^2>, eps = nu<|w|^2> at the start of the step. The FINAL lines (t = T) are compared too.

usage: compare_dt.py <cpu log> <gpu log> [--tol 1e-10]
Exit code 0 if every relative difference is below tol (default 1e-10). The CPU prints 11 significant
digits, so its quantisation alone gives relative differences up to ~5e-11.
"""
import re
import sys


def read(path, cpu):
    steps, final = {}, None
    for line in open(path, errors="replace"):
        f = line.split()
        if not f:
            continue
        if f[0] == "DT" and len(f) >= 6 and re.match(r"^\d+$", f[1]):
            if cpu:                       # DT step t dt umax E eps Ceff lim
                E, eps = f[5], f[6]
            elif len(f) >= 8:             # cfl build: DT step t tau maxS tau_cfl E eps lim
                E, eps = f[6], f[7]
            else:                         # DT step t tau E eps
                E, eps = f[4], f[5]
            if E == "-":
                continue
            steps[int(f[1])] = (float(f[2]), float(E), float(eps))
        elif f[0] == "FINAL":
            kv = dict(x.split("=", 1) for x in f[1:] if "=" in x)
            final = (float(kv["t"]), float(kv["E"]), float(kv["eps"]))
    return steps, final


def main():
    args = sys.argv[1:]
    tol = 1e-10
    if "--tol" in args:
        i = args.index("--tol")
        tol = float(args[i + 1])
        del args[i:i + 2]
    if len(args) != 2:
        sys.exit(__doc__)
    c, cf = read(args[0], True)
    g, gf = read(args[1], False)
    common = sorted(set(c) & set(g))
    if not common:
        sys.exit("no common DT steps")
    worst = [0.0, 0.0]
    print(f"{'step':>6} {'t':>10} {'E cpu':>18} {'E gpu':>22} {'rel dE':>9} {'eps cpu':>18} {'eps gpu':>22} {'rel deps':>9}")
    rows = [(s, c[s], g[s]) for s in common]
    if cf and gf:
        rows.append(("FINAL", cf, gf))
    for s, a, b in rows:
        dE = abs(b[1] / a[1] - 1.0) if a[1] else abs(b[1])
        dW = abs(b[2] / a[2] - 1.0) if a[2] else abs(b[2])
        worst[0] = max(worst[0], dE)
        worst[1] = max(worst[1], dW)
        print(f"{s!s:>6} {a[0]:10.4f} {a[1]:18.10e} {b[1]:22.15e} {dE:9.2e} {a[2]:18.10e} {b[2]:22.15e} {dW:9.2e}")
    ok = worst[0] < tol and worst[1] < tol
    print(f"steps compared: {len(common)}{' + FINAL' if cf and gf else ''}; max relative difference "
          f"E {worst[0]:.2e}, eps {worst[1]:.2e}; tolerance {tol:.0e}: {'OK' if ok else 'NOT OK'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
