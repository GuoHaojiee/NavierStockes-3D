#!/bin/bash
#SBATCH -J gpu_cfl
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks-per-node=8
#SBATCH -c 16
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --exclude=cn34,cn18,cn25
#SBATCH -t 01:00:00
#SBATCH -o /scratch/pr0208/guohaojie/logs/gpu_cfl_%x_%j.out
# gpu_cfl <group> [grid] — cuFFTMp solver with --nyquist / --cfl-mode (binary ns_cufftmp_cfl, build_cufftmp_cfl.sh).
# Partition, container ($M), launch (srun --mpi=pmix, one rank per GPU, -c 16, run_env.sh, bind_hca.sh across nodes),
# time limits and retries (mn_lib.sh mn_run) as in scripts/gpu/gpu_final.sbatch. Every NS_* variable of the submitting
# shell is removed inside the container. One output file per run:
#   $SCR/results/gpu_cfl/<jobid>/<label>.txt   label = <group>_N<grid>_g<gpus>_n<nodes>_<mode>_<impl>[_<extra>]_r<rep>
# and the job log keeps the result lines. Analysis (local): scripts/gpu_cfl/gpu_cfl_parse.py <result dirs...>.
# Groups (sbatch -N must give the nodes the group needs; 8 GPUs per node):
#   dry               1 node: 64^3 on 1 and 4 GPUs: verify (poly, dt=5e-5, 10 steps, L2 must be 6.0041e-10),
#                     measure fused/cub/host 10 steps (maxima bitwise equal), adaptive TG C=0.9 to t=1. ~5 min.
#                     Also usable inside an salloc allocation: bash gpu_cfl.sbatch dry
#   nyq               1 node: Nyquist validation, 64^3 TG nu=1/1600 dt=0.01, 4 GPUs (and 1 GPU for comparison):
#                     --nyquist zero|keep, 50 steps with E/eps every step and 1000 steps (t=10) every 50 steps;
#                     compared with the CPU FFTW logs in scripts/gpu_cfl/ref/ (compare_dt.py);
#                     plus the fused/cub/host maxima at 64^3 and 128^3 on 4 GPUs (30 steps, bitwise).
#   tg                1 node, 4 GPUs: the CPU dtcfl experiment at 256^3 (TG Re=1600, nu=0.000625, --nyquist zero,
#                     --cfl-visc 1.0 as the CPU runs, T=20): reference dt=0.00125 (16000 steps), fixed 20/4054,
#                     20/2703, 20/2252, adaptive C=0.5/0.75/0.9 (fused). DT every step for adaptive runs, every
#                     80 steps (0.1 time units) for the reference, FINAL at t=20.
#   overhead <grid>   the overhead matrix of one grid: off, measure+fused, measure+cub (+ measure+host at 256/512),
#                     GPUs 256: 1 4 | 512: 1 4 8 | 1024: 4 8 16 | 2048: 16 32 (GC_NGPU to change),
#                     TG, dt=1e-3, --warmup 10 + 100 timed steps, --microbench 1, 3 repetitions (GC_REP);
#                     repetition outermost, then GPU count, then the modes alternate.
#                     nodes: 256/512 -N 1, 1024 -N 2, 2048 -N 4.
#   large             optional, 1024^3 on GC_LARGE_GPUS (16; 8 also possible) GPUs: adaptive C=0.9 to t=10, then the
#                     fixed baseline dt = 10/ceil(10/dt_min) with dt_min of that adaptive run (as the CPU dtcfl
#                     fixed runs). -N 2 for 16 GPUs.
# Options: GC_BIN (/work/build/bin_gpu_new/ns_cufftmp_cfl), GC_REP (3), GC_NGPU (overhead), GC_DRY_NGPU ("1 4"),
#   GC_NYQ_NGPU ("4 1"), GC_TG_GPUS (4), GC_LARGE_GPUS (16), GC_OVH_ANY_GRID (test only), GC_ENV (extra
#   VAR=val for every run), GC_RESULTS ($SCR/results/gpu_cfl), GC_TIMEOUT_FACTOR (3).
# Exit code: 0 all runs OK, 2 binary missing, 3 a run not OK (see the "<<<" lines).
GROUP=${1:?usage: sbatch [-N n] gpu_cfl.sbatch dry|nyq|tg|overhead <grid>|large}
GRID=${2:-}
source ~/guohaojie/src/NavierStockes-3D/scripts/intel/intel_common.sh
source ~/guohaojie/src/NavierStockes-3D/scripts/intel/mn_lib.sh
unset HX
precheck
export CTM_TIMEOUT_FACTOR=${GC_TIMEOUT_FACTOR:-3}
BIN=${GC_BIN:-/work/build/bin_gpu_new/ns_cufftmp_cfl}; HBIN=$SCR${BIN#/work}
SRCD=~/guohaojie/src/NavierStockes-3D/scripts/gpu_cfl
REP=${GC_REP:-3}
RES=${GC_RESULTS:-$SCR/results/gpu_cfl}; OUT=$RES/${SLURM_JOB_ID:-local}; mkdir -p $OUT
NNODES=${SLURM_JOB_NUM_NODES:-1}
COMMIT=$(git -C $SCR/src/NavierStockes-3D log -1 --format=%h 2>/dev/null || echo unknown)
TG="--ic tg --nu 0.000625 --nyquist zero"
KEEP="^Grid:|^GPU_CONFIG|^MEM_ESTIMATE|^  adaptive|^CFL_STATS|^CFL_MICRO|^GPU_CFL_SUMMARY|^GPU_CFL_CAP_HIT|^BLOWUP|^FINAL|L2 error|Kinetic energy|Avg per step|Total steps|GPU memory in use|[Ee]rror|out of memory|Abort|abort|^GC_ENV"

echo "gpu_cfl: group=$GROUP${GRID:+ grid=$GRID} job ${SLURM_JOB_ID:-local} on ${SLURM_JOB_NODELIST:-?} ($NNODES nodes), commit $COMMIT"
echo "  binary $BIN  $(ls -l --time-style=+%F_%R $HBIN 2>&1 | awk '{print $6}')   results $OUT   time limit ${CTM_TIMEOUT_FACTOR} x expected"
[ -x $HBIN ] || { echo "ERROR: missing binary $HBIN (build it: scripts/gpu_cfl/build_cufftmp_cfl.sh)"; exit 2; }
grep -aq -- '--cfl-mode' $HBIN || { echo "ERROR: $HBIN has no --cfl-mode (old source? git checkout gpu-adaptive-cfl and rebuild)"; exit 2; }

if [ -n "$SLURM_JOB_ID" ]; then
    MN_PREWARM=0 job_containers_init
    t0=$(date +%s); srun --ntasks-per-node=1 --time=20 $M true >/dev/null 2>$OUT/prewarm.err || srun --ntasks-per-node=1 --time=20 $M true >/dev/null 2>>$OUT/prewarm.err \
        || echo "WARNING: could not create the container on all nodes (see $OUT/prewarm.err)"
    echo "container ready on all nodes in $(( $(date +%s) - t0 )) s"
fi
echo

# gc_launch <gpus> <time limit min> <args...>: one rank per GPU, as gf_launch of gpu_final.sbatch (bind_hca.sh across nodes)
gc_launch() {
    local g=$1 tl=$2; shift 2
    local nn=$(( (g + 7) / 8 )) rpn pre="" inner
    rpn=$(( g / nn ))
    [ $nn -gt 1 ] && pre=/work/build/bind_hca.sh
    inner="for v in \$(env | sed -n 's/^\(NS_[A-Za-z0-9_]*\)=.*/\1/p'); do unset \$v; done; export NS_MODE=gpu; source /work/build/run_env.sh; \
        export GC_RUN=1 ${GC_ENV:-}; \
        [ \${SLURM_PROCID:-0} = 0 ] && echo \"GC_ENV: \$(env | grep -E '^(NS_|CUDA_VISIBLE_DEVICES|NVSHMEM_|UCX_TLS|UCX_NET)' | sort | tr '\n' ' ')\"; \
        exec $pre $BIN $*"
    srun --mpi=pmix -N $nn --ntasks-per-node=$rpn --cpus-per-task=16 --time=$tl $M bash -c "$inner"
}
NBAD=0
# R <label> <gpus> <expected s> <solver args...>: one run, its result lines, status
R() {
    local label=$1 g=$2 exp=$3; shift 3
    local nn=$(( (g + 7) / 8 )) raw tmo tl st
    if [ $nn -gt $NNODES ]; then echo ">>> $label skipped: needs $nn nodes, the job has $NNODES"; NBAD=$((NBAD + 1)); return; fi
    raw=$OUT/$label.txt
    tmo=$(awk -v e=$exp -v f=$CTM_TIMEOUT_FACTOR 'BEGIN { t = f * e; print (t < 180 ? 180 : int(t)) }'); tl=$(( tmo / 60 + 2 ))
    echo ">>> [$(date +%H:%M:%S)] $label | gpus=$g nodes=$nn limit=${tmo}s | $*"
    mn_run $label $raw $tmo gc_launch $g $tl "$@"
    grep -aE "$KEEP" $raw | awk '!seen[$0]++' | head -30
    st=$MN_STATUS
    if [ $st = ERROR ] && grep -aqE "^BLOWUP|^GPU_CFL_CAP_HIT" $raw; then st=BLOWUP; fi
    if [ $st != OK ] && grep -aqiE "out of memory|cudaErrorMemoryAllocation|CUFFT_ALLOC_FAILED|nvshmem.*(alloc|heap)" $raw; then st=OOM; fi
    echo "<<< $label exit=$MN_RC status=$st retries=$MN_RETRIES"
    echo "RESULT $COMMIT ${SLURM_JOB_ID:-local} $label $st" >> $OUT/status.txt
    [ $st = OK ] || NBAD=$((NBAD + 1))
    echo
}
# value of key=... in the first line starting with <tag> of a run file
kv() { grep -a -m1 "^$2" $OUT/$1.txt 2>/dev/null | tr ' ' '\n' | sed -n "s/^$3=//p" | head -1; }
cmp_max() {   # <label a> <label b>: are the maxS columns of the DT lines identical?
    if cmp -s <(awk '$1=="DT"{print $2,$5}' $OUT/$1.txt) <(awk '$1=="DT"{print $2,$5}' $OUT/$2.txt) \
       && [ "$(grep -ac '^DT ' $OUT/$1.txt)" -gt 0 ]; then echo "  maxS bitwise equal: $1 = $2 ($(grep -ac '^DT ' $OUT/$1.txt) steps)"
    else echo "  maxS DIFFERENT (or missing): $1 vs $2"; NBAD=$((NBAD + 1)); fi
}
have_py() { command -v python3 >/dev/null 2>&1; }

case $GROUP in
dry)
    for g in ${GC_DRY_NGPU:-1 4}; do
        R dry_N64_g${g}_n1_verify_off_r1 $g 90 64 64 64 5e-5 10 verify
        l2=$(awk '/L2 error/ {print $NF; exit}' $OUT/dry_N64_g${g}_n1_verify_off_r1.txt)
        [ "$l2" = 6.0041e-10 ] && echo "  L2 $l2 OK" || { echo "  L2 '$l2' != 6.0041e-10"; NBAD=$((NBAD + 1)); }
        for im in fused cub host; do
            R dry_N64_g${g}_n1_measure_${im}_r1 $g 90 64 64 64 0.005 10 bench $TG --cfl-mode measure --reduce-impl $im --print-every 1
        done
        cmp_max dry_N64_g${g}_n1_measure_fused_r1 dry_N64_g${g}_n1_measure_cub_r1
        cmp_max dry_N64_g${g}_n1_measure_fused_r1 dry_N64_g${g}_n1_measure_host_r1
        R dry_N64_g${g}_n1_adaptive_fused_r1 $g 90 64 64 64 0 2000 bench $TG --cfl-mode adaptive --cfl 0.9 --cfl-visc 1.0 --t-end 1 --print-every 1
        echo "  adaptive to t=1: steps $(kv dry_N64_g${g}_n1_adaptive_fused_r1 GPU_CFL_SUMMARY steps) (CPU and 1-GPU laptop run: 12)"
    done ;;
nyq)
    NYG=${GC_NYQ_NGPU:-4 1}; G4=${NYG%% *}
    for g in $NYG; do for nq in zero keep; do
        R nyq_N64_g${g}_n1_nyq${nq}_off_s50_r1 $g 90 64 64 64 0.01 50 bench --ic tg --nu 0.000625 --nyquist $nq --print-every 1
        R nyq_N64_g${g}_n1_nyq${nq}_off_s1000_r1 $g 120 64 64 64 0.01 1000 bench --ic tg --nu 0.000625 --nyquist $nq --print-every 50
    done; done
    for N in 64 128; do
        for im in fused cub host; do
            R nyq_N${N}_g${G4}_n1_measure_${im}_r1 $G4 90 $N $N $N 0.005 30 bench $TG --cfl-mode measure --reduce-impl $im --print-every 1
        done
        cmp_max nyq_N${N}_g${G4}_n1_measure_fused_r1 nyq_N${N}_g${G4}_n1_measure_cub_r1
        cmp_max nyq_N${N}_g${G4}_n1_measure_fused_r1 nyq_N${N}_g${G4}_n1_measure_host_r1
    done
    echo "=============== Nyquist validation against the CPU FFTW solver (scripts/gpu_cfl/ref, NS_NYQ0=1 / 0)"
    if have_py; then
        for g in $NYG; do for nq in zero keep; do [ $nq = zero ] && c=1 || c=0
            for st in 50 1000; do
                ref=$SRCD/ref/cpu_N64_tg_nyq${c}_s$st.txt
                echo "-- $g GPU(s), --nyquist $nq, $st steps vs $(basename $ref):"
                python3 $SRCD/compare_dt.py $ref $OUT/nyq_N64_g${g}_n1_nyq${nq}_off_s${st}_r1.txt $([ $st = 1000 ] && echo "--tol 1e-9") | tail -2
            done
        done; done
    else echo "python3 not found on $(hostname): run scripts/gpu_cfl/compare_dt.py on the files later"; fi ;;
tg)
    T="$TG --cfl-visc 1.0"; g=${GC_TG_GPUS:-4}; nn=$(( (g + 7) / 8 ))
    R tg_N256_g${g}_n${nn}_ref_off_r1 $g 900 256 256 256 0.00125 16000 bench $T --print-every 80
    for p in "0.5 4054" "0.75 2703" "0.9 2252"; do set -- $p
        R tg_N256_g${g}_n${nn}_fixed_off_C$1_r1 $g 400 256 256 256 $(awk -v n=$2 'BEGIN { printf "%.17g", 20 / n }') $2 bench $T --print-every 10
    done
    for C in 0.5 0.75 0.9; do
        R tg_N256_g${g}_n${nn}_adaptive_fused_C${C}_r1 $g 400 256 256 256 0 20000 bench $T --cfl-mode adaptive --cfl $C --t-end 20 --print-every 1
    done
    echo "=============== 256^3 summary (CPU: steps 2236 / 1491 / 1242 adaptive, E_ref(20)=0.02160165 eps_ref(20)=0.001890447)"
    for f in $OUT/tg_*.txt; do l=$(basename $f .txt)
        printf "%-40s steps=%-6s wall=%-10s %s\n" $l "$(awk '/Total steps:/ {print $NF; exit}' $f)" \
            "$(awk '/Total wall time:/ {print $(NF-1); exit}' $f)" "$(grep -a -m1 '^FINAL' $f)"
    done ;;
overhead)
    # GC_OVH_ANY_GRID=1: any grid (script test on a small grid; give GC_NGPU)
    [[ $GRID =~ ^(256|512|1024|2048)$ ]] || [ "${GC_OVH_ANY_GRID:-0}" = 1 ] || { echo "ERROR: overhead needs a grid 256|512|1024|2048"; exit 1; }
    case $GRID in 256) NG="1 4"; EXP=120;; 512) NG="1 4 8"; EXP=180;; 1024) NG="4 8 16"; EXP=300;; 2048) NG="16 32"; EXP=600;; *) NG=1; EXP=120;; esac
    NG=${GC_NGPU:-$NG}
    MODES="off:- measure:fused measure:cub"; [ $GRID -le 512 ] && MODES="$MODES measure:host"
    for rep in $(seq $REP); do
        echo "=============== repetition $rep / $REP"
        for g in $NG; do nn=$(( (g + 7) / 8 )); for mi in $MODES; do
            m=${mi%:*}; im=${mi#*:}
            extra="--cfl-mode $m"; [ $im != - ] && extra="$extra --reduce-impl $im"
            R ovh_N${GRID}_g${g}_n${nn}_${m}_${im/-/none}_r$rep $g $EXP $GRID $GRID $GRID 0.001 110 bench $TG $extra \
                --warmup 10 --step-stats 1 --microbench 1
        done; done
    done
    echo "=============== CFL_STATS of this job"
    grep -a -H '^CFL_STATS' $OUT/ovh_*.txt | sed 's|.*/||; s|\.txt:CFL_STATS||' | awk '{print $1, $10, $11, $13, $14, $15, $16}' ;;
large)
    g=${GC_LARGE_GPUS:-16}; nn=$(( (g + 7) / 8 ))
    T="$TG --cfl-visc 1.0"
    R large_N1024_g${g}_n${nn}_adaptive_fused_C0.9_r1 $g 2400 1024 1024 1024 0 40000 bench $T --cfl-mode adaptive --cfl 0.9 --t-end 10 --print-every 1
    dmin=$(kv large_N1024_g${g}_n${nn}_adaptive_fused_C0.9_r1 GPU_CFL_SUMMARY dt_min)
    if [ -n "$dmin" ]; then
        ns=$(awk -v d=$dmin 'BEGIN { n = 10 / d; m = int(n); if (m < n) m++; print m }')
        dt=$(awk -v n=$ns 'BEGIN { printf "%.17g", 10 / n }')
        echo "  fixed baseline: dt_min=$dmin -> NSTEPS=$ns dt=$dt"
        R large_N1024_g${g}_n${nn}_fixed_off_C0.9_r1 $g 3600 1024 1024 1024 $dt $ns bench $T --print-every 10
    else echo "  no dt_min from the adaptive run: fixed baseline not run"; NBAD=$((NBAD + 1)); fi ;;
*) echo "ERROR: group '$GROUP' (dry|nyq|tg|overhead <grid>|large)"; exit 1 ;;
esac

[ -n "$SLURM_JOB_ID" ] && cleanup_all
echo "=============== $(grep -c . $OUT/status.txt 2>/dev/null) runs, not OK: $NBAD   results: $OUT"
[ $NBAD -gt 0 ] && { echo "gpu_cfl: $NBAD run(s)/check(s) not OK -> exit 3"; exit 3; }
echo "gpu_cfl: all OK"
exit 0
