#!/bin/bash
# build_accfft_gpu.sh — build AccFFT's GPU library (libaccfft_gpu.a, double precision) WITHOUT CMake, install it,
# then build the solver NavierStokes_periodic_accfft_gpu.cu -> ns_accfft_gpu.
#
# Why no CMake: scripts/gpu/accfft_gpu_check.sh (11-22, container CUDA 12.5): configuration A (AccFFT's own arch list,
#   which contains compute_35, dropped in CUDA 12) built 0 of 9 examples; configuration B (sm_80) already failed in the
#   CMake configure step. The library is four source files, so they are compiled directly:
#     src/transpose_cuda.cu                                       nvcc   (local-transpose / memcpy kernels)
#     src/transpose_gpu.cpp  src/accfft_gpu.cpp  src/accfft_common.cpp  mpicxx (host side, cuFFT plans, transposes)
#   all with -DENABLE_GPU -O3 (CMake's flags: -DENABLE_GPU, -O3, OpenMP; nvcc: -fno-strict-aliasing -lineinfo).
#   Left out on purpose: src/accfft_gpuf.cpp (single precision: the solver is double), src/operators_*.{cpp,cu}
#   (accfft_utils_gpu: gradient/laplacian helpers the solver does not use), the CPU sources. include/parUtils.txx and
#   ompUtils.txx are header-only (no .cpp). accfft_common.cpp calls fftw_malloc / fftw_init_threads, so the link
#   needs FFTW (-lfftw3_omp -lfftw3); the solver links the result with -lcufft.
# Patches: every scripts/gpu/accfft_gpu_patches/*.patch is applied (patch -p1, in name order) to a COPY of the source
#   in the build directory; the source tree itself is never modified. No patch is needed for CUDA 12.5 / GCC 11 (the
#   compute_35 problem is a CMake default, not the code). Patches (add one only with a line saying why):
#   0001-method12-wait-isend.patch  correctness, transpose method 12 (forward fast_transpose_cuda_v1_2 / _v1_2_h and
#     the -12 branches of fast_transpose_cuda_v_i / _v_hi): the MPI_Isend requests were never completed, so the next
#     transpose overwrote the pinned send buffer while a peer could still be receiving from it -> wrong and
#     non-reproducible results (workstation, 128^3 bench, 4 ranks: energy off by 2.5e-9..1.2e-8 relative, only with
#     method 12). One MPI_Waitall(nprocs, s_request, MPI_STATUSES_IGNORE) after the receive loop in each of the four
#     places. ACCFFT_MEASURE may choose method 12 (it did for 2 and 4 ranks here), so this matters for the default.
#
# Settings (environment, defaults: workstation / supercomputer container; the container is recognised by
# /etc/profile.d/ns3d_env.sh, which is then sourced):
#   ACCFFT_SRC         AccFFT source       ~/src/accfft            | first of /work/src/accfft /opt/src/accfft /opt/accfft-src
#   ACCFFT_GPU_PREFIX  install directory   ~/opt/accfft_gpu        | /work/opt/accfft_gpu      (lib/ include/ BUILD_INFO)
#   ACCFFT_GPU_ARCH    sm_XX               86 (RTX 3050)           | 80 (A100)
#   CUDA_ROOT          CUDA toolkit        ~/opt/cuda-12.5 if present, else the nvcc in PATH | $NVHPC_ROOT/cuda/12.5
#   CUFFT_LIB          libcufft.so         $CUDA_ROOT/lib64/libcufft.so | $NVHPC_ROOT/math_libs/12.5/targets/x86_64-linux/lib/libcufft.so
#                                          (cufft.h is taken from <dir of CUFFT_LIB>/../include)
#   FFTW_ROOT          FFTW 3              /usr                    | /opt/fftw3
#   ACCFFT_GPU_OUT     solver output dir   <repo>/build/bin_accfft_gpu | /work/build/bin_gpu_new (never bin_gcc)
#   ACCFFT_GPU_BUILD   build directory     $ACCFFT_GPU_PREFIX/build (wiped at every run)
#   ACCFFT_GPU_SKIP_LIB=1  only rebuild the solver against the installed library
# Run on the supercomputer (a compute node, no GPU needed for building):
#   source ~/guohaojie/runs/common.sh
#   srun -N1 -n1 -c16 --time=20 --exclude=cn34,cn18,cn25 $M bash /work/src/NavierStockes-3D/scripts/gpu/build_accfft_gpu.sh
# Workstation: bash scripts/gpu/build_accfft_gpu.sh
# Output: "STEP <name> OK|FAIL"; on FAIL the last 30 lines of that step's log. Logs: $ACCFFT_GPU_BUILD/*.log and
#   <OUT>/ns_accfft_gpu.log. The solver is written as ns_accfft_gpu.new and renamed only after a successful link.
# Exit code: 0 all OK, 1 a step failed.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
if [ -f /etc/profile.d/ns3d_env.sh ]; then
    source /etc/profile.d/ns3d_env.sh; SITE=hpc
else
    SITE=local
fi
if [ $SITE = hpc ]; then
    SRC=${ACCFFT_SRC:-}
    if [ -z "$SRC" ]; then for d in /work/src/accfft /opt/src/accfft /opt/accfft-src; do [ -f $d/src/accfft_gpu.cpp ] && { SRC=$d; break; }; done; fi
    PREFIX=${ACCFFT_GPU_PREFIX:-/work/opt/accfft_gpu}
    ARCH=${ACCFFT_GPU_ARCH:-80}
    CUDA_ROOT=${CUDA_ROOT:-$NVHPC_ROOT/cuda/12.5}
    CUFFT_LIB=${CUFFT_LIB:-$NVHPC_ROOT/math_libs/12.5/targets/x86_64-linux/lib/libcufft.so}
    FFTW_ROOT=${FFTW_ROOT:-/opt/fftw3}
    OUT=${ACCFFT_GPU_OUT:-/work/build/bin_gpu_new}
else
    SRC=${ACCFFT_SRC:-$HOME/src/accfft}
    PREFIX=${ACCFFT_GPU_PREFIX:-$HOME/opt/accfft_gpu}
    ARCH=${ACCFFT_GPU_ARCH:-86}
    if [ -z "${CUDA_ROOT:-}" ]; then
        if [ -x $HOME/opt/cuda-12.5/bin/nvcc ]; then CUDA_ROOT=$HOME/opt/cuda-12.5
        else CUDA_ROOT=$(dirname "$(dirname "$(command -v nvcc)")"); fi
    fi
    CUFFT_LIB=${CUFFT_LIB:-$CUDA_ROOT/lib64/libcufft.so}
    FFTW_ROOT=${FFTW_ROOT:-/usr}
    OUT=${ACCFFT_GPU_OUT:-$REPO/build/bin_accfft_gpu}
fi
W=${ACCFFT_GPU_BUILD:-$PREFIX/build}
case "$OUT" in */bin_gcc|*/bin_gcc/) echo "refusing to build into $OUT (used by the CPU jobs)"; exit 1 ;; esac
NVCC=$CUDA_ROOT/bin/nvcc
export PATH=$CUDA_ROOT/bin:$PATH
CUFFT_DIR=$(dirname "$CUFFT_LIB")
CUFFT_INC=$(cd "$CUFFT_DIR/../include" 2>/dev/null && pwd)
[ -f "$CUFFT_INC/cufft.h" ] || CUFFT_INC=$CUDA_ROOT/include
FFTW_INC=$FFTW_ROOT/include
FFTW_LIBDIR=""
for d in $FFTW_ROOT/lib $FFTW_ROOT/lib64 $FFTW_ROOT/lib/x86_64-linux-gnu; do
    ls $d/libfftw3_omp.* >/dev/null 2>&1 && ls $d/libfftw3.* >/dev/null 2>&1 && { FFTW_LIBDIR=$d; break; }
done

echo "build_accfft_gpu: site=$SITE"
echo "  AccFFT source : $SRC ($(git -C "$SRC" log -1 --format='%h %H %ad' --date=short 2>/dev/null || echo 'no git'))"
echo "  install       : $PREFIX   build dir: $W   solver -> $OUT/ns_accfft_gpu"
echo "  arch          : sm_$ARCH"
echo "  nvcc          : $NVCC ($($NVCC --version 2>/dev/null | tail -1))"
echo "  mpicxx        : $(command -v mpicxx) ($(mpicxx --version 2>/dev/null | head -1))"
echo "  CUDA_ROOT     : $CUDA_ROOT"
echo "  cuFFT         : $CUFFT_LIB   (cufft.h in $CUFFT_INC)"
echo "  FFTW          : include $FFTW_INC   lib ${FFTW_LIBDIR:-NOT FOUND (needs libfftw3 and libfftw3_omp)}"
fail=0
pre() {   # pre <what> <test...>
    local what=$1; shift
    if "$@"; then echo "STEP check $what OK"; else echo "STEP check $what FAIL"; fail=1; fi
}
pre "AccFFT source" test -f "$SRC/src/accfft_gpu.cpp"
pre "nvcc" test -x "$NVCC"
pre "mpicxx" command -v mpicxx >/dev/null
pre "libcufft.so" test -e "$CUFFT_LIB"
pre "cufft.h" test -f "$CUFFT_INC/cufft.h"
pre "fftw3.h" test -f "$FFTW_INC/fftw3.h"
pre "FFTW libraries" test -n "$FFTW_LIBDIR"
[ $fail = 0 ] || { echo "build_accfft_gpu: missing prerequisites -> nothing built"; exit 1; }

step() {   # step <name> <log> <command...>
    local name=$1 log=$2; shift 2
    if "$@" > "$log" 2>&1; then echo "STEP $name OK"; return 0; fi
    echo "STEP $name FAIL ($log), last 30 lines:"; tail -30 "$log" | sed 's/^/    | /'; return 1
}

if [ "${ACCFFT_GPU_SKIP_LIB:-0}" != 1 ]; then
    rm -rf "$W"; mkdir -p "$W" || exit 1
    # copy of the source (without .git); patches go on the copy only
    step "copy source" $W/copy.log bash -c "cd '$SRC' && tar --exclude=.git --exclude='build*' -cf - . | (cd '$W' && mkdir src-copy && cd src-copy && tar xf -)" || exit 1
    S=$W/src-copy
    npatch=0
    for p in $(ls "$HERE"/accfft_gpu_patches/*.patch 2>/dev/null | sort); do
        step "patch $(basename $p)" $W/patch_$(basename $p .patch).log patch -p1 -d "$S" -i "$p" || exit 1
        npatch=$((npatch + 1))
    done
    echo "  patches applied: $npatch"
    INC="-I$S/include -I$CUDA_ROOT/include -I$CUFFT_INC -I$FFTW_INC"
    mkdir -p $W/obj
    step "nvcc transpose_cuda.cu" $W/transpose_cuda.log \
        $NVCC -O3 -DENABLE_GPU -arch=sm_$ARCH -ccbin mpicxx -Xcompiler -fno-strict-aliasing,-fopenmp -lineinfo \
        $INC -c $S/src/transpose_cuda.cu -o $W/obj/transpose_cuda.o || exit 1
    for f in transpose_gpu accfft_gpu accfft_common; do
        step "mpicxx $f.cpp" $W/$f.log \
            mpicxx -O3 -DENABLE_GPU -fopenmp -fno-strict-aliasing $INC -c $S/src/$f.cpp -o $W/obj/$f.o || exit 1
    done
    step "ar libaccfft_gpu.a" $W/ar.log ar rcs $W/libaccfft_gpu.a $W/obj/transpose_cuda.o $W/obj/transpose_gpu.o \
        $W/obj/accfft_gpu.o $W/obj/accfft_common.o || exit 1
    # install: library, every header of the (patched) copy, build information
    inst() {
        rm -rf "$PREFIX/lib" "$PREFIX/include" && mkdir -p "$PREFIX/lib" "$PREFIX/include" &&
        cp $W/libaccfft_gpu.a "$PREFIX/lib/" && cp $S/include/*.h $S/include/*.txx "$PREFIX/include/" &&
        { echo "AccFFT GPU library built by scripts/gpu/build_accfft_gpu.sh on $(date '+%F %T') ($(hostname))"
          echo "source: $SRC $(git -C "$SRC" log -1 --format='%H %ad' --date=short 2>/dev/null)"
          echo "patches: $npatch $(ls "$HERE"/accfft_gpu_patches/*.patch 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')"
          echo "nvcc: $($NVCC --version | tail -1)   arch: sm_$ARCH"
          echo "mpicxx: $(mpicxx --version | head -1)"
          echo "objects: transpose_cuda.o transpose_gpu.o accfft_gpu.o accfft_common.o (-DENABLE_GPU -O3)"; } > "$PREFIX/BUILD_INFO"
    }
    step "install $PREFIX" $W/install.log inst || exit 1
    echo "  undefined symbols of libaccfft_gpu.a resolved by cuFFT/CUDA/MPI/FFTW/OpenMP at link time:" \
         "$(nm -u $W/libaccfft_gpu.a 2>/dev/null | awk '{print $2}' | grep -E '^(cufft|cuda|fftw|MPI|omp|GOMP)' | sed -E 's/_.*//' | sort -u | tr '\n' ' ')"
else
    echo "  ACCFFT_GPU_SKIP_LIB=1: using the installed $PREFIX/lib/libaccfft_gpu.a"
    [ -f "$PREFIX/lib/libaccfft_gpu.a" ] || { echo "STEP library FAIL: $PREFIX/lib/libaccfft_gpu.a missing"; exit 1; }
fi

# ---- solver (flags as build_heffte_gpu.sh)
mkdir -p "$OUT" || exit 1
RPN="-Xlinker -rpath,$CUFFT_DIR -Xlinker -rpath,$FFTW_LIBDIR"
[ -d "$CUDA_ROOT/lib64" ] && RPN="$RPN -Xlinker -rpath,$CUDA_ROOT/lib64"
name=ns_accfft_gpu
if step "solver $name" $OUT/$name.log \
        $NVCC -O3 -std=c++17 -arch=sm_$ARCH -ccbin mpicxx -Xcompiler -fopenmp "$REPO/NavierStokes_periodic_accfft_gpu.cu" \
        -I"$REPO" -I"$PREFIX/include" -I"$CUDA_ROOT/include" -I"$CUFFT_INC" -I"$FFTW_INC" \
        -L"$PREFIX/lib" -laccfft_gpu -L"$CUFFT_DIR" -lcufft -L"$FFTW_LIBDIR" -lfftw3_omp -lfftw3 -lm $RPN \
        -o "$OUT/$name.new"; then
    mv -f "$OUT/$name.new" "$OUT/$name"
    echo "  solver commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo ?)$([ -n "$(git -C "$REPO" status --porcelain -- NavierStokes_periodic_accfft_gpu.cu 2>/dev/null)" ] && echo ' (+ uncommitted or untracked changes)')"
    ls -l "$OUT/$name"
else
    rm -f "$OUT/$name.new"; exit 1
fi
echo "build_accfft_gpu: all steps OK"
exit 0
