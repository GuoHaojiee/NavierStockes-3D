#!/bin/bash
# build_cufftmp_cfl.sh — build the cuFFTMp solver with --nyquist / --cfl-mode (NavierStokes_periodic_cufftmp_multinode.cu)
# inside the GCC/NVHPC container, with the cuFFTMp flags of scripts/compile_all.sh, as ns_cufftmp_cfl in a SEPARATE
# directory (default /work/build/bin_gpu_new). bin_gcc/ns_cufftmp_multinode (used by gpu_final.sbatch) is not touched.
# Run on a compute node (see docs/cluster_runbook.md):
#   source ~/guohaojie/runs/common.sh
#   srun -N1 -n1 -c16 --gres=gpu:1 --time=20 --exclude=cn34,cn18,cn25 $M bash /work/src/NavierStockes-3D/scripts/gpu_cfl/build_cufftmp_cfl.sh
# The compiler log is <OUT>/ns_cufftmp_cfl.log. The binary is written as .new and renamed only after a successful link,
# so a failed build keeps the previous binary.
source /etc/profile.d/ns3d_env.sh
SRC=${GC_SRC:-/work/src/NavierStockes-3D}; OUT=${GC_OUT:-/work/build/bin_gpu_new}
case "$OUT" in */bin_gcc|*/bin_gcc/) echo "refusing to build into $OUT (used by the other jobs)"; exit 1 ;; esac
mkdir -p $OUT; cd $SRC || exit 1
name=ns_cufftmp_cfl
echo "source $(git -C $SRC rev-parse --short HEAD 2>/dev/null || echo ?) ($(git -C $SRC rev-parse --abbrev-ref HEAD 2>/dev/null))" \
     " nvcc: $(nvcc --version | tail -1)  CUFFTMP_HOME=$CUFFTMP_HOME  NVSHMEM_HOME=$NVSHMEM_HOME -> $OUT/$name"
if nvcc -O3 -std=c++17 -arch=sm_80 NavierStokes_periodic_cufftmp_multinode.cu \
        -I$CUFFTMP_HOME/include/cufftmp -I$NVSHMEM_HOME/include -I$MPI_HOME/include \
        -L$CUFFTMP_HOME/lib -L$NVSHMEM_HOME/lib -L$MPI_HOME/lib -lcufftMp -lnvshmem_host -lcufft -lmpi -lm \
        -Xlinker -rpath,$CUFFTMP_HOME/lib -Xlinker -rpath,$NVSHMEM_HOME/lib -o $OUT/$name.new > $OUT/$name.log 2>&1; then
    mv -f $OUT/$name.new $OUT/$name
    # the binary must know the new options (a stale source tree would build the old solver)
    if grep -aq -- '--cfl-mode' $OUT/$name && grep -aq -- '--nyquist' $OUT/$name; then echo "OK   $name"
    else echo "FAIL $name: built, but without --cfl-mode/--nyquist (is $SRC on branch gpu-adaptive-cfl?)"; exit 1; fi
else
    rm -f $OUT/$name.new; echo "FAIL $name (see $OUT/$name.log)"; tail -20 $OUT/$name.log; exit 1
fi
ls -l $OUT/$name
