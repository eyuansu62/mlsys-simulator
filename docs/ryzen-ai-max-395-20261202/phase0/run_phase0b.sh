#!/bin/bash
# Phase-0 follow-up: larger CPU triad, then all HIP sections.
set -u
cd "$(dirname "$0")"
ROCM=/opt/rocm
mkdir -p out
STAMP=$(date +%Y%m%d-%H%M%S)

echo "[0/6] CPU triad large array (4e8 floats per array, 4.8 GB total)"
sed 's/#define N 200000000L/#define N 400000000L/' cpu_triad.c > bin_cpu_triad_large.c
gcc -O3 -fopenmp -o bin_cpu_triad_large bin_cpu_triad_large.c -lm
OMP_NUM_THREADS=1 ./bin_cpu_triad_large > out/cpu_triad_large_1t_$STAMP.txt 2>&1
OMP_NUM_THREADS=32 ./bin_cpu_triad_large > out/cpu_triad_large_32t_$STAMP.txt 2>&1

echo "[1/6] compile HIP microbench"
$ROCM/bin/hipcc -O3 -o bin_hipmb hip_microbench.cpp -lhipblas -lamdhip64 || exit 1

echo "[2/6] bw"
./bin_hipmb bw > out/hip_bw_$STAMP.txt 2>&1
echo "[3/6] gemm"
./bin_hipmb gemm > out/hip_gemm_$STAMP.txt 2>&1
echo "[4/6] launch"
./bin_hipmb launch > out/hip_launch_$STAMP.txt 2>&1

echo "[5/6] sustained 90s with sampling"
(
    i=0
    while :; do
        {
            echo "=== sample $(date +%s) ==="
            amd-smi metric 2>/dev/null | egrep -i "SOCKET_POWER|GFX_CLOCK|GFX_ACTIVITY|MEM_ACTIVITY|TEMPERATURE|AVERAGE" | head -14
        } >> out/sustained_samples_$STAMP.txt
        i=$((i + 1))
        [ $i -ge 18 ] && break
        sleep 5
    done
) &
SAMP=$!
./bin_hipmb sustained 90 > out/hip_sustained_$STAMP.txt 2>&1
wait $SAMP 2>/dev/null || true

echo "[6/6] contention: CPU triad 32t || GPU d2d copy"
OMP_NUM_THREADS=32 ./bin_cpu_triad_large > out/contend_cpu_$STAMP.txt 2>&1 &
CP=$!
./bin_hipmb bw > out/contend_gpu_$STAMP.txt 2>&1 &
GP=$!
wait $CP 2>/dev/null
wait $GP 2>/dev/null
echo "done: out/"
tail -n 4 out/hip_bw_$STAMP.txt out/cpu_triad_large_32t_$STAMP.txt out/hip_sustained_$STAMP.txt
