#!/bin/bash
# Phase-0 measurement orchestration for the Ryzen AI MAX+ 395 (395-4).
# Run on the remote host. Captures everything into ./out with a run stamp.
set -u
cd "$(dirname "$0")"
ROCM=/opt/rocm
mkdir -p out
STAMP=$(date +%Y%m%d-%H%M%S)

{
    echo "host: $(hostname)  $(date -Is)"
    uname -a
    echo "cmdline: $(cat /proc/cmdline)"
    echo "lscpu: ---"
    lscpu
    amd-smi version 2>&1
    echo "gtt_total_bytes: $(cat /sys/class/drm/card0/device/mem_info_gtt_total)"
    echo "vis_vram_total_bytes: $(cat /sys/class/drm/card0/device/mem_info_vis_vram_total)"
    free -g
} > out/inventory_$STAMP.txt 2>&1

timeout 120 rocminfo > out/rocminfo_$STAMP.txt 2>&1 || true
amd-smi static --json > out/amd_smi_static_$STAMP.json 2>&1 || true
amd-smi metric > out/amd_smi_metric_idle_$STAMP.txt 2>&1 || true

echo "[1/6] CPU triad 1t"
gcc -O3 -fopenmp -o bin_cpu_triad cpu_triad.c -lm
OMP_NUM_THREADS=1 ./bin_cpu_triad > out/cpu_triad_1t_$STAMP.txt 2>&1
echo "[2/6] CPU triad 32t"
OMP_NUM_THREADS=32 ./bin_cpu_triad > out/cpu_triad_32t_$STAMP.txt 2>&1

echo "[3/6] HIP microbench: bw/gemm/launch"
$ROCM/bin/hipcc -O3 -o bin_hipmb hip_microbench.cpp -lhipblas -lamdhip64 || exit 1
./bin_hipmb bw > out/hip_bw_$STAMP.txt 2>&1
./bin_hipmb gemm > out/hip_gemm_$STAMP.txt 2>&1
./bin_hipmb launch > out/hip_launch_$STAMP.txt 2>&1

echo "[4/6] sustained 90s with power/clock sampling"
(
    i=0
    while :; do
        {
            echo "=== sample $(date +%s) ==="
            amd-smi metric 2>/dev/null | egrep -i "SOCKET_POWER|GFX_CLOCK|GFX_ACTIVITY|MEM_ACTIVITY|TEMPERATURE|AVERAGE" | head -12
        } >> out/sustained_samples_$STAMP.txt
        i=$((i + 1))
        [ $i -ge 18 ] && break
        sleep 5
    done
) &
SAMP=$!
./bin_hipmb sustained 90 > out/hip_sustained_$STAMP.txt 2>&1
wait $SAMP 2>/dev/null || true

echo "[5/6] contention: CPU triad 32t || GPU d2d copy"
OMP_NUM_THREADS=32 ./bin_cpu_triad > out/contend_cpu_$STAMP.txt 2>&1 &
CP=$!
./bin_hipmb bw > out/contend_gpu_$STAMP.txt 2>&1 &
GP=$!
wait $CP 2>/dev/null
wait $GP 2>/dev/null

echo "[6/6] done: out/"
ls -la out/
tail -n 4 out/hip_bw_$STAMP.txt out/cpu_triad_32t_$STAMP.txt out/hip_sustained_$STAMP.txt
