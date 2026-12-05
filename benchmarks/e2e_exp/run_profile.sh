#!/usr/bin/env bash
set -u
if (( $# != 5 )); then
    echo "Usage: $0 PYTHON IMAGE PARAMS RESULTS CPU_LIST" >&2
    exit 2
fi
python=$1
image=$2
params=$3
out=$4
IFS=, read -ra cpu_order <<< "$5"
mkdir -p "$out" || exit
export PYTHONPATH="$PWD/tests" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_WAIT_POLICY=PASSIVE
export YOLO_CONFIG_DIR="$out/ultralytics"
unset GOMP_CPU_AFFINITY GOMP_SPINCOUNT MKL_NUM_THREADS MKL_DYNAMIC
failed=0
run() {
    local label=$1 rc
    shift
    printf '%s %s\n' "$(date -Is)" "$label"
    { printf 'command:'; printf ' %q' "$@"; printf '\n'; "$@"; } > "$out/$label.log" 2>&1
    rc=$?
    printf '%s\t%s\n' "$label" "$rc" | tee -a "$out/status.tsv"
    if (( rc )); then failed=1; tail -12 "$out/$label.log"; fi
}
run build make -f Makefile -f benchmarks/e2e_exp/profile.mk build/p1/libyolov8s_profile.so bench-memory CC=gcc
run build-fma gcc -std=c11 -Wall -Wextra -O3 -mavx512f -fopenmp -o build/p1/fma_peak.x benchmarks/e2e_exp/fma_peak.c
run disassembly objdump -d build/p1/fma_peak.x
for threads in 1 4 8; do
    cpus=$(IFS=,; echo "${cpu_order[*]:0:threads}")
    places=$(printf '{%s},' "${cpu_order[@]:0:threads}")
    export OMP_NUM_THREADS=$threads OMP_PLACES=${places%,}
    for trial in 1 2 3 4 5; do
        run "fma-$threads-$trial" perf stat -x, -o "$out/fma-$threads-$trial.csv" \
            -e cycles:u,ref-cycles:u,instructions:u taskset -c "$cpus" build/p1/fma_peak.x 180000
    done
    run "empty-$threads" taskset -c "$cpus" build/p1/fma_peak.x 0
    for side in 640 1024 2048; do
        run "core-$side-$threads" taskset -c "$cpus" "$python" benchmarks/e2e_exp/operator_profile.py "$side" "$cpus" \
            --image "$image" --library build/p1/libyolov8s_profile.so --params "$params" --out "$out/core-$side-$threads.json"
    done
    run "ports-1024-$threads" taskset -c "$cpus" "$python" benchmarks/e2e_exp/operator_profile.py 1024 "$cpus" \
        --image "$image" --library build/p1/libyolov8s_profile.so --params "$params" --mode ports \
        --wall-trials 0 --out "$out/ports-1024-$threads.json"
done
export OMP_NUM_THREADS=1 OMP_PLACES="{${cpu_order[0]}}"
for trial in 1 2 3; do
    run "memory-$trial" taskset -c "${cpu_order[0]}" build/memory/bench_memory_kernels.x warm "$trial"
    run "stores-$trial" taskset -c "${cpu_order[0]}" build/memory/bench_l1_store.x "$trial"
done
perf stat -a -C "${cpu_order[0]}" -e uncore_imc_0/cas_count_read/,uncore_imc_0/cas_count_write/ -- sleep 0.25 \
    > "$out/uncore-access.log" 2>&1
printf 'finished\t%s\n' "$failed" | tee -a "$out/status.tsv"
exit "$failed"
