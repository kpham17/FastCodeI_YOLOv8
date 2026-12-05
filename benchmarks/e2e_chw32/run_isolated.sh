#!/usr/bin/env bash
set -u
if (( $# != 8 )); then
    echo "Usage: $0 PYTHON CHECKPOINT IMAGE PARAMS CHW16_LIB CHW32_LIB OUT CPU_LIST" >&2
    exit 2
fi
python=$1
checkpoint=$2
image=$3
params=$4
chw16=$5
chw32=$6
out=$7
IFS=, read -ra cpu_order <<< "$8"
mkdir -p "$out" build/p1-chw32 || exit
export PYTHONPATH="$PWD/tests" PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR="$out/ultralytics"
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_WAIT_POLICY=PASSIVE
unset MKL_NUM_THREADS MKL_DYNAMIC GOMP_CPU_AFFINITY GOMP_SPINCOUNT
failed=0
run() {
    local label=$1 rc
    shift
    printf '%s %s\n' "$(date -Is)" "$label"
    { printf 'command:'; printf ' %q' "$@"; printf '\n'; "$@"; } > "$out/$label.log" 2>&1
    rc=$?
    printf '%s\t%s\n' "$label" "$rc" | tee -a "$out/status.tsv"
    if (( rc )); then failed=1; tail -10 "$out/$label.log"; fi
}
run build-fma gcc -std=c11 -O3 -mavx512f -fopenmp -o build/p1-chw32/fma_peak.x benchmarks/e2e_exp/fma_peak.c
for width in 16 32; do
    run "build-memory-$width" gcc -std=c11 -O3 -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off \
        -mtune=skylake-avx512 -DMEMORY_BENCH_MATCHED "-DFASTCODE_ACTIVATION_BLOCK=$width" -Iinclude -Itests -Ibenchmarks \
        -o "build/p1-chw32/memory_bench_$width.x" benchmarks/bench_memory_kernels.c \
        kernels/universal_concat.c kernels/fused_upconcat.c kernels/residual_add.c -lm
done
run build-store gcc -std=c11 -O3 -march=native -Iinclude -Itests -Ibenchmarks \
    -o build/p1-chw32/l1_store.x benchmarks/bench_l1_store.c
for cores in 1 4 8; do
    cpus=$(IFS=,; echo "${cpu_order[*]:0:cores}")
    places=$(printf '{%s},' "${cpu_order[@]:0:cores}")
    export OMP_NUM_THREADS=$cores OMP_PLACES=${places%,}
    for trial in 1 2 3; do
        run "fma-$cores-$trial" perf stat -x, -o "$out/fma-$cores-$trial.csv" \
            -e cycles:u,ref-cycles:u,instructions:u taskset -c "$cpus" build/p1-chw32/fma_peak.x 180000
    done
    if (( cores == 4 )); then continue; fi
    for layout in chw16 chw32; do
        library=$chw16
        if [[ $layout == chw32 ]]; then library=$chw32; fi
        label=block-$layout-$cores
        run "$label" taskset -c "$cpus" "$python" benchmarks/e2e_chw32/isolated.py "$cpus" \
            --checkpoint "$checkpoint" --image "$image" --params "$params" --library "$library" --out "$out/$label.csv"
    done
done
export OMP_NUM_THREADS=1 OMP_PLACES="{${cpu_order[0]}}"
for trial in 1 2 3; do
    for width in 16 32; do
        run "memory-$width-$trial" taskset -c "${cpu_order[0]}" "build/p1-chw32/memory_bench_$width.x" warm "$trial"
    done
    run "stores-$trial" taskset -c "${cpu_order[0]}" build/p1-chw32/l1_store.x "$trial"
done
perf stat -a -C "${cpu_order[0]}" -e uncore_imc_0/cas_count_read/,uncore_imc_0/cas_count_write/ -- sleep 0.25 \
    > "$out/uncore-access.log" 2>&1
printf 'finished\t%s\n' "$failed" | tee -a "$out/status.tsv"
exit "$failed"
