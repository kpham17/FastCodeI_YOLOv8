#!/usr/bin/env bash
set -u
if (( $# != 8 )); then
    echo "Usage: $0 PYTHON CHECKPOINT IMAGE V2_PARAMS RESULTS CPU_LIST OLD_LIBRARY V1_PARAMS" >&2
    exit 2
fi
python=$1
checkpoint=$2
image=$3
params=$4
out=$5
IFS=, read -ra cpu_order <<< "$6"
old_library=$7
old_params=$8
mkdir -p "$out" || exit
export PYTHONPATH="$PWD/tests" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_WAIT_POLICY=PASSIVE
export YOLO_CONFIG_DIR="$out/ultralytics"
unset GOMP_CPU_AFFINITY GOMP_SPINCOUNT MKL_NUM_THREADS MKL_DYNAMIC
failed=0
run() {
    local backend=$1 side=$2 threads=$3 sample_count=$4 repeat=$5
    local cpus places log label status
    cpus=$(IFS=,; echo "${cpu_order[*]:0:threads}")
    places=$(printf '{%s},' "${cpu_order[@]:0:threads}")
    label=$backend-$side-$threads-$repeat
    log=$out/$label.log
    printf '%s %s\n' "$(date -Is)" "$label"
    OMP_NUM_THREADS=$threads OMP_PLACES=${places%,} taskset -c "$cpus" "$python" benchmarks/e2e_exp/latency.py \
        "$backend" "$side" "$cpus" --checkpoint "$checkpoint" --image "$image" --params "$params" \
        --library build/p1/libyolov8s.so --old-library "$old_library" --old-params "$old_params" \
        --trials "$sample_count" --out "$out/$label.json" > "$log" 2>&1
    status=$?
    printf '%s\t%s\n' "$label" "$status" | tee -a "$out/status.tsv"
    if (( status )); then failed=1; tail -12 "$log"; fi
}
case ${E2E_RUN:-all} in
    all)
        for threads in 1 2 4 8; do
            for side in 640 1024 2048; do
                run native "$side" "$threads" 5 1
                run pytorch "$side" "$threads" 5 1
            done
        done
        run ab 1024 1 13 1
        ;;
    smoke)
        run native 640 1 5 smoke
        run native 640 4 5 smoke
        run pytorch 640 4 5 smoke
        ;;
esac
printf 'finished\t%s\n' "$failed" | tee -a "$out/status.tsv"
exit "$failed"
