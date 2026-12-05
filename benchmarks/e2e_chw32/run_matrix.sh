#!/usr/bin/env bash
set -u
if (( $# != 8 )); then
    echo "Usage: $0 PYTHON CHECKPOINT IMAGE PARAMS CHW16_LIB CHW32_LIB RESULTS CPU_LIST" >&2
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
mkdir -p "$out" || exit
export PYTHONPATH="$PWD/tests" PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR="$out/ultralytics"
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_WAIT_POLICY=PASSIVE
unset MKL_NUM_THREADS MKL_DYNAMIC GOMP_CPU_AFFINITY GOMP_SPINCOUNT
failed=0
run() {
    local label=$1 side=$2 cores=$3 block=$4 trial_count=$5
    local backend=native library=$chw16 cpus places name rc
    case $label in
        chw32) library=$chw32 ;;
        pytorch) backend=pytorch ;;
    esac
    cpus=$(IFS=,; echo "${cpu_order[*]:0:cores}")
    places=$(printf '{%s},' "${cpu_order[@]:0:cores}")
    name=$label-$side-$cores-$block
    printf '%s %s\n' "$(date -Is)" "$name"
    OMP_NUM_THREADS=$cores OMP_PLACES=${places%,} taskset -c "$cpus" "$python" benchmarks/e2e_exp/latency.py \
        "$backend" "$side" "$cpus" --checkpoint "$checkpoint" --image "$image" --params "$params" --library "$library" \
        --trials "$trial_count" --out "$out/$name.json" > "$out/$name.log" 2>&1
    rc=$?
    printf '%s\t%s\n' "$name" "$rc" | tee -a "$out/status.tsv"
    if (( rc )); then failed=1; tail -10 "$out/$name.log"; fi
    return "$rc"
}
cv_check() {
    "$python" -c '
import json, statistics as st, sys
groups = {}
for row in json.load(open(sys.argv[1]))["samples"]:
    if row["scope"] != "pack_only":
        groups.setdefault(row["scope"], []).append(row["elapsed_ms"])
sys.exit(0 if any(st.stdev(g) / st.mean(g) > 0.08 for g in groups.values()) else 1)
' "$1"
}
for cores in ${E2E_CORES:-1 2 4 8}; do
    for side in ${E2E_SIDES:-640 1024 2048}; do
        # Swap comparison order across adjacent configurations.
        if (( (side / 640 + cores) % 2 )); then
            order=(chw16 chw32 pytorch)
        else
            order=(pytorch chw32 chw16)
        fi
        for label in "${order[@]}"; do
            case " ${E2E_MATRIX_LAYOUTS:-chw16 chw32 pytorch} " in
                *" $label "*) ;;
                *) continue ;;
            esac
            if run "$label" "$side" "$cores" primary 5 && cv_check "$out/$label-$side-$cores-primary.json"; then
                run "$label" "$side" "$cores" repeat 8
            fi
        done
    done
done
printf 'finished\t%s\n' "$failed" | tee -a "$out/status.tsv"
exit "$failed"
