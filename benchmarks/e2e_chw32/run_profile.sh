#!/usr/bin/env bash
set -u
if (( $# != 8 )); then
    echo "Usage: $0 PYTHON IMAGE PARAMS CHW32_PROFILE CHW16_PROFILE RESULTS CPU_LIST MODE" >&2
    exit 2
fi
python=$1
image=$2
params=$3
profile32=$4
profile16=$5
out=$6
IFS=, read -ra cpu_order <<< "$7"
variant=$8
mkdir -p "$out" || exit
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
    if (( rc )); then failed=1; tail -9 "$out/$label.log"; fi
}
for cores in ${E2E_PROFILE_CORES:-1 4 8}; do
    cpus=$(IFS=,; echo "${cpu_order[*]:0:cores}")
    places=$(printf '{%s},' "${cpu_order[@]:0:cores}")
    export OMP_NUM_THREADS=$cores OMP_PLACES=${places%,}
    for side in ${E2E_PROFILE_SIDES:-640 1024 2048}; do
        for version in $variant; do
            library=$profile32
            if [[ $version == chw16 ]]; then library=$profile16; fi
            label=$version-$side-$cores
            run "$label" taskset -c "$cpus" "$python" benchmarks/e2e_exp/operator_profile.py "$side" "$cpus" \
                --image "$image" --library "$library" --params "$params" --out "$out/$label.json"
        done
    done
    if [[ $variant == *chw32* && -z "${E2E_PROFILE_SIDES:-}" ]]; then
        label=ports-chw32-1024-$cores
        run "$label" taskset -c "$cpus" "$python" benchmarks/e2e_exp/operator_profile.py 1024 "$cpus" \
            --image "$image" --library "$profile32" --params "$params" --mode ports --wall-trials 0 --out "$out/$label.json"
    fi
done
printf 'finished\t%s\n' "$failed" | tee -a "$out/status.tsv"
exit "$failed"
