#!/usr/bin/env bash
set -euo pipefail
if (( $# != 4 )); then
    echo "Usage: $0 OUT CHECKPOINT WEIGHTS IMAGE" >&2
    exit 2
fi
[[ $(hostname -s | tr '[:upper:]' '[:lower:]') == ece020 ]]
out=$(realpath -m "$1")
checkpoint=$(realpath "$2")
weights=$(realpath "$3")
image=$(realpath "$4")
cd "$(dirname "$0")/.."
mkdir "$out"
py=$(printenv Y8_PYTHON || echo python3.11)
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mask=$(printenv Y8_CPUS || echo 0,2,4,6,8,10,12,14)
IFS=, read -ra cpus <<< "$mask"
(( ${#cpus[@]} == 8 ))
"$py" - "$mask" <<'PY'
import os
import subprocess
import sys

mask = set(map(int, sys.argv[1].split(",")))
rows = [tuple(map(int, s.split(","))) for s in subprocess.check_output(
    ["lscpu", "-p=CPU,CORE,SOCKET"], text=True).splitlines() if not s.startswith("#")]
used = {(core, socket) for cpu, core, socket in rows if cpu in mask}
if len(used) != 8 or len({socket for _, socket in used}) != 1 or not mask <= os.sched_getaffinity(0):
    raise SystemExit("Mask must contain eight allowed physical cores from one socket")
PY
sha256sum "$checkpoint" "$weights" "$image" > "$out/inputs.sha256"
perf stat -a -C "${cpus[0]}" -e uncore_imc_0/cas_count_read/ -- sleep 0.5 > "$out/imc-probe.txt" 2>&1 || true
gcc -std=c11 -O3 -march=native -fno-fast-math -ffp-contract=off -fopenmp \
    benchmarks/yolov8s_p4_ceilings.c benchmarks/yolov8s_p4_pmu.c -o "$out/ceilings"
git archive 6b433f821b1e4d665da55097c647dca8e256a018 | (mkdir "$out/base"; tar -x -C "$out/base")
"$py" benchmarks/profile_yolov8s_p4.py "$out/build" --build --source "$out/base"
"$py" benchmarks/sample_yolov8s_host.py "$out/host.csv" > "$out/host.log" 2>&1 &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
profile() {
    local size=$1 threads=$2 events=$3 ingress=$4 bound
    bound=$(IFS=,; echo "${cpus[*]:0:threads}")
    local places
    places=$(sed 's/,/},{/g; s/^/{/; s/$/}/' <<< "$bound")
    OMP_PLACES="$places" taskset -c "$bound" "$py" benchmarks/profile_yolov8s_p4.py \
        "$out/$size-$threads-$events-$ingress.csv" --lib "$out/build/profile.so" \
        --checkpoint "$checkpoint" --weights "$weights" --image "$image" \
        --size "$size" --threads "$threads" --events "$events" --ingress "$ingress"
    printf 'Profile %s %s %s %s complete\n' "$size" "$threads" "$events" "$ingress"
}
for t in 1 2 4 8; do
    bound=$(IFS=,; echo "${cpus[*]:0:t}")
    taskset -c "$bound" "$out/ceilings" "$t" > "$out/ceilings-$t.csv"
    printf 'Controls %s complete\n' "$t"
done
for size in ${Y8_PROFILE_SIZES:-640 1024 2048}; do
    for t in 8 1 2 4; do
        profile "$size" "$t" core packed
    done
    profile "$size" 8 cache packed
    profile "$size" 8 issue packed
    profile "$size" 8 extra packed
    profile "$size" 8 core rgb
done
