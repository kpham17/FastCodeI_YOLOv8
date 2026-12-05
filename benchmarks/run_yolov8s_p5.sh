#!/usr/bin/env bash
# One benchmark process per case, matching inputs and socket placement.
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
py=${Y8_PYTHON:-python3.11}
socket=${Y8_SOCKET:-0}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
mapfile -t cpus < <("$py" - "$socket" <<'PY'
import os
import subprocess
import sys

cores = {}
for line in subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True).splitlines():
    if line.startswith("#"):
        continue
    cpu, core, socket = map(int, line.split(","))
    if socket == int(sys.argv[1]) and cpu in os.sched_getaffinity(0):
        cores[core] = min(cpu, cores.get(core, cpu))
print(*sorted(cores.values()), sep="\n")
PY
)
(( ${#cpus[@]} == 8 ))
early=e46864842b32d87da46aeb8cb0fd6979c3583781
p3=6b433f821b1e4d665da55097c647dca8e256a018
p4=2815ee665c65ee144f4c4ec52f17a83f973f6723
for item in "early=$early" "p3=$p3" "p4=$p4"; do
    label=${item%=*}
    mkdir "$out/$label"
    git archive "${item#*=}" | tar -x -C "$out/$label"
done
printf 'implementation,source,flags\nchw32,%s,0\nfusion,%s,15\np3,%s,15\np4,%s,15\n' \
  "$early" "$early" "$p3" "$p4" > "$out/versions.csv"
git rev-parse HEAD > "$out/harness-revision.txt"
gcc --version > "$out/gcc.txt"
lscpu > "$out/lscpu.txt"
sha256sum "$checkpoint" "$weights" "$image" > "$out/inputs.sha256"
"$py" - "$out" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "benchmarks")
from run_yolov8s_p3 import compile_library

out = Path(sys.argv[1])
for label in ("early","p3","p4"):
    compile_library(out / label, out / f"{label}.so", False)
PY
"$py" benchmarks/sample_yolov8s_host.py "$out/host.csv" > "$out/host.log" 2>&1 &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
cases=()
for size in ${Y8_SIZES:-640 1024 2048}; do
    for threads in ${Y8_THREADS:-8 4 2 1}; do
        cases+=("$size-$threads")
    done
done
if [[ -n ${Y8_CASES:-} ]]; then read -r -a cases <<< "$Y8_CASES"; fi
for case in "${cases[@]}"; do
    size=${case%-*}
    threads=${case#*-}
    mask=$(IFS=,; echo "${cpus[*]:0:threads}")
    taskset -c "$mask" "$py" benchmarks/run_yolov8s_p5.py "$out/$case" \
        --size "$size" --threads "$threads" --checkpoint "$checkpoint" --weights "$weights" --image "$image" \
        --library "chw32=$out/early.so" --library "fusion=$out/early.so" \
        --library "p3=$out/p3.so" --library "p4=$out/p4.so"
done
