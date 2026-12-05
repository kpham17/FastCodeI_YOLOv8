#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
    printf 'Usage: %s OUTPUT_DIR CHECKPOINT.pt WEIGHTS IMAGE [REPEATS]\n' "$0" >&2
    exit 2
fi
out=$(realpath -m "$1")
checkpoint=$(realpath "$2")
weights=$(realpath "$3")
image=$(realpath "$4")
repeats=$(printenv Y8_REPEATS || true)
if [ "$#" -eq 5 ]; then repeats=$5; fi
[ -n "$repeats" ] || repeats=9
py=$(printenv Y8_PYTHON || true)
[ -n "$py" ] || py=python3
socket=$(printenv Y8_SOCKET || true)
[ -n "$socket" ] || socket=0
flags=$(printenv Y8_FLAGS || true)
[ -n "$flags" ] || flags=0,15
cd "$(dirname "$0")/.."
mkdir "$out"
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1
mapfile -t cpus < <("$py" - "$socket" <<'PY'
import os
import subprocess
import sys

allowed = os.sched_getaffinity(0)
seen = {}
for line in subprocess.check_output(["lscpu","-p=CPU,CORE,SOCKET"],text=True).splitlines():
    if line.startswith("#"):
        continue
    cpu,core,socket = map(int,line.split(","))
    if cpu in allowed and socket == int(sys.argv[1]):
        seen[core] = min(seen.get(core,cpu),cpu)
for cpu in sorted(seen.values()):
    print(cpu)
PY
)
if [ "${#cpus[@]}" -lt 8 ]; then
    echo "Eight allowed physical cores are required on socket $socket" >&2
    exit 1
fi
make Y8_BUILD="$out/build" yolov8s > "$out/build.log"
git rev-parse HEAD > "$out/revision.txt"
git diff --binary HEAD | git hash-object --stdin > "$out/worktree_patch_id.txt"
lscpu > "$out/lscpu.txt"
sha256sum "$checkpoint" "$weights" "$image" > "$out/inputs.sha256"
lib="$out/build/libyolov8s.so"
common=(--checkpoint "$checkpoint" --weights "$weights" --image "$image" --library "$lib" --flags "$flags")
full_mask=$(IFS=,; echo "${cpus[*]:0:8}")
for side in 640 1024 2048; do
    taskset -c "$full_mask" "$py" tools/yolov8s_run.py check "${common[@]}" \
        --size "$side" --threads 1,2,4,8 --out "$out/check-$side"
done
for side in 640 1024 2048; do
    for t in 1 2 4 8; do
        mask=$(IFS=,; echo "${cpus[*]:0:t}")
        taskset -c "$mask" "$py" tools/yolov8s_run.py bench "${common[@]}" \
            --size "$side" --threads "$t" --out "$out/time-$side-$t" --repeats "$repeats"
    done
done
