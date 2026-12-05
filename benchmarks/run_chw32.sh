#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ]; then
    printf 'usage: %s OUTPUT_DIR ODD_REPEATS [IMAGE_SIZE ...]\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
out=$(realpath -m "$1")
repeats=$2
shift 2
if [ "$#" -eq 0 ]; then set -- 640 1024 2048; fi
mkdir -p "$out"

# Socket 0 on ece020 by default. Pick one allowed logical CPU per physical core.
socket=$(printenv CHW32_SOCKET || true)
socket=$(echo "$socket" | awk 'NF {print; next} {print 0}')
mapfile -t cpus < <(python3 - "$socket" <<'PY'
import os
import subprocess
import sys

allowed = os.sched_getaffinity(0)
selected = {}
for line in subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"]).decode().splitlines():
    if line.startswith("#"):
        continue
    cpu, core, socket = map(int, line.split(","))
    if cpu in allowed and socket == int(sys.argv[1]):
        selected[core] = min(selected.get(core, cpu), cpu)
for cpu in sorted(selected.values()):
    print(cpu)
PY
)
if [ "${#cpus[@]}" -lt 8 ]; then
    printf 'Need eight allowed physical cores on socket %s\n' "$socket" >&2
    exit 2
fi
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
make chw32 chw32-original chw32-ceiling
git rev-parse HEAD > "$out/head.txt"
lscpu > "$out/lscpu.txt"
cc --version > "$out/compiler.txt"
uptime > "$out/uptime-start.txt"
printf '%s\n' "${cpus[@]:0:8}" > "$out/cpu-list.txt"
for t in 1 2 4 8; do
    mask=$(IFS=,; echo "${cpus[*]:0:t}")
    taskset -c "$mask" build/chw32/ceiling.x "$t" > "$out/ceiling-$t.csv"
done
for resolution in "$@"; do
    OMP_NUM_THREADS=1 taskset -c "${cpus[0]}" build/chw32/original.x original "$resolution" 1 "$repeats" > "$out/main-$resolution.csv"
    for t in 1 2 4 8; do
        mask=$(IFS=,; echo "${cpus[*]:0:t}")
        if [ "$t" -gt 1 ]; then
            OMP_NUM_THREADS=$t taskset -c "$mask" build/chw32/original.x original "$resolution" "$t" "$repeats" > "$out/main-$resolution-$t.csv"
        fi
        OMP_NUM_THREADS=$t taskset -c "$mask" build/chw32/suite.x bench "$resolution" "$t" "$repeats" > "$out/chw32-$resolution-$t.csv"
    done
done
uptime > "$out/uptime-end.txt"
