#!/usr/bin/env bash
# Interleave variants on one hardware thread per physical core of one socket.
set -euo pipefail
if (( $# < 4 )); then
    echo "Usage: $0 OUT CHECKPOINT WEIGHTS IMAGE [LABEL=SOURCE ...]" >&2
    exit 2
fi
[[ $(hostname -s | tr '[:upper:]' '[:lower:]') == ece020 ]]
out=$(realpath -m "$1")
checkpoint=$(realpath "$2")
weights=$(realpath "$3")
image=$(realpath "$4")
shift 4
cd "$(dirname "$0")/.."
py=${Y8_PYTHON:-python3.11}
socket=${Y8_SOCKET:-0}
mkdir "$out"
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mapfile -t cpus < <("$py" - "$socket" <<'PY'
import os
import subprocess
import sys

cores = {}
allowed = os.sched_getaffinity(0)
for line in subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True).splitlines():
    if not line.startswith("#"):
        cpu, core, socket = map(int, line.split(","))
        if cpu in allowed and socket == int(sys.argv[1]):
            cores[core] = min(cpu, cores.get(core, cpu))
print(*sorted(cores.values()), sep="\n")
PY
)
(( ${#cpus[@]} == 8 ))
lscpu > "$out/lscpu.txt"
uname -a > "$out/uname.txt"
gcc --version > "$out/gcc.txt"
git rev-parse HEAD > "$out/checkout.txt"
sha256sum "$checkpoint" "$weights" "$image" > "$out/inputs.sha256"
printf 'baseline\t%s\n' 6b433f821b1e4d665da55097c647dca8e256a018 > "$out/sources.tsv"
git archive 6b433f821b1e4d665da55097c647dca8e256a018 | (mkdir "$out/base"; tar -x -C "$out/base")
specs=("baseline=$out/base" "$@")
profile_repeats=${Y8_PROFILE_REPEATS:-15}
"$py" - "$out" "$profile_repeats" "${specs[@]}" <<'PY'
import hashlib
from pathlib import Path
import re
import sys

sys.path.insert(0, "benchmarks")
from run_yolov8s_p3 import compile_library

out = Path(sys.argv[1])
for spec in sys.argv[3:]:
    label, directory = spec.split("=", 1)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", label) or label.endswith("_direct"):
        raise ValueError(f"invalid variant label {label}")
    source = Path(directory).resolve()
    if (out / f"{label}.so").exists():
        raise ValueError(f"duplicate label {label}")
    with (out / "sources.tsv").open("a") as log:
        for folder in ("inference", "kernels", "include"):
            for path in sorted((source / folder).glob("*.[ch]")):
                print(label, hashlib.sha256(path.read_bytes()).hexdigest(),
                      path.relative_to(source), sep="\t", file=log)
    compile_library(source, out / f"{label}.so", False)
    if int(sys.argv[2]):
        compile_library(source, out / f"{label}-profile.so", True)
PY
objdump -d -Mintel "$out/baseline.so" > "$out/baseline.asm"
args=()
for spec in "${specs[@]}"; do
    label=${spec%%=*}
    args+=(--library "$label=$out/$label.so")
    if (( profile_repeats )); then
        args+=(--profile-library "$label=$out/$label-profile.so")
    fi
done
"$py" benchmarks/sample_yolov8s_host.py "$out/host.csv" > "$out/host.log" 2>&1 &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
for side in ${Y8_SIZES:-640 1024 2048}; do
    for threads in ${Y8_THREADS:-1 2 4 8}; do
        mask=$(IFS=,; echo "${cpus[*]:0:threads}")
        taskset -c "$mask" "$py" benchmarks/run_yolov8s_p3.py "$out/$side-$threads" \
            --weights "$weights" --checkpoint "$checkpoint" --image "$image" \
            --size "$side" --threads "$threads" --repeats 15 --profile-repeats "$profile_repeats" \
            --no-torch --prefer-direct "${args[@]}"
    done
done
