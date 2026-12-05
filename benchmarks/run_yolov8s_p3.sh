#!/usr/bin/env bash
# Pass an archived starting tree and the current source root.
set -euo pipefail
if [ "$#" -ne 5 ]; then
    echo "Usage: $0 OUTPUT BASELINE_SOURCE CHECKPOINT WEIGHTS IMAGE" >&2
    exit 2
fi
out=$(realpath -m "$1")
base=$(realpath "$2")
checkpoint=$(realpath "$3")
weights=$(realpath "$4")
image=$(realpath "$5")
cd "$(dirname "$0")/.."
mkdir "$out"
py=$(printenv Y8_PYTHON || echo python3.11)
socket=$(printenv Y8_SOCKET || echo 0)
sizes=$(printenv Y8_P3_SIZES || echo '640 1024 2048')
teams=$(printenv Y8_P3_THREADS || echo '1 2 4 8')
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mapfile -t cpus < <("$py" - "$socket" <<'PY'
import os,subprocess,sys
allowed=os.sched_getaffinity(0)
cores={}
for line in subprocess.check_output(["lscpu","-p=CPU,CORE,SOCKET"],text=True).splitlines():
    if line.startswith("#"):
        continue
    cpu,core,socket=map(int,line.split(","))
    if socket==int(sys.argv[1]) and cpu in allowed:
        cores[core]=min(cores.get(core,cpu),cpu)
print(*sorted(cores.values()),sep="\n")
PY
)
if (( ${#cpus[@]} != 8 )); then
    echo "Need eight physical cores on socket $socket" >&2
    exit 2
fi
python3 benchmarks/sample_yolov8s_host.py "$out/host.csv" > "$out/host.log" 2>&1 &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true' EXIT
lscpu > "$out/lscpu.txt"
gcc --version > "$out/gcc.txt"
git rev-parse HEAD > "$out/revision.txt"
git diff --binary HEAD | git hash-object --stdin > "$out/worktree_patch_id.txt"
sha256sum "$checkpoint" "$weights" "$image" > "$out/inputs.sha256"
"$py" - "$out" "$base" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,"benchmarks")
from run_yolov8s_p3 import compile_library
out,base=map(Path,sys.argv[1:])
for name,source in (("baseline",base),("p3",Path.cwd())):
    compile_library(source,out/(name+".so"),False)
    compile_library(source,out/(name+"-profile.so"),True)
PY
make CHW32_BUILD="$out/reference" chw32-ceiling > "$out/ceiling-build.log"
for t in 1 2 4 8; do
    mask=$(IFS=,; echo "${cpus[*]:0:t}")
    taskset -c "$mask" "$out/reference/ceiling.x" "$t" > "$out/ceiling-$t.csv"
done
for size in $sizes; do
    for t in $teams; do
        mask=$(IFS=,; echo "${cpus[*]:0:t}")
        taskset -c "$mask" "$py" benchmarks/run_yolov8s_p3.py "$out/$size-$t" \
            --checkpoint "$checkpoint" --weights "$weights" --image "$image" \
            --size "$size" --threads "$t" --repeats 15 --warmups 3 --prefer-direct \
            --library "baseline=$out/baseline.so" --library "p3=$out/p3.so" \
            --profile-library "baseline=$out/baseline-profile.so" \
            --profile-library "p3=$out/p3-profile.so"
    done
done
