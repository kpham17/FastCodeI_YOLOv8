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
mkdir -p "$out/source"
py=${Y8_PYTHON:-python3.11}
mask=${Y8_CPUS:-0,2,4,6,8,10,12,14}
IFS=, read -r -a cpus <<< "$mask"
(( ${#cpus[@]} == 8 ))
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p4=2815ee665c65ee144f4c4ec52f17a83f973f6723
git archive "$p4" | tar -x -C "$out/source"
"$py" benchmarks/profile_yolov8s_p4.py "$out/build" --build --source "$out/source"
"$py" benchmarks/sample_yolov8s_host.py "$out/host.csv" > "$out/host.log" 2>&1 &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
for side in 640 1024 2048; do
    for threads in 8 4 2 1; do
        bound=$(IFS=,; echo "${cpus[*]:0:threads}")
        places=$(sed 's/,/},{/g; s/^/{/; s/$/}/' <<< "$bound")
        OMP_PLACES="$places" taskset -c "$bound" "$py" benchmarks/profile_yolov8s_p4.py \
            "$out/$side-$threads-core-packed.csv" --lib "$out/build/profile.so" \
            --checkpoint "$checkpoint" --weights "$weights" --image "$image" \
            --size "$side" --threads "$threads" --events core --ingress packed
        echo "Operator profiling complete for $side at $threads threads"
    done
done
