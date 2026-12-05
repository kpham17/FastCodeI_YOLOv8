#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then
    echo "Usage: $0 OUT WEIGHTS IMAGE" >&2
    exit 2
fi
[[ $(hostname -s | tr '[:upper:]' '[:lower:]') == ece020 ]]
out=$(realpath -m "$1")
weights=$(realpath "$2")
image=$(realpath "$3")
cd "$(dirname "$0")/.."
mkdir "$out"
py=${Y8_PYTHON:-python3.11}
mask=${Y8_CPUS:-0,2,4,6,8,10,12,14}
IFS=, read -r -a cpus <<< "$mask"
(( ${#cpus[@]} == 8 ))
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
make -j2 Y8_BUILD="$out/build" yolov8s > "$out/build.log"
gcc -Wall -Wextra -Werror -std=c11 -O3 -march=native -fno-fast-math -ffp-contract=off -fopenmp \
    -Iinclude benchmarks/yolov8s_p5_fusions.c -L"$out/build" -lyolov8s \
    -Wl,-rpath,"$out/build" -lm -o "$out/fusions.x"
"$py" benchmarks/sample_yolov8s_host.py "$out/host.csv" > "$out/host.log" 2>&1 &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
for size in 640 1024 2048; do
    for threads in 1 2 4 8; do
        bound=$(IFS=,; echo "${cpus[*]:0:threads}")
        taskset -c "$bound" "$out/fusions.x" "$size" "$threads" > "$out/fusion-$size-$threads.csv"
        taskset -c "$bound" "$out/fusions.x" "$size" "$threads" --split-only > "$out/split-$size-$threads.csv"
    done
done
for size in 640 1024 2048; do
    taskset -c "$mask" "$py" tools/yolov8s_run.py bench --size "$size" --threads 8 \
        --flags 0,1,2,4,8,15 --weights "$weights" --image "$image" --warmup 3 --repeats 15 \
        --library "$out/build/libyolov8s.so" --out "$out/flags-$size"
done
