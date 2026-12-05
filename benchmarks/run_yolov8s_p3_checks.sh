#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 OUTPUT CHECKPOINT WEIGHTS IMAGE" >&2
    exit 2
fi
out=$(realpath -m "$1")
checkpoint=$(realpath "$2")
weights=$(realpath "$3")
image=$(realpath "$4")
cd "$(dirname "$0")/.."
mkdir "$out"
py=$(printenv Y8_PYTHON || echo python3.11)
mask=$(printenv Y8_CHECK_CPUS || echo 0,2,4,6,8,10,12,14)
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
make -j2 Y8_BUILD="$out/inference" CHW32_BUILD="$out/kernel" \
    CHW32_CPUS="$mask" yolov8s yolov8s-sanitize \
    check-chw32 check-chw32-sanitize check-chw32-rgb check-chw32-rgb-sanitize
taskset -c "$mask" "$out/inference/test_api.x" "$weights"
for size in 640 1024 2048; do
    taskset -c "$mask" "$py" tools/yolov8s_run.py check --size "$size" --threads 1,2,4,8 \
        --flags 0,15 --direct-rgb --weights "$weights" --checkpoint "$checkpoint" \
        --image "$image" --library "$out/inference/libyolov8s.so" --out "$out/check-$size"
done
for size in 640 2048; do
    taskset -c "$mask" "$out/inference/test_sanitize.x" "$weights" "$size" 8 15
    taskset -c "$mask" "$out/inference/test_sanitize.x" "$weights" "$size" 8 15 rgb
done
"${CHW32_SAN_CC:-clang}" -std=c11 -O1 -g -march=native -fopenmp -fsanitize=thread -Iinclude \
    tests/test_yolov8s_sanitize.c inference/yolov8s.c kernels/chw32_conv.c \
    kernels/chw32_memory.c kernels/residual_add.c -lm -o "$out/inference/tsan.x"
archer=${Y8_ARCHER_LIBRARY:-$("${CHW32_SAN_CC:-clang}" -print-file-name=libarcher.so)}
if [[ ! -r "$archer" ]]; then
    echo "Set Y8_ARCHER_LIBRARY to the LLVM Archer shared library." >&2
    exit 2
fi
export OMP_TOOL_LIBRARIES="$archer" TSAN_OPTIONS=ignore_noninstrumented_modules=1
taskset -c "$mask" "$out/inference/tsan.x" "$weights" 128 8 15
taskset -c "$mask" "$out/inference/tsan.x" "$weights" 128 8 15 rgb
