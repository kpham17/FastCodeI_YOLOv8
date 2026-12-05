#!/usr/bin/env bash
set -euo pipefail
if (( $# < 6 )); then
    echo "Usage: $0 OUT CHECKPOINT WEIGHTS BASE_IMAGE EXTRA_IMAGE EXTRA_IMAGE [EXTRA_IMAGE ...]" >&2
    exit 2
fi
[[ $(hostname -s | tr '[:upper:]' '[:lower:]') == ece020 ]]
out=$(realpath -m "$1")
checkpoint=$(realpath "$2")
weights=$(realpath "$3")
base_image=$(realpath "$4")
shift 4
extras=()
for image in "$@"; do extras+=("$(realpath "$image")"); done
cd "$(dirname "$0")/.."
mkdir "$out"
py=$(printenv Y8_PYTHON || echo python3.11)
mask=$(printenv Y8_CHECK_CPUS || echo 0,2,4,6,8,10,12,14)
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum "$checkpoint" "$weights" "$base_image" "${extras[@]}" > "$out/inputs.sha256"
bash benchmarks/run_yolov8s_p3_checks.sh "$out/p3-tests" "$checkpoint" "$weights" "$base_image"
lib="$out/p3-tests/inference/libyolov8s.so"
make -j2 MEMORY_BUILD="$out/memory" check-memory check-memory-portable check-memory-sanitize
for image in "" "${extras[@]}"; do
    name=random-2026
    if [[ -n "$image" ]]; then
        name=$(basename "$image")
        image_arg=(--image "$image")
    else
        image_arg=()
    fi
    taskset -c "$mask" "$py" tools/yolov8s_run.py check --size 640 --threads 1,2,4,8 \
        --flags 0,15 --direct-rgb --weights "$weights" --checkpoint "$checkpoint" \
        --library "$lib" "${image_arg[@]}" --out "$out/$name"
done
mkdir "$out/fused"
IFS=, read -ra cpus <<< "$mask"
for size in 640 1024 2048; do
    for threads in 1 2 4 8; do
        bound=$(IFS=,; echo "${cpus[*]:0:threads}")
        taskset -c "$bound" "$py" tools/verify_yolov8s_reference.py --size "$size" --threads "$threads" \
            --weights "$weights" --checkpoint "$checkpoint" --image "$base_image" \
            --library "$lib" --out "$out/fused/$size-$threads.csv"
    done
done
make -j2 CHUNK_CPU="${cpus[0]}" test_correctness.x test_conv_strided.x check-chunk check-chunk-sanitize
taskset -c "${cpus[0]}" ./test_correctness.x
taskset -c "${cpus[0]}" ./test_conv_strided.x
for ingress in packed rgb; do
    args=()
    if [[ "$ingress" == rgb ]]; then args+=(--direct-rgb); fi
    taskset -c "$mask" "$py" tools/yolov8s_run.py infer --size 640 --threads 8 --flags 15 \
        --weights "$weights" --image "$base_image" --library "$lib" \
        --out "$out/cli-$ingress" "${args[@]}"
done
for layer in 3 4 5; do
    cmp "$out/cli-packed/P$layer.npy" "$out/cli-rgb/P$layer.npy"
done
printf 'P4 checks passed\n'
