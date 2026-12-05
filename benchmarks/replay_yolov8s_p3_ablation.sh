#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 9 ]; then
    echo "Usage: $0 OUTPUT BASE_SOURCE CHECKPOINT WEIGHTS IMAGE SIZE THREADS CPU_LIST VARIANT..." >&2
    exit 2
fi
out=$(realpath -m "$1")
base=$(realpath "$2")
checkpoint=$(realpath "$3")
weights=$(realpath "$4")
image=$(realpath "$5")
size=$6 t=$7 cpu=$8
shift 8
py=$(printenv Y8_PYTHON || echo python3.11)
cd "$(dirname "$0")/.."
repo=$PWD
mkdir "$out"
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
build=(--build "baseline=$base")
repeat=7
mode=(--skip-pack)
for name in "$@"; do
    case "$name" in
        short|cyclic|balanced|slab|fixed_stride|fixed_count|fixed_both) ;;
        pack_nt|pack_cache) mode=(--pack-only --no-hwc-inference);;
        direct) mode=(--skip-inference);;
        small_tails) repeat=15;;
        *) echo "Unknown variant $name" >&2; exit 2;;
    esac
done
for name in "$@"; do
    cp -r "$base" "$out/$name"
    git -C "$repo" show "325aded56dc5b0e12eb7fbbb7dafaa642aa2fee6:benchmarks/p3_variants/$name.patch" |
        (cd "$out/$name" && git apply --unidiff-zero)
    build+=(--build "$name=$out/$name")
done
taskset -c "$cpu" "$py" benchmarks/run_yolov8s_p3.py "$out/data" \
    --weights "$weights" --checkpoint "$checkpoint" --image "$image" \
    --threads "$t" --size "$size" --no-torch --no-build-profile "${mode[@]}" "${build[@]}" \
    --warmups 2 --repeats "$repeat"
