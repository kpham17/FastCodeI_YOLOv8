#!/usr/bin/env bash
set -euo pipefail

if (( $# < 6 )); then
    printf 'usage: taskset -c CPU %s SOURCE_TAR STOCK_HEADER CHECKPOINT IMAGE PARAMS OUT [benchmark options]\n' "$0" >&2
    exit 2
fi
source_tar=$(realpath "$1")
stock_header=$(realpath "$2")
checkpoint=$(realpath "$3")
image=$(realpath "$4")
params=$(realpath "$5")
out=$(realpath -m "$6")
shift 6
python_bin=${PYTHON:-python3}
flags='-O3 -std=c11 -march=native -mavx2 -mfma -mavx512f -mavx512vl -fno-fast-math -ffp-contract=off'
sanflags='-O1 -g -std=c11 -march=native -mavx2 -mfma -mavx512f -mavx512vl -fno-fast-math -ffp-contract=off -fno-omit-frame-pointer -fsanitize=address,undefined'

[[ $(hostname -s) == ece020 ]]
grep -qw avx512vl /proc/cpuinfo
"$python_bin" -c 'import os; assert len(os.sched_getaffinity(0)) == 1, "Pin this script to one logical CPU with taskset"'
mkdir "$out"
mkdir "$out/logs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$out/ultralytics"

{
    date -Is
    hostname -f
    lscpu
    taskset -pc "$$"
    gcc --version
    clang --version
    perf --version
    perf list --details uops_dispatched_port.port_0 uops_dispatched_port.port_1 uops_dispatched_port.port_5
    "$python_bin" -c 'import sys, torch, ultralytics; print(sys.version, torch.__version__, ultralytics.__version__)'
    printf 'CFLAGS=%s\nSANFLAGS=%s\n' "$flags" "$sanflags"
    printf 'Source git SHA: '
    git get-tar-commit-id < "$source_tar"
    sha256sum "$source_tar" "$stock_header" "$checkpoint" "$image" "$params/params.f32"
} > "$out/logs/environment.log" 2>&1

phase() {
    local name=$1
    shift
    printf '\n%s %s\n' "$(date -Is)" "$name"
    if "$@" > "$out/logs/$name.log" 2>&1; then
        printf '%s\tPASS\n' "$name" | tee -a "$out/logs/status.tsv"
    else
        local status=$?
        printf '%s\tFAIL(%d)\n' "$name" "$status" | tee -a "$out/logs/status.tsv"
        tail -n 16 "$out/logs/$name.log"
        return "$status"
    fi
}

for name in current stock guarded; do
    mkdir "$out/$name"
    tar -xf "$source_tar" -C "$out/$name"
done
current="$out/current"
stock="$out/stock"
guarded="$out/guarded"
phase prepare "$python_bin" "$current/benchmarks/prepare_silu_v2.py" \
    --stock "$stock_header" --out "$out/overlays"
for name in stock guarded; do
    cp "$out/overlays/$name/include/silu_v2.h" "$out/$name/include/silu_v2.h"
    cp "$out/overlays/$name/kernels/silu.c" "$out/$name/kernels/silu.c"
done

for name in current stock guarded; do
    phase "$name-build" make -C "$out/$name" p1 CC=gcc "CFLAGS=$flags"
    objdump -d -M intel "$out/$name/build/p1/libyolov8s.so" |
        awk '/<silu_f32>:/{show=1} show{print} show && NF==0{exit}' > "$out/logs/$name-silu.asm" || :
    objdump -d -M intel "$out/$name/build/p1/libyolov8s.so" | grep -E 'vrcp14ps|vrcpps' \
        > "$out/logs/$name-reciprocal.asm" || :
done

# The stock implementation is an experimental control with an alignment
# precondition and a broken tail. Only benchmark valid model-sized buffers.
phase benchmark "$python_bin" "$current/tests/benchmark_silu_v2_restore.py" \
    --checkpoint "$checkpoint" --image "$image" --params "$params" \
    --current "$current/build/p1/libyolov8s.so" --stock "$stock/build/p1/libyolov8s.so" \
    --guarded "$guarded/build/p1/libyolov8s.so" --sizes 640 1024 2048 \
    --out "$out/measurements" "$@" || :

cd "$guarded"
phase guarded-p0-build make all kernels build/p0/test_p0_pool.x build/p0/test_p0_memory.x \
    CC=gcc "CFLAGS=$flags"
# Run each binary independently so an accuracy failure cannot skip guards.
phase guarded-p0-correctness ./test_correctness.x || :
phase guarded-p0-strided ./test_conv_strided.x || :
phase guarded-p0-pool ./build/p0/test_p0_pool.x || :
phase guarded-p0-memory ./build/p0/test_p0_memory.x || :
cpu=$("$python_bin" -c 'import os; print(next(iter(os.sched_getaffinity(0))))')
phase guarded-p0-regressions make check-memory check-chunk CC=gcc "MEMORY_CPU=$cpu" "CHUNK_CPU=$cpu" || :
phase guarded-p0-sanitizer make check-p0-sanitize CC='clang -fno-integrated-as' "P0_SANFLAGS=$sanflags" || :
phase guarded-sanitized-pool ./build/p0/pool_san.x || :
phase guarded-sanitized-memory ./build/p0/memory_san.x --small || :

phase guarded-p1-correctness make check-p1 CC=gcc "CFLAGS=$flags" "P1_PARAMS=$params" ||
    phase guarded-p1-graph ./build/p1/test_yolov8s_graph.x "$params/params.tsv" "$params/params.f32" || :
phase guarded-p1-sanitizer make check-p1-sanitize CC='clang -fno-integrated-as' \
    "P0_SANFLAGS=$sanflags" "P1_PARAMS=$params" ||
    phase guarded-p1-graph-sanitizer ./build/p1/graph_san.x "$params/params.tsv" "$params/params.f32" || :
read -r -a sanitize_args <<< "$sanflags"
phase guarded-boundary-build clang -fno-integrated-as "${sanitize_args[@]}" -Iinclude \
    tests/test_silu_v2_boundaries.c kernels/silu.c -lm -o build/p1/boundary_san.x
phase guarded-boundaries ./build/p1/boundary_san.x || :

phase guarded-p0-reference "$python_bin" benchmarks/silu_v2_validation.py p0 \
    --checkpoint "$checkpoint" --library kernels/libfastkernels.so --out "$out/p0-archive" \
    --all-shapes --sizes 640 1024 2048 || :
phase guarded-p1-reference "$python_bin" benchmarks/silu_v2_validation.py p1 \
    --checkpoint "$checkpoint" --image "$image" --library build/p1/libyolov8s.so \
    --out "$params" --sizes 640 1024 2048 || :
