#!/usr/bin/env bash
set -u
if (( $# != 7 )); then
    echo "Usage: $0 PYTHON CHECKPOINT IMAGE PARAMS FROZEN_LIB RESULTS CPU_LIST" >&2
    exit 2
fi
python=$1
checkpoint=$2
image=$3
params=$4
frozen=$5
out=$6
cpus=$7
IFS=, read -ra cpu_list <<< "$cpus"
threads=${#cpu_list[@]}
places=$(printf '{%s},' "${cpu_list[@]}")
mkdir -p "$out"/{upstream,prefix,repaired}
origin=10943512f0da290d24cfc6f0aefd965e08ae2bfb
git show "$origin:include/fused_conv.h" > "$out/upstream/fused_probe_input.h" || exit
printf '%s\n' "$origin" > "$out/upstream-commit.txt"
cp include/fused_conv.h "$out/repaired/fused_probe_input.h"
diff -u "$out/upstream/fused_probe_input.h" "$out/repaired/fused_probe_input.h" > "$out/approved-repairs.patch"
sha256sum "$out"/{upstream,repaired}/fused_probe_input.h > "$out/kernel-sha256.txt"
awk '/^\/\/ 2\. CHW32 FUSED/ {exit} {print}' "$out/upstream/fused_probe_input.h" > "$out/prefix/fused_probe_input.h"
cmp -n "$(wc -c < "$out/prefix/fused_probe_input.h")" "$out/prefix/fused_probe_input.h" "$out/upstream/fused_probe_input.h" || exit
build() {
    local stem=$1 mode=$2
    shift 2
    "$@" -std=c11 -O3 -march=native -Wall -Wextra -fno-fast-math -ffp-contract=off -fopenmp -fPIC -shared \
        -I"$out/$stem" benchmarks/e2e_chw32/p0_probe.c -o "$out/$stem/probe-$mode.so" > "$out/$stem-$mode.log" 2>&1
}
build upstream gcc gcc
printf 'upstream-gcc\t%s\n' "$?" > "$out/build-status.tsv"
build upstream clang clang -fno-integrated-as
printf 'upstream-clang\t%s\n' "$?" >> "$out/build-status.tsv"
build repaired gcc gcc || exit
build repaired clang clang -fno-integrated-as || exit
build prefix gcc gcc || exit
export PYTHONPATH="$PWD/tests" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=$threads OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close OMP_PLACES=${places%,} PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR="$out/ultralytics"
unset MKL_NUM_THREADS MKL_DYNAMIC
probe() {
    local variant=$1
    shift
    taskset -c "$cpus" "$python" benchmarks/e2e_chw32/test_p0.py \
        --library "$out/$variant/probe-gcc.so" --frozen-library "$frozen" --params "$params" \
        --checkpoint "$checkpoint" --image "$image" --threads "$threads" --out "$out/$variant" "$@" \
        > "$out/$variant-run.log" 2>&1
}
probe prefix --skip-packing-benchmark
printf 'prefix\t%s\n' "$?" >> "$out/build-status.tsv"
probe repaired
result=$?
printf 'repaired\t%s\n' "$result" >> "$out/build-status.tsv"
exit "$result"
