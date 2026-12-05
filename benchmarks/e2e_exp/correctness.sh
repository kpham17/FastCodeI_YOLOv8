#!/usr/bin/env bash
set -u
if (( $# != 6 )); then
    echo "Usage: $0 PYTHON CHECKPOINT IMAGE LEGACY_PARAMS RESULTS CORES" >&2
    exit 2
fi
python=$1
checkpoint=$2
image=$3
legacy=$4
results=$5
cores=$6
first_cpu=${cores%%,*}
mkdir -p "$results" || exit
export YOLO_CONFIG_DIR="$results/ultralytics"
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ASAN_OPTIONS=detect_leaks=1
export UBSAN_OPTIONS=halt_on_error=1
export PYTHONUNBUFFERED=1
fresh=$results/params-v2
status=$results/correctness.tsv
: > "$status"
failed=0
run() {
    local name=$1 rc
    shift
    printf '%s\t%s\n' "$(date -Is)" "$name"
    { printf 'command:'; printf ' %q' "$@"; printf '\n'; "$@"; } > "$results/$name.log" 2>&1
    rc=$?
    printf '%s\t%s\n' "$name" "$rc" | tee -a "$status"
    if (( rc )); then
        failed=1
        tail -10 "$results/$name.log"
    fi
}
run build taskset -c "$cores" make -j4 all kernels p1 CC=gcc
test "$failed" -eq 0 || exit "$failed"
run c-p0 taskset -c "$cores" make check-p0
run c-memory-chunk taskset -c "$cores" make check-memory check-chunk "MEMORY_CPU=$first_cpu" "CHUNK_CPU=$first_cpu"
run c-p1-v1 taskset -c "$cores" make check-p1 "P1_PARAMS=$legacy"
run p0-pretrained taskset -c "$cores" "$python" tests/yolov8s_p0_reference.py --checkpoint "$checkpoint" --out "$fresh" --library kernels/libfastkernels.so --all-shapes --sizes 640 1024 2048
run c-p1-v2 taskset -c "$cores" make check-p1 "P1_PARAMS=$fresh"
run p1-pretrained taskset -c "$cores" "$python" tests/yolov8s_p1_reference.py --checkpoint "$checkpoint" --image "$image" --out "$fresh" --library build/p1/libyolov8s.so --sizes 640 1024 2048
run sanitizer-p0 taskset -c "$cores" make check-p0-sanitize "CC=clang -fno-integrated-as"
run sanitizer-p1 taskset -c "$cores" make check-p1-sanitize "P1_PARAMS=$fresh" "CC=clang -fno-integrated-as"
run sanitizer-memory-chunk taskset -c "$cores" make check-memory-sanitize check-chunk-sanitize "CC=clang -fno-integrated-as" "MEMORY_CPU=$first_cpu" "CHUNK_CPU=$first_cpu"
printf 'finished\t%s\n' "$failed" | tee -a "$status"
exit "$failed"
