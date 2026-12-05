#!/usr/bin/env bash
# Run the image-level paired checks on one socket.
set -u
if (( $# != 7 )); then
    echo "Usage: $0 OUT CHECKPOINT WEIGHTS LIB BASE_IMAGE EXTRA_IMAGE EXTRA_IMAGE" >&2
    exit 2
fi
out=$(realpath -m "$1")
checkpoint=$(realpath "$2")
weights=$(realpath "$3")
lib=$(realpath "$4")
images=("$(realpath "$5")" "$(realpath "$6")" "$(realpath "$7")")
cd "$(dirname "$0")/.."
mkdir "$out" || exit
py=${Y8_PYTHON:-python3.11}
mask=${Y8_CHECK_CPUS:-0,2,4,6,8,10,12,14}
IFS=, read -r -a cpus <<< "$mask"
(( ${#cpus[@]} == 8 )) || exit 2
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
rc=0
for size in ${Y8_SIZES:-640 1024 2048}; do
    for threads in ${Y8_THREADS:-8 4 2 1}; do
        mask=$(IFS=,; echo "${cpus[*]:0:threads}")
        options=()
        if [[ $size-$threads == 640-8 ]]; then options+=(--visualize); fi
        taskset -c "$mask" "$py" tools/verify_yolov8s_end_to_end.py \
            --checkpoint "$checkpoint" --weights "$weights" --library "$lib" \
            --images "${images[@]}" --seed 2026 --size "$size" --threads "$threads" \
            --output "$out/$size-$threads" "${options[@]}" || rc=$?
    done
done
thread_list=" ${Y8_THREADS:-8 4 2 1} "
if (( rc == 0 )) && [[ $thread_list == *" 1 "* && $thread_list =~ [248] ]]; then
    taskset -c "${cpus[0]}" "$py" - "$out" <<'PYTHON' || rc=$?
from pathlib import Path
import sys
sys.path.insert(0, "tools")
from verify_yolov8s_end_to_end import compare_thread_matrix

raise SystemExit(0 if compare_thread_matrix(Path(sys.argv[1])) else 1)
PYTHON
fi
exit "$rc"
