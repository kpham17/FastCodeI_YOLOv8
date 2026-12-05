#!/usr/bin/env bash
# Compare the P5 and submission builds on the same physical cores.
set -euo pipefail
if (( $# != 4 )); then
    echo "Usage: $0 OUT CHECKPOINT WEIGHTS IMAGE" >&2
    exit 2
fi
out=$(realpath -m "$1")
checkpoint=$(realpath "$2")
weights=$(realpath "$3")
image=$(realpath "$4")
cd "$(dirname "$0")/.."
p5=325aded56dc5b0e12eb7fbbb7dafaa642aa2fee6
py=${Y8_PYTHON:-python3.11}
IFS=, read -r -a cpus <<< "${Y8_CHECK_CPUS:-0,2,4,6,8,10,12,14}"
if (( ${#cpus[@]} != 8 )); then
    echo "Set Y8_CHECK_CPUS to eight distinct physical cores on one socket." >&2
    exit 2
fi
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

mkdir "$out"
mkdir "$out/p5"
git archive "$p5" | tar -x -C "$out/p5"
git rev-parse HEAD > "$out/checkout.txt"
sha256sum "$checkpoint" "$weights" "$image" > "$out/inputs.sha256"
lscpu > "$out/lscpu.txt"
make -s -C "$out/p5" Y8_BUILD="$out/p5-build" yolov8s
make -s Y8_BUILD="$out/submission-build" yolov8s
sha256sum "$out/p5-build/libyolov8s.so" "$out/submission-build/libyolov8s.so" > "$out/libraries.sha256"
"$py" benchmarks/sample_yolov8s_host.py "$out/host.csv" > "$out/host.log" 2>&1 &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT

for size in ${Y8_SIZES:-640 1024 2048}; do
    for threads in ${Y8_THREADS:-1 2 4 8}; do
        mask=$(IFS=,; echo "${cpus[*]:0:threads}")
        taskset -c "$mask" "$py" benchmarks/run_yolov8s_p3.py "$out/$size-$threads" \
            --checkpoint "$checkpoint" --weights "$weights" --image "$image" \
            --size "$size" --threads "$threads" --repeats 15 --warmups 3 \
            --no-torch --prefer-direct \
            --library "p5=$out/p5-build/libyolov8s.so" \
            --library "submission=$out/submission-build/libyolov8s.so"
    done
done

"$py" - "$out" <<'PYTHON'
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
with (root / "paired.csv").open("w", newline="") as samples, \
     (root / "summary.csv").open("w", newline="") as summary:
    raw = csv.writer(samples)
    stats = csv.writer(summary)
    raw.writerow(("size", "threads", "ingress", "trial", "p5_ms", "submission_ms"))
    stats.writerow(("size", "threads", "ingress", "pairs", "p5_median_ms",
                    "submission_median_ms", "median_paired_change_pct"))
    for path in sorted(root.glob("*-*/samples.csv"), key=lambda p: tuple(map(int, p.parent.name.split("-")))):
        size, threads = path.parent.name.split("-")
        cells = defaultdict(dict)
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["kind"] == "inference":
                    ingress, label = "packed", row["mode"]
                elif row["kind"] == "rgb_to_features":
                    ingress, label = "rgb", row["mode"].removesuffix("_direct")
                else:
                    continue
                cells[ingress][int(row["trial"]), label] = float(row["ms"])
        for ingress in ("packed", "rgb"):
            before = [cells[ingress][i, "p5"] for i in range(15)]
            after = [cells[ingress][i, "submission"] for i in range(15)]
            raw.writerows((size, threads, ingress, i, a, b)
                          for i, (a, b) in enumerate(zip(before, after)))
            shift = median(100 * (b / a - 1) for a, b in zip(before, after))
            stats.writerow((size, threads, ingress, len(before), f"{median(before):.4f}",
                            f"{median(after):.4f}", f"{shift:.3f}"))
PYTHON
