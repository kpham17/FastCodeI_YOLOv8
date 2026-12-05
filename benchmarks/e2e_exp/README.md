# Reproduce YOLOv8s P0/P1 on ece020

This harness profiles the FP32 backbone and neck at batch one. Use a clean checkout of `e2e_exp` on ece020 with GCC, Clang, GNU Make, perf, and a Python environment matching the correctness logs. The measured runtime used PyTorch 2.6.0+cpu and Ultralytics 8.4.12. Reuse the official `yolov8s.pt`, the local Ultralytics `bus.jpg`, and the pretrained v1 archive from the preceding integration. The checkpoint and image are needed for accuracy and performance on the same input.

Set the four input paths to their locations on ece020.

```bash
PY=/path/to/venv/bin/python
CHECKPOINT=/path/to/yolov8s.pt
IMAGE=/path/to/bus.jpg
V1=/path/to/params-v1
OUT=$(mktemp -d /scratch/yolov8s-e2e.XXXXXX)
BASE=0db39bafcd7a8f2b443bbb9e9eea692e467a45d3
OLD=4323b7bf81f5dd21c40350e1336c45787532d240
CPUS=4,6,8,10,12,14,0,2

git diff --exit-code "$BASE" -- kernels include Makefile memory_kernels.mk tests
git worktree add --detach "$OUT/previous" "$OLD"
make -C "$OUT/previous" -j2 build/p1/libyolov8s.so CC=gcc
bash benchmarks/e2e_exp/correctness.sh "$PY" "$CHECKPOINT" "$IMAGE" "$V1" "$OUT" 5,7,9,11
gcc -O2 -Wall -Wextra -fPIC -shared -fopenmp -o benchmarks/e2e_exp/team.so benchmarks/e2e_exp/team.c
bash benchmarks/e2e_exp/run_latency.sh "$PY" "$CHECKPOINT" "$IMAGE" "$OUT/params-v2" \
    "$OUT/latency" "$CPUS" "$OUT/previous/build/p1/libyolov8s.so" "$V1"
bash benchmarks/e2e_exp/run_profile.sh "$PY" "$IMAGE" "$OUT/params-v2" "$OUT/profile" "$CPUS"
"$PY" benchmarks/e2e_exp/repeat_noisy.py "$OUT/latency" \
    --image "$IMAGE" --checkpoint "$CHECKPOINT" --params "$OUT/params-v2"
printf '%s\n' "$?" > "$OUT/noise-status"
bash benchmarks/e2e_exp/capture_host.sh "$PY" "$CHECKPOINT" "$IMAGE" "$V1" "$OUT"
"$PY" benchmarks/e2e_exp/report.py "$OUT"
```

Run the measured blocks sequentially. The first one, two, four or eight entries of `CPUS` select the timing team. Check the socket, core and sibling assignments with `lscpu -e=CPU,CORE,SOCKET,NODE` before changing that order. The report reflects the recorded ece020 topology.

`run_latency.sh` launches independent native and PyTorch processes with matching affinity. The native output remains CHW16 and the PyTorch output remains NCHW. The `ab` case alternates measurement order on one pinned core. `run_profile.sh` keeps linker instrumentation out of the latency binary. It counts user events over the actual OpenMP TIDs and records counter scheduling times. Programs requiring access to socket-wide memory-controller counters depend on the host perf permissions.

`report.py` checks the complete latency and profile matrix, all feature hashes, validation status and 45 convolution names per profiled forward. It writes the Markdown report, summary JSON and combined CSVs into `OUT`. Per-case JSON and raw test logs remain under that directory. Retain the logs, samples and hashes together when archiving the run.
