# CHW32 YOLOv8s on ece020

`make p1-chw32` builds `build/p1-chw32/libyolov8s.so` with the CHW32 graph and parallel SPPF wrapper. `make p1` retains the CHW16 build. Both accept the existing pretrained v1 and v2 parameter archives. CHW32 activates inside the fused convolution. Its public prepared-convolution API reports the block width with `conv_layer_channel_block()` and physical spans with `conv_layer_output_shape()`. The graph-wide equivalent is `yolov8s_channel_block()`.

The model consumes normalized batch-one RGB and returns P3, P4 and P5 from layers 15, 18 and 21. `YOLOV8S_DIRECT` uses the reused workspace and fused upconcat. `YOLOV8S_BASELINE` materializes the corresponding intermediate tensors. The same layout applies to the two modes.

## Build and check on ece020

Use GCC, Clang, GNU Make, perf and the local PyTorch 2.6.0+cpu and Ultralytics 8.4.12 environment. Set the four input paths to the official checkpoint, Ultralytics sample image, and existing pretrained v1 and v2 archives on the school machine.

```bash
PY=/path/to/venv/bin/python
CHECKPOINT=/path/to/yolov8s.pt
IMAGE=/path/to/bus.jpg
V1=/path/to/params-v1
V2=/path/to/params-v2
OUT=$(mktemp -d /scratch/yolov8s-chw32.XXXXXX)
CPU4=4,6,8,10
CPU8=4,6,8,10,12,14,0,2

git worktree add --detach "$OUT/chw16" e23402d383bffefde86b893fbf367f156702a7c9
make -C "$OUT/chw16" -j4 p1 CC=gcc
CHW16="$OUT/chw16/build/p1/libyolov8s.so"

make -j4 p1-chw32 CC=gcc
CHW32=build/p1-chw32/libyolov8s.so
bash benchmarks/e2e_chw32/run_p0.sh "$PY" "$CHECKPOINT" "$IMAGE" "$V2" "$CHW16" "$OUT/p0" "$CPU4"
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE taskset -c "$CPU4" make check-p1-chw32 P1_PARAMS="$V2" CC=gcc
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE taskset -c "$CPU4" build/p1-chw32/test_yolov8s_graph.x \
    "$V1/params.tsv" "$V1/params.f32"
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE taskset -c "$CPU4" "$PY" tests/yolov8s_p1_reference.py \
    --checkpoint "$CHECKPOINT" --image "$IMAGE" --out "$V2" --library "$CHW32" --sizes 640 1024 2048
OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
    taskset -c "$CPU4" make check-p1-chw32-sanitize P1_PARAMS="$V2" "CC=clang -fno-integrated-as"
```

The P0 driver records the expected failures from the original upstream code and returns the repaired-kernel gate status. For an independently regenerated v2 archive, use the frozen checkout's `tests/yolov8s_p0_reference.py` exporter with `--checkpoint`, `--out`, `--library` and `--all-shapes` from the frozen build.

## Measure on one socket

Check `lscpu -e=CPU,CORE,SOCKET,NODE` before using this CPU order. Run the measured blocks sequentially. CPU lists are prefixes of the specified eight distinct physical cores. Each whole-pipeline case starts separate pinned processes for the frozen CHW16, final CHW32 and PyTorch paths.

```bash
gcc -O2 -Wall -Wextra -fPIC -shared -fopenmp -o benchmarks/e2e_exp/team.so benchmarks/e2e_exp/team.c
bash benchmarks/e2e_chw32/run_matrix.sh "$PY" "$CHECKPOINT" "$IMAGE" "$V2" \
    "$CHW16" "$CHW32" "$OUT/matrix" "$CPU8"

make -f Makefile -f benchmarks/e2e_exp/profile.mk P1_LAYOUT=32 P1_BUILD=build/p1-chw32 \
    build/p1-chw32/libyolov8s_profile.so CC=gcc
make -C "$OUT/chw16" -f Makefile -f benchmarks/e2e_exp/profile.mk build/p1/libyolov8s_profile.so CC=gcc
bash benchmarks/e2e_chw32/run_profile.sh "$PY" "$IMAGE" "$V2" build/p1-chw32/libyolov8s_profile.so \
    "$OUT/chw16/build/p1/libyolov8s_profile.so" "$OUT/profiles" "$CPU8" "chw16 chw32"

make P1_BUILD=build/p1-chw32-serial P1_LAYOUT=32 P1_POOL_FLAGS=-DYOLOV8S_SERIAL_POOL \
    build/p1-chw32-serial/libyolov8s.so CC=gcc
bash benchmarks/e2e_chw32/run_pool_ab.sh "$PY" "$IMAGE" "$V2" \
    build/p1-chw32-serial/libyolov8s.so "$CHW32" "$OUT/pool-ab"

bash benchmarks/e2e_chw32/run_isolated.sh "$PY" "$CHECKPOINT" "$IMAGE" "$V2" \
    "$CHW16" "$CHW32" "$OUT/isolated" "$CPU8"
```

The serial-pool build uses the same final kernels and layout. Isolated timing includes the first convolution and every C2f/SPPF block, plus paired layout memory fixtures and machine-peak probes. The profiler records separately instrumented wall timing and aggregate PMU counters. [Migration report](../../docs/YOLOV8S_CHW32_MIGRATION_REPORT.md)
