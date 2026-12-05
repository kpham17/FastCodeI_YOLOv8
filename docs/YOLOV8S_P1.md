# YOLOv8s P1 backbone and neck

P1 runs YOLOv8s layers 0–21 with the verified P0 pretrained weights and returns
the three backbone and neck feature maps at layers 15, 18, and 21. It accepts
batch-one normalized RGB FP32 input in CHW order at 640, 1024, or 2048 square.
Layer 22 and detection postprocessing are outside this API.

See the [ece020 results](YOLOV8S_P1_REPORT.md) for the full correctness and
performance measurements.

## C API

Use `include/yolov8s.h` with `build/p1/libyolov8s.so`. The model owns its
prepared weights from the P0 archive. A workspace owns its aligned activation
arena, packed RGB input, and shared scratch. Create separate workspaces for
concurrent calls using a shared immutable model. Capacities passed to the API
are in floats. The workspace size query and weight size query report bytes.

```c
yolov8s_model *model = NULL;
yolov8s_workspace *workspace = NULL;
yolov8s_feature features[3];
int status = yolov8s_model_load(&model, "params.tsv", "params.f32");
if (!status)
    status = yolov8s_workspace_create(&workspace, 640, YOLOV8S_DIRECT);
if (!status)
    status = yolov8s_pack_input(workspace, rgb_chw, 3 * 640 * 640);
if (!status)
    status = yolov8s_forward(model, workspace, features, NULL, NULL);
/* Consume features on success, before the following workspace destroy. */
yolov8s_workspace_destroy(workspace);
yolov8s_model_destroy(model);
```

The graph allocates during setup only. Repeat a forward on the same packed
input or pack a new RGB tensor into the workspace. Output data is a borrowed
CHW16 view valid until the next forward on that workspace or its destruction.
Trace views are valid during the callback. The two fused upsample boundaries
are traced through the first channel region of their concatenated destination.

| Retained producer | Last consumer |
| --- | --- |
| Layer 4 | Layer 14 |
| Layer 6 | Layer 11 |
| Layer 9 | Layer 20 |
| Layer 12 | Layer 17 |
| Layers 15, 18 and 21 | Caller |

The direct implementation writes each C2f split and bottleneck output in place
within the final joined input. The first bottleneck convolution reuses one
temporary region. SPPF writes each consecutive pool into an adjacent region.
The baseline uses the same prepared convolutions and materializes the
conventional split and concat buffers. Layers 10–11 and 13–14 use fused
upsample and concat in direct mode. Both modes use the existing concat kernel
at layers 17 and 20. Workspace accounting counts eliminated intermediate
payload bytes once. A removed materialization avoids both a write and a read.

## Native verification and timing

Build the libraries and tests on ece020 with the existing P0 compiler flags.
Use the P0 `yolov8s.pt`, a local normalized-image fixture source such as
Ultralytics `bus.jpg`, and the same idle logical CPU for all single-core runs.
Prepared convolutions use OpenMP in both graph modes. Set `OMP_NUM_THREADS`
to the number of cores available in the process affinity mask for multithreaded
inference.

```sh
make all kernels p1 CC=gcc
export OMP_NUM_THREADS=1
taskset -c "$cpu" make check-p0 check-memory check-chunk MEMORY_CPU="$cpu" CHUNK_CPU="$cpu"
for side in 640 1024 2048; do
  taskset -c "$cpu" python tests/yolov8s_p1_reference.py \
    --checkpoint "$checkpoint" --image "$image" --library build/p1/libyolov8s.so \
    --out build/p1/pretrained --sizes "$side"
  if [ "$side" = 640 ]; then
    taskset -c "$cpu" make check-p1 P1_PARAMS=build/p1/pretrained
    taskset -c "$cpu" make check-p1-sanitize P1_PARAMS=build/p1/pretrained \
      CC='clang -fno-integrated-as'
  fi
  taskset -c "$cpu" python tests/benchmark_yolov8s_p1.py \
    --checkpoint "$checkpoint" --image "$image" --library build/p1/libyolov8s.so \
    --params build/p1/pretrained --sizes "$side" --out "build/p1/timing-$side"
done
```

The reference runs unfused PyTorch in FP32 eval mode, exhaustively checks
each graph boundary, and independently feeds the eight C2f blocks and SPPF
with PyTorch-derived inputs. The benchmark folds PyTorch Conv and batch
normalization before timing. Its packed-graph and RGB-to-features cases state
the input and output layout boundaries explicitly. Allocation, archive loading,
profiling, and validation have separate measurements or run outside the timed
cases. The graph test uses linker wrapping on Linux to check for allocator
calls in both native modes.
