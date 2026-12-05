# YOLOv8s backbone and neck on ece020

The native library computes layers 0–21 at batch size 1 in FP32. It returns P3
(layer 15), P4 (layer 18), and P5 (layer 21). All intermediate tensors use
CHW32. The graph uses the existing fused Conv–BatchNorm–SiLU, residual add,
max pool, upsample, and concat kernels. The SIMD kernels and packed-weight
layout are inherited from final_kernel at commit 46cbf9c.
[CHW32 contract](chw32.md) · [Ultralytics YOLOv8 architecture](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8.yaml)

| Input side | P3 H×W×C | P4 H×W×C | P5 H×W×C |
|---:|---|---|---|
| 640 | 80×80×128 | 40×40×256 | 20×20×512 |
| 1024 | 128×128×128 | 64×64×256 | 32×32×512 |
| 2048 | 256×256×128 | 128×128×256 | 64×64×512 |

## Build and run

On ece020, use Python 3.11 with PyTorch 2.6.0+cpu, Ultralytics 8.4.12, NumPy,
and Pillow. The C shared library uses GCC 8.5, OpenMP, and the repository's
CHW32_FLAGS. Build it with make yolov8s. Use a trusted checkpoint because
PyTorch deserializes Python objects while loading it.

Download the v8.3.0 YOLOv8s release weights and choose an RGB image. The
measurements use the Ultralytics bus image, bilinearly resized to a square
and divided by 255 in FP32. The same float values feed the CHW32 packer and
the PyTorch input. The checkpoint's SHA-256 is
1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f77ac9aa78a.
[Checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt) · [Input image](https://ultralytics.com/images/bus.jpg)

From the repository root on ece020:

    make yolov8s
    python tools/yolov8s_weights.py yolov8s.pt /scratch/yolov8s.weights
    OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0,2,4,6 \
        python tools/yolov8s_run.py infer --size 640 --threads 4 --flags 15 \
        --weights /scratch/yolov8s.weights --image bus.jpg --out /scratch/y8-features

The three NumPy files use physical shape [C/32,H,W,32]. For native integration,
include [yolov8s.h](../include/yolov8s.h). Load weights once, create one context
per resolution and concurrent invocation, and pass a 64-byte-aligned input
packed with chw32_pack_rgb. The three output views live until the next run.
An optional layer trace exposes each intermediate during its callback.

The exporter reads the 45 convolution modules and their original BatchNorm
coefficients in graph order. The C loader checks record geometry, packs OIHW
with chw32_pack_weights, and prepares affine scale and shift with
chw32_prepare_bn. The native path applies these coefficients once in the
existing fused epilogue. Timing excludes model loading, packing, arena
creation, and layout changes.

## Activation lifetimes and copy elimination

The planner labels each owning tensor with its first write and last read.
It assigns aligned offsets in a reusable arena before the first run. Owners
whose lifetimes overlap use disjoint storage. A destination born at the same
operation as a source's last read also uses disjoint storage unless the kernel
explicitly supports the alias. Backbone outputs needed by the top-down and
bottom-up joins stay live through those consumers. P3, P4, and P5 stay live
through the end of the run. The caller's packed RGB buffer is accounted for
separately from the arena.

| Flag | Change | Eliminated traffic |
|---:|---|---|
| 1 | C2f writes the stem and each bottleneck into its final channel span | Read and rewrite of the concatenated C2f activations |
| 2 | SPPF writes the reduction and three pooled tensors into one concat allocation | Read and rewrite of the four channel spans |
| 4 | Top-down joins use the existing fused upsample/concat kernel | Write and reload of the materialized upsample buffer |
| 8 | Downsampling writes directly into the first span of the bottom-up join | Read and rewrite of the downsampled tensor |

Flags can be combined. Flag 0 runs the original separate-kernel schedule.
C2f splits remain zero-copy and bottleneck sums overwrite the second
convolution's output. SPPF retains three independent 5×5 pool calls. The
bottom-up join still copies the retained skip channels into its final span.
The traffic estimate counts logical FP32 loads and stores removed by the graph
change. It excludes write allocation, cache writeback, and internal kernel
traffic. Fused top-down layer times are charged to the concat layers 11 and 14.

## Correctness and performance protocol

The reference calls the layers of the pretrained PyTorch model in FP32
inference mode. The numerical comparison initially used unfused PyTorch and
conservative error limits to establish the baseline. The final acceptance
limits were tightened to elementwise 0.005 + 0.001 × |reference|, normalized
RMSE of 0.0005, and cosine similarity of at least 0.9999998. The final checks
cover every element of all 22 layers and separately check the retained
P3/P4/P5 buffers. The relative-error column divides by max(0.001, |reference|).
Normalized RMSE divides the L2 error by the reference L2 norm. SHA-256
comparisons of the full CHW32 tensors check that thread counts and fusion
choices produce identical results within the native implementation.

PyTorch CPU timing uses the same checkpoint and image, channels-last tensors,
inference mode, fused Conv–BatchNorm, and the oneDNN backend when available.
The benchmark runs each implementation with the same warmups and alternates
their measurement order. It pins an identical prefix of eight physical cores
from one socket for both implementations. The native benchmark also checks
that its actual OpenMP workers run on distinct allowed CPUs. The profiler
times layers, backbone/top-down/bottom-up blocks, and kernel categories
separately from the latency samples. Empty OpenMP region time is a control
measurement for startup and join overhead.

Run the full verification and timing sweep this way. The output directory
is created for that run.

    Y8_PYTHON=python3.11 bash benchmarks/run_yolov8s.sh /scratch/y8-results \
        yolov8s.pt /scratch/yolov8s.weights bus.jpg 7
    python3 benchmarks/summarize_yolov8s.py /scratch/y8-results /scratch/y8-csv

To check the fused PyTorch timing path and both OpenMP configurations on a
representative eight-core configuration:

    OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0,2,4,6,8,10,12,14 \
        python tools/verify_yolov8s_reference.py --size 2048 --threads 8 \
        --library build/yolov8s/libyolov8s.so --weights /scratch/yolov8s.weights \
        --checkpoint yolov8s.pt --image bus.jpg --out /scratch/y8-fused-check.csv

To repeat the memory-safety test:

    make yolov8s-sanitize
    OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0,2,4,6,8,10,12,14 \
        build/yolov8s/test_sanitize.x /scratch/yolov8s.weights 2048 8 15
