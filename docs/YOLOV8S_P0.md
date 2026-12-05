# YOLOv8s P0 kernels

P0 covers the FP32, batch-1 kernels needed by YOLOv8s backbone and neck layers
0–21. The exporter and loader cover the 45 convolutions in those layers. C2f
and SPPF graph composition and the Detect module are outside this implementation.
See the [verification report](YOLOV8S_P0_REPORT.md) for local and ece020
correctness and benchmark results.

## Prepared convolution

Use `include/conv_layer.h` for prepared inference and `include/conv2D_newest.h`
for raw convolution, shape queries, and packing. The implementation keeps the
existing CHW16 6×32 AVX-512 kernels. It accepts 1×1 stride 1 and 3×3 stride 1 or 2
with pad 1. For 3×3 the output height and width are each
`(input_side - 1) / stride + 1`. The 1×1 flattened output length must leave a
four-pixel tail modulo six. The 3×3 output width must contain at least one full
tile and leave a two- or four-pixel tail. Cout must be divisible by 32.

- CHW16 storage is `[ceil(C/16)][H][W][16]`. Pack dense CHW with
  `conv2d_pack_chw16`. It pads the RGB stem from three logical channels to
  sixteen physical lanes, with zeroes in lanes 3 through 15.
- Packed weights use `[Cout/16][ceil(Cin/16)][KH][KW][16_in][16_out]`. The
  packer also zeroes the weights corresponding to the padded input lanes.
- All capacities are in floats. Raw and prepared forward require 64-byte
  alignment and disjoint input and output spans. A view starting at a block
  boundary `c0` begins at `c0*H*W` floats. Forward performs no allocation
  and writes the full output extent.
- Zero-initialize `conv_layer`, then call `conv_layer_load` or
  `conv_layer_prepare`. A prepared layer owns its packed parameters.
  `conv_layer_prepare` accepts separate bias and optional BN arrays. Prepared
  layers pack weights in 32-output-channel groups for the upstream AVX-512
  kernel from `3e771a7`. The convolution applies the prepared per-channel scale
  and shift in its final FMA epilogue, then runs identity or the existing SiLU.
  Set `OMP_NUM_THREADS` to control the convolution's OpenMP team size. Use
  `OMP_NUM_THREADS=1` for single-core runs, or build with `OMPFLAGS=` for
  a serial build of the same kernel.
  `conv_layer_destroy` releases the owner and resets it. Return values are
  `memory_status` plus the two Conv-specific errors in the header.

For example, applying the exported stem to caller-provided buffers uses:

```c
conv_layer stem = {0};
int status = conv_layer_load(&stem, "params.tsv", "params.f32", "model.0");
conv2d_extent shape;
if (!status)
    status = conv2d_output_shape(stem.spec, 640, 640, &shape);
if (!status)
    status = conv2d_pack_chw16(3, 640, 640, rgb_chw, rgb_count,
                             input_chw16, input_capacity);
if (!status)
    status = conv_layer_forward(&stem, 640, 640, input_chw16, input_capacity,
                               output_chw16, output_capacity);
conv_layer_destroy(&stem);
```

Use the shape query to size the aligned float buffers before packing and
forward. SiLU accepts disjoint buffers and exact in-place operation for any
length. The guarded AVX2 polynomial handles blocks with all values in
`[-80, 80]`. The stable scalar formula handles other blocks and tails.
NaNs propagate, positive infinity is preserved, and negative infinity
returns NaN, matching PyTorch CPU behavior.

## Build and verify

On an AVX-512F host with GNU Make and GCC:

```sh
make all kernels
make check-p0
make check-p0-sanitize
python tests/yolov8s_p0_reference.py --checkpoint /path/to/yolov8s.pt \
  --out build/p0/pretrained --library kernels/libfastkernels.so \
  --all-shapes --sizes 640 1024 2048
```

The Python command uses an existing trusted checkpoint and a new destination
directory. The export is published as one directory after all three files are
written. Omitting `--library` only exports. `--synthetic` uses deterministic
random weights with the installed YOLOv8s configuration. The tested
environment used PyTorch 2.6.0+cpu and Ultralytics 8.4.12.

- `params.tsv` starts with `fastcode-yolov8s-p0-v2` for new exports. Each
  subsequent row gives the layer name, logical Cin, Cout, square kernel size, stride,
  padding, activation (0 identity, 1 SiLU), byte offset, and float count.
  Rows follow `include/yolov8s_p0_layers.def`.
- `params.f32` contains little-endian FP32 OIHW weights followed by Cout
  shifts and Cout scales per row. Existing `fastcode-yolov8s-p0-v1` archives
  supply folded weights and bias and run through the same kernel with unit scale.
  Use `--archive-version 1` when exporting for legacy consumers.
  `provenance.json` records the checkpoint SHA-256, model configuration through
  layer 21, BN epsilons, and library versions.
- The harness checks unique production convolution shapes against PyTorch
  using independent weights and then checks five prepared checkpoint layers
  per size. At 640 it captures their inputs from PyTorch eval mode. It
  verifies full output tensors and reports absolute and relative errors,
  tolerance violations, and nonfinite results. Reported relative maxima
  exclude reference magnitudes of `1e-5` or less.
- The C suite covers independent double-accumulation references, indexed
  OIHW packing, zeroed stem lanes, incomplete and overlapping spans,
  bounded writes to block views, fused versus separate BN, SiLU boundaries,
  and actual YOLOv8s memory-kernel shapes. The PyTorch harness also checks
  malformed archives and all three successive maxpool stages.

On an AVX2/FMA host, test-only emulation runs the same 6×32 control flow and
pointer accesses with C substitutes for the AVX-512 intrinsics. Rebuild when
switching back to the hardware build:

```sh
make -B check-p0 kernels \
  CFLAGS='-std=c11 -O2 -march=native -mavx2 -mfma -fno-fast-math -ffp-contract=off -include tests/avx512_test_emulation.h'
```

## Benchmarks

Choose an idle CPU with an idle SMT sibling. Record `lscpu`, compiler and
flags, selected CPU, and hardware-counter availability along with the output.

```sh
for size in 640 1024 2048; do
  make benchmark-p0 P0_CPU=2 P0_IMAGE="$size"
done
```

The benchmark reports seven raw and prepared trials per workload after two
warmups, with median, minimum, and maximum in milliseconds. Setup includes
allocation, synthetic input initialization, and weight preparation. One FMA
counts as two FLOPs. The nominal convolution operation count uses logical Cin,
including the three RGB channels, and counts all filter taps at padded
spatial positions. The Linux hardware counter measures user-space core cycles
around raw convolution and its timestamp reads. When the hardware counter is
unavailable or multiplexed, the cycle fields report `N/A`. The full
benchmarks require the native AVX-512 build.
