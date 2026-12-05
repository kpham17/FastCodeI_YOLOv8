# FP32 CHW32 kernel interface

Use [include/chw32.h](../include/chw32.h) and link the static library built by
make chw32 with OpenMP and libm. The supported target is ece020 with AVX-512F,
AVX-512VL, AVX-512DQ, AVX2, and FMA. Each call operates on one image. The API
does no allocation, layout conversion, or weight preparation during execution.

## Storage and alignment

- A logical C-channel H×W tensor occupies ceil(C/32)×H×W×32 floats. Its index
  for (c,y,x) is (((c/32)×H+y)×W+x)×32+c%32.
- Allocate the physical size above with 64-byte base alignment. Use positive
  spatial dimensions up to 2048, channel counts up to 1024, and positive thread counts. CHW32 allocations, packed
  weights, and the BatchNorm scale and shift vectors share this alignment.
- Initialize every unused activation lane in a padded block to +0. The
  convolution packer zeroes weights for unused input and output channels.
  BatchNorm preparation zeroes its padded coefficients.
- A three-channel source is packed by chw32_pack_rgb from interleaved FP32 RGB
  into a single CHW32 block. The kernel reads the three logical channels and
  advances by 32 floats per pixel. This packer performs storage conversion only.
  Apply any image normalization before calling it.
- Split views and concatenation inputs require whole logical 32-channel blocks.
  Two-way splitting returns aliases at offsets 0 and first×H×W in floats.
  The source owns their lifetime. Concatenation preserves descriptor order.
- Standalone upsampling uses a 2× nearest-neighbor kernel. Fused upsampling and
  concatenation writes the upsampled channels first and then the skip channels.
  The skip is already CHW32 at 2H×2W. Use whole blocks for the fused operation.
- Input and output ranges must be disjoint, except that standalone BatchNorm
  and SiLU may overwrite their input, and residual addition may overwrite its
  first input. The shortcut in residual addition must remain disjoint from
  the output. The low-level calls use caller-owned allocations and rely on the
  documented storage and shape preconditions.

## Convolution and BatchNorm

Use row-major PyTorch-style [Cout][Cin][Kh][Kw] FP32 source weights.
chw32_pack_weights writes the same number of floats as
round32(Cout)×round32(Cin)×Kh×Kw into caller-supplied storage.

| Operation | Packed axis order from outermost to innermost |
|---|---|
| 1×1 | output block of 32, input block of 32, input lane, output lane |
| 3×3 | output block of 32, input half-block of 16, ky, kx, input lane, output lane |

The output is convolution cross-correlation with stride 1 for 1×1 and stride
1 or 2 for 3×3. The 3×3 kernel uses one pixel of zero padding on all sides.
Each output dimension for 3×3 is (input−1)/stride+1 with integer division.
The standalone convolution uses NULL scale and shift. In that mode, add any
convolution bias explicitly in a subsequent operation. For fused inference,
use chw32_prepare_bn once per layer and pass both vectors to chw32_conv.

- scale = gamma / sqrt(running_variance + epsilon)
- shift = beta + (conv_bias − running_mean) × scale
- output = SiLU(fma(conv_sum, scale, shift))

A NULL conv_bias means zero. Coefficients and inputs must be finite. Running variance plus epsilon must be positive. On its
normal input range, SiLU uses the existing fifth-order Taylor exponential
approximation with range reduction and reciprocal. Large inputs saturate to
the corresponding FP32 approximation. Use the same rounding environment for
the calling thread and OpenMP workers.

## Model coverage and verification

The workload inventory is in [tests/chw32_workloads.h](../tests/chw32_workloads.h).
It uses the YOLOv8s channel and depth scales through layer 21. C2f consists of
the existing primitive kernels and zero-copy splits. SPPF uses three serial
calls to same-size 5×5 stride-1 max pool with padding two and negative-infinity
padding semantics, followed by a four-way concat. The two top-down joins can
use the fused upsample/concat entry point. The bottom-up joins are concatenation.

On ece020, run these targets from the repository.

- `make all` builds native inference and the CHW32 workload suite.
- make check-chw32 runs all workload cases at 640, 1024, and 2048 with 1, 2, 4,
  and 8 threads. CHW32_CPUS overrides the default physical CPU mask.
- make check-chw32-sanitize runs the edge tests with Clang ASan and UBSan.
- The historical original-versus-CHW32 comparison is reproducible from
  [the archived P5 checkout](YOLOV8S_P6_SUBMISSION.md#historical-experiments).
  In that checkout run `bash benchmarks/run_chw32.sh OUTPUT 9`.

## Integration checklist

- [x] Document tensor, padding, alignment, and packed-weight conventions.
- [x] Provide fused 1×1 and stride-1/2 fused 3×3, including RGB input.
- [x] Provide standalone convolution, BatchNorm, SiLU, max pool, split, concat,
  upsample, fused upsample/concat, and residual addition.
- [x] Keep split as a zero-copy operation and use OpenMP for substantial work.
- [x] Check the unique backbone and neck shapes at all requested input sizes.
- [x] Connect model weight import, layer dispatch, and activation lifetimes.
- [x] Validate pretrained model activations and all three output feature maps.
  [YOLOv8s inference report](yolov8s_inference.md)
