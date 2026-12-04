# YOLOv8s P0 local verification

| Item | Value |
|---|---|
| Local branch | `codex/yolov8s-p0` |
| Starting main | `619e7c051043df354cd17e9f8d097f4df1cdd82e` |
| Verified implementation | `52e356c6a55b21f7bb8799c38e96c80fd909674c` |
| Local CPU and compiler | Intel Core i9-14900HX, MinGW-w64 GCC 15.2.0 |
| Checkpoint SHA-256 | `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a` |
| Reference | PyTorch 2.6.0+cpu, Ultralytics 8.4.12, one intra-op and one inter-op thread |

The native AVX-512 targets compiled and linked with
`-std=c11 -march=native -O3 -mavx2 -mfma -mavx512f -fno-fast-math -ffp-contract=off`.
The local correctness run used the test-only AVX-512 shim and AVX2/FMA on the
host. It used `-O2` in place of `-O3` and omitted `-mavx512f`.

## Local checks

| Check | Cases | Worst absolute error | Worst relative error |
|---|---:|---:|---:|
| Raw convolution vs. PyTorch | 25 unique shapes at each of 640, 1024 and 2048 | `7.63e-6` | `1.00e-1` |
| Prepared checkpoint Conv vs. PyTorch | 5 layers at each of those three sizes | `1.07e-4` | `1.46e-1` |
| SiLU vs. PyTorch | 15 checkpoint activation tensors | `7.63e-6` | `3.47e-6` |
| Maxpool vs. PyTorch | 3 successive stages at each of 20, 32 and 64 | 0 | 0 |

All comparisons had zero tolerance violations and zero unexpected nonfinite
outputs. The reported relative maxima omit reference magnitudes at or below
`1e-5`. Thresholds were set before testing. Raw convolution used
`atol=8e-5, rtol=5e-5`, prepared convolution used
`atol=3e-4, rtol=2e-4`, and SiLU used `atol=2e-6, rtol=6e-7`.
These combine an absolute allowance for near-zero values with a relative
allowance for FP32 accumulation, reordering, and activation approximation.
At 640, hooks verified the spatial input shapes of all 45 checkpoint
convolutions and captured inputs for the five prepared-layer comparisons.

The C suite additionally passed all six convolution view and boundary cases
(maximum absolute error `4.66e-7`), folded-versus-unfused BN with and without
bias (maximum absolute error `1.06e-6`), and residual add, concat, upsample
and concat, and prepared BN at every target resolution. The C pool test passed
with negative inputs, including all boundary pixels. The loader rejected
malformed manifests and truncated data. The source and destination guards
in the view tests passed.

## Commands and files

- Build and link with `make -B all kernels`. Run the C checks with
  `make -B check-p0` and the emulation flags in the
  [kernel guide](YOLOV8S_P0.md). The verification checkout retains the command
  logs in `build/p0/native-build.log` and `build/p0/check-p0.log`.
- Run the checkpoint comparison with
  `python tests/yolov8s_p0_reference.py --checkpoint build/p0/yolov8s.pt --out build/p0/pretrained-final --library build/p0/p0-emulated.dll --all-shapes --sizes 640 1024 2048`.
  The local report output is `build/p0/pretrained-check-final.log`.
- Convolution and parameter changes are in `include/conv2D_newest.h`,
  `include/conv_layer.h`, `include/yolov8s_p0_layers.def`, and
  `kernels/{conv2D_newest,conv_layer,yolov8s_params}.c`. Activation and pool
  changes are in `include/silu*.h`, `kernels/silu.c`, and
  `kernels/batchnorm_maxpool_skeleton.c`. The Makefile, test sources, and
  benchmark sources carry the build and verification updates.

## Pending target verification

- Native AVX-512 numerical validation and timings on ece020 remain pending.
  This work was kept local as requested. Raw and prepared timing, actual
  core-cycle ratios, and an old-kernel timing comparison are therefore N/A.
- The local GCC linker could not find `libasan` or `libubsan`. The
  `check-p0-sanitize` target is available for a host with those runtimes.
- The legacy standalone NHWC chunk tests were preserved. The local P0 run
  exercised the CHW16 memory kernels.
