# YOLOv8s P1 verification on ece020

P1 runs the pretrained YOLOv8s backbone and neck, layers 0–21, in FP32 CHW16.
It returns the P3, P4, and P5 feature maps. Both C implementations and
the PyTorch reference stop before Detect.

| Item | Value |
| --- | --- |
| Verified P0 starting point | `dc0bd94bf6622e0bd38004bbf6bf15a2a8e9c1bf` |
| P1 implementation | `8eb4e2fd1919928dbb096bba76c452952e859b32` |
| P1 source snapshot tested on ece020 | `06452ca65b5526397c123576614a7eafb5ee93b8` |
| Remote run directory | `/scratch/zihengli-yolov8s-p1.OLzynW` |
| Checkpoint SHA-256 | `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a` |
| Ultralytics `bus.jpg` SHA-256 | `c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63` |
| Native tools | Xeon Silver 4208 with AVX-512F, GCC 8.5.0, Clang 20.1.8 with GNU assembler for sanitizers |
| Reference tools | Python 3.11.13, PyTorch 2.6.0+cpu, Ultralytics 8.4.12, NumPy 2.4.6 |

The graph and workspace live in `kernels/yolov8s.c` and `include/yolov8s.h`.
C2f and SPPF composition live in `kernels/yolov8s_blocks.c`. The Makefile
adds P1 build, regression, and sanitizer targets. The `tests` directory
contains the C tests, PyTorch checkpoint validator, and benchmark harness.
The P0 convolution, activation, pooling, and memory kernels are unchanged.

## Native correctness and memory safety

The clean build, P0 correctness and memory regressions, P1 C tests, and
P1 ASan/UBSan target passed. The C tests cover both C2f depths and shortcut
modes, SPPF intermediates, buffer guards, repeated 640 inference and model
setup, and retained output views. Allocator interception observed zero
calls during input packing or forward in either native mode at 640.

At each size, the validator used seeded RGB and bilinearly resized,
normalized `bus.jpg`. It compared all 22 graph boundaries, eight
isolated C2f outputs, and the four SPPF regions and final SPPF output for
each input. All 210 full-tensor PyTorch comparisons had zero tolerance
violations and zero nonfinite outputs. The direct and baseline results
also matched bitwise at all checked graph and isolated block boundaries.

| Input | Graph max absolute | Graph max relative | Isolated block max absolute | Worst RMSE | Final map shapes in CHW order |
| ---: | ---: | ---: | ---: | ---: | --- |
| 640² | `4.95911e-5` | `0.669077` | `1.90735e-5` | `2.54702e-6` | 128×80×80, 256×40×40, 512×20×20 |
| 1024² | `5.34058e-5` | `0.618177` | `1.81198e-5` | `2.54949e-6` | 128×128×128, 256×64×64, 512×32×32 |
| 2048² | `6.10352e-5` | `0.696127` | `1.95503e-5` | `2.55069e-6` | 128×256×256, 256×128×128, 512×64×64 |

Thresholds were fixed before testing. Graph comparisons used
`atol=3e-3, rtol=1e-3` and isolated comparisons used
`atol=1e-3, rtol=5e-4`, allowing for accumulation order and BN folding
across layers. Reported relative error is
`abs_error / max(abs(reference), 1e-5)`. The maximum isolated relative
errors were 0.170677, 0.175647, and 0.27246 at 640, 1024, and 2048.
Per-tensor relative errors, RMSE, and violation counts are in the raw
reference logs.

## Benchmark method

GCC used `-std=c11 -march=native -O3 -mavx2 -mfma -mavx512f -fno-fast-math -ffp-contract=off`.
Correctness and sanitizers began on logical CPU 5. Timed runs used logical
CPU 6 for all variants and sizes. CPU 6 and SMT sibling 22 both measured
0.00% utilization when selected. A two-second sibling sample during the
2048 run measured 0.50%. PyTorch intra-op and inter-op threads were both
set to one.

The timed workload used normalized `bus.jpg`, two warmups and five trials
per variant and scope. Graph-only native timing starts with packed RGB and
returns CHW16 views. RGB-to-features timing includes packing into the
existing native workspace. Folded PyTorch consumes contiguous RGB NCHW and
returns NCHW features in both scopes. Image preprocessing, model setup,
debug checks, and feature conversions used only by the harness are outside
the timed calls. Block profiling was performed separately with callbacks.
The benchmark measured actual user-space core cycles with
`PERF_COUNT_HW_CPU_CYCLES`. All five samples were valid for each of the
68 timing and profile rows at each resolution.

Reproduction commands are in the [P1 guide](YOLOV8S_P1.md).

## Pipeline latency and memory

Timings show the median and full range of five trials. The speedup columns
divide the comparison median by the native direct median.

| Size | Scope | Native baseline ms | Native direct ms | Folded PyTorch ms | Direct vs. baseline | Direct vs. PyTorch |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 640 | Graph only | 495.61 (485.64–505.60) | 481.59 (475.46–505.34) | 509.78 (509.10–526.61) | 1.029× | 1.059× |
| 640 | RGB to feature maps | 497.32 (483.01–511.35) | 494.76 (473.11–502.10) | 514.87 (504.78–552.14) | 1.005× | 1.041× |
| 1024 | Graph only | 1328.40 (1300.37–1338.51) | 1260.70 (1253.05–1280.49) | 1441.70 (1391.72–1471.42) | 1.054× | 1.144× |
| 1024 | RGB to feature maps | 1325.40 (1316.66–1339.92) | 1290.51 (1267.24–1295.61) | 1442.78 (1406.18–1455.27) | 1.027× | 1.118× |
| 2048 | Graph only | 5538.46 (5528.29–5885.95) | 5402.06 (5361.60–5415.09) | 6083.94 (6010.92–6394.65) | 1.025× | 1.126× |
| 2048 | RGB to feature maps | 5564.84 (5538.72–5591.80) | 5444.44 (5408.90–5506.02) | 6087.69 (6073.30–6135.53) | 1.022× | 1.118× |

The direct graph used 807.00 million, 2,168.57 million, and 9,273.71 million
median hardware core cycles at 640, 1024, and 2048, respectively. The native
baseline used 835.89 million, 2,241.27 million, and 9,576.25 million.
The graph and RGB timings use independent trials. The direct packing-only
medians were 3.90 ms, 9.95 ms, and 39.78 ms across the three sizes.

| Size | Baseline workspace MiB | Direct workspace MiB | Copy payload removed MiB | PyTorch tracked peak MiB | PyTorch allocations |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 74.22 | 56.25 | 60.16 | 43.75 | 158 |
| 1024 | 190.00 | 144.00 | 154.00 | 112.00 | 158 |
| 2048 | 760.00 | 576.00 | 616.00 | 448.00 | 160 |

Native workspace includes the activation arena, reusable scratch, and
persistent packed RGB input. At 2048 those regions were 192, 128, and
256 MiB in direct mode, and 216, 288, and 256 MiB in baseline mode. Both
native paths use 36,057,728 bytes of prepared weights and biases separately.
PyTorch's peak and allocation counts cover CPU allocator events visible
to its profiler. Copy payload counts removed materializations once. The
associated read plus write traffic is twice that payload.

Native loading and weight preparation took 33.64–34.80 ms across the
three benchmark processes. Workspace creation took 0.06–0.07 ms before
first touch. PyTorch checkpoint loading took 135.34–142.64 ms, and its
Conv–BN folding took another 29.81–32.12 ms. All setup was outside
steady-state measurements.

## Block profiles and P2 priorities

These separate instrumented medians include trace overhead. Layers 2, 4,
6, 8, 12, 15, 18, and 21 are C2f, and layer 9 is SPPF. Each fused upsample
pair appears once. Removed payload scales with the square of the image side.

| Layer or fused pair | 640 ms baseline → direct | 1024 ms baseline → direct | 2048 ms baseline → direct | Copy payload removed at 640 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 40.10 → 41.74 | 105.54 → 95.73 | 417.33 → 398.33 | 15.62 MiB |
| 4 | 55.84 → 55.55 | 145.12 → 144.15 | 607.30 → 587.98 | 9.38 MiB |
| 6 | 52.76 → 51.52 | 141.36 → 133.75 | 603.95 → 609.23 | 4.69 MiB |
| 8 | 35.83 → 30.35 | 79.66 → 79.83 | 340.09 → 336.59 | 1.95 MiB |
| 9 | 29.95 → 29.93 | 78.37 → 77.32 | 358.86 → 360.40 | 1.56 MiB |
| 10-11 | 1.30 → 0.74 | 3.15 → 1.75 | 12.55 → 6.95 | 3.12 MiB |
| 12 | 40.91 → 41.61 | 115.45 → 112.21 | 515.07 → 513.48 | 3.91 MiB |
| 13-14 | 2.44 → 1.15 | 6.19 → 3.39 | 26.26 → 14.35 | 6.25 MiB |
| 15 | 43.05 → 44.71 | 116.99 → 115.43 | 466.77 → 468.57 | 7.81 MiB |
| 18 | 35.74 → 32.08 | 89.77 → 84.30 | 374.13 → 369.08 | 3.91 MiB |
| 21 | 35.06 → 31.22 | 89.52 → 86.25 | 383.05 → 384.72 | 1.95 MiB |

At 640, the layer 3 convolution stage recorded 27.48 useful FP32
FLOPs/core cycle including its bias, SiLU, and profiling overhead. The
useful FLOP count excludes spatial padding and padded input channels.
The target's 32 FLOPs/core-cycle FMA ceiling applies to raw FP32
arithmetic. At 640, fused layers 13–14 moved 12.80 logical GB/s and
stored 3.33 bytes per core cycle. These are tensor traffic estimates
derived from the measured stage, rather than DRAM traffic measurements.

Layers 4 and 6 were the two largest profiled stages at all sizes and
together accounted for about 1.20 seconds of stage medians at 2048.
P2 should profile their 3×3 convolutions and post-activation work first,
then examine layers 12 and 15. The direct SPPF path eliminated concat
traffic but left its 2048 median near 360 ms. The three pool passes are
the next SPPF-specific workload to profile. Layers 17 and 20 still use
the verified concat kernel.

The raw trials, full layer profiles, validation logs, and runner are in
`build/p1/ece020-results`. The archive SHA-256 is
`b50d9b5f1ac55d9c215ea5b72fd70358f79c2f178d8daaa818e999a44d637892`.
The preflight Ultralytics import reported resetting its default user
settings. The validation and timing runs used a scratch-local config.
