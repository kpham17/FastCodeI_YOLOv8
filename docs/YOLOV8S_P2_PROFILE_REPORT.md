# YOLOv8s P2 profiling report

Measured on 2026-12-05 on ECE020.ECE.LOCAL.CMU.EDU, a two-socket Intel Xeon Silver 4208 system. The frozen integration commit is 0db39ba. Upstream main was 1094351 at the comparison. The histories diverge by 10 integration commits and 3 upstream commits. Upstream adds a CHW32 fused Conv/BN/SiLU implementation. The frozen graph uses its existing CHW16 operators. [Integration snapshot](https://github.com/kpham17/FastCodeI_YOLOv8/commit/0db39bafcd7a8f2b443bbb9e9eea692e467a45d3) [Upstream main](https://github.com/kpham17/FastCodeI_YOLOv8/commit/10943512f0da290d24cfc6f0aefd965e08ae2bfb)

## Baseline correctness

The GCC native P0 and P1, memory and chunk, and legacy v1 plus regenerated v2 archive checks passed. Clang ASan/UBSan passed the existing P0, P1, memory and chunk targets. The native P1 graph test checks the 640 workspace lifecycle, allocation-free forwards and feature views. Pretrained P0 shape checks passed and all 210 P1 PyTorch comparisons passed the existing FP32 tolerances. Both random and image inputs passed at each size. Direct and materialized graph modes were bitwise equal on all 22 graph boundaries and isolated blocks. Native 1, 2, 4 and 8-core output hashes agree, including the profiling build.

| Input | P3, layer 15 | P4, layer 18 | P5, layer 21 |
| --- | --- | --- | --- |
| 640 | 128×80×80 | 256×40×40 | 512×20×20 |
| 1024 | 128×128×128 | 256×64×64 | 512×32×32 |
| 2048 | 128×256×256 | 256×128×128 | 512×64×64 |

The production graph uses the frozen SiLU in `kernels/silu.c`. The earlier stock teammate v2 failed pretrained validation at 1024. The guarded v2 passed full-graph validation and exceeded the standalone error tolerance. The existing implementation is required for this baseline. Any substitution requires explicit SiLU approval. [Prior SiLU results](YOLOV8S_SILU_V2_REPORT.md)

## Steady-state latency

Batch-one FP32, pretrained YOLOv8s and the same resized normalized RGB image for both paths. Timing covers layers 0–21 through P3/P4/P5. Native graph timing starts with prepacked CHW16 RGB. Native RGB-to-features includes repacking into its reusable workspace. PyTorch 2.6.0+cpu consumes contiguous NCHW RGB directly, so its graph-only and RGB-to-features boundaries coincide. PyTorch uses inference mode, folded Conv+BN, oneDNN enabled, matched intra-op threads and one inter-op thread. Each scope has two warmups and at least five timed forwards. Checkpoint loading, weight preparation, workspace creation, image preprocessing and instrumentation are outside these timings.

Pinned to socket 0 physical CPUs 4, 6, 8, 10, 12, 14, 0 and 2 in that order. OpenMP uses explicit singleton places, close binding, passive waits and dynamic teams disabled. MKL thread limits were cleared. The probe checked actual libgomp worker TIDs, CPUs and singleton affinity masks. PyTorch worker CPU ticks verified active workers on the same singleton places. Both runtimes used first-touch allocation under CPU affinity. Raw timing JSON includes anonymous NUMA page counts, SMT sibling activity, per-thread affinity and CPU ticks across each block.

| Input | Cores | Native graph ms | Native RGB ms | PyTorch ms | Graph speedup / eff. | RGB speedup / eff. | PyTorch speedup / eff. | Native RGB FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | 1 | 454.01 | 462.53 | 528.98 | 1.00× / 100% | 1.00× / 100% | 1.00× / 100% | 2.2 |
| 640 | 2 | 268.94 | 275.54 | 294.25 | 1.69× / 84% | 1.68× / 84% | 1.80× / 90% | 3.6 |
| 640 | 4 | 199.88 | 204.68 | 195.12 | 2.27× / 57% | 2.26× / 56% | 2.71× / 68% | 4.9 |
| 640 | 8 | 142.53 | 146.10 | 122.27 | 3.19× / 40% | 3.17× / 40% | 4.33× / 54% | 6.8 |
| 1024 | 1 | 1239.44 | 1236.77 | 1441.65 | 1.00× / 100% | 1.00× / 100% | 1.00× / 100% | 0.8 |
| 1024 | 2 | 693.97 | 692.83 | 723.53 | 1.79× / 89% | 1.79× / 89% | 1.99× / 100% | 1.4 |
| 1024 | 4 | 477.82 | 488.29 | 463.65 | 2.59× / 65% | 2.53× / 63% | 3.11× / 78% | 2.0 |
| 1024 | 8 | 316.62 | 323.20 | 291.58 | 3.91× / 49% | 3.83× / 48% | 4.94× / 62% | 3.1 |
| 2048 | 1 | 5083.59 | 5145.63 | 6202.71 | 1.00× / 100% | 1.00× / 100% | 1.00× / 100% | 0.2 |
| 2048 | 2 | 2800.09 | 2846.34 | 2983.15 | 1.82× / 91% | 1.81× / 90% | 2.08× / 104% | 0.4 |
| 2048 | 4 | 1890.97 | 1926.94 | 1860.28 | 2.69× / 67% | 2.67× / 67% | 3.33× / 83% | 0.5 |
| 2048 | 8 | 1207.45 | 1250.80 | 1168.79 | 4.21× / 53% | 4.11× / 51% | 5.31× / 66% | 0.8 |

Speedup is T1/Tp, scaling efficiency is speedup divided by physical cores. The detailed CSV and JSON retain every sample, range, coefficient of variation and packing-only timing. Configurations with initial graph or RGB CV above 8% received eight additional samples.

Across timed sibling observations the median non-idle fraction was 0.0% and the maximum was 100.0%. The median share of sampled anonymous pages on NUMA node 0 was 100.0% (minimum 100.0%). 2 configuration(s) received the noise-triggered repeat. Per-sample counters and raw JSON retain any outliers.

High variation remained in the combined sample set for 640 at 1 cores (native graph, CV 8.2%), 640 at 8 cores (PyTorch, CV 23.3%). The timing table uses medians and the raw ranges retain the outliers.

| Input | Workspace MiB | Packed RGB MiB | Prepared weights MiB | Avoided copy payload MiB |
| --- | --- | --- | --- | --- |
| 640 | 56.25 | 25.00 | 34.42 | 60.16 |
| 1024 | 144.00 | 64.00 | 34.42 | 154.00 |
| 2048 | 576.00 | 256.00 | 34.42 | 616.00 |

Avoided copy payload counts one copy's payload. Its logical read plus write would be twice that value.

## 1024 single-core A/B

The historical report showed +14.2% for the fused graph. This run alternated execution order in 13 paired trials on CPU 4, using the same RGB tensor and native direct mode. The previous build at `4323b7b` used folded v1 and the fused build used v2 from the same checkpoint. Previous median 1256.02 ms [1227.27, 1291.33], fused median 1165.01 ms [1151.23, 1175.65], median change -7.2%. Fused was slower in 0/13 pairs. The paired median difference was -92.32 ms with a percentile bootstrap interval [-106.92, -74.72] ms. The earlier slowdown reversed on this repeat. The A/B includes the integrated convolution, its affine epilogue, and the OpenMP regions. It cannot attribute the difference to BatchNorm folding because the previous build already folded BatchNorm.

## Layer and operator profiles

The instrumentation wraps existing kernel entry points in a separate shared library. C trace boundaries cover the 20 timed stages, including fused 10–11 and 13–14. Conv+BN wall time subtracts its nested SiLU interval and includes caller validation and OpenMP regions. The graph residual is forward wall time less the sum of exclusive kernels. It includes graph dispatch, trace and timing overhead. Timing and PMU samples use separate forwards. The raw operator data covers all 45 named convolutions, their shapes, strides, useful FLOPs and timings.

| Layer or fused pair | 640 | 1024 | 2048 |
| --- | --- | --- | --- |
| 0 | 7.12 | 17.68 | 65.18 |
| 1 | 5.64 | 13.56 | 51.12 |
| 2 | 13.59 | 27.33 | 106.55 |
| 3 | 4.64 | 11.17 | 43.26 |
| 4 | 17.90 | 33.81 | 128.12 |
| 5 | 3.74 | 9.17 | 37.39 |
| 6 | 15.89 | 29.48 | 110.27 |
| 7 | 3.48 | 8.45 | 33.87 |
| 8 | 5.90 | 14.98 | 56.59 |
| 9 | 16.17 | 40.13 | 140.87 |
| 10-11 | 0.72 | 1.75 | 7.16 |
| 12 | 10.63 | 21.50 | 80.82 |
| 13-14 | 1.24 | 3.40 | 14.07 |
| 15 | 12.02 | 24.21 | 92.05 |
| 16 | 2.34 | 5.24 | 20.10 |
| 17 | 0.43 | 1.04 | 3.95 |
| 18 | 9.55 | 18.55 | 69.09 |
| 19 | 1.79 | 4.45 | 17.06 |
| 20 | 0.19 | 0.53 | 2.03 |
| 21 | 6.24 | 15.80 | 59.70 |

Layer table values are median milliseconds at eight cores. Raw evidence includes one and four cores.

Slowest five stages at eight cores by input.

- 640 pixels per side — 4 (17.9 ms), 9 (16.2 ms), 6 (15.9 ms), 2 (13.6 ms), 15 (12.0 ms)
- 1024 pixels per side — 9 (40.1 ms), 4 (33.8 ms), 6 (29.5 ms), 2 (27.3 ms), 15 (24.2 ms)
- 2048 pixels per side — 9 (140.9 ms), 4 (128.1 ms), 6 (110.3 ms), 2 (106.6 ms), 15 (92.1 ms)

| Input | Cores | 1×1 Conv+BN | 3×3 Conv+BN | SiLU | SPPF max pooling | Residual add | Concat | Fused upsample+concat | Graph dispatch and trace residual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | 1 | 116.60 | 287.23 | 26.67 | 14.10 | 0.94 | 0.61 | 1.84 | 0.04 |
| 640 | 4 | 40.28 | 110.73 | 31.21 | 15.11 | 0.94 | 0.61 | 1.93 | 0.04 |
| 640 | 8 | 20.90 | 69.50 | 31.38 | 13.78 | 0.97 | 0.62 | 1.95 | 0.05 |
| 1024 | 1 | 307.98 | 738.26 | 61.68 | 34.92 | 2.78 | 1.51 | 5.19 | 0.05 |
| 1024 | 4 | 105.88 | 251.53 | 65.08 | 35.44 | 2.67 | 1.58 | 5.21 | 0.07 |
| 1024 | 8 | 55.33 | 139.34 | 64.58 | 33.97 | 2.67 | 1.61 | 5.13 | 0.06 |
| 2048 | 1 | 1334.64 | 3110.30 | 233.47 | 124.46 | 14.08 | 6.17 | 21.33 | 0.07 |
| 2048 | 4 | 425.08 | 1007.45 | 220.22 | 138.60 | 13.56 | 6.07 | 21.52 | 0.08 |
| 2048 | 8 | 219.39 | 546.95 | 217.78 | 118.47 | 13.72 | 5.97 | 21.23 | 0.08 |

Operator table values are median milliseconds summed by category within each profiled forward.

| 1024 at 8 cores, slowest convolutions | Cin → Cout | Kernel / stride | ms | Useful FLOPs/cycle |
| --- | --- | --- | --- | --- |
| model.0 | 3 → 32 | 3 / 2 | 9.87 | 4.86 |
| model.1 | 32 → 64 | 3 / 2 | 9.35 | 25.82 |
| model.3 | 64 → 128 | 3 / 2 | 8.94 | 27.20 |
| model.5 | 128 → 256 | 3 / 2 | 7.90 | 29.13 |
| model.7 | 256 → 512 | 3 / 2 | 7.83 | 29.57 |

## Machine-peak evidence

Intel specifies one 512-bit FMA unit per core for the Silver 4208. That is 16 FP32 lanes × two FLOPs, or 32 FLOPs/core-cycle. The ece020 register-only probe used 12 independent accumulators and 384 verified ZMM FMA instructions per loop iteration. Median measured FLOPs/core-cycle were 1T 31.37, 4T 31.79, 8T 31.86. The counters cover the probe process and its pinned workers. [Intel Silver 4208 specifications](https://www.intel.com/content/www/us/en/products/sku/193390/intel-xeon-silver-4208-processor-11m-cache-2-10-ghz/specifications.html)

Useful convolution FLOPs count two per logical multiply-add and exclude zero padding and padded RGB channels. The denominator sums user-mode hardware core cycles across the pinned worker TIDs for each Conv+BN interval, minus the nested SiLU interval. Only fully scheduled, readable groups are used. IPC, cache misses and the 2.10 GHz × cycles/reference-cycles frequency estimate are whole instrumented forward readings.

| Input | Cores | Conv useful FLOPs/cycle | % of 32 | % measured FMA | Valid conv trials | Graph IPC | Graph misses M | Graph GHz estimate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | 1 | 29.21 | 91.3% | 93.1% | 3 | 2.06 | 4.65 | 1.76 |
| 640 | 4 | 28.09 | 87.8% | 88.4% | 3 | 1.99 | 4.31 | 1.45 |
| 640 | 8 | 27.59 | 86.2% | 86.6% | 3 | 1.96 | 4.39 | 1.46 |
| 1024 | 1 | 28.48 | 89.0% | 90.8% | 3 | 1.99 | 21.60 | 1.76 |
| 1024 | 4 | 27.99 | 87.5% | 88.0% | 3 | 1.96 | 17.72 | 1.46 |
| 1024 | 8 | 27.63 | 86.3% | 86.7% | 3 | 1.93 | 16.57 | 1.47 |
| 2048 | 1 | 27.50 | 85.9% | 87.7% | 3 | 1.90 | 163.71 | 1.76 |
| 2048 | 4 | 27.57 | 86.1% | 86.7% | 3 | 1.91 | 115.96 | 1.47 |
| 2048 | 8 | 27.57 | 86.1% | 86.5% | 3 | 1.91 | 100.25 | 1.46 |

| 1024 cores | Port 0 dispatch/cycle | Port 1 | Port 5 | Valid samples |
| --- | --- | --- | --- | --- |
| 1 | 0.885 | 0.104 | 0.111 | 3 |
| 4 | 0.896 | 0.108 | 0.109 | 3 |
| 8 | 0.863 | 0.107 | 0.106 | 3 |

Port rates include non-FMA µops. They describe dispatch and cannot independently establish the limiting port. Cache miss events describe core PMU counts. Socket-wide memory-controller traffic was unavailable with the account's available perf configuration. The raw access test reported both IMC events as unsupported. Effective bandwidth uses logical tensor bytes.

The 16 KiB AVX-512 store ring reached 0.999 actual 64-byte stores/core-cycle. The table below reports warmed public kernel fixtures normalized to 64-byte output stores. Large footprints are above one socket's 11 MiB LLC. They are working-set tests with possible cache reuse.

| Kernel | Regime | Fixture | Tensor bytes | Effective GB/s | 64 B outputs/cycle |
| --- | --- | --- | --- | --- | --- |
| Concat | L1 | L1_concat_2KiB | 2,048 | 41.99 | 0.143 |
| Concat | Large | image2048_site2 | 100,663,296 | 12.16 | 0.034 |
| Fused upsample+concat | L1 | L1_fused_832B | 832 | 20.36 | 0.091 |
| Fused upsample+concat | Large | image2048_B | 75,497,472 | 10.68 | 0.038 |
| Residual add | L1 | L1_add_1536B | 1,536 | 51.85 | 0.133 |
| Residual add | Large | image2048_P2_dense_out | 50,331,648 | 12.15 | 0.025 |

| 2048 at 8 cores, in-graph operator | Logical GB/s |
| --- | --- |
| SiLU | 8.63 |
| SPPF max pooling | 0.21 |
| Residual add | 19.26 |
| Concat | 12.64 |
| Fused upsample+concat | 10.67 |

Pooling traffic counts one source tensor read and one output write per pass. This normalization omits reuse and repeated tap loads.

## P2 proposal for review

At 1024 and eight cores, Conv+BN accounts for 64.1% of the instrumented forward. Serial SiLU, pooling, residual add, concat and fused upconcat account for 35.6%. SiLU plus pooling takes 96.60 ms at one core and 98.55 ms at eight. The empty-region probe budgets 0.63 ms for 45 launches at eight cores. It measures launch and join in isolation. Production synchronization and imbalance remain in the convolution times. Hardware rates and scaling identify headroom. Register spills, issue limits, cache reuse and DRAM bandwidth remain hypotheses until isolated shape experiments or controller counters establish their contribution.

Order by estimated wall-time opportunity at 1024 and eight cores. Estimates are conditional and overlap.

- **Existing SiLU and pooling wrappers** — approximately 49.27 ms (16.2%). Start with vector-aligned, independent SiLU spans and CHW16 channel blocks for pooling, where the current API permits partitioning. A 2× improvement for those two classes is the estimate below. Reuse the exact SiLU and max pooling implementations, with a size threshold. No kernel edit planned. Risk is medium because splitting must preserve the arithmetic lanes, alias contracts and the three serial SPPF dependencies.
- **Convolution scheduling** — approximately 13.93 ms (4.6%). The measured 3×3 budget makes this the first convolution target. Vary existing task partitioning and scheduling on expensive C2f 3×3 and stride-2 calls. A 10% class improvement is the estimate below. Reuse the fused 1×1/3×3 implementations, weights and CHW16. No kernel changes in the initial sweep. If existing knobs cannot change the hotspot, isolate tile reuse and spill evidence before proposing an approved kernel edit. Risk is medium due to cache contention and worker imbalance.
- **Direct destinations at layers 17 and 20** — approximately 1.61 ms (0.5%). The estimate below is the measured concat budget before any producer-side cost. Preserve skip lifetimes and check first-fit workspace aliasing. Reuse the existing concat as fallback. No kernel edit in a graph-placement prototype. Multi-region convolution would require approval. Risk is medium to high because both producers and consumers use borrowed CHW16 views.
- **Persistent OpenMP team** — approximately 0.63 ms (0.2%). The estimate below is 45 empty-region launches at 8T. Defer a persistent runtime until task-level evidence shows significant production synchronization overhead. A persistent team may change kernel scheduling and needs approval if a kernel edit becomes necessary. Risk is high because of lifetime, barriers and workspace concurrency.

Keep the verified allocation-free CHW16 graph, prepacked weights, parameter archive compatibility, direct C2f/SPPF, fused upconcat, residual add, and current SiLU. Any proposal to change SiLU or another production kernel requires approval. Conv+SiLU fusion and CHW32 require separate numerical and layout evidence. For every accepted P2 change rerun the native and sanitizer suite, all boundary/output checks at all three resolutions, and isolated plus full-graph pinned measurements against this frozen baseline. P2 starts after review of this P0–P1 report.

## Reproduction and raw evidence

The experiment sources and commands are in [benchmarks/e2e_exp](../benchmarks/e2e_exp/README.md). The evidence bundle contains compiler and CPU metadata, raw latency and profile CSV/JSON, the A/B samples, correctness logs, perf outputs, and the upstream comparison. It excludes checkpoint and parameter payloads.
