# YOLOv8s CHW32 migration report

FP32 batch-one YOLOv8s layers 0–21 on ece020, an Intel Xeon Silver 4208 system. The run compares the frozen CHW16 branch at e23402d with the migration and PyTorch 2.6.0+cpu. The hardened CHW32 binary matches source at 1ae429f. The fused kernel originated at upstream 1094351. [Measured migration source](https://github.com/kpham17/FastCodeI_YOLOv8/commit/1ae429f96e355361d6d668824bd7bf1a6126cc7e) [Frozen CHW16](https://github.com/kpham17/FastCodeI_YOLOv8/tree/e2e_exp) [Upstream fused kernels](https://github.com/kpham17/FastCodeI_YOLOv8/commit/10943512f0da290d24cfc6f0aefd965e08ae2bfb)

## Integration and correctness

The reduction dimensions, AVX-512 microkernel tiling and OpenMP convolution scheduling come from the teammate's 1×1 and 3×3 kernels. GCC and Clang rejected the original interior 3×3 branch because it read an out-of-scope `in_p0`. The approved repair uses the current interior pointer `in_p`. The unchanged SiLU epilogue failed 270/270 representative preactivation comparisons. Its worst case in the raw evidence was model.1 at 1024 on the image fixture, with preactivation -95.1725, observed -95.1725, and absolute error 95.1725. The approved correction bounds exponent reconstruction and refines the existing reciprocal once. The existing Taylor polynomial and fused activation placement are retained. The approved pointer hardening counts input blocks by index and computes only valid tap and output-row pointers. It preserves multiply-add order, tile sizes and scheduling.

The repaired kernels passed 270 pretrained Conv+BN+SiLU comparisons at the existing `3e-4 + 2e-4 × |reference|` tolerance and 270 standalone SiLU comparisons at `2e-6 + 6e-7 × |reference|`. Maximum absolute errors were 4.2e-05 and 1.91e-06, respectively. The additional finite range and infinity/NaN probes passed. The 3×3 coverage includes stride 1 and 2, RGB, boundaries and tails on all supported inputs.

The complete graph passed 210 pretrained PyTorch comparisons at the previous tolerances. Both seeded random and image inputs passed. The direct and materialized graph paths matched bitwise on all 22 boundaries and isolated blocks. The final P3 build passed native, legacy v1 and v2 archive, and ASan/UBSan checks. Native output hashes match across 1, 2, 4 and 8 cores and between profile and latency builds. The standalone CHW16 P0, memory and chunk regressions also passed.

| Input | P3 at 15 | P4 at 18 | P5 at 21 |
| --- | --- | --- | --- |
| 640 | 128×80×80 | 256×40×40 | 512×20×20 |
| 1024 | 128×128×128 | 256×64×64 | 512×32×32 |
| 2048 | 128×256×256 | 256×128×128 | 512×64×64 |

CHW32 stores a spatial value as 32 contiguous channels in `[N][ceil(C/32)][H][W][32]`. RGB is zero padded. The existing 16-channel weight halves retain the pretrained v1/v2 file format. Bitwise checks confirmed identical packed values on existing lanes and zero values on the extra RGB half-pass. All intermediate tensors use CHW32.

| Component | Reuse / layout adaptation |
| --- | --- |
| Conv and SiLU | Teammate's fused 1×1 and 3×3 bodies, with the approved pointer and epilogue corrections. |
| C2f and SPPF | Existing graph composition, direct-write regions, zero-copy split views and in-place residuals. |
| Pooling | Existing 5×5 ZMM tile and scalar boundaries. Each CHW32 block runs in two lanes of 16. |
| Add, concat and upconcat | Existing flat add and contiguous copy. Upconcat uses new pixel strides and keeps its fused 2×2 placement. |
| Workspace | Existing allocator and skip lifetimes. New block width for packed RGB and trace views. Allocation-free forward. |

## Matched pipeline benchmark

Normalized RGB from the same image and checkpoint. Two warmups per scope, five primary samples, and eight additional samples for a configuration whose initial graph or RGB CV exceeded 8%. Native graph starts with packed input, and native RGB-to-features includes packing. PyTorch takes contiguous NCHW input directly. Its graph and RGB timing boundaries coincide. Detection, preprocessing, checkpoint load, parameter preparation and debug tracing are outside all timed scopes. The CHW32 column uses fresh measurements after pointer hardening. The frozen CHW16 and PyTorch controls use the same session, fixtures and pinned settings.

Socket 0 used physical CPUs 4, 6, 8, 10, 12, 14, 0 and 2 in that order, bound to singleton OpenMP places. Native actual team placement was probed. PyTorch used a matched intra-op team, one inter-op thread and oneDNN, with Conv+BN folded. Dynamic teams and MKL thread overrides were cleared. Raw records include worker affinity and CPU ticks, SMT sibling activity and anonymous NUMA pages.

| Input | Cores | CHW16 graph ms | CHW16 RGB ms | CHW32 graph ms | CHW32 RGB ms | PyTorch ms | Graph speedup | RGB speedup | CHW32 RGB FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | 1 | 476.03 | 466.71 | 477.75 | 486.44 | 502.07 | 1.00× | 0.96× | 2.1 |
| 640 | 2 | 301.53 | 305.27 | 257.88 | 268.61 | 325.71 | 1.17× | 1.14× | 3.7 |
| 640 | 4 | 195.98 | 201.91 | 159.00 | 174.17 | 195.87 | 1.23× | 1.16× | 5.7 |
| 640 | 8 | 149.20 | 150.81 | 109.26 | 124.63 | 124.33 | 1.37× | 1.21× | 8.0 |
| 1024 | 1 | 1299.80 | 1290.94 | 1265.28 | 1296.62 | 1447.12 | 1.03× | 1.00× | 0.8 |
| 1024 | 2 | 780.39 | 786.24 | 673.73 | 730.88 | 820.80 | 1.16× | 1.08× | 1.4 |
| 1024 | 4 | 466.52 | 478.92 | 403.73 | 435.51 | 457.75 | 1.16× | 1.10× | 2.3 |
| 1024 | 8 | 333.46 | 326.88 | 246.77 | 274.86 | 313.40 | 1.35× | 1.19× | 3.6 |
| 2048 | 1 | 5252.34 | 5275.55 | 5338.39 | 5545.20 | 6258.91 | 0.98× | 0.95× | 0.2 |
| 2048 | 2 | 3158.83 | 3194.37 | 2795.81 | 2931.85 | 3322.98 | 1.13× | 1.09× | 0.3 |
| 2048 | 4 | 1852.58 | 1888.83 | 1634.22 | 1773.83 | 1817.95 | 1.13× | 1.06× | 0.6 |
| 2048 | 8 | 1237.40 | 1279.94 | 964.60 | 1105.42 | 1146.77 | 1.28× | 1.16× | 0.9 |

| Input | Cores | CHW16 graph scaling | CHW32 graph scaling | PyTorch scaling | CHW32 RGB scaling |
| --- | --- | --- | --- | --- | --- |
| 640 | 1 | 1.00× / 100% | 1.00× / 100% | 1.00× / 100% | 1.00× / 100% |
| 640 | 2 | 1.58× / 79% | 1.85× / 93% | 1.54× / 77% | 1.81× / 91% |
| 640 | 4 | 2.43× / 61% | 3.00× / 75% | 2.56× / 64% | 2.79× / 70% |
| 640 | 8 | 3.19× / 40% | 4.37× / 55% | 4.04× / 50% | 3.90× / 49% |
| 1024 | 1 | 1.00× / 100% | 1.00× / 100% | 1.00× / 100% | 1.00× / 100% |
| 1024 | 2 | 1.67× / 83% | 1.88× / 94% | 1.76× / 88% | 1.77× / 89% |
| 1024 | 4 | 2.79× / 70% | 3.13× / 78% | 3.16× / 79% | 2.98× / 74% |
| 1024 | 8 | 3.90× / 49% | 5.13× / 64% | 4.62× / 58% | 4.72× / 59% |
| 2048 | 1 | 1.00× / 100% | 1.00× / 100% | 1.00× / 100% | 1.00× / 100% |
| 2048 | 2 | 1.66× / 83% | 1.91× / 95% | 1.88× / 94% | 1.89× / 95% |
| 2048 | 4 | 2.84× / 71% | 3.27× / 82% | 3.44× / 86% | 3.13× / 78% |
| 2048 | 8 | 4.24× / 53% | 5.53× / 69% | 5.46× / 68% | 5.02× / 63% |

Scaling cells show T1/Tp and T1/(p×Tp). Speedup columns compare against CHW16 at the same core count. The summary JSON and latency CSV include sample counts, minimum/maximum latency, CV and packing-only samples.

0 configurations received noise-triggered repeats. SMT sibling busy fraction had median 0.5% and maximum 100.0% across timed sibling observations. Anonymous pages on node 0 had median placement 100.0% with minimum 100.0%.

Positive deltas below indicate higher CHW32 latency. The pack-only column separates RGB packing cost from graph time. The isolated RGB and layer tables provide additional evidence for graph deltas.

| Input | Cores | Graph Δ ms | RGB Δ ms | Pack-only Δ ms |
| --- | --- | --- | --- | --- |
| 640 | 1 | +1.72 | +19.73 | +9.73 |
| 1024 | 1 | -34.52 | +5.68 | +25.18 |
| 2048 | 1 | +86.06 | +269.64 | +109.36 |

At 2048 on one core, doubling packed RGB storage from 256 to 512 MiB raised the measured pack median from 39.40 to 148.76 ms. The isolated RGB stride-2 call moved from 239.33 to 526.62 ms with the additional 16-channel half-pass. The independent RGB-to-features change was +269.64 ms. These separately timed medians indicate where time changed and do not form an exact sum.

## Workspace, RGB cost and activation traffic

| Input | Layout | Packed RGB MiB | Workspace MiB | Weights MiB | 1T pack ms |
| --- | --- | --- | --- | --- | --- |
| 640 | CHW16 | 25.00 | 56.25 | 34.421 | 3.91 |
| 640 | CHW32 | 50.00 | 81.25 | 34.439 | 13.63 |
| 1024 | CHW16 | 64.00 | 144.00 | 34.421 | 10.54 |
| 1024 | CHW32 | 128.00 | 208.00 | 34.439 | 35.72 |
| 2048 | CHW16 | 256.00 | 576.00 | 34.421 | 39.40 |
| 2048 | CHW32 | 512.00 | 832.00 | 34.439 | 148.76 |

| Input | Cores | Isolated operation | CHW16 ms | CHW32 ms | Speedup |
| --- | --- | --- | --- | --- | --- |
| 640 | 1 | RGB 3x3 stride 2 | 22.44 | 52.53 | 0.43× |
| 640 | 1 | C2f layer 4 | 49.67 | 52.59 | 0.94× |
| 640 | 1 | C2f layer 6 | 48.98 | 48.14 | 1.02× |
| 640 | 1 | SPPF layer 9 | 27.96 | 22.28 | 1.25× |
| 640 | 1 | C2f layer 12 | 36.50 | 37.95 | 0.96× |
| 640 | 1 | C2f layer 15 | 37.20 | 40.07 | 0.93× |
| 640 | 8 | RGB 3x3 stride 2 | 7.54 | 10.58 | 0.71× |
| 640 | 8 | C2f layer 4 | 18.03 | 13.86 | 1.30× |
| 640 | 8 | C2f layer 6 | 15.18 | 13.18 | 1.15× |
| 640 | 8 | SPPF layer 9 | 20.48 | 5.37 | 3.81× |
| 640 | 8 | C2f layer 12 | 10.24 | 8.77 | 1.17× |
| 640 | 8 | C2f layer 15 | 12.17 | 9.04 | 1.35× |
| 1024 | 1 | RGB 3x3 stride 2 | 57.59 | 138.62 | 0.42× |
| 1024 | 1 | C2f layer 4 | 131.42 | 137.41 | 0.96× |
| 1024 | 1 | C2f layer 6 | 128.98 | 128.79 | 1.00× |
| 1024 | 1 | SPPF layer 9 | 78.11 | 58.67 | 1.33× |
| 1024 | 1 | C2f layer 12 | 95.29 | 97.88 | 0.97× |
| 1024 | 1 | C2f layer 15 | 100.01 | 101.20 | 0.99× |
| 1024 | 8 | RGB 3x3 stride 2 | 17.99 | 24.78 | 0.73× |
| 1024 | 8 | C2f layer 4 | 34.69 | 26.47 | 1.31× |
| 1024 | 8 | C2f layer 6 | 28.75 | 26.74 | 1.07× |
| 1024 | 8 | SPPF layer 9 | 54.61 | 12.65 | 4.32× |
| 1024 | 8 | C2f layer 12 | 20.93 | 18.92 | 1.11× |
| 1024 | 8 | C2f layer 15 | 25.18 | 18.56 | 1.36× |
| 2048 | 1 | RGB 3x3 stride 2 | 239.33 | 526.62 | 0.45× |
| 2048 | 1 | C2f layer 4 | 575.58 | 585.08 | 0.98× |
| 2048 | 1 | C2f layer 6 | 569.24 | 530.79 | 1.07× |
| 2048 | 1 | SPPF layer 9 | 328.35 | 249.31 | 1.32× |
| 2048 | 1 | C2f layer 12 | 414.45 | 400.94 | 1.03× |
| 2048 | 1 | C2f layer 15 | 424.65 | 417.88 | 1.02× |
| 2048 | 8 | RGB 3x3 stride 2 | 67.79 | 93.98 | 0.72× |
| 2048 | 8 | C2f layer 4 | 130.46 | 109.29 | 1.19× |
| 2048 | 8 | C2f layer 6 | 108.88 | 103.05 | 1.06× |
| 2048 | 8 | SPPF layer 9 | 211.25 | 48.07 | 4.39× |
| 2048 | 8 | C2f layer 12 | 88.37 | 73.63 | 1.20× |
| 2048 | 8 | C2f layer 15 | 93.79 | 75.48 | 1.24× |

The isolated cases start from prepacked representative inputs. CHW32 pads the three RGB planes to 32 instead of 16, which adds input buffer traffic and a second 16-channel weight half-pass to the first convolution. The first-layer row measures that cost separately. Raw samples cover all eight isolated C2f blocks.

Removing the separate SiLU eliminates one logical FP32 activation read and write for each convolution output. 640 avoids 175 MiB, 1024 avoids 448 MiB, 2048 avoids 1792 MiB. Partial accumulation stores and hardware cache or DRAM effects are separate from these logical bytes.

## Operator profile and machine peak

The CHW32 layer profiles are fresh. Frozen CHW16 layer/PMU profiles are from the prior ece020 run and their output hashes match the fresh CHW16 benchmark. Both were recorded separately from steady-state latency. The trace covers all 22 layers, grouping 10–11 and 13–14. Raw profiles contain all 45 convolution names, logical shapes, strides, useful FLOPs and per-layer samples.

| One-core input | CHW16 conv+activation ms | CHW32 conv+activation ms | Δ ms | Layer 0 Δ ms | Pool Δ ms |
| --- | --- | --- | --- | --- | --- |
| 640 | 419.32 | 450.69 | +31.37 | +25.67 | -2.63 |
| 1024 | 1105.47 | 1247.89 | +142.41 | +66.56 | -0.26 |
| 2048 | 4742.30 | 5046.36 | +304.06 | +263.04 | -14.65 |

The isolated and instrumented results locate costs within the single-core graph. The packed scope excludes RGB packing, so graph differences can be read separately from the measured packing penalty.

| Layer or fused pair | 640 CHW16 / CHW32 ms | 1024 CHW16 / CHW32 ms | 2048 CHW16 / CHW32 ms |
| --- | --- | --- | --- |
| 0 | 7.12 / 10.13 | 17.68 / 25.36 | 65.18 / 94.85 |
| 1 | 5.64 / 4.84 | 13.56 / 12.31 | 51.12 / 46.57 |
| 2 | 13.59 / 8.81 | 27.33 / 18.38 | 106.55 / 73.19 |
| 3 | 4.64 / 4.13 | 11.17 / 11.40 | 43.26 / 46.15 |
| 4 | 17.90 / 13.71 | 33.81 / 26.61 | 128.12 / 109.99 |
| 5 | 3.74 / 3.44 | 9.17 / 8.88 | 37.39 / 40.29 |
| 6 | 15.89 / 12.93 | 29.48 / 26.81 | 110.27 / 104.40 |
| 7 | 3.48 / 3.63 | 8.45 / 8.88 | 33.87 / 37.85 |
| 8 | 5.90 / 5.77 | 14.98 / 14.04 | 56.59 / 53.61 |
| 9 | 16.17 / 5.25 | 40.13 / 12.79 | 140.87 / 48.91 |
| 10-11 | 0.72 / 0.72 | 1.75 / 1.82 | 7.16 / 7.24 |
| 12 | 10.63 / 8.72 | 21.50 / 19.08 | 80.82 / 73.60 |
| 13-14 | 1.24 / 1.43 | 3.40 / 3.66 | 14.07 / 14.40 |
| 15 | 12.02 / 8.98 | 24.21 / 18.74 | 92.05 / 75.95 |
| 16 | 2.34 / 2.20 | 5.24 / 5.10 | 20.10 / 22.50 |
| 17 | 0.43 / 0.44 | 1.04 / 1.03 | 3.95 / 4.07 |
| 18 | 9.55 / 7.60 | 18.55 / 16.15 | 69.09 / 62.01 |
| 19 | 1.79 / 1.83 | 4.45 / 4.46 | 17.06 / 18.93 |
| 20 | 0.19 / 0.20 | 0.53 / 0.51 | 2.03 / 2.05 |
| 21 | 6.24 / 6.07 | 15.80 / 14.91 | 59.70 / 57.21 |

Layer medians are instrumented eight-core samples. Raw profiles include one and four cores.

| Input | Cores | Layout | 1×1 ms | 3×3 ms | Separate SiLU ms | Pool ms | Add ms | Concat ms | Upconcat ms | Dispatch and trace residual ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | 1 | CHW16 | 114.01 | 279.20 | 26.11 | 14.09 | 0.92 | 0.57 | 1.87 | 0.04 |
| 640 | 1 | CHW32 | 121.83 | 328.86 | 0.00 | 11.46 | 1.06 | 0.61 | 1.96 | 0.05 |
| 640 | 4 | CHW16 | 40.28 | 110.73 | 31.21 | 15.11 | 0.94 | 0.61 | 1.93 | 0.04 |
| 640 | 4 | CHW32 | 44.20 | 126.18 | 0.00 | 6.53 | 1.22 | 0.60 | 2.05 | 0.05 |
| 640 | 8 | CHW16 | 20.90 | 69.50 | 31.38 | 13.78 | 0.97 | 0.62 | 1.95 | 0.05 |
| 640 | 8 | CHW32 | 23.35 | 80.21 | 0.00 | 3.29 | 1.21 | 0.64 | 2.14 | 0.05 |
| 1024 | 1 | CHW16 | 306.74 | 736.57 | 62.16 | 35.39 | 2.76 | 1.52 | 5.11 | 0.06 |
| 1024 | 1 | CHW32 | 346.08 | 901.81 | 0.00 | 35.14 | 3.15 | 1.62 | 5.57 | 0.07 |
| 1024 | 4 | CHW16 | 105.88 | 251.53 | 65.08 | 35.44 | 2.67 | 1.58 | 5.21 | 0.07 |
| 1024 | 4 | CHW32 | 113.71 | 318.08 | 0.00 | 15.27 | 2.97 | 1.50 | 5.42 | 0.09 |
| 1024 | 8 | CHW16 | 55.33 | 139.34 | 64.58 | 33.97 | 2.67 | 1.61 | 5.13 | 0.06 |
| 1024 | 8 | CHW32 | 58.64 | 173.73 | 0.00 | 7.85 | 3.29 | 1.54 | 5.48 | 0.07 |
| 2048 | 1 | CHW16 | 1348.87 | 3152.78 | 240.65 | 128.89 | 14.18 | 6.11 | 21.39 | 0.07 |
| 2048 | 1 | CHW32 | 1360.58 | 3685.77 | 0.00 | 114.24 | 15.01 | 6.36 | 21.64 | 0.08 |
| 2048 | 4 | CHW16 | 425.08 | 1007.45 | 220.22 | 138.60 | 13.56 | 6.07 | 21.52 | 0.08 |
| 2048 | 4 | CHW32 | 454.08 | 1233.09 | 0.00 | 55.45 | 14.91 | 6.22 | 21.59 | 0.13 |
| 2048 | 8 | CHW16 | 219.39 | 546.95 | 217.78 | 118.47 | 13.72 | 5.97 | 21.23 | 0.08 |
| 2048 | 8 | CHW32 | 232.76 | 691.01 | 0.00 | 29.38 | 14.62 | 6.12 | 21.63 | 0.13 |

The CHW32 convolution columns include fused SiLU. The CHW16 columns include Conv+BN and report SiLU separately. Dispatch residual is forward wall time less exclusive operator intervals. OpenMP convolution and pool dispatch are included in their respective intervals.

The Silver 4208 has one AVX-512 FP32 FMA unit per core, giving 32 FP32 FLOPs/core-cycle. The ece020 register-only probe measured 1T 31.41, 4T 31.77, 8T 31.84 FLOPs/core-cycle. Convolution efficiency uses aggregate user-mode cycles across active pinned workers. Useful FLOPs exclude zero padding and padded RGB channels and count two FLOPs per multiply-add. Core groups must be readable and fully scheduled. IPC, cache misses and frequency are whole instrumented forwards. [Intel 4208 specifications](https://www.intel.com/content/www/us/en/products/sku/193390/intel-xeon-silver-4208-processor-11m-cache-2-10-ghz/specifications.html)

| Input | Cores | Layout | Useful FLOPs/cycle | % of 32 | Valid trials | IPC | Cache misses M | GHz estimate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | 1 | CHW16 | 29.18 | 91.2% | 3 | 2.06 | 4.75 | 1.76 |
| 640 | 1 | CHW32 | 25.53 | 79.8% | 3 | 2.05 | 6.11 | 1.71 |
| 640 | 4 | CHW16 | 28.09 | 87.8% | 3 | 1.99 | 4.31 | 1.45 |
| 640 | 4 | CHW32 | 24.29 | 75.9% | 3 | 1.94 | 5.78 | 1.43 |
| 640 | 8 | CHW16 | 27.59 | 86.2% | 3 | 1.96 | 4.39 | 1.46 |
| 640 | 8 | CHW32 | 24.10 | 75.3% | 3 | 1.93 | 5.95 | 1.42 |
| 1024 | 1 | CHW16 | 28.50 | 89.1% | 3 | 1.99 | 21.98 | 1.70 |
| 1024 | 1 | CHW32 | 24.80 | 77.5% | 3 | 1.96 | 26.62 | 1.64 |
| 1024 | 4 | CHW16 | 27.99 | 87.5% | 3 | 1.96 | 17.72 | 1.46 |
| 1024 | 4 | CHW32 | 24.11 | 75.3% | 3 | 1.90 | 21.52 | 1.44 |
| 1024 | 8 | CHW16 | 27.63 | 86.3% | 3 | 1.93 | 16.57 | 1.47 |
| 1024 | 8 | CHW32 | 23.92 | 74.8% | 3 | 1.89 | 22.12 | 1.42 |
| 2048 | 1 | CHW16 | 27.50 | 85.9% | 3 | 1.90 | 165.93 | 1.70 |
| 2048 | 1 | CHW32 | 23.88 | 74.6% | 3 | 1.87 | 184.29 | 1.73 |
| 2048 | 4 | CHW16 | 27.57 | 86.1% | 3 | 1.91 | 115.96 | 1.47 |
| 2048 | 4 | CHW32 | 23.55 | 73.6% | 3 | 1.84 | 137.28 | 1.44 |
| 2048 | 8 | CHW16 | 27.57 | 86.1% | 3 | 1.91 | 100.25 | 1.46 |
| 2048 | 8 | CHW32 | 23.47 | 73.3% | 3 | 1.84 | 124.79 | 1.42 |

| 1024 CHW32 cores | Port 0 dispatch/cycle | Port 1 | Port 5 | Valid samples |
| --- | --- | --- | --- | --- |
| 1 | 0.881 | 0.109 | 0.104 | 3 |
| 4 | 0.854 | 0.108 | 0.100 | 3 |
| 8 | 0.851 | 0.106 | 0.100 | 3 |

Port events count a mix of dispatched µops. The data locates remaining throughput headroom without assuming that any individual port is the limiting resource.

| 1024 at 8 cores, slowest CHW32 convolutions | Cin → Cout | Kernel / stride | ms | Useful FLOPs/cycle |
| --- | --- | --- | --- | --- |
| model.0 | 3 → 32 | 3 / 2 | 25.36 | 1.89 |
| model.1 | 32 → 64 | 3 / 2 | 12.31 | 21.04 |
| model.3 | 64 → 128 | 3 / 2 | 11.40 | 23.59 |
| model.5 | 128 → 256 | 3 / 2 | 8.88 | 26.80 |
| model.7 | 256 → 512 | 3 / 2 | 8.88 | 28.05 |
| model.15.cv1 | 384 → 128 | 1 / 1 | 6.02 | 26.53 |

## L1 stores and large working sets

The L1 ZMM store ring measured 0.999 actual 64-byte stores/core-cycle. Kernel results count 64-byte output equivalents and useful logical read/write bytes. The large fixtures exceed the per-socket last-level cache and allow warmed reuse. The IMC probe reported unsupported events on this account.

| Layout | Operator | Working set | Fixture | Footprint B | Logical GB/s | 64-byte outputs/cycle |
| --- | --- | --- | --- | --- | --- | --- |
| CHW16 | concat | L1 | L1_concat_4KiB | 4,096 | 88.80 | 0.268 |
| CHW16 | concat | large | image2048_site2 | 201,326,592 | 12.21 | 0.032 |
| CHW16 | add | L1 | L1_add_3072B | 3,072 | 113.29 | 0.231 |
| CHW16 | add | large | image2048_P2_dense_out | 100,663,296 | 12.13 | 0.024 |
| CHW16 | upconcat | L1 | L1_fused_1664B | 1,664 | 46.73 | 0.173 |
| CHW16 | upconcat | large | image2048_B | 75,497,472 | 10.69 | 0.038 |
| CHW32 | concat | L1 | L1_concat_4KiB | 4,096 | 84.10 | 0.261 |
| CHW32 | concat | large | image2048_site2 | 201,326,592 | 12.22 | 0.032 |
| CHW32 | add | L1 | L1_add_3072B | 3,072 | 112.07 | 0.227 |
| CHW32 | add | large | image2048_P2_dense_out | 100,663,296 | 12.12 | 0.025 |
| CHW32 | upconcat | L1 | L1_fused_1664B | 1,664 | 46.84 | 0.174 |
| CHW32 | upconcat | large | image2048_B | 75,497,472 | 10.58 | 0.037 |

## P3 pool wrapper and remaining work

The initial CHW32 profile put the three serial SPPF pool passes among the largest operator costs. The P3 wrapper distributes complete CHW32 blocks among pinned workers for SPPF maps of side 20 and larger. It calls the same pool kernel and keeps the three dependent passes and direct destinations in order. At one core the original serial entry point handles the entire tensor.

| Input | Serial pool graph ms, 8T | Parallel pool graph ms, 8T | Speedup | Paired delta ms |
| --- | --- | --- | --- | --- |
| 640 | 119.29 | 109.76 | 1.09× | -9.84 |
| 1024 | 268.13 | 247.77 | 1.08× | -20.94 |
| 2048 | 1054.07 | 975.01 | 1.08× | -80.30 |

The A/B alternated order for seven pairs. Both configurations packed the same image and returned bitwise-identical features. The final validation reran with the selected wrapper.

The initial 1024 eight-core pool median was 49.97 ms and the final profile measured 7.85 ms. The raw entry point profiles include wrapper scheduling in the pool time.

1. Inspect the highest-cost 3×3 shapes and existing task partitioning first. Their measured useful FLOPs/core-cycle and wall-time share quantify the opportunity. Check per-task balance and disassembly before proposing a tile change.
2. Test a separate first-RGB packing strategy if the measured packing or first-layer delta justifies it. Keep the standard CHW32 graph and verify any special path independently at every resolution.
3. Evaluate direct destinations for the remaining concat layers only if their measured copy budget justifies additional skip-lifetime and workspace complexity.

## Reproduction and evidence

The raw bundle includes logs for both failed upstream compiles, the approved header patch, original and repaired numerical tests, final correctness, all timing samples, isolated tests, per-layer profiles and PMU data. The checkout builds the CHW16 comparison and the CHW32 graph as separate libraries. [Commands and source map](../benchmarks/e2e_chw32/README.md)
