# YOLOv8s CHW32 on ece020

The branch is based on [aec2b9a](https://github.com/kpham17/FastCodeI_YOLOv8/commit/aec2b9a9706ce2e6eabcd1752db303fe8b6ed993), which includes the teammate's threaded max-pool tile benchmark. The primary timing sweep used [4d6e520](https://github.com/kpham17/FastCodeI_YOLOv8/commit/4d6e5205dcb566df2041ad45a11c86d42def7904). All final fused and standalone 3×3 and standalone SiLU timing rows were replaced by separate ece020 sweeps of the corresponding kernels in [9ff580d](https://github.com/kpham17/FastCodeI_YOLOv8/commit/9ff580d466617854bc2c5f8c81d37d36b9a54157). The corrected legacy pooling timings were collected separately after the address-safety fix. The experiment covers layers 0 through 21 of YOLOv8s. [Model configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8.yaml)

## Correctness

The workload suite passed 54 cases at each of 640, 1024, and 2048, with each workload tested at 1, 2, 4, and 8 threads. There were 648 workload/thread passes. For convolution, the suite checks every output with a sparse filter fixture against double-precision scalar arithmetic. It also checks 512 position/channel selections for each dense fixture and compares the full output bitwise across thread counts. Convolution and SiLU use an absolute tolerance of 3e-5 plus a relative tolerance of 1.3e-4 in the model workload suite. Copies check full bit patterns including signed zero and a NaN payload. Max pool, residual add, and standalone BatchNorm have full-output references.

Dedicated edge tests cover odd widths, tiny images, convolution remainders, 3×3 padding, both strides, SiLU saturation, invalid split offsets, and in-place residual addition. Those edge binaries also passed Clang AddressSanitizer and UBSan. The existing NHWC split sanitizer, portable memory suite, scalar convolution tests, and channel-strided tests passed after restoring their build paths.

## Changes and baseline

- The original fused 6×32 convolution tiles and Taylor SiLU polynomial remain the arithmetic core. Safer width tails and padding boundaries handle dimensions outside the original specialized cases. SiLU limits the output at large magnitudes where the exponent-bit construction overflows.
- The RGB stem keeps 32-float storage while its 3×3 loop executes three input lanes. The 3×3 scheduler subdivides height for an underfilled width-task list and keeps full-height strips for larger task lists. Standalone SiLU evaluates the same Taylor polynomial in ZMM vectors. Its paired trial reduced single-core time by 14% to 20% across the three shapes. The final standalone SiLU rows were retimed after this change.
- CHW32 concat and residual addition reuse the existing copy or vector-add primitives. Nearest-neighbor upsampling retains the four-store design. CHW32 max pool calls the existing 5×5 AVX-512 tile for each 16-lane half with CHW32 address strides and applies a vector boundary path.
- The legacy build mixed the main CHW16 header with older NHWC packing and strided APIs. The original NHWC header was restored from the parent of main-history commit 4a179a4 and isolated for the legacy targets. The CHW32 API builds independently.

The original fused 1×1 is compiled directly from the pinned main source. Its 3×3 neighbor requires a one-line compile repair to reference the interior input pointer. The benchmark applies that repair in a generated build file. It retains the original padding work for the RGB case. Pooling, BatchNorm, and fused upsample/concat originals use CHW16 physical layout. The legacy pool guard was corrected from a five-output bound to a nine-input bound after ASan found a heap overread at 32×32. The reported baseline times use the fixed guard and a full scalar comparison before timing. The original API iterates all rows after emitting a five-row tile and retains redundant work in that full-tensor baseline. Concat, residual add, and standalone SiLU originals can time the equivalent contiguous spans. The original multicore columns cover existing threaded convolution and SiLU paths. Blank original timings denote a missing equivalent measurement.

## Method

All recorded experiments ran on ece020. Target timing used GCC 8.5, -O3, -march=native, -fno-fast-math, -ffp-contract=off, and -fopenmp. Runs used nested prefixes of CPU IDs 0, 2, 4, 6, 8, 10, 12, and 14 on socket 0 or the explicit socket 1 mask for the teammate's benchmark. OpenMP used close binding, passive waiting, and dynamic teams disabled.

For each timing, the harness allocated and initialized fixtures, packed weights outside the timed region, and performed three warmups. The reported time is the median of nine kernel calls. Timing includes the kernel's OpenMP overhead and excludes allocation, layout conversion, packing, and validation. Split batches 4096 zero-copy calls per sample to reduce clock-read error. Linux perf counters counted single-thread user-mode core cycles. The cycle efficiency uses the mean of the counted samples. Wall throughput uses the median time.

## Machine limits

The Xeon Silver 4208 has one 512-bit FMA unit per core. A 512-bit FP32 vector has 16 lanes and an FMA accounts for two operations per lane, so its arithmetic limit is 32 FP32 FLOPs per actual core cycle. The register-only control uses 12 independent FMA chains. Convolution throughput counts two operations per logical input/channel product at valid spatial taps. BatchNorm, SiLU, and MACs on padded lanes are overhead relative to that numerator. [Intel Xeon Silver 4208 specifications](https://www.intel.com/content/www/us/en/products/sku/193390/intel-xeon-silver-4208-processor-11m-cache-2-10-ghz/specifications.html)

L1D is 32 KiB per core, L2 is 1 MiB per core, and socket LLC is 11 MiB. At the independent load/store-port limit, two 64-byte loads and a 64-byte store can carry up to 192 bytes per cycle on server Skylake-family cores. A copy pairs each 64-byte store with one 64-byte load. The port sum is an upper bound. Cache refills, writebacks, address generation, and mixed load/store traffic reduce attainable rates. Six DDR4-2400 channels imply a 115.2 GB/s per-socket pin-rate upper bound. The installed-channel population, write allocation, and bus traffic affect the actual application rate. [Intel architecture discussion](https://community.intel.com/t5/Software-Tuning-Performance/How-to-Interpret-Latencies-in-Intel-64-and-IA-32-Architectures/m-p/1154588)

The memory controls measure temporal vector copy or two-read addition. Each worker first-touches its own buffers. Their bandwidth counts input and output bytes that the program explicitly accesses. The workload CSV uses the same minimum byte convention, so write allocation and repeated tap loads can consume extra physical traffic. Cache tiers are estimates from the tensor and weight footprint, with a per-core budget for L1/L2 and a shared budget for LLC. The L3+L2 label covers footprints above the nominal LLC capacity that could still reside in the non-inclusive LLC and private L2s combined. These cases use the L3 control as a reference. Convolution can still reuse tiles in L1 when its entire tensor is larger than cache. A rate above 100% of a measured memory reference can occur when the workload and the control have different residency, write-allocation behavior, or interference on the shared host. A copy reference for pooling, SiLU, or BatchNorm is only a memory bound on the operation. An isolated max-pool tile has a separate reference of 16 comparison-equivalents per core cycle.

The 3×3 interior kernel uses two 64-byte weight loads and six input broadcasts for 12 vector FMAs per iteration. The steady-state FMA stream fits below the ideal load-port rate. Borders, incomplete tiles, output read/modify/write between input half-blocks, limited task counts, and the fused epilogue reduce whole-call utilization. Disassembly confirmed both the ZMM FMA sequence in the worker and the 12 independent ZMM FMA instructions in the register control.

## Results files

- [Per-workload results](chw32_results.csv) contains dimensions, pass status, original and final times, rate and measured reference, speedup, and parallel efficiency for every workload.
- [Measured hardware controls](chw32_ceilings.csv) contains the single- and multicore reference rates.
- Reproduce with the commands in the [CHW32 interface guide](chw32.md). Apply benchmarks/summarize_chw32.py to the output directory and its generated checks.log to rebuild the per-workload CSV. The published archived sweep uses the separately verified ece020 correctness log, which can be processed with --historical-log.

## Selected timings

Times are milliseconds. Original is one thread. All per-workload and per-thread measurements are in the CSV.

| Image | Workload | Original | 1 core | 2 cores | 4 cores | 8 cores | Speedup |
|---:|---|---:|---:|---:|---:|---:|---:|
| 640 | stem | 43.851 | 11.568 | 6.247 | 3.674 | 2.845 | 4.07× |
| 2048 | stem | 475.089 | 106.357 | 58.740 | 38.699 | 34.830 | 3.05× |
| 640 | c2f_in_p3 | 4.052 | 4.704 | 2.223 | 1.433 | 0.796 | 5.91× |
| 2048 | sppf_out | 94.877 | 112.530 | 46.678 | 26.376 | 15.552 | 7.24× |
| 2048 | neck_down_p4 | 113.485 | 106.990 | 55.687 | 32.213 | 19.699 | 5.43× |
| 640 | sppf_pool | 4.577 | 0.091 | 0.068 | 0.041 | 0.037 | 2.43× |
| 2048 | sppf_pool | 38.112 | 0.990 | 0.524 | 0.335 | 0.199 | 4.97× |
| 640 | upjoin_p4 | 1.040 | 0.935 | 0.532 | 0.276 | 0.177 | 5.28× |
| 2048 | upjoin_p4 | 13.707 | 13.810 | 9.281 | 7.644 | 7.650 | 1.81× |
| 2048 | add_p2 | 7.899 | 7.822 | 4.774 | 3.780 | 3.937 | 1.99× |
| 2048 | standalone_silu | 11.577 | 13.799 | 7.612 | 6.093 | 6.064 | 2.28× |

## Measured reference rates

| Control | Units | 1 core | 2 cores | 4 cores | 8 cores |
|---|---|---:|---:|---:|---:|
| register fma | GFLOP/s | 51.6 | 102.9 | 177.3 | 351.9 |
| L1 copy | GB/s | 175.0 | 329.2 | 610.0 | 800.4 |
| L2 copy | GB/s | 74.9 | 105.5 | 205.7 | 362.1 |
| L3 copy | GB/s | 21.1 | 46.5 | 148.1 | 217.2 |
| DRAM copy | GB/s | 10.1 | 19.1 | 29.2 | 27.9 |
| L1 add | GB/s | 193.0 | 339.1 | 567.2 | 690.0 |
| L2 add | GB/s | 62.7 | 117.8 | 169.3 | 311.6 |
| L3 add | GB/s | 19.0 | 34.6 | 67.4 | 119.4 |
| DRAM add | GB/s | 11.6 | 19.1 | 24.1 | 24.4 |

## Interpretation and remaining gaps

- The RGB stem improved 3.79× to 4.47× on one core across the three sizes after removing arithmetic on the padding lanes. Its eight-core scaling remains limited by the small three-channel reduction, activation streams, and the SiLU epilogue.
- Fused 1×1 reaches 94.6% of the 32-FLOP/core-cycle limit and 7.24× speedup at best. Fused 3×3 reaches 92.5% and 6.41×. The calibrated eight-core register-only rate is about 6.8× the one-core rate. Convolution has additional tile, cache, and scheduling costs. The narrow 640 P5 bottleneck improved 11.62 ms to 8.87 ms in the paired strip-alignment trial.
- The median original-to-final one-core ratio for fused1x1 is 1.00×. The largest measured slowdown was sppf_out at 2048 pixels (19% more time). The table records the remaining one-core gap.
- The median original-to-final one-core ratio for fused3x3 is 1.00×. The largest measured slowdown was down_p2 at 640 pixels (20% more time). The table records the remaining one-core gap.
- The median original-to-final one-core ratio for silu is 0.87×. The largest measured slowdown was standalone_silu at 2048 pixels (19% more time). The table records the remaining one-core gap.
- The teammate’s isolated CHW16 max-pool tile reproduced about 95.7% of its comparison peak at one and eight cores. The full CHW32 pooling operation delivered 38.5–50.5× the one-core throughput of the boundary-repaired legacy full-tensor API. The legacy traversal also recomputes rows after each tile.
- At 2048, the eight-core bottom-up P4 concat achieved 25.9 GB/s, 93% of the matched copy control. The P4 fused upsample/concat achieved 19.7 GB/s, 71% of that control, and was flat between four and eight cores. Eight-core residual add at P2 achieved 25.6 GB/s against the 24.4 GB/s addition control. Four-to-eight-core DRAM control rates show the available bandwidth plateau.
- Dense convolutions use sampled scalar reference checks and full bitwise cross-thread comparisons. Full dense comparison with real checkpoint tensors remains part of integration. The standalone convolution and upsampling original timing gaps reflect missing equivalent measured entry points. The full tensor benchmark ran on a shared host, so a dedicated-node repeat would provide tighter wall-time uncertainty.
