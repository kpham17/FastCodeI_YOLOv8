# YOLOv8s P5 final report

The final detector uses the P4 native graph from [2815ee6](https://github.com/kpham17/FastCodeI_YOLOv8/commit/2815ee665c65ee144f4c4ec52f17a83f973f6723) for pretrained YOLOv8s layers 0–21. The batch-one CPU graph produces FP32 CHW32 features at 640, 1024, and 2048 pixels per side. The PyTorch checkpoint supplies the original layer-22 detection head. The experiments used ece020 and the existing final_kernel branch.

## Image-to-detections pipeline

Both CLIs decode JPEG or PNG with OpenCV, use Ultralytics fixed-square LetterBox, and normalize the same RGB pixels to FP32. The hybrid calls the native direct-RGB wrapper and reads P3/P4/P5 as [C/32,H,W,32]. It transposes block and lane into channel order, copies into owning contiguous [1,C,H,W] tensors, and invokes the original head. This preserves feature memory after the next native call or arena destruction. The head performs its own anchor generation and box decoding. Both paths call stock class-aware Ultralytics NMS and rescale boxes to original-image coordinates. Defaults are confidence 0.25, IoU 0.70, and 300 detections. [Hybrid CLI](../tools/yolov8s_end_to_end.py) · [Standard reference CLI](../tools/yolov8s_pytorch_reference.py) · [Ultralytics LetterBox](https://docs.ultralytics.com/reference/data/augment/#ultralytics.data.augment.LetterBox) · [Standard NMS](https://docs.ultralytics.com/reference/utils/nms/)

The reference loads the original serialized YOLOv8s model in CPU FP32 eval mode, uses inference mode and calls its normal eager forward. It retains the original Conv and BatchNorm modules, contiguous default NCHW, and the installed PyTorch defaults. The harness checks that the checkpoint still exposes all 45 original Conv–BN modules before timing. The same checkpoint, three detection feature shapes, intra-op thread count and core mask apply to the native and PyTorch paths.

## Comparison design

| Label | Source | Native graph flags and ingress |
|:---|:---|:---|
| Standard PyTorch | YOLOv8s v8.3.0 weights, PyTorch 2.6.0+cpu, Ultralytics 8.4.12 | Original eager CPU FP32 model |
| CHW32 | e468648, native baseline | Flags 0, RGB pack before graph |
| Graph fusion | e468648 | Flags 15, RGB pack before graph |
| P3 | 6b433f8 | Flags 15, direct RGB |
| P4 | 2815ee6 | Flags 15, direct RGB and weighted partitioning |

This uses one code snapshot for the first two native rows so the flag contrast isolates graph-level fusion. P3 and P4 use the same GCC 8.5 flags as both earlier native rows. The P4 source provides the 6×32 convolution tiles, original SiLU, CHW32 fusions, direct RGB, weighted scheduling, and activation arena. [P3 scheduling](YOLOV8S_P3_REPORT.md) · [P4 scheduling and operator analysis](YOLOV8S_P4_REPORT.md)

The 2048 one- and two-core cases used socket-0 prefixes of 0,2,4,6,8,10,12,14, and the remaining cases used socket-1 prefixes of 1,3,5,7,9,11,13,15. PyTorch and all native modes used the same one-thread-per-core mask within each matched case. The 2048 scaling curve spans both sockets. Each case has three warmups and 15 timed trials for each implementation. The five methods rotate positions and reverse their order in alternating blocks. NUMA page counts and two-second CPU snapshots are retained. The native operator PMU pass uses physically distinct socket-1 cores and a separately instrumented build. The benchmark waves overlapped across the two sockets. Shared-host and NUMA observations are recorded in both host logs. Speedups compare variants within each case. A pilot inherited an explicit inter-op thread limit from the P4 convention. The final timed waves retained the installed PyTorch default inter-op setting. The pilot and interrupted 2048 two-core data are archived with their own provenance.

- **A, prepared backbone and neck.** Starts from contiguous NCHW for PyTorch or prepacked CHW32 for native code. The original official PyTorch forward is timed only up to entry to the detection head.
- **B, RGB to features.** Starts at identical normalized FP32 HWC RGB. Includes the transpose for PyTorch, the packer for original CHW32/graph fusion, or the direct stem for P3/P4.
- **C, image to detections.** Starts with encoded image bytes in RAM and includes image decode, letterbox, normalization, B, the hybrid feature bridge, the stock head and decode, NMS, and rescale. The timings exclude checkpoint and weight setup, reading bytes from storage, and output/visualization. The study benchmarks all five variants at the same output boundary.

For A and B when they share a run, the timed stage starts after and before ingress conversion respectively as specified above. For P3 and P4, A uses an additional call to the prepacked native interface. The Torch head has lightweight boundary timestamps during the benchmark. The raw cpu_ms column covers the whole trial turn, including the additional prepared call for P3 and P4. Linux performance counters are sampled in the separate native profiling suite.

Measured 2048 process page totals were 660,244 local and 1,111 remote pages on the two-core socket-0 case, and 640,236 local and 31,288 remote pages on the eight-core socket-1 case. These totals include model, runtime and other mappings. The 640 eight-core PyTorch end-to-end median was 193.69 ms, with a 234.08 ms maximum. That slow sample spent 39.62 ms more than the typical backbone and neck. In the slowest 1024 eight-core graph-fusion sample, about 44 ms of excess appeared in the head and 31 ms in the backbone and neck. The comparison retains these observations. The recorded data locate their stage but do not uniquely identify the concurrent workload or OS effect.

| Side | A PyTorch ms | A P4 ms | A speedup | B PyTorch ms | B P4 ms | B speedup | C PyTorch ms | C P4 ms | C speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 142.07 | 75.92 | 1.83× | 142.60 | 74.53 | 1.92× | 193.69 | 128.94 | 1.51× |
| 1024 | 332.90 | 194.03 | 1.71× | 334.73 | 187.87 | 1.76× | 442.59 | 309.29 | 1.43× |
| 2048 | 1308.14 | 787.23 | 1.66× | 1318.00 | 764.34 | 1.72× | 1740.29 | 1250.84 | 1.39× |

| Side | Cores | P4 useful GFLOP/s | FMA ref. | P4 A scaling | P4 A efficiency | PyTorch C ms | P4 C ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 1 | 45.1 | 81.5% | 1.00× | 100.0% | 732.64 | 633.56 |
| 640 | 2 | 91.0 | 81.7% | 2.01× | 100.7% | 417.49 | 326.52 |
| 640 | 4 | 149.5 | 84.7% | 3.31× | 82.8% | 273.17 | 208.87 |
| 640 | 8 | 262.4 | 74.4% | 5.81× | 72.7% | 193.69 | 128.94 |
| 1024 | 1 | 44.9 | 81.0% | 1.00× | 100.0% | 2014.91 | 1620.16 |
| 1024 | 2 | 85.7 | 77.0% | 1.91× | 95.5% | 1069.27 | 890.21 |
| 1024 | 4 | 150.4 | 85.1% | 3.35× | 83.7% | 670.70 | 520.39 |
| 1024 | 8 | 264.8 | 75.0% | 5.90× | 73.7% | 442.59 | 309.29 |
| 2048 | 1 | 41.4 | 74.7% | 1.00× | 100.0% | 8610.46 | 7152.90 |
| 2048 | 2 | 69.7 | 62.6% | 1.68× | 84.1% | 4912.45 | 4233.01 |
| 2048 | 4 | 148.4 | 84.1% | 3.59× | 89.6% | 2602.08 | 2102.67 |
| 2048 | 8 | 262.6 | 74.4% | 6.34× | 79.3% | 1740.29 | 1250.84 |

Eight-core stage medians, independently taken in milliseconds.

| Side | P4 preprocessing | P4 RGB backbone + neck | P4 feature bridge | P4 head + decode | P4 NMS + rescale | PyTorch head + decode |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 8.89 | 74.53 | 2.36 | 40.83 | 1.26 | 40.33 |
| 1024 | 15.77 | 187.87 | 11.85 | 91.18 | 1.65 | 91.00 |
| 2048 | 46.58 | 764.34 | 60.32 | 372.43 | 3.79 | 371.56 |

In the 640 eight-core P4 case, checkpoint load took 91.1 ms, native weight loading and packing took 51.8 ms, and arena creation took 5.2 ms. The representative bus visualization took 6.3 ms to draw and 56.1 ms to encode and write as PNG. These are separately measured setup/output costs. Stage medians are independent of full-call medians. [Startup data](yolov8s_p5/startup.csv) · [Visualization timings](yolov8s_p5/example-output-timing.json)

## Machine ceiling and native kernel efficiency

ece020 has two Intel Xeon Silver 4208 sockets, eight physical cores per socket, two hardware threads per core, 32 KiB L1D and 1 MiB L2 per core, and 11 MiB LLC per socket. One 16-lane AVX-512 FMA unit yields 32 FP32 FLOPs per actual core-cycle. Two aligned 64-byte loads and one aligned 64-byte store give independent L1 bounds of 128 B/cycle and 64 B/cycle. L2 can transfer up to 64 B/cycle per core. Six populated DDR4-2400 channels yield an ideal 115.2 GB/s of pin bandwidth per socket. The distributed LLC bandwidth depends on slice addresses, reuse in the private caches, and contention. [Intel specifications](https://www.intel.com/content/www/us/en/products/sku/193390/intel-xeon-silver-4208-processor-11m-cache-2-10-ghz/specifications.html) · [P4 machine methodology](YOLOV8S_P4_REPORT.md#machine-ceilings)

| P4 control | 1 core | 2 cores | 4 cores | 8 cores |
| :--- | ---: | ---: | ---: | ---: |
| FMA GFLOP/s | 55.42 | 111.35 | 176.59 | 352.89 |
| FMA FLOPs/core-cycle | 31.97 | 31.97 | 31.93 | 31.96 |
| FMA active frequency (GHz) | 1.75 | 1.76 | 1.40 | 1.40 |
| ZMM loads (bytes/core-cycle) | 124.21 | 123.73 | 109.38 | 115.54 |
| ZMM stores (bytes/core-cycle) | 63.71 | 63.63 | 56.61 | 59.79 |
| L1 load (GB/s) | 365.65 | 604.55 | 595.09 | 1040.30 |
| L1 store (GB/s) | 189.12 | 317.72 | 365.25 | 600.35 |
| L1 copy (GB/s) | 186.71 | 366.12 | 383.26 | 707.26 |
| L2 copy (GB/s) | 84.35 | 132.66 | 204.38 | 327.69 |
| L3 copy (GB/s) | 21.36 | 44.93 | 114.62 | 207.30 |
| DRAM copy (GB/s) | 10.08 | 18.86 | 25.00 | 25.56 |
| L1 add (GB/s) | 156.48 | 307.57 | 334.95 | 776.01 |
| L2 add (GB/s) | 50.96 | 109.09 | 184.17 | 322.35 |
| L3 add (GB/s) | 15.96 | 35.23 | 66.70 | 125.05 |
| DRAM add (GB/s) | 11.74 | 19.08 | 22.49 | 24.98 |
| barrier (µs) | 0.18 | 3.81 | 5.93 | 8.21 |
| fork join (µs) | 0.29 | 8.31 | 11.32 | 14.97 |

The table consolidates the 15-sample socket-0 P4 controls. Its FMA control sustains about 31.9–32.0 useful FLOPs/core-cycle. Its wall-rate scaling depends on active frequency, about 1.75 GHz in the one-core control and 1.40 GHz on eight cores. A frequency-matched per-kernel denominator is more informative than comparing every kernel to peak FMA GFLOP/s. The archived assembly confirms twelve independent ZMM accumulators and two weight loads plus six input broadcasts per steady-state full 6×32 iteration. Port capacity is tightest for FMA in that interior loop. Borders, partial-sum circulation and the affine/SiLU epilogue lower achieved work per cycle. P4 measured memory-controller events as unsupported, so memory traffic from tensor geometry remains an estimate. [P4 instruction and roofline analysis](YOLOV8S_P4_REPORT.md#where-the-gap-comes-from)

| Representative 2048 convolution | Eight-core ms | GFLOP/s | FLOPs/core-cycle | FMA ref. | Scaling | Efficiency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB stem, packed | 34.197 | 53.0 | 5.06 | 15.0% | 3.63× | 45.4% |
| Early stride-two 3×3 | 43.664 | 221.0 | 23.92 | 62.6% | 6.51× | 81.4% |
| C2f dense 3×3 | 17.808 | 268.5 | 27.83 | 76.1% | 6.49× | 81.2% |
| Neck projection 1×1 | 24.014 | 268.3 | 26.26 | 76.0% | 7.04× | 88.0% |

| Historical CHW32 fixture | Eight-core ms | Eight-core rate | One-core work/cycle | Matched memory ref. | Scaling | Efficiency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual add | 3.937 | 25.57 GB/s | 4.65 B/cycle | 104.8% DRAM | 1.99× | 24.8% |
| Upsample/concat | 7.650 | 19.74 GB/s | 3.77 B/cycle | 70.7% DRAM | 1.81× | 22.6% |
| SPPF max pool | 0.199 | 42.11 GB/s | 13.68 cmp/cycle | 19.4% L3 | 4.97× | 62.2% |
| Standalone SiLU | 6.064 | 22.13 GB/s | 5.71 B/cycle | 79.2% DRAM | 2.28× | 28.4% |

| Side | Eight-core convolution ms | FMA floor ms | Excess active ms | Inactive ms | Mean completion gap ms | Median active GHz |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 83.57 | 55.52 | 15.51 | 12.51 | 9.56 | 1.40 |
| 1024 | 212.59 | 142.92 | 40.69 | 28.70 | 23.98 | 1.40 |
| 2048 | 830.79 | 572.68 | 142.67 | 115.84 | 103.95 | 1.41 |

The active-frequency floor divides useful FLOPs by 32 FLOPs/cycle, the observed active GHz and the number of cores. Excess active time uses counted cycles above that useful floor. Inactive time is the wall duration beyond the equivalent active-core time. Completion spread is a measured component, including workload distribution, worker progress, and start skew. The budget sums operator medians, which can differ slightly from medians of summed samples.

The current P4 convolution profiles use user-mode cycles, reference cycles and retired instructions at every resolution and thread count. The [operator CSV](yolov8s_p5/operators.csv) records all 45 shapes, useful GFLOP/s, useful FLOPs per active core-cycle, wave completion gap, scaling, parallel efficiency, and conditional memory and FMA references. For standalone CHW32 memory, BatchNorm, SiLU and pool fixtures, the consolidated [workload table](chw32_results.csv) includes effective bandwidth, measured reference percentages and one-core byte/cycle and comparison/cycle metrics. The pool denominator is 16 comparison-equivalents per core-cycle. The P5 convolution study recompiles the pinned P4 source. The older workload rows identify their original commits and comparisons. Percentages above 100% of a memory reference can occur when actual cache residence, write behavior or host load differs from the streaming control. Native peak utilization uses the backbone and neck alone.

## Consolidated ablations

| 2048, eight cores | Separate ms | Fused ms | Paired speedup | Logical MiB avoided | Temporary MiB avoided |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1×1 Conv + BN + SiLU | 2.72423 | 2.30220 | 1.19× | 32.00 | 8.00 |
| 3×3 Conv + BN + SiLU | 16.44547 | 15.73229 | 1.05× | 32.00 | 8.00 |
| Upsample + concat | 3.27781 | 1.93642 | 1.70× | 32.00 | 16.00 |
| RGB pack + stem | 55.55056 | 11.89424 | 4.67× | 560.00 | 512.00 |
| CHW32 split (time in µs) | 2694.40079 | 0.00653 | 412713.72× | 64.00 | 32.00 |

| Side | P4 graph ablation | Flags-0 ms | Changed ms | Median ratio | Logical MiB avoided | Arena MiB saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | C2f direct writes | 78.87 | 77.81 | 1.014× | 60.94 | 0.78 |
| 640 | SPPF grouping | 78.87 | 79.16 | 0.996× | 3.12 | 0.00 |
| 640 | Fused upsample/concat | 78.87 | 78.49 | 1.005× | 18.75 | 0.00 |
| 640 | Bottom-up direct writes | 78.87 | 79.61 | 0.991× | 2.34 | 0.00 |
| 640 | All graph fusions | 78.87 | 76.77 | 1.027× | 85.16 | 2.34 |
| 1024 | C2f direct writes | 204.69 | 197.98 | 1.034× | 156.00 | 2.00 |
| 1024 | SPPF grouping | 204.69 | 205.17 | 0.998× | 8.00 | 0.00 |
| 1024 | Fused upsample/concat | 204.69 | 202.58 | 1.010× | 48.00 | 0.00 |
| 1024 | Bottom-up direct writes | 204.69 | 204.68 | 1.000× | 6.00 | 0.00 |
| 1024 | All graph fusions | 204.69 | 196.29 | 1.043× | 218.00 | 6.00 |
| 2048 | C2f direct writes | 847.85 | 816.20 | 1.039× | 624.00 | 8.00 |
| 2048 | SPPF grouping | 847.85 | 847.29 | 1.001× | 32.00 | 0.00 |
| 2048 | Fused upsample/concat | 847.85 | 838.57 | 1.011× | 192.00 | 0.00 |
| 2048 | Bottom-up direct writes | 847.85 | 847.78 | 1.000× | 24.00 | 0.00 |
| 2048 | All graph fusions | 847.85 | 806.94 | 1.051× | 872.00 | 24.00 |

| Side | Disjoint P4 activation owners (MiB) | Actual P4 arena (MiB) | Peak live set (MiB) |
| :--- | ---: | ---: | ---: |
| 640 | 105.08 | 19.53 | 18.75 |
| 1024 | 269.00 | 50.00 | 48.00 |
| 2048 | 1076.00 | 200.00 | 192.00 |

The activation planner places tensor owners according to their live intervals. The disjoint-owner measurement uses a temporary build that gives every owner a unique offset and reports the arena reservation via the same native ABI. It preserves the aliases for views and reports the same peak live set. Reservation is an address-space size. Actual resident pages and latency depend on first touch and reuse. The disjoint-allocator variant is used to measure capacity.

The stand-alone Conv–BN–SiLU comparison includes all three native calls and applies BatchNorm in-place on one scratch buffer. Both paths compute the same checked output before timing. The matched upsample and concat trial reuses the same low-resolution and skip tensors across the fused and two-call variants. The RGB stem trial compares the existing packer plus convolution to the existing direct-RGB entry point with the same kernel data. The CHW32 split trial uses the same two logical views and checks them against a materialization that writes both slices into an independent output allocation. The isolated split row is measured in microseconds. The split benchmark reports metadata calls averaged over 4096 iterations to reduce timer error. Materialization runs one copy per observation. This measures an isolated split, while the graph comparison already uses zero-copy slices in every CHW32 stage.

The CHW32 layout comparison draws on the original [workload comparisons](chw32_performance.md) and the CHW16/NHWC history. Those implementations also differ in kernels, blocking, or API geometry, and an otherwise identical full graph in an alternative physical layout is unavailable. The five-way benchmark compares complete computational scopes. It attributes P2-style graph fusion by matching the same CHW32 snapshot with flags 0 and 15. The one-flag ablations estimate individual effects in the flags-0 context. Their speedups do not add because fusions change tensor liveness, cache reuse, and orchestration together. In the separate instrumented 2048 eight-core pass, C2f layers 2, 4, 6, 8, 12, 15, 18, and 21 took 578.11 ms with materialized concatenation and 548.27 ms with direct writes. The SPPF layer took 20.44 versus 18.97 ms. The two top-down upsample and concat pairs took 20.09 versus 10.54 ms. The two bottom-up downsample and concat pairs took 38.05 versus 34.78 ms. These grouped layer-profile medians are from three instrumented repetitions. The graph-level latency table uses 15 uninstrumented repeats. [Flag-profile samples](yolov8s_p5/graph-flag-profiles.csv)

The P3 short-strip study found 827.69 to 802.62 ms on the prepared 2048 eight-core screening case. The P4 weighted-only ablation reduced 640 prepared time from 77.92 to 72.05 ms, and the combined weighted/four-row variant reached 70.93 ms in the same pilot. The P4 worker follow-up measured a reduction from 1.501 to 1.0345 in the ratio of busiest to mean valid products for a representative 40×40 C2f convolution. These scheduling experiments support the weighted P4 release. [P3 strip ablations](yolov8s_p3/ablation_samples.csv) · [P4 scheduling ablations](yolov8s_p4/screen-timing-samples.csv.gz)

For the 2048 graph, summing the eight C2f input split sizes gives 192 MiB of logical slices. Materializing them would read and write about 384 MiB per inference before consumer reads. The isolated split measures the copy equivalent for one such tensor. The unified benchmarks use the optimized split in every CHW32 mode, so they establish no independent full-graph speedup for splitting.

## Correctness and reliability

The P4 suite passed all 648 CHW32 kernel/team combinations, 2,400 full-tensor comparisons, and 264 fused-reference layer comparisons used for native validation. Those are separate from the standard unfused PyTorch timing comparison. The bus image covers the full size/core/ingress/flag matrix. The extra inputs are two real images and deterministic random input. Native validation checks all 22 layers and all three retained features and their cross-thread bit patterns. The CHW32 edge, RGB guard-page, API and memory-kernel tests passed. ASan and UBSan covered the edge kernels and both graph ingress paths at 640 and 2048. LLVM Archer and ThreadSanitizer covered both eight-thread 128×128 graph paths.

The complete detection comparison used bus, Zidane, fruit and uniform random RGB at all 12 size/core combinations. The validator compares P3/P4/P5, every raw head tensor, decoded XYWH, and dense class confidence before NMS. The feature acceptance limits are 0.0075 absolute + 0.0015 × |reference| and NRMSE ≤ 0.0008. The raw head checks use 0.04 + 0.003 × |reference| and NRMSE ≤ 0.002. The decoded coordinates use 0.5 pixel + 0.002 × |reference| and NRMSE ≤ 0.002. Dense class scores use 0.004 + 0.001 × |reference| and NRMSE ≤ 0.003. Final matches require identical class IDs, IoU ≥ 0.98, at most 1 pixel coordinate error and 0.004 confidence error. The original default is used for NMS class handling.

All 48 detection cases, 480 component-tensor comparisons, and 36 cross-thread detector comparisons passed. Across 172 final matches the worst box deviation was 0.008057 px, maximum confidence error 0.0001568, and lowest IoU 0.9999561. No above-threshold anchor switched class. There were 0 confidence-cutoff crossings. The independent eight-core threshold audit covered 12 cases and found 0 same-class candidate-pair IoU threshold crossings among anchors each implementation scored above the confidence cutoff. Dense low-confidence argmax changes are retained in the data. [Per-image records](yolov8s_p5/detections.json) · [Tensor metrics](yolov8s_p5/detection-tensors.csv) · [NMS threshold audit](yolov8s_p5/threshold-checks.json)

The legacy standalone test fault was reproducible when its 1×1 test weights occupied a pointer 32 bytes past a 64-byte boundary. GDB located the fault at the aligned AVX-512 load in NHWC kernel_pack. The original test requested only 32-byte alignment and called the packer even though it passed the unpacked pointer to the convolution. The P5 test fixture uses 64-byte alignment, calls the legacy convolution with the packed weights and frees them. The native CHW32 graph uses separate storage and APIs. The corrected legacy fixture passed repeated native execution and an ASan/UBSan build. [Fault trace](yolov8s_p5/legacy-proof.log) · [Corrected sanitizer log](yolov8s_p5/legacy-fixed-clang.log)

## Remaining limits

The final backbone and neck remain above the frequency-adjusted useful FMA floor. The stem has only three input channels and spends a comparatively large share of time on activation movement and the output epilogue. The dense stages have higher intensity and retain excess active cycles from weight and partial-output traffic, tails, and the original epilogue. Worker completion spread adds another measurable component. The E2E chart includes the original detection head, decode, NMS and the CHW32 bridge. These stages reduce the whole-detector gain relative to the backbone-only gain. Bridge tensors allocate about 5.47, 14 and 56 MiB for 640, 1024 and 2048 respectively, and conversion reads and writes that amount once. Machine utilization is reported only for the native graph.

## Reproduction

Use ece020 with GCC 8.5, Clang 20 and LLVM Archer, Python 3.11, PyTorch 2.6.0+cpu, TorchVision 0.21.0+cpu, Ultralytics 8.4.12, OpenCV and Matplotlib. Set `Y8_PYTHON` to the validated interpreter. Save fresh scratch directories. [README commands](../README.md#build-and-export-weights) · [P5 provenance](yolov8s_p5/provenance.txt)

    bash benchmarks/run_yolov8s_p5.sh /scratch/p5-timing yolov8s.pt yolov8s.weights bus.jpg
    bash benchmarks/run_yolov8s_p5_ablations.sh /scratch/p5-ablations yolov8s.weights bus.jpg
    bash benchmarks/run_yolov8s_p5_profile.sh /scratch/p5-pmu yolov8s.pt yolov8s.weights bus.jpg
    python benchmarks/summarize_yolov8s_p5.py /scratch/p5-timing /scratch/p5-summary \
        --ablations /scratch/p5-ablations --operators /scratch/p5-pmu
    python benchmarks/measure_yolov8s_p5_arena.py /scratch/p5-summary/arenas.csv \
        --weights yolov8s.weights
    bash benchmarks/check_yolov8s_p5.sh /scratch/p5-check yolov8s.pt yolov8s.weights \
        build/yolov8s/libyolov8s.so bus.jpg zidane.jpg fruits.jpg
    python benchmarks/plot_yolov8s_p5.py /scratch/p5-summary /scratch/p5-figures \
        --images /scratch/p5-check/640-8

The standalone alignment sanitizer uses `clang -fgnu89-inline -O1 -g -march=native -fopenmp -fsanitize=address,undefined tests/test_correctness.c -lm`. The GNU inline mode emits definitions needed by this legacy single-file test when sanitizers inhibit inlining. The existing native validation suite is linked from the README.

## Data and figures

[Raw latency samples](yolov8s_p5/timing-samples.csv) · [Latency statistics](yolov8s_p5/latency.csv) · [Stage statistics](yolov8s_p5/stages.csv) · [Fusion samples](yolov8s_p5/fusion-samples.csv) · [Graph flag samples](yolov8s_p5/graph-flag-samples.csv) · [Per-worker PMU samples](yolov8s_p5/operator-samples.csv.gz) · [Metadata and NUMA placement](yolov8s_p5/metadata.json) · [Clean-checkout validation log](yolov8s_p5/clean-validation.log.gz)

| Figure | Raster | Vector |
| :--- | ---: | ---: |
| Backbone latency | [PNG](yolov8s_p5/figures/01_backbone_latency.png) | [PDF](yolov8s_p5/figures/01_backbone_latency.pdf) |
| Detection latency | [PNG](yolov8s_p5/figures/02_detection_latency.png) | [PDF](yolov8s_p5/figures/02_detection_latency.pdf) |
| Scaling | [PNG](yolov8s_p5/figures/03_scaling.png) | [PDF](yolov8s_p5/figures/03_scaling.pdf) |
| Peak utilization | [PNG](yolov8s_p5/figures/04_peak_utilization.png) | [PDF](yolov8s_p5/figures/04_peak_utilization.pdf) |
| Fusion vs standalone | [PNG](yolov8s_p5/figures/05_fusion_vs_standalone.png) | [PDF](yolov8s_p5/figures/05_fusion_vs_standalone.pdf) |
| Optimization progression | [PNG](yolov8s_p5/figures/06_optimization_progression.png) | [PDF](yolov8s_p5/figures/06_optimization_progression.pdf) |
| Time breakdown | [PNG](yolov8s_p5/figures/07_time_breakdown.png) | [PDF](yolov8s_p5/figures/07_time_breakdown.pdf) |
| Machine peak gap | [PNG](yolov8s_p5/figures/08_machine_peak_gap.png) | [PDF](yolov8s_p5/figures/08_machine_peak_gap.pdf) |
| Activation memory | [PNG](yolov8s_p5/figures/09_activation_memory.png) | [PDF](yolov8s_p5/figures/09_activation_memory.pdf) |
| Detection examples | [PNG](yolov8s_p5/figures/10_detection_examples.png) | [PDF](yolov8s_p5/figures/10_detection_examples.pdf) |
