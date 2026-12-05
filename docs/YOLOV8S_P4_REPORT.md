# YOLOv8s P4 on ece020

P4 starts at [6b433f821b1e4d665da55097c647dca8e256a018](https://github.com/kpham17/FastCodeI_YOLOv8/commit/6b433f821b1e4d665da55097c647dca8e256a018) on final_kernel. The baseline runs that revision. The workload is the 45 convolutions and supporting operations in pretrained YOLOv8s layers 0–21, with batch 1, FP32, CHW32 activations, and inputs of 640, 1024, and 2048 pixels per side. The prepared path starts with prepacked CHW32. The direct path starts with normalized interleaved FP32 RGB. Both return P3, P4, and P5 before the detection head.

## Machine ceilings

ece020 has two eight-core Xeon Silver 4208 sockets with SMT and distinct NUMA nodes. Cache sizes are 32 KiB L1D and 1 MiB L2 per core, and 11 MiB LLC per socket. One AVX-512 FMA unit issues up to 32 FP32 FLOPs per actual core cycle. The ceilings at 1, 2, 4, and 8 cores are 32, 64, 128, and 256 FLOPs per cycle across the active cores. At 1.4 GHz these imply 44.8, 89.6, 179.2, and 358.4 GFLOP/s. At the nominal 2.1 GHz base frequency they imply 67.2, 134.4, 268.8, and 537.6 GFLOP/s. The measured AVX-512 workload clock determines sustained throughput. [Intel Xeon Silver 4208 specifications](https://www.intel.com/content/www/us/en/products/sku/193390/intel-xeon-silver-4208-processor-11m-cache-2-10-ghz/specifications.html)

The L1 data port upper bounds are 128 bytes/cycle for two aligned 64-byte loads and 64 bytes/cycle for one store per core. The sum assumes independent ports. Address generation, cache transactions and instruction issue reduce mixed load/store bandwidth. The L2 transfer upper bound is 64 bytes/cycle per core. LLC bandwidth depends on mesh traffic, slice addresses and private L2 residency. Six populated DDR4-2400 channels would supply at most 115.2 GB/s per socket at the pins. The front end can allocate up to four fused-domain µops per cycle. [Skylake-X instruction data](https://uops.info/html-instr/VMOVAPS_ZMM_M512.html) · [Intel architecture discussion](https://community.intel.com/t5/Software-Tuning-Performance/How-to-Interpret-Latencies-in-Intel-64-and-IA-32-Architectures/m-p/1154588)

| Control | 1 core | 2 cores | 4 cores | 8 cores |
|:---|---:|---:|---:|---:|
| FP32 FMA, GFLOP/s | 55.42 | 111.35 | 176.59 | 352.89 |
| FP32 FMA, FLOPs/core-cycle | 31.97 | 31.97 | 31.93 | 31.96 |
| FMA active GHz | 1.75 | 1.76 | 1.40 | 1.40 |
| Integer adds/core-cycle | 2.94 | 2.94 | 2.64 | 2.78 |
| ZMM loads, GB/s | 365.65 | 604.55 | 595.09 | 1040.30 |
| ZMM loads, bytes/core-cycle | 124.21 | 123.73 | 109.38 | 115.54 |
| ZMM stores, GB/s | 189.12 | 317.72 | 365.25 | 600.35 |
| ZMM stores, bytes/core-cycle | 63.71 | 63.63 | 56.61 | 59.79 |
| L1 copy, GB/s | 186.71 | 366.12 | 383.26 | 707.26 |
| L2 copy, GB/s | 84.35 | 132.66 | 204.38 | 327.69 |
| L3 copy, GB/s | 21.36 | 44.93 | 114.62 | 207.30 |
| DRAM copy, GB/s | 10.08 | 18.86 | 25.00 | 25.56 |
| L1 add, GB/s | 156.48 | 307.57 | 334.95 | 776.01 |
| L2 add, GB/s | 50.96 | 109.09 | 184.17 | 322.35 |
| L3 add, GB/s | 15.96 | 35.23 | 66.70 | 125.05 |
| DRAM add, GB/s | 11.74 | 19.08 | 22.49 | 24.98 |
| In-team barrier, µs | 0.18 | 3.81 | 5.93 | 8.21 |
| Empty fork/join, µs | 0.29 | 8.31 | 11.32 | 14.97 |

The FMA control sustained 31.9–32.0 FLOPs per core-cycle. Its wall-time rate scaled 6.37× from one to eight cores because the one-core control ran near 1.75 GHz and the eight-core control ran at 1.40 GHz. P3's 7.89× control had a lower one-core run at roughly 1.4 GHz. The 8-core E2E percentage uses the 352.89 GFLOP/s reference. The worker analysis uses actual cycles and clock estimates from each operator pass.

The controls run 15 samples per configuration. FMA uses 12 independent accumulation chains. Load and store controls explicitly issue unrolled ZMM operations. Temporal copy and two-read add use 16 KiB/core, 512 KiB/core, 6–10 MiB per socket, and 192 MiB per socket. These are footprint-based cache targets. The LLC-sized working set can use private L2s as well. Memory bandwidth counts logical accessed bytes. Fork/join and in-team barriers use passive OpenMP. CPU clocks use user-mode reference cycles scaled at 2.1 GHz. The uncore memory-controller read event returned unsupported, so per-call DRAM traffic is estimated from logical bytes and cache evidence.

## Where the gap comes from

At 640 on eight cores, the sum of convolution medians in the first socket-0 worker run was 82.49 ms. At those operations' measured active frequencies, pure useful FMA would take 55.45 ms. The rest was 11.57 ms of excess active-core time and 15.44 ms of capacity unused by the workers, subject to rounding and independent medians. The mean gap from each worker finishing to the last worker finishing summed to 12.39 ms across all calls. It includes work imbalance, differences in progress, and start-time skew. The empty-team control takes 14.97 µs per fork/join, or 0.87 ms for 58 graph calls. Its removal could save about 1% under those conditions.

Layer 6.m.0.cv1 is a 40×40, 128-to-128 C2f 3×3 convolution. It ran in 2.12 ms, reached 61% of the register-only wall reference, and executed 27.67 useful FLOPs per active core-cycle. The memory-stall event covered 5.2% of counted core cycles, load ports 2 and 3 together averaged 0.69 µops/core-cycle, and L2 fills were about 4.4 GB/s. The busiest worker received 1.501× the mean valid products and the mean completion gap was 0.60 ms. Its 2.12 ms divides into 1.27 ms at the measured FMA ceiling, 0.20 ms of excess active execution and 0.65 ms of unavailable core capacity.

The packed stem has a different signature. Three input channels yield few MACs per cache line and per BatchNorm–SiLU epilogue. At 640 it executed 5.85 useful FLOPs/core-cycle, spent 59.4% of counted cycles in the memory-stall event, and retired about 244,000 L3-missing loads. The busiest worker had 1.04× mean useful work. With one touched cache line per CHW32 RGB pixel, the ideal intensity is 4.49 useful FLOPs per minimum byte. The temporal DRAM-copy reference gives a 115 GFLOP/s streaming estimate, versus an observed 58 GFLOP/s. Re-reading, write allocation and cache eviction can reduce the attainable rate further. Direct RGB consumes 12 input bytes per pixel and avoids the padded allocation.

The 640 2.cv1 1×1 convolution has balanced workload, 21.23 useful FLOPs per active core-cycle, 5.5% memory-stall cycles and about 19 GB/s of L2 fills in the separate event pass. The affine and Taylor SiLU epilogue and the remainder path matter on short reductions. Active-cycle losses include the full instruction stream and are distinct from idle capacity.

| Side | Cores | Convolution ms | FMA floor ms | Excess active ms | Inactive ms | Mean completion gap ms | Typical active GHz |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 1 | 416.50 | 356.49 | 55.17 | 4.59 | 0.00 | 1.75 |
| 640 | 2 | 254.10 | 207.86 | 38.16 | 13.47 | 9.79 | 1.45 |
| 640 | 4 | 134.73 | 111.12 | 17.58 | 6.03 | 3.46 | 1.40 |
| 640 | 8 | 80.52 | 55.48 | 11.85 | 13.16 | 10.28 | 1.40 |
| 1024 | 1 | 1097.30 | 925.53 | 159.87 | 10.93 | 0.00 | 1.73 |
| 1024 | 2 | 573.18 | 482.47 | 77.92 | 10.50 | 2.50 | 1.67 |
| 1024 | 4 | 368.49 | 285.58 | 50.74 | 32.01 | 26.78 | 1.40 |
| 1024 | 8 | 196.86 | 143.09 | 30.35 | 23.37 | 18.83 | 1.40 |
| 2048 | 1 | 4672.93 | 3802.99 | 820.00 | 45.34 | 0.00 | 1.70 |
| 2048 | 2 | 2369.94 | 1978.13 | 356.74 | 31.06 | 3.19 | 1.64 |
| 2048 | 4 | 1368.03 | 1153.39 | 189.95 | 24.64 | 12.99 | 1.40 |
| 2048 | 8 | 763.42 | 575.81 | 118.82 | 68.45 | 58.74 | 1.40 |

The socket-1 repeat found a different gap mix at larger resolutions. At 1024 on eight cores, approximately 30 ms of the 54 ms convolution gap to the active-frequency FMA floor was excess execution on busy cores. At 2048, busy-core execution accounted for about 119 ms of a 188 ms gap, compared with 68 ms of inactive capacity. The 2048 packed stem accounted for 27 ms of active excess and had 65% memory-stall cycles. The 2048 backbone convolutions 1, 3, 5 and 7 received at most 1.04× mean useful work and sustained 24.7–27.2 useful FLOPs per busy core-cycle. Their combined active excess was about 24 ms. The measured load/stall behavior and workload distributions thus separate the low-intensity stem, the 640 narrow-load imbalance, and the remaining dense execution overhead at larger shapes.

The frequency-adjusted budget uses N physical workers, their actual unhalted user-mode cycles and their mean frequency from reference cycles. The useful FMA floor is useful FLOPs divided by 32, N and the measured GHz. Dividing actual core-cycles by N and the measured GHz gives the equivalent active wall time. The active excess is the active-wall estimate less the useful floor. The inactive term is measured operator time less active time. The completion-gap column is a separately observed component of capacity loss. Summing medians of independent operator trials introduces small differences. Worker profiles add timer and counter-read overhead. Wall-latency comparisons use a separately compiled uninstrumented library.

The per-operator streaming roof uses the minimum unique input, output, weight and affine bytes and computes the lesser of the FMA rate and the temporal DRAM-copy rate times arithmetic intensity. It is conditional on crossing DRAM and omits repeated accesses, write allocation and cache-line traffic beyond the stem's first touched line. The operator CSV includes estimated logical partial-sum traffic and the recorded cache events. The kernel-category CSV compares logical copy or add bandwidth to the measured working-set tiers. The max-pool numerator uses one read and one write per tensor element, so it is a minimum byte convention. These are diagnostic references conditional on residency.

The existing direct ingress provides an additional controlled contrast on the stem. Across the socket-1 eight-core profiling phases, the packed and direct stem medians were 3.03 and 1.48 ms at 640, 8.52 and 2.91 ms at 1024, and 34.32 and 11.87 ms at 2048. The 2048 memory-stall event dropped from 65.1% to 2.9% of busy cycles. The direct path is already part of P3. Its smaller, contiguous input footprint improves locality.

## 6×32 instruction throughput and locality

GCC 8.5 emitted 24 instructions per steady-state input-channel iteration in both sampled interior loops. Each has 12 ZMM FMAs, two aligned ZMM weight loads, six scalar broadcasts, two address updates, a comparison and a branch. The single FMA unit requires at least 12 cycles. Eight load operations at two per cycle need at least four cycles, and 24 instructions at four per cycle need roughly six cycles before branch fusion or additional µops. Twelve independent accumulators hide the usual FMA result latency. The sampled inner loops have no vector stack references. The surrounding workers have additional stack traffic. Some 3×3 broadcasts use base-plus-index addressing in the generated loop. Neither the load count nor the front-end width imposes a tighter isolated interior bound than the FMA unit. [Baseline ece020 disassembly](yolov8s_p4/baseline.asm.gz)

Edges and width remainders have fewer accumulators and less weight reuse. The fused affine and original 256-bit Taylor SiLU code runs once per output, so short reductions incur more epilogue instructions per MAC. The FP512 retired event counts each FMA twice and also includes affine or other qualifying vector arithmetic. The observed port dispatch includes all µops using those ports. Cycle-activity stall events overlap other indicators and cannot be added to the time-budget components.

The 3×3 loop uses 18 KiB of weights per 16-channel pass. Eight passes over a 40×40, 128-channel output write and reload 11,468,800 logical partial-output bytes before the final output. An 18×8 strip has an 18 KiB output footprint before inputs and weights. A four-row strip brings it to 9 KiB. Retaining accumulators across all passes would expand the immediate weight reuse distance to 144 KiB per output block with 128 input channels. A 12×16 tile cuts weight bytes but raises load operations from eight to thirteen for the same 12 FMAs. The interior evidence favored a scheduling trial first.

## Scheduling and fusion experiments

The [P3 ablations](YOLOV8S_P3_REPORT.md#changes-and-ablations) already covered cyclic task rotation, alternative row/channel layouts, short strips, tail merging and fixed-count/stride specializations. The P4 weighted variant keeps P3's contiguous task ordering and chooses worker boundaries by cumulative valid taps. Its heaviest worker on the 40×40 example has 1.051× mean useful work by construction. The second variant also uses four-row tiles in the selected shapes. The model predicts 1.034× mean work for that example. The implementation balances narrow stride-one calls only when output-channel blocks alone cannot fill the team.

| Size, eight cores | Ingress | P3 ms | Weighted boundaries, 8 rows | Weighted boundaries, 4 rows |
|---:|:---|---:|---:|---:|
| 640 | Packed | 77.92 | 72.05 | 70.93 |
| 640 | RGB | 75.65 | 70.22 | 69.13 |
| 1024 | Packed | 198.15 | 191.85 | 192.78 |
| 1024 | RGB | 180.39 | 174.09 | 173.72 |

Each cell uses 15 interleaved samples. The four-row variant won 14/15 prepared 640 trials, 15/15 RGB 640 trials, and 15/15 for both 1024 modes against P3. Shorter rows provided an additional 1.12 ms at 640 prepared and cost 0.93 ms at 1024 prepared compared with the eight-row weighted version. Both variants retain the same output math, cache-line ownership, and graph layout.

A separate row-height-only trial retained equal-count assignment. At eight cores, 640 packed changed from 85.64 to 83.79 ms and direct RGB changed from 79.86 to 80.45 ms. At 1024 packed changed from 202.95 to 203.01 ms and direct RGB changed from 197.87 to 201.15 ms. The height change alone did not improve both ingress paths reproducibly. It is used in the work-weighted variant for its stronger 640 results. [Row-height-only samples](yolov8s_p4/rows-only-timing-samples.csv.gz)

The socket-1 worker follow-up measured layer 6.m.0.cv1 at 2.13 ms for P3 and 1.89 ms for the combined scheduler. The busiest worker fell from 1.501× to 1.0345× mean useful work and the mean completion gap fell from 0.598 to 0.289 ms. Useful work per busy cycle moved from 27.53 to 26.25 FLOPs. The latency gain therefore comes from the narrower completion spread despite a small active-cycle cost. Some smaller calls lost time, so the full-graph paired measurement governs the choice. [Candidate worker data](yolov8s_p4/candidate-workers-640-8.csv.gz)

For further fusion, the P3 2048 eight-core residual-add total was 7.56 ms. A post-SiLU add inside the convolution epilogue could avoid one read and one write of the destination, but must still load the skip tensor and perform the addition. Even eliminating the entire recorded residual-add category would recover under 1% of full inference. For the C2f convolution pairs at 2048, eliminating the materialized producer output and one complete consumer read removes up to 240 MiB of logical intermediate traffic by tensor geometry. At 25.6 GB/s this is about 9.8 ms if it all streams through DRAM. Some of the activation is already cache resident. A fused producer/consumer tiling experiment must account for overlapping halos, repeated weight accesses and extra live inputs. This is an estimate of the opportunity, and no new fused implementation was timed.

### Full-graph paired comparison

| Side | Cores | Packed P3 ms | Packed P4 ms | Packed pair wins | RGB P3 ms | RGB P4 ms | RGB pair wins | P4 packed GFLOP/s | P4 / measured FMA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 1 | 443.23 | 438.33 | 8/15 | 425.92 | 421.33 | 9/15 | 45.5 | 82.0% |
| 640 | 2 | 229.70 | 241.03 | 2/15 | 238.38 | 224.59 | 10/15 | 82.7 | 74.2% |
| 640 | 4 | 149.95 | 146.09 | 14/15 | 147.96 | 144.21 | 14/15 | 136.4 | 77.2% |
| 640 | 8 | 84.78 | 76.98 | 15/15 | 82.95 | 75.17 | 15/15 | 258.8 | 73.3% |
| 1024 | 1 | 1190.29 | 1202.48 | 5/15 | 1220.58 | 1201.16 | 8/15 | 42.7 | 77.1% |
| 1024 | 2 | 630.40 | 610.77 | 12/15 | 595.40 | 615.16 | 3/15 | 84.1 | 75.5% |
| 1024 | 4 | 348.16 | 342.39 | 15/15 | 342.12 | 336.39 | 15/15 | 150.0 | 85.0% |
| 1024 | 8 | 206.38 | 197.56 | 12/15 | 200.27 | 192.34 | 14/15 | 260.0 | 73.7% |
| 2048 | 1 | 4919.38 | 4837.45 | 8/15 | 4969.23 | 4961.64 | 8/15 | 42.7 | 77.1% |
| 2048 | 2 | 2720.44 | 2721.20 | 8/15 | 2707.87 | 2703.15 | 8/15 | 76.0 | 68.2% |
| 2048 | 4 | 1394.62 | 1397.25 | 6/15 | 1359.09 | 1342.97 | 12/15 | 148.0 | 83.8% |
| 2048 | 8 | 791.54 | 774.52 | 13/15 | 775.59 | 765.80 | 15/15 | 266.9 | 75.6% |

| Side | P3 packed scaling | P4 packed scaling | P4 efficiency | P4 packed 8-core gain | P4 RGB 8-core gain |
|---:|---:|---:|---:|---:|---:|
| 640 | 5.23× | 5.69× | 71.2% | 9.2% | 9.4% |
| 1024 | 5.77× | 6.09× | 76.1% | 4.3% | 4.0% |
| 2048 | 6.21× | 6.25× | 78.1% | 2.2% | 1.3% |

Each full-graph case has 15 native timings per method and ingress. Absolute latency varies across cohorts. For example, the standalone packed P3 2048 two-core rerun on socket 0 took 2300.78 ms versus 2720.44 ms in the paired phase. The paired P4 median was 2721.20 ms. For the 640 and 1024 two-core cases, the initial prepared and direct results moved in opposite directions. The 15-pair socket-1 repeat changed the packed and direct medians by under 0.2% at both sizes. The 2048 four-core packed median increased 0.2% while direct RGB improved 1.2%. [Two-core repeat](yolov8s_p4/two-core-repeat-timing-samples.csv.gz)

Single-core median paired differences for the 1024 packed path were +7.74 ms (0.65%) on socket 0 and +1.05 ms (0.09%) on the socket-1 repeat. The direct path improved in both paired medians. The 640 and 2048 one-core paired medians also improved slightly. The paired observations are consistent with a small or zero serial effect at the resolution of these shared-node runs. [Single-core repeat](yolov8s_p4/one-core-repeat-timing-samples.csv.gz)

In the separate 2048 eight-core paired operator pass, the convolution category fell from 780.20 to 763.33 ms. Layer 6.m.0.cv1 fell from 17.58 to 15.59 ms. Residual add, max pool, and upsample/concat were within 0.19 ms of their respective baseline category medians. [2048 paired operator samples](yolov8s_p4/large-profile-samples.csv.gz)

The 85–90% utilization and 7× scaling stretch targets remain unmet. At the measured 352.89 GFLOP/s eight-core FMA reference, reaching 85% would require removing approximately 11, 26, and 85 ms from the 640, 1024, and 2048 P4 prepared-input medians. The 640 worker improvement substantially reduced the narrow C2f imbalance, while the 2048 profile shows more time available from active execution than from imbalance. On packed input, the front-end RGB stem is a quantified opportunity. For direct RGB, most of that stem traffic is already gone. Large dense stages should be the focus of future locality or epilogue experiments. The observed load-port use and fused inner loops give low priority to a new register block or persistent OpenMP team.



## Reproduction

On ece020 use GCC 8.5, Clang 20, Python 3.11 with PyTorch 2.6.0+cpu and Ultralytics 8.4.12. Use the checkpoint, weights and bus.jpg hashes from [P3](YOLOV8S_P3_REPORT.md#changes-and-ablations). The same GCC flags build both libraries. Weights and activations are allocated outside the timed samples. Timed samples use a nested prefix of one hardware thread per physical core on one socket, alternating execution order for paired samples. The host samples record frequency and competing CPU activity. The first diagnostics phase was on socket 0. A worker-affinity check caught intermittent migration of the calling thread in the first phase. That run retained its valid observations and its log. The full diagnostics repeat pinned the calling thread and used CPUs 1,3,5,7,9,11,13,15 on socket 1 for both controls and all operator samples. Socket-0 paired latency ran with its own placement checks. The repeat overlapped the paired suite on the other socket. Its host samples capture shared-node activity, and two-second frequency snapshots are distinct from measured operator PMU clocks.

From the final_kernel checkout, substitute fresh directories for the outputs and set `Y8_PYTHON` to the school Python interpreter. Measure paired latency with these commands.

    Y8_PROFILE_REPEATS=0 bash benchmarks/run_yolov8s_p4.sh \
        /scratch/p4-paired yolov8s.pt yolov8s.weights bus.jpg "weighted4=$PWD"
    bash benchmarks/run_yolov8s_p4.sh /scratch/p4-baseline yolov8s.pt yolov8s.weights bus.jpg
    bash benchmarks/run_yolov8s_p4_profile.sh \
        /scratch/p4-counters yolov8s.pt yolov8s.weights bus.jpg
    python3 benchmarks/summarize_yolov8s_p4.py --latency /scratch/p4-baseline \
        --diagnostics /scratch/p4-counters --out /scratch/p4-summary
    python3 benchmarks/summarize_yolov8s_p4.py --latency /scratch/p4-paired \
        --out /scratch/p4-paired-summary

For the screening run archive the pinned baseline in two temporary trees. Apply [weighted.patch](../benchmarks/p4_variants/weighted.patch) to the first and [weighted4.patch](../benchmarks/p4_variants/weighted4.patch) to the second with `patch -p1`. Pass both source directories as `weighted=DIR` and `weighted4=DIR`, set `Y8_SIZES='640 1024'` and `Y8_THREADS=8`, and retain the default 15 convolution-profile repetitions. The separate row-height-only comparison uses [rows4.patch](../benchmarks/p4_variants/rows4.patch) with the same sizes and core count. The profiling runner compiles the pinned baseline in its own directory and uses the same CPU placement for the reference ceilings and operator runs.

## Correctness and memory safety

The four-row weighted variant passed 2,400 full-tensor checks. The bus image covered 640, 1024, and 2048. The additional inputs were FP32 uniform random values with NumPy seed 2026, the Ultralytics Zidane image, and the OpenCV fruit image, all at 640. Every case covered both ingress modes, graph fusion flags 0 and 15, and all four team sizes. The native feature tensors matched bitwise across thread counts, fusion choices and ingress paths. The largest absolute difference against PyTorch was 0.00324535, the highest normalized RMSE was 0.000188963, and the lowest cosine similarity was 0.999999983877. [Zidane image](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/zidane.jpg) · [Fruit image](https://github.com/opencv/opencv/blob/4.x/samples/data/fruits.jpg)

The 648 existing CHW32 workload and team combinations, inference lifecycle tests, RGB guard-page tests, and native, portable and sanitized memory-kernel suites passed. ASan and UBSan covered both ingress paths at 640 and 2048. LLVM Archer and ThreadSanitizer covered both ingress paths of the eight-thread 128×128 graph. The 640 CLI produced bitwise-identical P3, P4 and P5 files through both ingress paths.

Another 264 fused PyTorch layer checks passed across the 12 size/thread combinations. The legacy NHWC split guard and sanitizer suites passed. An initial legacy standalone correctness invocation exited with a segmentation fault. Reruns passed on P3 and P4, and the two legacy correctness binaries had identical SHA-256 hashes. The strided-convolution standalone suite also passed on both. [Initial legacy log](yolov8s_p4/correctness-extra.log.gz) · [Legacy rerun](yolov8s_p4/legacy-repeat.log)

    bash benchmarks/run_yolov8s_p4_checks.sh \
        /scratch/p4-checks yolov8s.pt yolov8s.weights bus.jpg zidane.jpg fruits.jpg

## Raw data

- [Paired timing CSV](yolov8s_p4/paired-timing-samples.csv.gz), [paired summary CSV](yolov8s_p4/paired-timings.csv.gz), [P3 rerun with category and operator timings](yolov8s_p4/latency-timing-samples.csv.gz), and [screening ablations](yolov8s_p4/screen-timing-samples.csv.gz).
- [Socket-0 machine samples](yolov8s_p4/diagnostics-ceiling-samples.csv), [socket-1 machine samples](yolov8s_p4/diagnostics-repeat-ceiling-samples.csv), and [first uncore probe](yolov8s_p4/diagnostics-imc-probe.txt).
- [Convolution summary](yolov8s_p4/diagnostics-repeat-convolutions.csv), [all raw worker intervals and PMU deltas](yolov8s_p4/diagnostics-repeat-workers.csv.gz), [kernel-category data](yolov8s_p4/diagnostics-repeat-kernels.csv), and [socket-0 worker records](yolov8s_p4/diagnostics-workers.csv.gz).
- [Paired placement and teams](yolov8s_p4/paired-teams.csv), [observed NUMA mappings](yolov8s_p4/paired-numa.json), [host CPU samples](yolov8s_p4/paired-host.csv.gz), and [input and source hashes](yolov8s_p4/provenance.txt).
- [Correctness and sanitizer log](yolov8s_p4/correctness.log.gz), [full-tensor bus-image comparison at 2048](yolov8s_p4/correctness-check-2048.csv.gz), and [fused PyTorch comparisons](yolov8s_p4/fused-reference.csv).
