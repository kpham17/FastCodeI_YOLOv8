# YOLOv8s P3 on ece020

Starting revision e46864842b32d87da46aeb8cb0fd6979c3583781, from final_kernel.
The scope is pretrained YOLOv8s layers 0–21 at batch 1, FP32. Outputs and
intermediate activations retain the same CHW32 layout. The test image and
checkpoint are the release files listed in the [inference report](yolov8s_inference.md).

## Reproduce

With the Python 3.11, PyTorch 2.6.0+cpu, and Ultralytics 8.4.12 environment
described in the inference report, run these commands from the repository
root on ece020. Choose new output directories on scratch.

    mkdir /scratch/y8p3-baseline
    git archive e46864842b32d87da46aeb8cb0fd6979c3583781 | tar -x -C /scratch/y8p3-baseline
    python tools/yolov8s_weights.py yolov8s.pt /scratch/y8p3.weights
    Y8_PYTHON=python3.11 bash benchmarks/run_yolov8s_p3.sh /scratch/y8p3-run \
        /scratch/y8p3-baseline yolov8s.pt /scratch/y8p3.weights bus.jpg
    python benchmarks/summarize_yolov8s_p3.py /scratch/y8p3-run /scratch/y8p3-report
    Y8_PYTHON=python3.11 bash benchmarks/run_yolov8s_p3_checks.sh /scratch/y8p3-check \
        yolov8s.pt /scratch/y8p3.weights bus.jpg

Both native versions are compiled in the same run with GCC 8.5, -O3,
-march=native, -fno-fast-math, -ffp-contract=off and OpenMP. Each mode
gets three warmups and 15 interleaved timed calls at each image size and
core count. Setup, weight preparation and file I/O are excluded. The
prepared-input comparison uses the same normalized RGB values. PyTorch
uses batch-1 channels-last FP32, Conv–BN fusion, inference mode, oneDNN,
and one inter-op thread. Native libraries use static OpenMP scheduling,
close placement, passive waiting, and one hardware thread per physical
core on the selected socket. The runs record observed native CPU IDs.

The native prepared-input measurements use the same preallocated CHW32
buffer for both libraries. The HWC measurement runs the old packer and
graph consecutively, or runs the P3 graph directly from interleaved RGB.
Standalone pack measures a reused, already-touched destination buffer,
with the first touch recorded separately. Use the standalone pack samples
for conversion cost. The HWC and prepacked samples come from separate
measurement phases, which experience different shared-node load. The profile libraries add
timers separately from steady-state timing. Each observed convolution
has a weight index, PyTorch module path, dimensions, and useful FLOPs.
Three full-graph profiling trials collect all layers and kernel categories.

## Findings before modifications

The repeat reproduced the 640 and 1024 eight-core baselines and the
approximately 0.8-second 2048 eight-core baseline. The prior 2048 two-
and four-core anomaly was not reproduced at the same severity. Fresh
socket-0 medians were 2737.7 ms and 1439.4 ms, versus the previous
4400.6 ms and 2461.0 ms. The independent socket-1 diagnostic measured
2489.0 ms and 1439.0 ms. That diagnostic used five samples and is separate
from the 15-sample paired comparison. PyTorch also varied across repeats.

Socket 0 uses CPUs 0,2,4,6,8,10,12,14, and socket 1 uses the odd CPUs.
The original 2048 socket-1 diagnostic used largely local memory. At two
cores its address-space totals were 309,256 pages on node 1 and 30,747
on node 0. The display includes the model, Python and other mappings.
The user CPU cgroup had no quota or throttling. User-mode perf events in
the socket-1 diagnostic averaged 1.62 GHz at two cores and 1.45 GHz at
four, including benchmark setup and PyTorch. These numbers are not
per-kernel clocks. Other activity is observable on the machine. For
example, during the slow 640 two-core HWC phase CPU 16, the sibling of
worker CPU 0, averaged 63% busy in the sampled intervals, versus 1%
during the prepared-input phase. The two native HWC implementations
both slowed down. The OS disables schedstats run-queue accounting on
this host, so the queued-time column cannot rule out scheduler delays.

The initial 45-convolution profile on socket 1 found that at 640 several
40×40 C2f 3×3 calls reached about 4.2× eight-core scaling. The four large
stride-2 backbone convolutions reached roughly 5.9–6.3×. Equal task
counts do not imply equal work. For a 40×40 128-to-128 stride-1 call,
the original schedule divides 48 equal-count tasks into lots whose
largest spatial footprint is 1.49× the mean. Wide full-height strips
also reload partial outputs between 16-channel passes. With width 18,
an 8-row output strip is about 18 KiB versus 90 KiB at 40 rows. The weights
within one 3×3 half-pass already occupy 18 KiB, so reducing the strip
working set improves L2 locality and reduces cache turnover. It does
not establish that the entire strip fits L1 at all times.

## Changes and ablations

- The 3×3 scheduler caps dense multicore strips at eight output rows. The
  existing six-pixel tile, 16-channel weight passes, accumulation order,
  width partitioning, and single-thread strip height remain in use. The
  packed RGB stem retains its 12-row strips. Under the eight-core screening
  comparison, the shorter dense strips measured 83.57, 202.03 and 802.62 ms
  at 640, 1024 and 2048 versus 84.25, 205.19 and 827.69 ms.
- The parallel RGB packer uses a masked unaligned load of the three valid
  floats and fills the remaining lanes with zeros. It writes complete
  aligned cache lines and gives each worker a contiguous range of pixels.
  Large multicore buffers use streaming stores followed by a fence on each
  worker before the join. Single-core uses cacheable stores. The 2048
  standalone pack screening measured 66.25 ms for the old packer,
  34.01 ms for parallel cacheable stores and 20.90 ms for parallel
  streaming stores at eight cores. The one-core streaming trial took
  83.63 ms and the one-core cacheable trial took 62.44 ms.
- The direct RGB stem uses the same 3×3 computation, packed weights, and
  Taylor SiLU epilogue. Only input addressing differs. It reads contiguous
  HWC at the external boundary and writes layer 0 directly to CHW32. This
  removes the padded input allocation and store and gives each worker
  contiguous output row bands. At 2048, the graph can consume a 48 MiB RGB
  input directly and avoids the 512 MiB packed buffer. The 2048 eight-core
  ablation measured 826.35 ms from direct RGB versus 878.17 ms from the new
  parallel packer followed by the unchanged graph. The direct option is
  exposed as y8_run_rgb in C and by --direct-rgb for the inference CLI.
  Existing callers can continue to use y8_run on a prepacked input.
- The trials also evaluated round-robin static scheduling, two alternative
  splits across rows and channel groups, and compiler specialization for
  fixed strides and input counts. The 640 and 1024 medians for those
  broader variants provided insufficient evidence to retain them.
  Their raw samples are included with the targeted-strip trial data.

The existing fused C2f/SPPF/neck paths and activation arena are retained.
Changing the residual epilogue or keeping one OpenMP team alive across
the entire graph would involve additional kernel interfaces. The empty
region control and residual-add profiles bound their potential payoff
under the measured conditions. They were lower priority than convolution
locality and the explicit RGB conversion. First-touch remains on the
selected socket, where the worker threads can access the same local
memory channels. The short-strip and direct-ingress changes require no
additional workspace inside inference.

The scheduling and ingress revision is 9b13fa8. The accepted configurations
were compiled from the same native source used for that revision. The
reported executable sweep preceded the addition of comments and the final
CLI wiring. The matching benchmark inputs have these SHA-256 values.

| Input | SHA-256 |
|---|---|
| YOLOv8s checkpoint | 1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f77ac9aa78a |
| Exported FP32 weights | 7d79fe21c1d99d19d058bd3ff26bb91d23899a8019077b80e12ed7ee17b2f516 |
| RGB JPEG | c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63 |

The [ablation replay script](../benchmarks/replay_yolov8s_p3_ablation.sh)
applies each saved trial patch to a throwaway copy of the appropriate
source tree and runs paired timing. For example, use the archived starting
tree with the short, cyclic, balanced, and slab variants at eight cores.

    Y8_PYTHON=python3.11 bash benchmarks/replay_yolov8s_p3_ablation.sh \
        /scratch/y8p3-strips /scratch/y8p3-baseline yolov8s.pt \
        /scratch/y8p3.weights bus.jpg 640 8 1,3,5,7,9,11,13,15 \
        short cyclic balanced slab

For the targeted small_tails trial, pass the P3 source tree at 9b13fa8 as
the base. That extra trial stayed flat at 640 on four cores and regressed
at 640 and 1024 on eight cores. The final schedule uses the strip cap.


### Measurement interpretation

The 2048 one-core profile was repeated with the instrumented libraries
interleaved. During the original sequential profile, the P3 profile group
took roughly 8.6 seconds per pass while the paired, uninstrumented median
was 4.67 seconds. The raw file preserves that run. The profile summaries
use the interleaved repeat. The prepared-input latency table still uses
the original 15 paired samples. The 2048 two-core graph slightly exceeds
the earlier-in-the-run FMA control rate. The control and graph reflect
different effective frequencies and contention during their respective
measurement intervals. A few 2048 per-operator scaling ratios exceed
eight even in the repeated profile. Those rows show different effective
single-core conditions across profile runs. Use the paired eight-core
times and the full-graph latency table to judge the optimization.

In the 15-sample sweep, one-core prepared medians increased 0.5% at 640
and 0.7% at 1024 and fell 1.2% at 2048. The serial strip partition is the
same as in the starting implementation. Eight-core prepared latency
improved at 1024 and 2048. The 640 eight-core prepared median increased
0.6%. The stretch latency and 80–90% eight-core useful utilization targets
remain open. Direct RGB was faster than the old pack-plus-inference path
at every reported configuration, with the largest differences amplified
by variable sibling activity on the shared node.

## Results

Median latency in milliseconds from prepacked inputs. The PyTorch column starts from the same RGB values in channels-last layout. Variability, individual observations, and throughput for each case are in the CSVs.

| Side | Cores | Original | P3 | PyTorch | P3 speedup vs 1 core | P3 efficiency | P3 GFLOP/s | P3 / measured FMA rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 1 | 468.97 | 471.36 | 500.78 | 1.00× | 100.0% | 42.3 | 94.9% |
| 640 | 2 | 241.37 | 245.34 | 260.57 | 1.92× | 96.1% | 81.2 | 91.5% |
| 640 | 4 | 136.32 | 135.63 | 157.78 | 3.48× | 86.9% | 146.9 | 82.9% |
| 640 | 8 | 84.17 | 84.67 | 102.74 | 5.57× | 69.6% | 235.3 | 66.9% |
| 1024 | 1 | 1202.83 | 1211.85 | 1265.98 | 1.00× | 100.0% | 42.4 | 95.2% |
| 1024 | 2 | 640.21 | 622.11 | 640.41 | 1.95× | 97.4% | 82.6 | 93.0% |
| 1024 | 4 | 354.64 | 348.04 | 376.62 | 3.48× | 87.0% | 147.6 | 83.3% |
| 1024 | 8 | 203.18 | 201.48 | 217.43 | 6.01× | 75.2% | 255.0 | 72.5% |
| 2048 | 1 | 4723.05 | 4666.54 | 4739.16 | 1.00× | 100.0% | 44.3 | 99.5% |
| 2048 | 2 | 2395.47 | 2299.38 | 2393.84 | 2.03× | 101.5% | 89.9 | 101.3% |
| 2048 | 4 | 1432.66 | 1389.45 | 1470.43 | 3.36× | 84.0% | 148.8 | 83.9% |
| 2048 | 8 | 819.11 | 799.60 | 868.55 | 5.84× | 73.0% | 258.5 | 73.5% |

Median RGB packing and latency in milliseconds from HWC RGB. The direct path performs no separate packing.

| Side | Cores | Original pack | Parallel/SIMD pack | Original HWC→features | P3 direct HWC→features |
|---:|---:|---:|---:|---:|---:|
| 640 | 1 | 6.72 | 6.08 | 478.61 | 455.75 |
| 640 | 2 | 6.75 | 4.20 | 444.94 | 418.65 |
| 640 | 4 | 6.78 | 2.24 | 160.69 | 149.32 |
| 640 | 8 | 9.75 | 1.95 | 93.84 | 82.73 |
| 1024 | 1 | 16.17 | 15.25 | 1227.41 | 1214.79 |
| 1024 | 2 | 17.16 | 10.75 | 1064.03 | 643.66 |
| 1024 | 4 | 25.63 | 5.74 | 365.28 | 342.59 |
| 1024 | 8 | 15.24 | 4.77 | 205.47 | 180.60 |
| 2048 | 1 | 62.27 | 60.20 | 4675.90 | 4576.64 |
| 2048 | 2 | 62.12 | 41.55 | 2434.30 | 2283.03 |
| 2048 | 4 | 62.97 | 21.73 | 1495.45 | 1368.49 |
| 2048 | 8 | 61.17 | 20.72 | 877.15 | 777.10 |

The measured register-only FP32 FMA rates at one, two, four, and eight cores were 44.5, 88.8, 177.3, 351.6 GFLOP/s. The eight-to-one ratio was 7.89× in this control. The prior 6.82× ratio had a higher single-core control reading. The CPU can issue one 16-lane FP32 AVX-512 FMA per cycle, or 32 FLOPs per core-cycle. Observed 1.4 GHz AVX-512 operation implies about 44.8 GFLOP/s per active core. The controls are empirical references under the machine load at measurement time. Convolution throughput here counts valid logical MACs and divides by the full graph latency. [Intel Xeon Silver 4208 specifications](https://www.intel.com/content/www/us/en/products/sku/193390/intel-xeon-silver-4208-processor-11m-cache-2-10-ghz/specifications.html)

- At 640, eight-core prepared latency changed from 84.17 to 84.67 ms (+0.6% latency), versus 102.74 ms for PyTorch. Direct RGB at eight cores took 82.73 ms.
- At 1024, eight-core prepared latency changed from 203.18 to 201.48 ms (-0.8% latency), versus 217.43 ms for PyTorch. Direct RGB at eight cores took 180.60 ms.
- At 2048, eight-core prepared latency changed from 819.11 to 799.60 ms (-2.4% latency), versus 868.55 ms for PyTorch. Direct RGB at eight cores took 777.10 ms.

## Operator scaling and remaining limits

| Side | Conv module | Original 8-core ms | P3 8-core ms | P3 speedup vs 1 core |
|---:|---|---:|---:|---:|
| 640 | 1 | 3.443 | 3.449 | 6.52× |
| 640 | 6.m.0.cv1 | 2.097 | 2.101 | 4.48× |
| 640 | 15.cv1 | 2.303 | 2.246 | 5.83× |
| 1024 | 5 | 7.860 | 7.813 | 6.99× |
| 1024 | 6.m.1.cv2 | 4.154 | 4.142 | 6.03× |
| 1024 | 21.m.0.cv2 | 3.571 | 3.548 | 6.45× |
| 2048 | 0 | 34.997 | 34.106 | 4.17× |
| 2048 | 1 | 41.811 | 38.821 | 12.88× |
| 2048 | 6.m.0.cv1 | 18.214 | 16.954 | 5.82× |
| 2048 | 7 | 35.675 | 33.725 | 8.13× |
| 2048 | 15.cv1 | 24.078 | 24.099 | 6.50× |

At 2048 and eight cores, profiled fused convolution takes 775.28 ms and residual add takes 7.56 ms. The empty OpenMP region control was 16.50 microseconds. Applying that cost to all 58 graph calls gives 0.96 ms, an order-of-magnitude control for team management. Real barriers also wait for the longest worker. The measured cost puts persistent teams and new dispatch interfaces behind convolution tiling in priority.

Temporal DRAM copy was 27.9 GB/s with four cores and 27.8 GB/s with eight. At eight cores, the parallel 2048 pack moved an estimated 28.3 logical GB/s from its HWC source to the padded destination. Streaming and the copy control have different write traffic. Direct RGB avoids this bandwidth demand entirely. For the convolution-dominated path, the measured arithmetic headroom and the per-call profile point toward further improvements in partial-output locality and cache traffic. Test those on an otherwise idle socket before revising the microkernels.

## Verification

The inference suite passed 1200 full-tensor comparisons with pretrained weights. It checked all 22 intermediate outputs and the retained P3/P4/P5 tensors for both ingress paths, both graph fusion settings, all target sizes, and all four team sizes. The fused PyTorch timing path also passed 264 full-layer checks, with its OpenMP team bound to the expected physical CPUs. The CLI exported bitwise-identical P3/P4/P5 files for both ingress forms at 640. Tensor hashes matched across ingress, thread counts, and graph fusion modes. The largest absolute error was 0.00324535, the largest normalized RMSE 0.000186997, and the lowest cosine similarity 0.999999984. The original acceptance thresholds were preserved.

The 648 existing individual-kernel checks and the RGB guard-page and bitwise tests passed. AddressSanitizer and UBSan covered the kernel edge tests, RGB packing, and both ingress forms of the 640 and 2048 graphs. OpenMP-aware ThreadSanitizer with LLVM Archer covered a 128×128 graph at eight threads for both ingress forms.

## Raw data

- [results.csv](yolov8s_p3/results.csv)
- [profiles.csv](yolov8s_p3/profiles.csv)
- [raw_samples.csv](yolov8s_p3/raw_samples.csv)
- [controls.csv](yolov8s_p3/controls.csv)
- [teams.csv](yolov8s_p3/teams.csv)
- [ablation_samples.csv](yolov8s_p3/ablation_samples.csv)
- [original_samples.csv](yolov8s_p3/original_samples.csv)
- [original_conv_profiles.csv](yolov8s_p3/original_conv_profiles.csv)
- [accuracy.csv](yolov8s_p3/accuracy.csv)
- [fused_reference.csv](yolov8s_p3/fused_reference.csv)
- [host.csv](yolov8s_p3/host.csv)
- [numa_repeat.csv](yolov8s_p3/numa_repeat.csv)
- [perf_numa.csv](yolov8s_p3/perf_numa.csv)
- [numa_and_frequency.csv](yolov8s_p3/numa_and_frequency.csv)
- [repeat_profile.csv](yolov8s_p3/repeat_profile.csv)
