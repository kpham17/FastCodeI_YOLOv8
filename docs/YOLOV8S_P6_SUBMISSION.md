# YOLOv8s P6 submission

The submission keeps the validated P5 inference path. It uses pretrained
YOLOv8s in FP32 at batch size 1, with a native CHW32 backbone and neck
(layers 0–21) and the original PyTorch detection head. The standard
PyTorch model remains available as the full-image reference.

## Cleanup

- The default Make target builds the YOLOv8s shared library, its API test,
  and the CHW32 kernel suite. Native source, detector source, compiler flags,
  and PyTorch reference source match P5. The original SiLU approximation,
  fusions, RGB ingress, zero-copy views, activation reuse, and OpenMP
  scheduling are preserved.
- Removed the inactive NHWC convolution and channel-split experiments, the
  standalone CHW16 BatchNorm and pool comparators, the superseded memory
  kernel implementations, their targets and tests, and the isolated
  timing/debug tools tied to those implementations. The production residual
  helper, shared max-pool primitives, and production interfaces remain.
- Preserved the CHW32 tests, including the dense/sparse tensor oracles, the
  32×32 pool boundary case using the CHW32 implementation, and threaded RGB
  checks. The existing guarded residual-add tests also cover scalar fallback,
  unaligned storage, aliasing, C++ linkage, and ASan/UBSan.
- Moved the rejected P3 patches and legacy writeups to the P5 archive.
  The P3 replay script reads the patches from the pinned revision.
  The three P4 patch fixtures linked by the P4 report remain available.
  The performance reports, measured data, and final figures remain in place.
- The README documents a clean build, the pinned Python packages, checkpoint
  export, both detectors, and the test and benchmark commands. Build
  products, Python caches, local models, and ad hoc results are ignored.

## Historical experiments

Use a full Git clone for historical benchmarks. Check out the original P5
tree in a separate detached worktree to reproduce its legacy commands,
including the original CHW32 kernel comparison and the standalone NHWC
sanitizer command recorded in the P5 report.

```sh
git worktree add --detach ../yolov8s-p5-archive archive/yolov8s-p5
```

| Archive tag | Preserved revision |
| --- | --- |
| `archive/yolov8s-p5` | Validated P5 tree at `325aded56dc5b0e12eb7fbbb7dafaa642aa2fee6` |
| `archive/yolov8s-inference-baseline` | Early CHW32 implementation at `e46864842b32d87da46aeb8cb0fd6979c3583781` |
| `archive/yolov8s-chw32-experiments` | Experimental CHW32 branch at `0609f08` |
| `archive/yolov8s-chw16-experiments` | Frozen experimental CHW16 branch at `e23402d` |

Pinned P3 and P4 revisions remain ancestors of the submission. The
[CHW32 performance data](chw32_performance.md), [P3 report](YOLOV8S_P3_REPORT.md),
[P4 report](YOLOV8S_P4_REPORT.md), and [P5 report](YOLOV8S_P5_FINAL_REPORT.md)
index the original kernel timings, ceilings, fusion and scaling experiments,
correctness and sanitizer logs, PyTorch measurements, and final figures.

## Validation on ece020

GCC 8.5, Clang 20, and the pinned Python 3.11 packages were used.
The test suite passed 648 CHW32 workload cases, 2,400 native tensor
comparisons, and 264 fused PyTorch layer comparisons. The residual-add
test passed 49 cases in each of the native, portable, and ASan/UBSan
builds. The API lifecycle, CHW32 edge, guard-page, RGB, and graph
ASan/UBSan tests passed. The graph also passed TSan with LLVM Archer for
packed and direct RGB input.

The detector matched the PyTorch reference in all 48 cases at 640, 1024,
and 2048 with 1, 2, 4, and 8 physical cores. All 480 tensor checks and 36
cross-thread detection checks met the P5 thresholds. Across matched boxes,
minimum IoU was 0.999956 and maximum coordinate error was 0.0081 pixels.
The largest normalized tensor error was 0.5484 against a limit of 1.0.

Both README detector commands ran from a clean source export and produced
five detections for the 640-pixel bus image. The four downloaded assets
and weight export matched the P5 digests. The retained plotter regenerated
all ten figures in both PNG and PDF.

- [Native and sanitizer log](yolov8s_p6/native-preflight.log.gz)
- [Detection pass log](yolov8s_p6/detector-preflight.log.gz)
- [Detection comparisons](yolov8s_p6/detections.json)
- [Tensor comparisons](yolov8s_p6/detection-tensors.csv)
- [Thread consistency](yolov8s_p6/thread-consistency.json)
- [Input digests](yolov8s_p6/inputs.sha256)

## Performance check

The P5 and submission shared libraries were byte-identical. Both builds
used the P5 compiler flags and the same model and input files. The 640-by-640
eight-core end-to-end control alternated the two libraries in the P5
harness on socket 0. Its 15 warm-cache trials per build gave medians of
124.86 ms for P5 and 126.47 ms for the submission, with a median paired
difference of +0.76%. That difference measures run-to-run variation for
the same native binary and detector code.

[End-to-end samples](yolov8s_p6/end-to-end-samples.csv)

The native check interleaved 15 pairs per ingress at each resolution and
thread count on socket 1. Across all 24 cells, median paired latency
differences ranged from −1.88% to +0.41%. Eight-core medians follow.

| Resolution | P5 packed | Submission packed | P5 direct RGB | Submission direct RGB |
| --- | ---: | ---: | ---: | ---: |
| 640 | 76.80 ms | 77.00 ms | 75.17 ms | 74.83 ms |
| 1024 | 196.36 ms | 195.59 ms | 188.61 ms | 189.14 ms |
| 2048 | 787.57 ms | 789.52 ms | 705.48 ms | 708.46 ms |

The host was shared. The interleaved pairs compare the builds under the same
placement and host conditions. Absolute latencies will vary by host load
and CPU frequency.

- [24-cell timing summary](yolov8s_p6/summary.csv)
- [360 matched native pairs](yolov8s_p6/paired.csv)
- [Raw timing samples](yolov8s_p6/raw-timing-samples.csv.gz)
- [Host utilization and frequency](yolov8s_p6/host.csv.gz)
- [Native library checksums](yolov8s_p6/libraries.sha256)

## Branch integration

The previous GitHub `main` is an ancestor of this submission, so
integration uses a fast-forward. The archive tags preserve the divergent
CHW16 and CHW32 experiment commits and the early inference baseline.
These archives cover the retirement of `codex/yolov8s-inference`,
`e2e_chw32`, `e2e_exp`, and `final_kernel`. The pre-existing
`old_copy` ref points to an ancestor already in `main` and was outside
the specified retirement list.
