# YOLOv8s P0 verification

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

## Native verification on ece020

The December 4, 2026 run used source archive commit
`16f79b0fa2dea152305a60fb86da1c2b63b4c446` in
`/scratch/zihengli-yolov8s-p0.lCDqZQ`. The host reported an Intel Xeon Silver
4208 with AVX-512F. GCC 8.5.0 compiled the optimized binaries using
`-std=c11 -march=native -O3 -mavx2 -mfma -mavx512f -fno-fast-math -ffp-contract=off`.
The reference used Python 3.11.13, PyTorch 2.6.0+cpu, Ultralytics 8.4.12, and
NumPy 2.4.6. The checkpoint SHA-256 matches the value above.

| Native check | Result |
| --- | --- |
| Build and C correctness | `make all kernels` and `make check-p0` passed. |
| Memory and chunk regressions | `make check-memory` and `make check-chunk` passed. |
| ASan and UBSan | All four sanitizer binaries passed with Clang 20.1.8 and GNU assembler. |
| Raw convolution | 75 shapes passed at 640, 1024, and 2048. Worst absolute error was `1.0252e-5`. |
| Prepared checkpoint Conv | 15 comparisons passed. Worst absolute error was `1.2207e-4`. |
| SiLU and maxpool | 15 activation comparisons passed with worst absolute error `7.63e-6`. All nine maxpool stages matched PyTorch exactly. |

All native PyTorch comparisons had zero tolerance violations and zero
nonfinite outputs. The harness checked all 45 checkpoint input shapes at
640 and rejected malformed manifests and truncated parameter data. The native
C/reference runs used CPU 8 and CPU 11, respectively, with their SMT siblings
measured at 0.50% and 0.00% utilization when selected.

The GCC sanitizer linker lacked `libasan.so.5.0.0`. Clang's integrated
assembler rejected the existing batchnorm assembly syntax. The passing
sanitizer command used GNU assembler without source changes.

```sh
make all kernels CC=gcc
taskset -c 8 make check-p0 check-memory check-chunk MEMORY_CPU=8 CHUNK_CPU=8
make check-p0-sanitize CC='clang -fno-integrated-as'
taskset -c 11 /path/to/venv/bin/python tests/yolov8s_p0_reference.py \
  --checkpoint /path/to/yolov8s.pt --out /path/to/new-archive \
  --library kernels/libfastkernels.so --all-shapes --sizes 640 1024 2048
for size in 640 1024 2048; do
  for run in 1 2 3; do
    taskset -c 14 ./benchmark.x "$size" > "benchmark-$size-run$run.csv"
  done
done
```

### Native timing

All nine benchmark processes ran on logical CPU 14. The selection sample
measured 0.50% activity on CPU 14 and 0.00% on SMT sibling 30. Each process
used two warmups and seven timed calls per workload. The table gives the
median of the three process medians and the full range across the 21 calls.
Setup is the median of three setup measurements. Core cycles came from
`PERF_COUNT_HW_CPU_CYCLES` for all 72 workload/process pairs.

| Image | Workload | Raw ms (range) | Prepared ms (range) | Setup ms | FP32 FLOPs/core cycle |
| ---: | --- | ---: | ---: | ---: | ---: |
| 640 | RGB stem | 21.0927 (18.2063–23.9837) | 25.8808 (24.1315–29.5703) | 14.6333 | 5.55 |
| 640 | P2 C2f first Conv | 4.0416 (3.8182–4.9482) | 7.0200 (6.4867–8.2143) | 6.2023 | 30.58 |
| 640 | P3 C2f first Conv | 4.0254 (3.7136–4.5934) | 5.3749 (5.0511–5.6939) | 2.1374 | 31.55 |
| 640 | P3 bottleneck | 9.6058 (8.3214–10.9051) | 10.8241 (9.3803–12.2094) | 1.1852 | 31.58 |
| 640 | P3 downsample | 19.6463 (17.8255–22.9493) | 21.0421 (19.9630–24.8611) | 6.5868 | 30.24 |
| 640 | P4 bottleneck | 10.5051 (8.5198–11.3898) | 11.0095 (8.9509–11.4472) | 1.2753 | 32.12 |
| 640 | SPPF final Conv | 8.6836 (7.5874–10.0618) | 9.0232 (8.3164–10.6564) | 3.4595 | 30.99 |
| 640 | Neck layer 12 first Conv | 12.9487 (11.4695–15.2749) | 14.1649 (12.4417–16.1538) | 3.6429 | 30.91 |
| 1024 | RGB stem | 51.8933 (49.6746–59.4889) | 67.1593 (64.2721–75.2976) | 37.4620 | 5.40 |
| 1024 | P2 C2f first Conv | 11.0987 (10.3150–12.5167) | 18.9035 (16.9642–20.9412) | 14.0268 | 30.68 |
| 1024 | P3 C2f first Conv | 11.2547 (10.3374–13.3191) | 14.9171 (14.2011–17.1881) | 7.6731 | 29.64 |
| 1024 | P3 bottleneck | 24.5012 (22.6860–28.4999) | 26.0709 (24.3043–30.4068) | 3.2342 | 30.75 |
| 1024 | P3 downsample | 49.8673 (48.1603–59.0713) | 54.6446 (52.4024–63.6065) | 14.8137 | 29.59 |
| 1024 | P4 bottleneck | 23.3857 (21.4925–26.6005) | 24.1687 (23.5745–28.7327) | 2.0666 | 31.79 |
| 1024 | SPPF final Conv | 22.7376 (20.0571–25.5131) | 22.6410 (21.5186–26.5499) | 4.7793 | 30.42 |
| 1024 | Neck layer 12 first Conv | 51.2630 (45.5790–55.4922) | 53.5837 (48.8336–59.1168) | 9.7470 | 19.85 |
| 2048 | RGB stem | 217.2203 (200.6677–238.3189) | 261.7357 (251.5583–305.2999) | 140.5242 | 5.18 |
| 2048 | P2 C2f first Conv | 41.6275 (39.5354–50.2196) | 69.2591 (67.8837–81.7180) | 56.4870 | 30.54 |
| 2048 | P3 C2f first Conv | 44.4447 (39.7348–50.9845) | 57.4375 (54.1719–67.4787) | 27.5454 | 30.42 |
| 2048 | P3 bottleneck | 95.7061 (91.1665–106.7301) | 99.1021 (96.1697–112.2690) | 15.8136 | 30.05 |
| 2048 | P3 downsample | 198.1046 (185.2817–222.5013) | 211.5820 (197.4179–230.5342) | 58.7109 | 30.06 |
| 2048 | P4 bottleneck | 89.8821 (87.6840–103.2964) | 96.5191 (91.2552–104.3232) | 8.0588 | 31.22 |
| 2048 | SPPF final Conv | 128.0546 (122.9690–137.7339) | 128.1843 (124.4760–140.3468) | 16.4952 | 20.07 |
| 2048 | Neck layer 12 first Conv | 218.6231 (212.9061–225.6697) | 226.7386 (218.5902–234.7653) | 43.0081 | 17.57 |

The raw cycle rate uses logical channel counts and includes nominal padding
taps. The RGB stem uses 16 physical input lanes for three logical channels.
The 640 P4 bottleneck measured 32.12 nominal FLOPs per core cycle. Counting
only in-bounds taps for that case gives about 31.06. The timing rows measure
individual workloads. The repeat run below includes the stock comparison.

The native logs are retained locally under
`build/p0/ece020-runs/results-16f79b0`. The results archive SHA-256 is
`d11e8e3c627ae57004df6edd2d7bd4b40f38239b51120b637955b1505ff0c895`.

## Repeat run and stock comparison on ece020

The second December 4, 2026 run built P0 snapshot
`0302f5b71e7cfe6f9a21cc5a18530d9748085aaa` in
`/scratch/zihengli-yolov8s-p0-rerun.0TdXbb`. It used the same Xeon Silver 4208,
GCC 8.5.0, optimization flags, checkpoint, Python 3.11.13, PyTorch 2.6.0+cpu,
Ultralytics 8.4.12, and NumPy 2.4.6. The fresh build passed `check-p0`,
`check-memory`, `check-chunk`, and `check-p0-sanitize` with Clang 20.1.8
and GNU assembler for the sanitizer run. Correctness ran on logical CPU 6,
with SMT sibling 22 idle in the selection sample.

| Reference check | Full tensor cases | Worst absolute error | Worst relative error |
| --- | ---: | ---: | ---: |
| P0 raw convolution | 75 | `1.0252e-5` | `1.49143e-1` |
| P0 prepared checkpoint Conv | 15 | `1.2207e-4` | `1.45266e-1` |
| P0 SiLU | 15 | `7.62939e-6` | `3.47132e-6` |
| P0 maxpool | 9 | 0 | 0 |
| Stock 3×3 raw convolution | 33 | `1.19209e-5` | `1.03085e-1` |
| Stock 3×3 through the P0 prepared wrapper | 6 | `1.06812e-4` | `2.12067e-1` |

All checks had zero tolerance violations and zero nonfinite outputs. The
stock control used the 3×3 6×32 function from `include/conv2D_newest.h` at
`619e7c0` with the same P0 input packing, weight packing, and benchmark
harness. The stock 3×3 control passed ASan and UBSan on small cases, then
passed the PyTorch sweep for all 33 eligible raw shapes before timing.
Stock 1×1 timings are N/A because the original loop can form a pointer
beyond the input allocation after the final input block of a spatial tile.

P0 and stock timings were interleaved on logical CPU 13. The selection
sample showed 0.00% activity on both CPU 13 and SMT sibling 29. Every
size and variant ran in three separate processes. Each workload used two
warmups and seven timed calls per process. Medians are medians of the three
process medians, with ranges across all 21 calls. Setup is measured separately.
Raw rates use the same nominal padding convention above. Hardware core
counters were available for all 72 P0 and 36 stock workload/process pairs.

| Image | Workload | P0 raw ms (range) | P0 prepared ms (range) | P0 setup ms | P0 raw FLOPs/core cycle | Stock raw ms (range) | Stock/P0 raw time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | RGB stem | 18.71 (17.57–22.92) | 24.16 (22.92–26.76) | 15.03 | 5.53 | 18.06 (17.28–20.43) | 0.97× |
| 640 | P2 C2f first Conv | 3.81 (3.78–4.84) | 6.42 (6.36–8.18) | 5.63 | 30.81 | N/A | N/A |
| 640 | P3 C2f first Conv | 3.72 (3.69–4.21) | 5.20 (5.02–5.61) | 2.08 | 31.66 | N/A | N/A |
| 640 | P3 bottleneck | 8.45 (8.29–10.69) | 9.14 (9.07–11.62) | 1.18 | 31.65 | 8.76 (8.59–11.02) | 1.04× |
| 640 | P3 downsample | 17.24 (16.83–17.95) | 18.91 (18.29–20.72) | 6.12 | 31.25 | 17.86 (17.27–22.30) | 1.04× |
| 640 | P4 bottleneck | 8.36 (8.17–9.35) | 8.81 (8.57–10.26) | 1.29 | 31.63 | 8.62 (8.40–10.84) | 1.03× |
| 640 | SPPF final Conv | 7.75 (7.51–8.49) | 8.09 (7.92–8.66) | 2.99 | 30.58 | N/A | N/A |
| 640 | Neck layer 12 first Conv | 11.54 (11.27–14.28) | 12.24 (12.03–15.44) | 3.80 | 31.17 | N/A | N/A |
| 1024 | RGB stem | 47.76 (46.45–56.80) | 63.61 (60.25–66.66) | 35.75 | 5.43 | 45.99 (44.48–51.98) | 0.96× |
| 1024 | P2 C2f first Conv | 9.97 (9.76–12.57) | 17.22 (16.60–20.19) | 13.73 | 30.63 | N/A | N/A |
| 1024 | P3 C2f first Conv | 10.26 (9.75–12.69) | 13.55 (13.07–16.89) | 7.38 | 30.80 | N/A | N/A |
| 1024 | P3 bottleneck | 21.96 (21.32–23.58) | 24.00 (23.27–25.29) | 2.69 | 31.61 | 22.81 (21.87–28.33) | 1.04× |
| 1024 | P3 downsample | 46.94 (45.63–51.24) | 50.14 (48.65–58.16) | 13.90 | 29.76 | 45.82 (45.18–55.32) | 0.98× |
| 1024 | P4 bottleneck | 22.24 (21.67–28.10) | 22.83 (22.03–28.74) | 1.82 | 30.90 | 22.48 (21.92–23.73) | 1.01× |
| 1024 | SPPF final Conv | 20.14 (19.75–24.95) | 21.34 (20.68–24.69) | 4.43 | 30.32 | N/A | N/A |
| 1024 | Neck layer 12 first Conv | 42.33 (41.55–50.44) | 42.60 (40.92–50.29) | 8.15 | 21.74 | N/A | N/A |
| 2048 | RGB stem | 199.45 (194.61–207.88) | 259.88 (251.72–265.52) | 136.31 | 5.32 | 182.22 (179.89–195.86) | 0.91× |
| 2048 | P2 C2f first Conv | 40.76 (39.50–46.70) | 68.51 (67.32–77.31) | 53.22 | 30.52 | N/A | N/A |
| 2048 | P3 C2f first Conv | 40.44 (39.91–49.64) | 54.52 (53.95–59.09) | 26.79 | 30.34 | N/A | N/A |
| 2048 | P3 bottleneck | 91.91 (88.39–104.81) | 97.61 (94.84–110.50) | 13.76 | 30.31 | 89.95 (88.87–113.67) | 0.98× |
| 2048 | P3 downsample | 186.18 (183.45–198.18) | 200.11 (197.49–214.82) | 54.01 | 30.02 | 187.18 (182.66–225.79) | 1.01× |
| 2048 | P4 bottleneck | 89.59 (87.81–100.73) | 92.84 (91.61–101.98) | 7.96 | 31.21 | 90.32 (89.09–96.75) | 1.01× |
| 2048 | SPPF final Conv | 123.94 (121.34–133.36) | 126.15 (125.43–138.15) | 15.72 | 19.92 | N/A | N/A |
| 2048 | Neck layer 12 first Conv | 211.94 (209.91–216.38) | 220.00 (216.09–228.51) | 40.72 | 17.46 | N/A | N/A |

The stock/P0 ratio divides the stock raw median by the P0 raw median.
At 2048, the P0 raw RGB stem was about 9.5% slower than stock. The other
measured 3×3 medians were within about 5% of stock, with overlapping trial
ranges. No further optimization changes were made in this run.

The repeat logs, runner scripts, and checkpoint provenance are retained
under `build/p0/ece020-rerun/results-0302f5b`. The results archive SHA-256 is
`7372087d856eb311058061b5e60e0ddf74baf15a868fc6119a9407c09ef95570`.
