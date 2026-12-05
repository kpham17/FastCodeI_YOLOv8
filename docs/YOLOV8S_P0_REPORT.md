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
individual workloads. The legacy kernel comparison remains N/A because the
old path was outside the verified benchmark suite.

The native logs are retained locally under
`build/p0/ece020-runs/results-16f79b0`. The results archive SHA-256 is
`d11e8e3c627ae57004df6edd2d7bd4b40f38239b51120b637955b1505ff0c895`.
