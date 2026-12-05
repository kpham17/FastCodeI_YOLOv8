# Fused conv + batchnorm: per-core efficiency

No fused-specific benchmark existed, so
`benchmarks/bench_fused_conv_bn.c` was added for
`conv_1x1_bn_stride1_chwc_yolov8l_flat_6x32_omp` and `conv_3x3_bn`.

## Results

Efficiency is useful FLOPs divided by aggregate worker core cycles, normalized
to **32 FLOPs/core-cycle** (one 512-bit FP32 FMA per cycle). Counters are
collected per OpenMP thread and summed.

Measured on an Intel Xeon Silver 4208 with GCC 8.5, AVX-512, `80x80`,
`Cin=Cout=128` (3x3 stride 1), two warmups, and 21 timed calls. Threads were
pinned to distinct physical cores on one socket.

| Kernel | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|---:|
| 1x1 + BN | **97.98%** | 95.06% | 91.52% | 86.84% |
| 3x3 + BN | **97.18%** | 97.29% | 95.80% | 45.58% |

The 8-thread 3x3 result is notably lower; rerun on an idle machine before
attributing the drop to the kernel or scheduler. Three repeat runs confirmed
the result with `OMP_WAIT_POLICY` unset: **44.6–45.5%**, at **9.70–9.83 ms**.
With `OMP_WAIT_POLICY=PASSIVE`, three runs measured **92.9–94.5%** at
**9.70–10.12 ms**. Passive waiters sleep, so their cycles are absent from this
active-cycle denominator; the efficiency jump is mostly barrier-spin
accounting, not a comparable throughput gain.

The actual 8-thread throughput was only **184–191 GFLOP/s**, versus
**173 GFLOP/s** at 4 threads. The source creates 12 tasks
(`4 output-channel pairs * 3 width strips`); at 8 threads, four workers receive
two tasks and four receive one, then all meet at an implicit barrier. This
limited, uneven task distribution is a likely scaling bottleneck. The passive
wait result confirms that spinning explains much of the low cycle-efficiency
number, but not the weak 4-to-8-thread throughput scaling.

## Reproduce

```sh
make benchmark-fused FUSED_THREADS=1 FUSED_CPUS=0 FUSED_REPEATS=21
OMP_PROC_BIND=true OMP_PLACES=cores OMP_DYNAMIC=false \
  taskset -c 0,2,4,6,8,10,12,14 \
  ./benchmark_fused_conv_bn.x 8 21 both
OMP_PROC_BIND=true OMP_PLACES=cores OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE \
  taskset -c 0,2,4,6,8,10,12,14 \
  ./benchmark_fused_conv_bn.x 8 21 3x3
```
