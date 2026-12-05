# Multithreaded maxpool tile benchmark

The existing single-thread benchmark times one AVX-512 5x5 maxpool tile.
`benchmarks/bench_maxpool_threaded.c` extends this as a throughput test by
running independent tiles on each OpenMP worker. It does **not** make the
public `fast_maxpool2d` API multithreaded; that API remains serial.

Each tile produces 25 outputs across 16 lanes and reduces 25 inputs per
output: `25 * 16 * 24 = 9600` comparison-equivalents. Efficiency is measured
against the existing one-`vmaxps`-per-cycle ceiling of 16
comparison-equivalents/core-cycle. Linux core-cycle counters are summed across
the OpenMP workers. The benchmark uses passive OpenMP waiting to avoid
counting worker spin while the team is between samples.

## Results

Intel Xeon Silver 4208, GCC 8.5, AVX-512, one socket, pinned to physical CPUs
`1,3,5,7,9,11,13,15`. Each worker ran 10,000 tile calls per sample; results
are medians across three separate process runs. Efficiency is the median
per-core rate divided by 16 comparisons/core-cycle.

| Threads | Comparison-equivalents/core-cycle | Per-core efficiency | Aggregate Gcomparison-equivalents/s | Throughput speedup |
|---:|---:|---:|---:|---:|
| 1 | 15.31 | 95.70% | 21.27 | 1.00x |
| 2 | 15.32 | 95.77% | 42.36 | 1.99x |
| 4 | 15.31 | 95.67% | 84.22 | 3.96x |
| 8 | 15.30 | 95.60% | 168.12* | 7.90x* |

`*` One of the three 8-thread runs measured 107.18 Gcomparison-equivalents/s;
the other two measured 168.12 and 168.13. Core-cycle efficiency stayed within
95.30–95.63%, suggesting the outlier was scheduling or placement noise rather
than a change in the tile's execution efficiency. Initial runs pinned to
CPUs `0,2,4,6` also showed substantial throughput interference, so use the
listed CPU affinity when comparing rates.

## Reproduce

```sh
make benchmark-maxpool MAXPOOL_THREADS=1 MAXPOOL_CPUS=1 MAXPOOL_REPEATS=10000
make benchmark-maxpool MAXPOOL_THREADS=8 \
  MAXPOOL_CPUS=1,3,5,7,9,11,13,15 MAXPOOL_REPEATS=10000
```

The target pins threads, disables dynamic team sizing, and sets
`OMP_WAIT_POLICY=PASSIVE`. The benchmark validates all outputs of one tile
against a scalar reference before timing.
