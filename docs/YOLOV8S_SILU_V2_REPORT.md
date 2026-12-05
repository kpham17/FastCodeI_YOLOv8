# YOLOv8s SiLU v2 restoration experiment

The P1 SiLU remains the default because guarded v2 exceeded the existing standalone PyTorch tolerance. The stock and guarded variants remain reproducible as benchmark overlays. The experiment changed only the SiLU implementation in each overlay, and the production kernels are unchanged.

## Variants and setup

- **Current P1** uses the implementation from `d73597a`.
- **Stock v2** uses the byte-exact `include/silu_v2.h` from `619e7c051043df354cd17e9f8d097f4df1cdd82e`, Git blob `1586398c66b3af8fe9574e356ad9718ced7fef69`. An adapter exposes it through the P1 SiLU ABI and retains its alignment and count preconditions.
- **Guarded v2** keeps the eight-vector, 64-element bulk body, Taylor polynomial, and AVX-512VL YMM reciprocal sites. It reuses the Phase 2 exponent guard, uses unaligned input loads, corrects the range-reduction coefficient in the remainder vectors, and handles the final zero to seven elements with a scalar tail.

All measured builds used GCC 8.5.0 on ece020's Intel Xeon Silver 4208, pinned to logical CPU 7 with one thread. The shared flags were `-O3 -std=c11 -march=native -mavx2 -mfma -mavx512f -mavx512vl -fno-fast-math -ffp-contract=off`. Each resolution used the official `yolov8s.pt` checkpoint and resized `bus.jpg`. PyTorch 2.6.0+cpu supplied the references and 45 preactivation tensors per size, captured immediately after batch normalization. Standalone totals sum per-tensor medians from seven timed trials after two warmups. Whole-pipeline medians cover five in-memory `P1_DIRECT` forwards after two warmups, from prepacked input to the three feature outputs at layers 15, 18, and 21.

## Results on ece020

The standalone gate was `abs(error) <= 2e-6 + 6e-7 * abs(reference)`. Each table uses the same size and variant order.

| Input | Variant | Elements over tolerance | Max absolute error | SiLU total, ms | FP32 elements per core cycle | Pipeline median, ms | Pipeline outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 640×640 | Current P1 | 0 / 22,937,600 | 3.81e-6 | 20.880 | 0.463 | 498.810 | Pass |
| 640×640 | Stock v2 | 13,201,891 / 22,937,600 | 5.05e-4 | 12.100 | 0.834 | 476.492 | Pass |
| 640×640 | Guarded v2 | 13,201,891 / 22,937,600 | 5.05e-4 | 13.261 | 0.733 | 475.588 | Pass |
| 1024×1024 | Current P1 | 0 / 58,720,256 | 3.81e-6 | 68.664 | 0.347 | 1296.362 | Pass |
| 1024×1024 | Stock v2 | 33,765,066 / 58,720,256 | 95.1725 | 40.169 | 0.627 | 1184.027 | Fail |
| 1024×1024 | Guarded v2 | 33,765,063 / 58,720,256 | 5.05e-4 | 42.919 | 0.582 | 1262.973 | Pass |
| 2048×2048 | Current P1 | 0 / 234,881,024 | 3.81e-6 | 252.072 | 0.368 | 5266.408 | Pass |
| 2048×2048 | Stock v2 | 135,416,985 / 234,881,024 | 5.05e-4 | 175.247 | 0.551 | 5048.702 | Pass |
| 2048×2048 | Guarded v2 | 135,416,985 / 234,881,024 | 5.05e-4 | 181.921 | 0.530 | 5302.777 | Pass |

Guarded v2 fixed the stock exponent-range failure at 1024 (`model.1`, minimum input −95.1725). It still exceeded the standalone tolerance in all 45 tensors at every size. Its standalone times fell by 36.5%, 37.5%, and 27.8%. Pipeline wall time fell by 4.7% and 2.6% at 640 and 1024, and rose by 0.7% at 2048. Any further accuracy work needs to isolate the reciprocal error and evaluate refinement against both gates. This run preserves the original reciprocal and polynomial.

### Arithmetic execution ports

The PMU exposed user-mode µop dispatch to ports 0, 1, and 5. For the `model.0` preactivation, the following values are median dispatch counts divided by median active core cycles from separate trials. Each cell lists ports 0 / 1 / 5 in that order. The events count any µops dispatched to the selected port, including non-FP work. The raw `silu_ports.csv` also includes `model.8.cv2` and `model.21.cv2`. Disassembly confirmed YMM `vrcp14ps` instructions in both v2 builds.

| Input | Current P1 | Stock v2 | Guarded v2 |
| --- | --- | --- | --- |
| 640×640 | 0.487 / 0.480 / 0.220 | 0.467 / 0.453 / 0.200 | 0.490 / 0.481 / 0.192 |
| 1024×1024 | 0.492 / 0.481 / 0.204 | 0.462 / 0.450 / 0.179 | 0.513 / 0.502 / 0.186 |
| 2048×2048 | 0.486 / 0.476 / 0.201 | 0.463 / 0.451 / 0.181 | 0.508 / 0.498 / 0.185 |

## Guarded v2 regression results

- The P0 strided convolution, pooling, memory, and legacy memory and chunk checks passed. The P0 folded Conv+SiLU numerical check failed with 14 violations and a maximum absolute error of `1.50e-4`. The pretrained P0 run checked all 75 requested raw convolution cases and reported 15 failing tensor comparisons.
- The P1 native and instrumented block tests each failed the existing `1e-6` C2f output assertion. Both independent graph tests passed, including the ASan/UBSan build. The full P1 pretrained PyTorch validation passed all 210 comparisons across the three sizes, with direct and baseline modes bitwise equal on the graph and isolated block outputs.
- The dedicated ASan/UBSan boundary test passed all lengths from 0 to 135 with unaligned buffers, in-place and disjoint buffers, extrema, nonfinites, and bounds sentinels. The instrumented P0 strided, pool, and memory checks also passed. The instrumented P0 layer test failed the same folded Conv+SiLU numerical check as the native test.

## Reproduction

Use this integration branch, the original Git header, the official checkpoint and sample image, and the P0 pretrained parameter archive. The measured source snapshot was `32abd832`; the integration branch adds an independent graph rerun to its runner. Git on Windows can apply checkout CRLF conversion during `archive`. Disabling conversion for the archive preserves the Bash runner's line endings.

```bash
git -c core.autocrlf=false archive --format=tar --output=source.tar HEAD
git show 619e7c0:include/silu_v2.h > silu_v2.stock.h
tar -xf source.tar benchmarks/run_silu_restore.sh
PYTHON=/path/to/venv/bin/python taskset -c 7 bash benchmarks/run_silu_restore.sh \
  source.tar silu_v2.stock.h /path/to/yolov8s.pt /path/to/bus.jpg /path/to/pretrained \
  silu-results --port-event port_0=0x1a1 --port-event port_1=0x2a1 --port-event port_5=0x20a1
```
