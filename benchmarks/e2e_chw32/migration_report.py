"""Verify the ece020 evidence and produce the CHW32 migration report."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e_exp"))
from report import check_status, core_summary, group, operator_summary, paired_ab, read_json, show, stats, table, write_csv

BASE = "e23402d383bffefde86b893fbf367f156702a7c9"
UPSTREAM = "10943512f0da290d24cfc6f0aefd965e08ae2bfb"
SIDES = (640, 1024, 2048)
CORES = (1, 2, 4, 8)
PROFILES = (1, 4, 8)
PYTORCH = "graph_and_rgb_to_features"


def verify_gates(root):
    for phase in ("p0", "p1-native", "p1-reference", "p1-sanitize", "pool-ab",
                  "final-native", "final-reference", "final-sanitize", "matrix", "hardened-p0", "hardened-build",
                  "hardened-native", "hardened-reference", "hardened-sanitize", "hardened-matrix",
                  "hardened-pool-ab", "profile-isolated", "baseline-profile"):
        if (root / f"{phase}-status").read_text().strip() != "0":
            raise RuntimeError(f"{phase} did not pass")
    p0 = list(csv.DictReader((root / "hardened/ops.csv").open()))
    if len(p0) != 540 or any(row["status"] != "measured" or int(row["violations"]) or int(row["nonfinite"]) for row in p0):
        raise RuntimeError("Expected 540 passing fused/epilogue rows")
    for (side, image, kind), rows in group(p0, ("side", "input", "test")).items():
        if len({row["name"] for row in rows}) != 45:
            raise RuntimeError(f"Missing pretrained convolution for {side} {image} {kind}")
    old = list(csv.DictReader((root / "upstream-prefix/ops.csv").open()))
    reference = (root / "hardened-reference.log").read_text()
    comparisons = re.findall(r"violations=(\d+) nonfinite=(\d+) reference_nonfinite=(\d+)", reference)
    if len(comparisons) != 210 or any(row != ("0", "0", "0") for row in comparisons):
        raise RuntimeError("Final PyTorch graph and isolated block checks must all pass")
    for side in SIDES:
        for fixture in ("random", "image"):
            prefix = f"size={side} input={fixture} direct "
            actual = [(128, side // 8, side // 8), (256, side // 16, side // 16), (512, side // 32, side // 32)]
            if prefix + f"final CHW shapes={actual}" not in reference or prefix + "matched baseline bitwise" not in reference:
                raise RuntimeError(f"Missing shape or direct equality for {side} {fixture}")
    return p0, old


def load_matrix(root):
    check_status(root / "matrix/status.tsv")
    records = {path.stem: read_json(path) for path in (root / "matrix").glob("*.json")}
    all_samples = []
    results = {}
    for side in SIDES:
        for cores in CORES:
            for backend, layout in (("chw16", "CHW16"), ("chw32", "CHW32"), ("pytorch", "NCHW")):
                prefix = f"{backend}-{side}-{cores}"
                runs = [name for name in (f"{prefix}-primary", f"{prefix}-repeat") if name in records]
                if not runs or not runs[0].endswith("-primary"):
                    raise RuntimeError(f"Missing primary timing case {prefix}")
                reference = records[f"{backend}-{side}-1-primary"]
                primary = records[runs[0]]
                if primary["layout"] != layout or primary["shapes"] != reference["shapes"]:
                    raise RuntimeError(f"Unexpected layout or unstable shape for {prefix}")
                if primary["shapes"] != [[128, side // 8, side // 8], [256, side // 16, side // 16],
                                          [512, side // 32, side // 32]]:
                    raise RuntimeError(f"Wrong feature shapes in {prefix}")
                for run in runs:
                    record = records[run]
                    if backend == "pytorch":
                        if record["torch_intraop"] != cores or record["torch_interop"] != 1:
                            raise RuntimeError(f"PyTorch team mismatch in {run}")
                        before = record["threads_before"]
                        active = [s for tid, s in record["threads_after"].items()
                                  if s["ticks"] > before.get(tid, {}).get("ticks", 0)]
                        if {s["cpu"] for s in active} != {t["cpu"] for t in record["topology"]}:
                            raise RuntimeError(f"PyTorch workers did not cover the pinned cores in {run}")
                    else:
                        if record["hashes"] != reference["hashes"] or len(record["team"]) != cores:
                            raise RuntimeError(f"Native equivalence or worker count failed in {run}")
                    all_samples.extend(dict(row, backend=backend, run=run) for row in record["samples"])
                samples = [row for row in all_samples if row["backend"] == backend and row["side"] == side and row["threads"] == cores]
                scopes = (PYTORCH,) if backend == "pytorch" else ("graph", "rgb_to_features", "pack_only")
                results[backend, side, cores] = {
                    scope: stats([row["elapsed_ms"] for row in samples if row["scope"] == scope]) for scope in scopes
                }
                if any(metrics["n"] < 5 for metrics in results[backend, side, cores].values()):
                    raise RuntimeError(f"Too few timing samples in {prefix}")
    write_csv(root / "latency_samples.csv", all_samples)
    return results, records, all_samples


def load_profiles(root, matrix):
    check_status(root / "profiles/status.tsv")
    results, ports, wall, pmu = {}, {}, [], []
    for side in SIDES:
        for cores in PROFILES:
            frozen_path = (root / f"focused-chw16-profile/chw16-{side}-1.json" if cores == 1 else
                           root / f"frozen-profile/core-{side}-{cores}.json")
            for layout, path in (("chw16", frozen_path),
                                 ("chw32", root / f"profiles/chw32-{side}-{cores}.json")):
                data = read_json(path)
                if data["hashes"] != matrix[f"{layout}-{side}-{cores}-primary"]["hashes"]:
                    raise RuntimeError(f"Instrumented {layout} outputs differ at {side}, {cores}T")
                for trial in (1, 2, 3):
                    counts = {row["name"] for row in data["wall"] if row["kind"] == "conv_bn" and row["trial"] == trial}
                    if len(counts) != 45:
                        raise RuntimeError(f"Incomplete convolution profile for {layout} {side} {cores}T")
                results[layout, side, cores] = data
                metadata = {"layout": layout, "side": side, "threads": cores, "mode": "core"}
                wall.extend(dict(row, **metadata) for row in data["wall"])
                pmu.extend(dict(row, **metadata) for row in data["pmu"])
    for cores in PROFILES:
        data = read_json(root / f"profiles/ports-chw32-1024-{cores}.json")
        ports[cores] = data
        pmu.extend(dict(row, layout="chw32", side=1024, threads=cores, mode="ports") for row in data["pmu"])
    write_csv(root / "layer_samples.csv", [row for row in wall if row["kind"] == "layer"])
    write_csv(root / "operator_samples.csv", [row for row in wall if row["kind"] != "layer"])
    write_csv(root / "pmu_samples.csv", pmu)
    measured = group([row for row in wall if row["kind"] == "conv_bn"], ("layout", "side", "threads", "name"))
    performance = group([row for row in pmu if row["kind"] == "conv_bn" and row["mode"] == "core"
                         and row["counter_valid"] and row["cycles"]], ("layout", "side", "threads", "name"))
    conv = []
    for key, values in measured.items():
        rates = [row["flops"] / row["cycles"] for row in performance[key]]
        row = {attr: values[0][attr] for attr in ("layout", "side", "threads", "name", "cin", "cout",
                                                  "kernel", "stride", "input_side", "output_side", "flops")}
        row.update(median_ms=median(v["elapsed_ns"] for v in values) / 1e6, valid_counter_samples=len(rates),
                   useful_flops_per_core_cycle=median(rates) if rates else None,
                   fraction_of_peak=median(rates) / 32 if rates else None)
        conv.append(row)
    write_csv(root / "convolution_summary.csv", conv)
    return results, ports, conv


def isolated_evidence(root):
    area = root / "isolated"
    check_status(area / "status.tsv")
    times, memory, store, peak = [], [], [], []
    for file in sorted(area.glob("block-*.csv")):
        times.extend(csv.DictReader(file.open()))
    if len(times) != 600:
        raise RuntimeError(f"Expected 600 first-convolution and block samples, got {len(times)}")
    for trial in range(1, 4):
        for cores in PROFILES:
            stem = area / f"fma-{cores}-{trial}"
            text = stem.with_suffix(".log").read_text()
            setup = dict(re.findall(r"(threads|flops|wall_ns)=(\d+)", text))
            counters = {row[2].removesuffix(":u"): int(row[0]) for row in csv.reader(stem.with_suffix(".csv").open())
                        if len(row) > 4 and row[2] in ("cycles:u", "ref-cycles:u", "instructions:u")}
            if int(setup["threads"]) != cores:
                raise RuntimeError(f"Incorrect FMA team in {stem}")
            peak.append({"threads": cores, "trial": trial, **{k: int(v) for k, v in setup.items()}, **counters,
                         "flops_per_cycle": int(setup["flops"]) / counters["cycles"]})
        for layout in (16, 32):
            lines = (area / f"memory-{layout}-{trial}.log").read_text().splitlines()
            start = next(i for i, line in enumerate(lines) if line.startswith("run,round,"))
            memory.extend(dict(row, layout=f"CHW{layout}") for row in csv.DictReader(line for line in lines[start:] if "," in line))
        lines = (area / f"stores-{trial}.log").read_text().splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("run,round,"))
        store.extend(csv.DictReader(line for line in lines[start:] if "," in line))
    write_csv(root / "isolated_samples.csv", times)
    write_csv(root / "fma_peak_samples.csv", peak)
    write_csv(root / "memory_samples.csv", memory)
    write_csv(root / "store_samples.csv", store)
    return times, memory, store, peak



def report(root, p0, old, timing, matrix, samples, profiles, ports, conv, isolated):
    runs, memory, stores, peak = isolated
    lines = []

    def add(*paragraphs):
        lines.extend(paragraphs)

    fused = [row for row in p0 if row["test"] == "fused"]
    silu = [row for row in p0 if row["test"] == "silu"]
    failed_old = [row for row in old if row["test"] == "silu" and int(row.get("violations") or 0)]
    worst_old = max(failed_old, key=lambda row: float(row["max_abs"]))
    short = lambda digest: digest[:7]
    source = (root / "source-commit.txt").read_text().strip()
    add("# YOLOv8s CHW32 migration report", "",
        "FP32 batch-one YOLOv8s layers 0–21 on ece020, an Intel Xeon Silver 4208 system. "
        f"The run compares the frozen CHW16 branch at {short(BASE)} with the migration and PyTorch 2.6.0+cpu. "
        f"The hardened CHW32 binary matches source at {source[:7]}. The fused kernel originated at upstream {short(UPSTREAM)}. "
        f"[Measured migration source](https://github.com/kpham17/FastCodeI_YOLOv8/commit/{source}) "
        "[Frozen CHW16](https://github.com/kpham17/FastCodeI_YOLOv8/tree/e2e_exp) "
        f"[Upstream fused kernels](https://github.com/kpham17/FastCodeI_YOLOv8/commit/{UPSTREAM})", "",
        "## Integration and correctness", "",
        "The reduction dimensions, AVX-512 microkernel tiling and OpenMP convolution scheduling come from the teammate's "
        "1×1 and 3×3 kernels. GCC and Clang rejected the original interior 3×3 branch because it read an out-of-scope "
        "`in_p0`. The approved repair uses the current interior pointer `in_p`. The unchanged SiLU epilogue failed "
        f"{len(failed_old)}/270 representative preactivation comparisons. Its worst case in the raw evidence was "
        f"{worst_old['name']} at {worst_old['side']} on the {worst_old['input']} fixture, with preactivation "
        f"{float(worst_old['worst_preactivation']):.4f}, observed {float(worst_old['worst_actual']):.4f}, "
        f"and absolute error {float(worst_old['max_abs']):.4f}. The approved correction bounds exponent reconstruction "
        "and refines the existing reciprocal once. The existing Taylor polynomial and fused activation placement are retained. "
        "The approved pointer hardening counts input blocks by index and computes only valid tap and output-row pointers. "
        "It preserves multiply-add order, tile sizes and scheduling.",
        "",
        f"The repaired kernels passed {len(fused)} pretrained Conv+BN+SiLU comparisons at the existing "
        f"`3e-4 + 2e-4 × |reference|` tolerance and {len(silu)} standalone SiLU comparisons at "
        f"`2e-6 + 6e-7 × |reference|`. Maximum absolute errors were "
        f"{max(float(row['max_abs']) for row in fused):.3g} and {max(float(row['max_abs']) for row in silu):.3g}, respectively. "
        "The additional finite range and infinity/NaN probes passed. The 3×3 coverage includes stride 1 and 2, RGB, "
        "boundaries and tails on all supported inputs.", "",
        "The complete graph passed 210 pretrained PyTorch comparisons at the previous tolerances. Both seeded random and "
        "image inputs passed. The direct and materialized graph paths matched bitwise on all 22 boundaries and isolated "
        "blocks. The final P3 build passed native, legacy v1 and v2 archive, and ASan/UBSan checks. "
        "Native output hashes match across 1, 2, 4 and 8 cores and between profile and latency builds. "
        "The standalone CHW16 P0, memory and chunk regressions also passed.", "",
        table(["Input", "P3 at 15", "P4 at 18", "P5 at 21"],
              [(side, f"128×{side//8}×{side//8}", f"256×{side//16}×{side//16}", f"512×{side//32}×{side//32}") for side in SIDES]), "",
        "CHW32 stores a spatial value as 32 contiguous channels in `[N][ceil(C/32)][H][W][32]`. RGB is zero padded. "
        "The existing 16-channel weight halves retain the pretrained v1/v2 file format. Bitwise checks confirmed identical "
        "packed values on existing lanes and zero values on the extra RGB half-pass. All intermediate tensors use CHW32.", "",
        table(["Component", "Reuse / layout adaptation"], [
            ("Conv and SiLU", "Teammate's fused 1×1 and 3×3 bodies, with the approved pointer and epilogue corrections."),
            ("C2f and SPPF", "Existing graph composition, direct-write regions, zero-copy split views and in-place residuals."),
            ("Pooling", "Existing 5×5 ZMM tile and scalar boundaries. Each CHW32 block runs in two lanes of 16."),
            ("Add, concat and upconcat", "Existing flat add and contiguous copy. Upconcat uses new pixel strides and keeps its fused 2×2 placement."),
            ("Workspace", "Existing allocator and skip lifetimes. New block width for packed RGB and trace views. Allocation-free forward."),
        ]), "",
        "## Matched pipeline benchmark", "",
        "Normalized RGB from the same image and checkpoint. Two warmups per scope, five primary samples, and eight additional "
        "samples for a configuration whose initial graph or RGB CV exceeded 8%. Native graph starts with packed input, and "
        "native RGB-to-features includes packing. PyTorch takes contiguous NCHW input directly. Its graph and RGB timing "
        "boundaries coincide. Detection, preprocessing, checkpoint load, parameter preparation and debug tracing are "
        "outside all timed scopes. The CHW32 column uses fresh measurements after pointer hardening. "
        "The frozen CHW16 and PyTorch controls use the same session, fixtures and pinned settings.", "",
        "Socket 0 used physical CPUs 4, 6, 8, 10, 12, 14, 0 and 2 in that order, bound to singleton OpenMP places. "
        "Native actual team placement was probed. PyTorch used a matched intra-op team, one inter-op thread and oneDNN, "
        "with Conv+BN folded. Dynamic teams and MKL thread overrides were cleared. Raw records include worker affinity and "
        "CPU ticks, SMT sibling activity and anonymous NUMA pages.", "")
    timing_rows, scaling_rows, summary = [], [], []
    noisy, regressions = [], []
    for side in SIDES:
        for cores in CORES:
            old_times = timing["chw16", side, cores]
            new_times = timing["chw32", side, cores]
            torch_times = timing["pytorch", side, cores][PYTORCH]
            old_g, old_e = (old_times[key]["median_ms"] for key in ("graph", "rgb_to_features"))
            new_g, new_e = (new_times[key]["median_ms"] for key in ("graph", "rgb_to_features"))
            pt = torch_times["median_ms"]
            ratios = [timing[backend, side, 1][scope]["median_ms"] / value for backend, scope, value in (
                ("chw16", "graph", old_g), ("chw32", "graph", new_g), ("pytorch", PYTORCH, pt))]
            rgb_scale = timing["chw32", side, 1]["rgb_to_features"]["median_ms"] / new_e
            timing_rows.append([side, cores, show(old_g), show(old_e), show(new_g), show(new_e), show(pt),
                                f"{old_g/new_g:.2f}×", f"{old_e/new_e:.2f}×", show(1000/new_e, 1)])
            scaling_rows.append([side, cores, *[f"{rate:.2f}× / {rate/cores:.0%}" for rate in (*ratios, rgb_scale)]])
            summary.append({"side": side, "cores": cores, "chw16": old_times, "chw32": new_times, "pytorch": torch_times,
                            "chw32_graph_speedup": old_g/new_g, "chw32_rgb_speedup": old_e/new_e,
                            "chw32_rgb_fps": 1000/new_e, "chw16_rgb_fps": 1000/old_e, "pytorch_fps": 1000/pt,
                            "chw32_graph_scaling": ratios[1], "chw32_graph_efficiency": ratios[1]/cores,
                            "chw32_rgb_scaling": rgb_scale, "chw32_rgb_efficiency": rgb_scale/cores})
            for backend, records in (("CHW16", old_times), ("CHW32", new_times), ("PyTorch", {PYTORCH: torch_times})):
                noisy.extend((side, cores, backend, scope, cfg["cv"]) for scope, cfg in records.items()
                             if scope != "pack_only" and cfg["cv"] > 0.08)
            if new_g > old_g or new_e > old_e:
                regressions.append((side, cores, new_g-old_g, new_e-old_e,
                                    new_times["pack_only"]["median_ms"]-old_times["pack_only"]["median_ms"]))
    add(table(["Input", "Cores", "CHW16 graph ms", "CHW16 RGB ms", "CHW32 graph ms", "CHW32 RGB ms",
               "PyTorch ms", "Graph speedup", "RGB speedup", "CHW32 RGB FPS"], timing_rows), "",
        table(["Input", "Cores", "CHW16 graph scaling", "CHW32 graph scaling", "PyTorch scaling", "CHW32 RGB scaling"], scaling_rows), "",
        "Scaling cells show T1/Tp and T1/(p×Tp). Speedup columns compare against CHW16 at the same core count. "
        "The summary JSON and latency CSV include sample counts, minimum/maximum latency, CV and packing-only samples.", "")
    siblings = [v for row in samples if row["scope"] != "pack_only" for v in row["sibling_busy"].values() if v is not None]
    numa = [v["N0"] / sum(v.values()) for row in matrix.values() if (v := row["numa_pages_after"]).get("N0")]
    repeats = sum(stem.endswith("-repeat") for stem in matrix)
    add(f"{repeats} configurations received noise-triggered repeats. SMT sibling busy fraction had median "
        f"{median(siblings):.1%} and maximum {max(siblings):.1%} across timed sibling observations. "
        f"Anonymous pages on node 0 had median placement {median(numa):.1%} with minimum {min(numa):.1%}.", "")
    if noisy:
        add(table(["Input", "Cores", "Backend", "Scope with remaining variation", "CV"],
                  [(side, cores, layout, scope, f"{cv:.1%}") for side, cores, layout, scope, cv in noisy]), "")
    if regressions:
        add("Positive deltas below indicate higher CHW32 latency. The pack-only column separates RGB packing cost "
            "from graph time. The isolated RGB and layer tables provide additional evidence for graph deltas.", "",
            table(["Input", "Cores", "Graph Δ ms", "RGB Δ ms", "Pack-only Δ ms"],
                  [(s, t, f"{g:+.2f}", f"{e:+.2f}", f"{p:+.2f}") for s, t, g, e, p in regressions]), "")
    else:
        add("CHW32 improved graph and RGB medians in every matched CHW16 configuration.", "")
    if regressions:
        old_pack = timing["chw16", 2048, 1]["pack_only"]["median_ms"]
        new_pack = timing["chw32", 2048, 1]["pack_only"]["median_ms"]
        old_rgb = timing["chw16", 2048, 1]["rgb_to_features"]["median_ms"]
        new_rgb = timing["chw32", 2048, 1]["rgb_to_features"]["median_ms"]
        old_first = median(float(row["elapsed_ms"]) for row in runs if row["layout"] == "CHW16" and
                           row["side"] == "2048" and row["threads"] == "1" and row["test"] == "RGB 3x3 stride 2")
        new_first = median(float(row["elapsed_ms"]) for row in runs if row["layout"] == "CHW32" and
                           row["side"] == "2048" and row["threads"] == "1" and row["test"] == "RGB 3x3 stride 2")
        add(f"At 2048 on one core, doubling packed RGB storage from 256 to 512 MiB raised the measured "
            f"pack median from {old_pack:.2f} to {new_pack:.2f} ms. The isolated RGB stride-2 call moved from "
            f"{old_first:.2f} to {new_first:.2f} ms with the additional 16-channel half-pass. "
            f"The independent RGB-to-features change was {new_rgb-old_rgb:+.2f} ms. These separately timed "
            "medians indicate where time changed and do not form an exact sum.", "")
    add("## Workspace, RGB cost and activation traffic", "")
    memory_rows = []
    for side in SIDES:
        for name, label in (("chw16", "CHW16"), ("chw32", "CHW32")):
            facts = matrix[f"{name}-{side}-1-primary"]["memory"]
            memory_rows.append([side, label, show(facts["input_bytes"] / 2**20),
                                show(sum(facts[k] for k in ("input_bytes", "arena_bytes", "scratch_bytes")) / 2**20),
                                show(facts["weight_bytes"] / 2**20, 3),
                                show(timing[name, side, 1]["pack_only"]["median_ms"])])
    add(table(["Input", "Layout", "Packed RGB MiB", "Workspace MiB", "Weights MiB", "1T pack ms"], memory_rows), "")
    stage_costs = group(runs, ("layout", "side", "threads", "test"))
    iso_rows = []
    for side in SIDES:
        for cores in (1, 8):
            for test in ("RGB 3x3 stride 2", "C2f layer 4", "C2f layer 6", "SPPF layer 9", "C2f layer 12", "C2f layer 15"):
                values = [median(float(row["elapsed_ms"]) for row in stage_costs[layout, str(side), str(cores), test])
                          for layout in ("CHW16", "CHW32")]
                iso_rows.append([side, cores, test, *[show(v) for v in values], f"{values[0]/values[1]:.2f}×"])
    add(table(["Input", "Cores", "Isolated operation", "CHW16 ms", "CHW32 ms", "Speedup"], iso_rows), "",
        "The isolated cases start from prepacked representative inputs. CHW32 pads the three RGB planes to 32 instead of "
        "16, which adds input buffer traffic and a second 16-channel weight half-pass to the first convolution. "
        "The first-layer row measures that cost separately. Raw samples cover all eight isolated C2f blocks.", "")
    traffic = [sum(int(row["elements"]) for row in silu if row["side"] == str(side) and row["input"] == "image") * 8 / 2**20
               for side in SIDES]
    add("Removing the separate SiLU eliminates one logical FP32 activation read and write for each convolution output. "
        + ", ".join(f"{side} avoids {mib:.0f} MiB" for side, mib in zip(SIDES, traffic))
        + ". Partial accumulation stores and hardware cache or DRAM effects are separate from these logical bytes.", "")
    add("## Operator profile and machine peak", "",
        "The CHW32 layer profiles are fresh. Frozen CHW16 layer/PMU profiles are from the prior ece020 run and their output "
        "hashes match the fresh CHW16 benchmark. Both were recorded separately from steady-state latency. The trace covers "
        "all 22 layers, grouping 10–11 and 13–14. Raw profiles contain all 45 convolution names, logical shapes, strides, "
        "useful FLOPs and per-layer samples.", "")
    stages = {}
    ops = {}
    cores_metrics = {}
    for (layout, side, cores), data in profiles.items():
        layer_groups = group([row for row in data["wall"] if row["kind"] == "layer"], ("layer",))
        stages[layout, side, cores] = {key[0]: median(row["elapsed_ns"] for row in rows) / 1e6 for key, rows in layer_groups.items()}
        ops[layout, side, cores] = operator_summary(data)
        cores_metrics[layout, side, cores] = core_summary(data)
    if regressions:
        investigation = []
        for side in SIDES:
            old_ops, new_ops = (ops[layout, side, 1] for layout in ("chw16", "chw32"))
            old_work = old_ops["conv1"] + old_ops["conv3"] + old_ops["silu"]
            new_work = new_ops["conv1"] + new_ops["conv3"] + new_ops["silu"]
            rgb_old = stages["chw16", side, 1]["0"]
            rgb_new = stages["chw32", side, 1]["0"]
            investigation.append([side, show(old_work), show(new_work), f"{new_work-old_work:+.2f}",
                                  f"{rgb_new-rgb_old:+.2f}", f"{new_ops['pool']-old_ops['pool']:+.2f}"])
        add(table(["One-core input", "CHW16 conv+activation ms", "CHW32 conv+activation ms", "Δ ms",
                   "Layer 0 Δ ms", "Pool Δ ms"], investigation), "",
            "The isolated and instrumented results locate costs within the single-core graph. The packed scope "
            "excludes RGB packing, so graph differences can be read separately from the measured packing penalty.", "")
    headers = ["Layer or fused pair", *[f"{side} CHW16 / CHW32 ms" for side in SIDES]]
    add(table(headers, [[key, *[f"{stages['chw16', side, 8][key]:.2f} / {stages['chw32', side, 8][key]:.2f}" for side in SIDES]]
                        for key in stages["chw32", 640, 8]]), "",
        "Layer medians are instrumented eight-core samples. Raw profiles include one and four cores.", "")
    add(table(["Input", "Cores", "Layout", "1×1 ms", "3×3 ms", "Separate SiLU ms", "Pool ms", "Add ms",
               "Concat ms", "Upconcat ms", "Dispatch and trace residual ms"],
              [[side, cores, layout.upper(), *[show(ops[layout, side, cores][key])
                for key in ("conv1", "conv3", "silu", "pool", "add", "concat", "upconcat", "other")]]
               for side in SIDES for cores in PROFILES for layout in ("chw16", "chw32")]), "",
        "The CHW32 convolution columns include fused SiLU. The CHW16 columns include Conv+BN and report SiLU separately. "
        "Dispatch residual is forward wall time less exclusive operator intervals. OpenMP convolution and pool dispatch "
        "are included in their respective intervals.", "")

    peaks = {cores: median(row["flops_per_cycle"] for row in peak if row["threads"] == cores) for cores in PROFILES}
    add("The Silver 4208 has one AVX-512 FP32 FMA unit per core, giving 32 FP32 FLOPs/core-cycle. "
        "The ece020 register-only probe measured "
        + ", ".join(f"{cores}T {peaks[cores]:.2f}" for cores in PROFILES)
        + " FLOPs/core-cycle. Convolution efficiency uses aggregate user-mode cycles across active pinned workers. "
        "Useful FLOPs exclude zero padding and padded RGB channels and count two FLOPs per multiply-add. "
        "Core groups must be readable and fully scheduled. IPC, cache misses and frequency are whole instrumented forwards. "
        "[Intel 4208 specifications](https://www.intel.com/content/www/us/en/products/sku/193390/intel-xeon-silver-4208-processor-11m-cache-2-10-ghz/specifications.html)", "")
    metrics = []
    for side in SIDES:
        for cores in PROFILES:
            for layout in ("chw16", "chw32"):
                row = cores_metrics[layout, side, cores]
                rate = row["flop_cycle"]
                metrics.append([side, cores, layout.upper(), show(rate), f"{rate / 32:.1%}" if rate is not None else "NA",
                                row["valid_conv_trials"], show(row["ipc"]), show(row["misses_m"]), show(row["ghz"])])
    add(table(["Input", "Cores", "Layout", "Useful FLOPs/cycle", "% of 32", "Valid trials", "IPC", "Cache misses M", "GHz estimate"], metrics), "")
    port_rows = []
    for cores, profile in ports.items():
        rows = [row for row in profile["pmu"] if row["kind"] == "forward" and row["counter_valid"] and row["cycles"]]
        port_rows.append([cores, *[show(median(row[key]/row["cycles"] for row in rows), 3) if rows else "NA"
                                   for key in ("port_0", "port_1", "port_5")], len(rows)])
    add(table(["1024 CHW32 cores", "Port 0 dispatch/cycle", "Port 1", "Port 5", "Valid samples"], port_rows), "",
        "Port events count a mix of dispatched µops. The data locates remaining throughput headroom without assuming "
        "that any individual port is the limiting resource.", "")

    fastest = sorted((row for row in conv if row["layout"] == "chw32" and row["side"] == 1024 and row["threads"] == 8),
                     key=lambda row: row["median_ms"], reverse=True)[:6]
    add(table(["1024 at 8 cores, slowest CHW32 convolutions", "Cin → Cout", "Kernel / stride", "ms", "Useful FLOPs/cycle"],
              [[row["name"], f"{row['cin']} → {row['cout']}", f"{row['kernel']} / {row['stride']}",
                show(row["median_ms"]), show(row["useful_flops_per_core_cycle"])] for row in fastest]), "")

    add("## L1 stores and large working sets", "")
    mem_rows = []
    for layout in ("CHW16", "CHW32"):
        for kind, tiny_case in (("concat", "L1_concat_"), ("add", "L1_add_"), ("upconcat", "L1_fused_")):
            eligible = [row for row in memory if row["layout"] == layout and row["kernel"] == kind]
            l1 = next(row["case"] for row in eligible if row["case"].startswith(tiny_case))
            large = max((row for row in eligible if row["case"].startswith("image2048") and
                         (kind != "add" or row["case"].endswith("dense_out"))), key=lambda row: int(row["tensor_footprint_B"]))["case"]
            for regime, case in (("L1", l1), ("large", large)):
                rows = [row for row in eligible if row["case"] == case]
                rates = [float(row["output_64B_per_core_cycle"]) for row in rows if row["output_64B_per_core_cycle"] != "NA"]
                mem_rows.append([layout, kind, regime, case, f"{int(rows[0]['tensor_footprint_B']):,}",
                                 show(median(int(row["logical_traffic_B"])/float(row["ns_per_call"]) for row in rows)),
                                 show(median(rates), 3) if rates else "NA"])
    store_peak = median(float(row["stores_per_cycle"]) for row in stores)
    access = (root / "isolated/uncore-access.log").read_text()
    ddr = ("The IMC probe reported unsupported events on this account." if ("not supported" in access or "Permission" in access)
           else "The IMC access probe is recorded separately from the kernel timings.")
    add(f"The L1 ZMM store ring measured {store_peak:.3f} actual 64-byte stores/core-cycle. "
        "Kernel results count 64-byte output equivalents and useful logical read/write bytes. The large fixtures "
        "exceed the per-socket last-level cache and allow warmed reuse. " + ddr, "",
        table(["Layout", "Operator", "Working set", "Fixture", "Footprint B", "Logical GB/s", "64-byte outputs/cycle"], mem_rows), "")

    add("## P3 pool wrapper and remaining work", "",
        "The initial CHW32 profile put the three serial SPPF pool passes among the largest operator costs. "
        "The P3 wrapper distributes complete CHW32 blocks among pinned workers for SPPF maps of side 20 and larger. "
        "It calls the same pool kernel and keeps the three dependent passes and direct destinations in order. "
        "At one core the original serial entry point handles the entire tensor.", "")
    pool_ab = []
    for side in SIDES:
        record = read_json(root / f"pool-ab/pool-{side}.json")
        if record["old_hashes"] != record["hashes"]:
            raise RuntimeError(f"SPPF A/B output differs at {side}")
        serial, parallel, difference, interval, slower = paired_ab(record)
        pool_ab.append({"side": side, "serial": serial, "parallel": parallel, "paired_delta_ms": difference,
                        "paired_interval_ms": interval, "parallel_slower_pairs": slower})
    add(table(["Input", "Serial pool graph ms, 8T", "Parallel pool graph ms, 8T", "Speedup", "Paired delta ms"],
              [(r["side"], show(r["serial"]["median_ms"]), show(r["parallel"]["median_ms"]),
                f"{r['serial']['median_ms']/r['parallel']['median_ms']:.2f}×", f"{r['paired_delta_ms']:+.2f}") for r in pool_ab]), "",
        "The A/B alternated order for seven pairs. Both configurations packed the same image and returned bitwise-identical features. "
        "The final validation reran with the selected wrapper.", "")
    initial = operator_summary(read_json(root / "initial-profile-1024-8.json"))
    proposed = ops["chw32", 1024, 8]
    add(f"The initial 1024 eight-core pool median was {initial['pool']:.2f} ms and the final profile measured "
        f"{proposed['pool']:.2f} ms. The raw entry point profiles include wrapper scheduling in the pool time.", "",
        "1. Inspect the highest-cost 3×3 shapes and existing task partitioning first. Their measured useful FLOPs/core-cycle "
        "and wall-time share quantify the opportunity. Check per-task balance and disassembly before proposing a tile change.",
        "2. Test a separate first-RGB packing strategy if the measured packing or first-layer delta justifies it. "
        "Keep the standard CHW32 graph and verify any special path independently at every resolution.",
        "3. Evaluate direct destinations for the remaining concat layers only if their measured copy budget justifies "
        "additional skip-lifetime and workspace complexity.", "",
        "## Reproduction and evidence", "",
        "The raw bundle includes logs for both failed upstream compiles, the approved header patch, original and "
        "repaired numerical tests, final correctness, all timing samples, isolated tests, per-layer profiles and PMU data. "
        "The checkout builds the CHW16 comparison and the CHW32 graph as separate libraries. "
        "[Commands and source map](../benchmarks/e2e_chw32/README.md)")
    result = {"latency": summary, "pool_ab": pool_ab, "peak_fma_flops_per_cycle": peaks, "l1_stores_per_cycle": store_peak,
              "chw32_core_metrics": [dict(row, side=side, cores=cores) for (layout, side, cores), row in cores_metrics.items() if layout == "chw32"],
              "stages_8t": {str(side): {layout: stages[layout, side, 8] for layout in ("chw16", "chw32")} for side in SIDES},
              "remaining_regressions": regressions, "noisy_cells": noisy, "memory": mem_rows}
    return "\n".join(lines) + "\n", result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    root = parser.parse_args().evidence
    p0, old = verify_gates(root)
    timing, matrix, samples = load_matrix(root)
    profiles, ports, conv = load_profiles(root, matrix)
    isolated = isolated_evidence(root)
    markdown, data = report(root, p0, old, timing, matrix, samples, profiles, ports, conv, isolated)
    (root / "YOLOV8S_CHW32_MIGRATION_REPORT.md").write_text(markdown)
    (root / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    print("Verified 36 benchmark configurations, 18 layer-profile cases, and all correctness gates.")


if __name__ == "__main__":
    main()
