"""Verify and summarize the ece020 P0/P1 evidence directory."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import re
from statistics import mean, median, stdev


BASE = "0db39bafcd7a8f2b443bbb9e9eea692e467a45d3"
PREVIOUS = "4323b7bf81f5dd21c40350e1336c45787532d240"
SIDES = 640, 1024, 2048
TEAMS = 1, 2, 4, 8
PROFILE_TEAMS = 1, 4, 8
LABELS = {"conv1": "1×1 Conv+BN", "conv3": "3×3 Conv+BN", "silu": "SiLU",
          "pool": "SPPF max pooling", "add": "Residual add", "concat": "Concat",
          "upconcat": "Fused upsample+concat", "other": "Graph dispatch and trace residual"}


def read_json(path):
    return json.loads(path.read_text())


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, dict) else value for key, value in row.items()})


def stats(values):
    return {"n": len(values), "median_ms": median(values), "min_ms": min(values),
            "max_ms": max(values), "cv": stdev(values) / mean(values)}


def group(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in fields)].append(row)
    return groups


def check_status(path):
    rows = dict(line.split() for line in path.read_text().splitlines())
    if rows.get("finished") != "0" or any(code != "0" for code in rows.values()):
        raise RuntimeError(f"Failure recorded in {path}: {rows}")


def correct(root):
    check_status(root / "correctness.tsv")
    graph = (root / "p1-pretrained.log").read_text()
    comparisons = re.findall(r"violations=(\d+) nonfinite=(\d+) reference_nonfinite=(\d+)", graph)
    if len(comparisons) != 210 or any(set(row) != {"0"} for row in comparisons):
        raise RuntimeError("Expected 210 in-tolerance pretrained comparisons")
    for side in SIDES:
        for fixture in ("random", "image"):
            prefix = f"size={side} input={fixture} direct"
            line = f"{prefix} final CHW shapes="
            feature_shapes = [(128, side // 8, side // 8), (256, side // 16, side // 16), (512, side // 32, side // 32)]
            if line + str(feature_shapes) not in graph or f"{prefix} matched baseline bitwise" not in graph:
                raise RuntimeError(f"Missing validation for {side} {fixture}")
    return len(comparisons)


def latency(root):
    check_status(root / "latency/status.tsv")
    files = {path.stem: read_json(path) for path in sorted((root / "latency").glob("*.json"))}
    samples = [dict(row, run=stem) for stem, record in files.items() for row in record["samples"]]
    result = {key: stats([row["elapsed_ms"] for row in rows]) for key, rows in group(
             samples, ("backend", "side", "threads", "scope")).items()}
    for name, record in files.items():
        if not name.startswith("pytorch-"):
            continue
        wanted = {entry["cpu"] for entry in record["topology"]}
        before = record["threads_before"]
        serving = [state for tid, state in record["threads_after"].items()
                   if state["ticks"] > before.get(tid, {}).get("ticks", 0)]
        if {state["cpu"] for state in serving} != wanted or any(
                state["affinity"] != [state["cpu"]] for state in serving):
            raise RuntimeError(f"PyTorch workers did not cover exactly the selected cores in {name}")
    for side in SIDES:
        first = files[f"native-{side}-1-1"]["hashes"]
        for threads in TEAMS:
            native, torch = (files[f"{backend}-{side}-{threads}-1"] for backend in ("native", "pytorch"))
            if native["hashes"] != first or native["shapes"] != torch["shapes"]:
                raise RuntimeError(f"Shape or native equivalence failed for {side} {threads}T")
            if len(native["team"]) != threads or torch["torch_intraop"] != threads or torch["torch_interop"] != 1:
                raise RuntimeError(f"Unexpected team for {side} {threads}T")
            for backend, scopes in (("native", ("graph", "rgb_to_features", "pack_only")),
                                    ("pytorch", ("graph_and_rgb_to_features",))):
                for scope in scopes:
                    if result[backend, side, threads, scope]["n"] < 5:
                        raise RuntimeError(f"Incomplete trial set for {backend} {side} {threads}T {scope}")
    write_csv(root / "latency_samples.csv", samples)
    return result, files


def profile(root, latency_files):
    directory = root / "profile"
    check_status(directory / "status.tsv")
    all_wall, all_pmu = [], []
    profiles = {}
    for path in sorted(directory.glob("*.json")):
        data = read_json(path)
        side, threads, mode = (data[k] for k in ("side", "threads", "mode"))
        profiles[mode, side, threads] = data
        expected = latency_files[f"native-{side}-{threads}-1"]["hashes"]
        if data["hashes"] != expected:
            raise RuntimeError(f"Instrumented and uninstrumented outputs differ at {side}, {threads}T")
        metadata = {"side": side, "threads": threads, "mode": mode}
        all_wall.extend(dict(row, **metadata) for row in data["wall"])
        all_pmu.extend(dict(row, **metadata) for row in data["pmu"])
    for side in SIDES:
        for threads in PROFILE_TEAMS:
            wall = profiles["core", side, threads]["wall"]
            if any(len({row["name"] for row in wall if row["kind"] == "conv_bn" and row["trial"] == trial}) != 45
                   for trial in (1, 2, 3)):
                raise RuntimeError(f"Missing convolution profiles for {side}, {threads}T")
    for kind, filename in (("layer", "layer_samples.csv"), ("operator", "operator_samples.csv")):
        write_csv(root / filename, [r for r in all_wall if (r["kind"] == "layer") == (kind == "layer")])
    write_csv(root / "pmu_samples.csv", all_pmu)
    wall_convs = group([row for row in all_wall if row["kind"] == "conv_bn"], ("side", "threads", "name"))
    pmu_convs = group([row for row in all_pmu if row["kind"] == "conv_bn" and row["mode"] == "core"
                       and row["counter_valid"] and row["cycles"]], ("side", "threads", "name"))
    conv_summary = []
    for key, timings in wall_convs.items():
        counters = pmu_convs[key]
        rates = [row["flops"] / row["cycles"] for row in counters]
        conv_summary.append({**{field: timings[0][field] for field in
                                ("side", "threads", "layer", "name", "cin", "cout", "kernel", "stride",
                                 "input_side", "output_side", "flops")},
                             "median_ms": median(row["elapsed_ns"] for row in timings) / 1e6,
                             "median_useful_flops_per_core_cycle": median(rates) if rates else None,
                             "fraction_of_32_flop_peak": median(rates) / 32 if rates else None,
                             "valid_pmu_trials": len(rates)})
    write_csv(root / "convolution_summary.csv", conv_summary)
    return profiles


def effective_peaks(root):
    trials = []
    for threads in PROFILE_TEAMS:
        for trial in range(1, 6):
            stem = root / f"profile/fma-{threads}-{trial}"
            lines = stem.with_suffix(".log").read_text()
            settings = dict(re.findall(r"(threads|flops|wall_ns)=(\d+)", lines))
            if int(settings["threads"]) != threads:
                raise RuntimeError(f"Unexpected FMA team {settings}")
            counters = {}
            for row in csv.reader(stem.with_suffix(".csv").open()):
                if len(row) > 4 and row[2] in ("cycles:u", "ref-cycles:u", "instructions:u"):
                    counters[row[2].removesuffix(":u")] = int(row[0])
            trials.append({"threads": threads, "trial": trial, "flops": int(settings["flops"]),
                           "wall_ns": int(settings["wall_ns"]), **counters,
                           "flops_per_cycle": int(settings["flops"]) / counters["cycles"]})
    write_csv(root / "fma_peak_samples.csv", trials)
    return trials


def memory_peak(root):
    traffic, stores = [], []
    for sample in range(1, 4):
        for name, rows in (("memory", traffic), ("stores", stores)):
            lines = (root / f"profile/{name}-{sample}.log").read_text().splitlines()
            header = next(i for i, line in enumerate(lines) if line.startswith("run,round,"))
            rows.extend(csv.DictReader(line for line in lines[header:] if "," in line))
    write_csv(root / "memory_samples.csv", traffic)
    write_csv(root / "store_peak_samples.csv", stores)
    memory_rows = []
    tiny = {"concat": "L1_concat_2KiB", "upconcat": "L1_fused_832B", "add": "L1_add_1536B"}
    for kernel, case in tiny.items():
        memory = [row for row in traffic if row["kernel"] == kernel]
        large = max((row for row in memory if row["case"].startswith("image2048")
                     and (kernel != "add" or row["case"].endswith("dense_out"))),
                    key=lambda row: int(row["tensor_footprint_B"]))
        for kind, selection in (("L1", case), ("Large", large["case"])):
            selected = [row for row in memory if row["case"] == selection]
            footprint = int(selected[0]["tensor_footprint_B"])
            median_ns = median(float(row["ns_per_call"]) for row in selected)
            rates = [float(row["output_64B_per_core_cycle"]) for row in selected
                     if row["output_64B_per_core_cycle"] != "NA"]
            memory_rows.append([LABELS[kernel], kind, selection, f"{footprint:,}",
                                f"{footprint / median_ns:.2f}", f"{median(rates):.3f}" if rates else "NA"])
    return memory_rows, median(float(row["stores_per_cycle"]) for row in stores)


def core_summary(data):
    pmu = [row for row in data["pmu"] if row["counter_valid"]]
    conv = [row for row in pmu if row["kind"] == "conv_bn"]
    by_trial = group(conv, ("trial",))
    values = []
    for rows in by_trial.values():
        cycles = sum(row["cycles"] for row in rows)
        if len(rows) == 45 and cycles:
            values.append(sum(row["flops"] for row in rows) / cycles)
    graph = [row for row in pmu if row["kind"] == "forward"]
    return {"flop_cycle": median(values) if values else None, "valid_conv_trials": len(values),
            "total_rows": len(data["pmu"]), "valid_rows": len(pmu),
            "ipc": median(row["instructions"] / row["cycles"] for row in graph) if graph else None,
            "misses_m": median(row["cache_misses"] / 1e6 for row in graph) if graph else None,
            "ghz": median(2.10 * row["cycles"] / row["ref_cycles"] for row in graph if row["ref_cycles"]) if graph else None}


def operator_summary(data):
    by_trial = defaultdict(lambda: defaultdict(float))
    for row in data["wall"]:
        kind = row["kind"]
        if kind == "layer":
            continue
        if kind == "conv_bn":
            kind = f"conv{row['kernel']}"
        by_trial[row["trial"]][kind] += row["elapsed_ns"] / 1e6
    for categories in by_trial.values():
        categories["other"] = categories["forward"] - sum(categories[name] for name in LABELS if name != "other")
    return {kind: median(values[kind] for values in by_trial.values()) for kind in (*LABELS, "forward")}


def paired_ab(record):
    pairs = group(record["samples"], ("trial",))
    differences = []
    old, new = [], []
    for rows in pairs.values():
        pair = {row["scope"]: row["elapsed_ms"] for row in rows}
        old.append(pair["previous_graph"])
        new.append(pair["fused_graph"])
        differences.append(new[-1] - old[-1])
    rng = random.Random(1024)
    resampled = sorted(median(rng.choices(differences, k=len(differences))) for _ in range(10000))
    return stats(old), stats(new), median(differences), (resampled[250], resampled[9749]), sum(value > 0 for value in differences)


def show(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "NA"



def render(root, comparisons, latencies, latency_files, profiles, peak_trials, memory_rows, store_peak):
    blocks = []
    def add(*lines):
        blocks.extend(lines)

    config = read_json(root / "host.json")
    add("# YOLOv8s P2 profiling report", "",
        f"Measured on {config['date']} on {config['host']}, a two-socket Intel Xeon Silver 4208 system. "
        f"The frozen integration commit is {BASE[:7]}. Upstream main was {config['upstream'][:7]} at the comparison. "
        f"The histories diverge by {config['ahead']} integration commits and {config['behind']} upstream commits. "
        "Upstream adds a CHW32 fused Conv/BN/SiLU implementation. The frozen graph uses its existing CHW16 operators. "
        f"[Integration snapshot](https://github.com/kpham17/FastCodeI_YOLOv8/commit/{BASE}) "
        f"[Upstream main](https://github.com/kpham17/FastCodeI_YOLOv8/commit/{config['upstream']})",
        "",
        "## Baseline correctness", "",
        "The GCC native P0 and P1, memory and chunk, and legacy v1 plus regenerated v2 archive checks passed. "
        "Clang ASan/UBSan passed the existing P0, P1, memory and chunk targets. "
        "The native P1 graph test checks the 640 workspace lifecycle, allocation-free forwards and feature views. "
        f"Pretrained P0 shape checks passed and all {comparisons} P1 PyTorch comparisons passed the existing FP32 tolerances. "
        "Both random and image inputs passed at each size. Direct and materialized graph modes were bitwise equal on all "
        "22 graph boundaries and isolated blocks. Native 1, 2, 4 and 8-core output hashes agree, including the profiling build.", "",
        table(["Input", "P3, layer 15", "P4, layer 18", "P5, layer 21"],
              [(side, f"128×{side//8}×{side//8}", f"256×{side//16}×{side//16}", f"512×{side//32}×{side//32}") for side in SIDES]),
        "",
        "The production graph uses the frozen SiLU in `kernels/silu.c`. The earlier stock teammate v2 failed pretrained "
        "validation at 1024. The guarded v2 passed full-graph validation and exceeded the standalone error tolerance. "
        "The existing implementation is required for this baseline. Any substitution requires explicit SiLU approval. "
        "[Prior SiLU results](YOLOV8S_SILU_V2_REPORT.md)", "",
        "## Steady-state latency", "",
        "Batch-one FP32, pretrained YOLOv8s and the same resized normalized RGB image for both paths. "
        "Timing covers layers 0–21 through P3/P4/P5. Native graph timing starts with prepacked CHW16 RGB. "
        "Native RGB-to-features includes repacking into its reusable workspace. PyTorch 2.6.0+cpu consumes contiguous "
        "NCHW RGB directly, so its graph-only and RGB-to-features boundaries coincide. PyTorch uses inference mode, "
        "folded Conv+BN, oneDNN enabled, matched intra-op threads and one inter-op thread. "
        "Each scope has two warmups and at least five timed forwards. Checkpoint loading, weight preparation, "
        "workspace creation, image preprocessing and instrumentation are outside these timings.", "",
        "Pinned to socket 0 physical CPUs 4, 6, 8, 10, 12, 14, 0 and 2 in that order. "
        "OpenMP uses explicit singleton places, close binding, passive waits and dynamic teams disabled. "
        "MKL thread limits were cleared. The probe checked actual libgomp worker TIDs, CPUs and singleton affinity masks. "
        "PyTorch worker CPU ticks verified active workers on the same singleton places. Both runtimes used first-touch allocation under CPU affinity. Raw timing JSON includes anonymous NUMA page counts, "
        "SMT sibling activity, per-thread affinity and CPU ticks across each block.", "")
    rows = []
    serialized = []
    for side in SIDES:
        for threads in TEAMS:
            g, e, p = (latencies[backend, side, threads, scope] for backend, scope in (
                       ("native", "graph"), ("native", "rgb_to_features"), ("pytorch", "graph_and_rgb_to_features")))
            native_speed = latencies["native", side, 1, "graph"]["median_ms"] / g["median_ms"]
            rgb_speed = latencies["native", side, 1, "rgb_to_features"]["median_ms"] / e["median_ms"]
            torch_speed = latencies["pytorch", side, 1, "graph_and_rgb_to_features"]["median_ms"] / p["median_ms"]
            rows.append([side, threads, show(g["median_ms"]), show(e["median_ms"]), show(p["median_ms"]),
                         f"{native_speed:.2f}× / {native_speed/threads:.0%}",
                         f"{rgb_speed:.2f}× / {rgb_speed/threads:.0%}",
                         f"{torch_speed:.2f}× / {torch_speed/threads:.0%}",
                         show(1000 / e["median_ms"], 1)])
            serialized.append({"side": side, "threads": threads, "native_graph": g, "native_rgb_to_features": e,
                               "pytorch": p, "native_graph_speedup": native_speed,
                               "native_graph_efficiency": native_speed / threads,
                               "native_rgb_speedup": rgb_speed, "native_rgb_efficiency": rgb_speed / threads,
                               "torch_speedup": torch_speed, "torch_efficiency": torch_speed / threads,
                               "native_rgb_fps": 1000 / e["median_ms"], "pytorch_fps": 1000 / p["median_ms"]})
    add(table(["Input", "Cores", "Native graph ms", "Native RGB ms", "PyTorch ms", "Graph speedup / eff.",
               "RGB speedup / eff.", "PyTorch speedup / eff.", "Native RGB FPS"], rows), "",
        "Speedup is T1/Tp, scaling efficiency is speedup divided by physical cores. "
        "The detailed CSV and JSON retain every sample, range, coefficient of variation and packing-only timing. "
        "Configurations with initial graph or RGB CV above 8% received eight additional samples.", "")
    sibling_busy = [v for record in latency_files.values() for row in record["samples"]
                    if row["scope"] != "pack_only" for v in row["sibling_busy"].values() if v is not None]
    numa_ratios = [pages.get("N0", 0) / sum(pages.values()) for record in latency_files.values()
                   if sum((pages := record["numa_pages_after"]).values())]
    repeats = sum(name.endswith("-repeat") for name in latency_files)
    add(f"Across timed sibling observations the median non-idle fraction was {median(sibling_busy):.1%} "
        f"and the maximum was {max(sibling_busy):.1%}. The median share of sampled anonymous pages on NUMA node 0 "
        f"was {median(numa_ratios):.1%} (minimum {min(numa_ratios):.1%}). "
        f"{repeats} configuration(s) received the noise-triggered repeat. Per-sample counters and raw JSON retain any outliers.", "")
    noisy = [f"{row['side']} at {row['threads']} cores ({scope}, CV {row[key]['cv']:.1%})"
             for row in serialized for key, scope in (("native_graph", "native graph"), ("native_rgb_to_features", "native RGB"),
                                                       ("pytorch", "PyTorch")) if row[key]["cv"] > 0.08]
    if noisy:
        add("High variation remained in the combined sample set for " + ", ".join(noisy) + ". "
            "The timing table uses medians and the raw ranges retain the outliers.", "")
    memory = [latency_files[f"native-{side}-1-1"]["memory"] for side in SIDES]
    add(table(["Input", "Workspace MiB", "Packed RGB MiB", "Prepared weights MiB", "Avoided copy payload MiB"],
              [(side, show(sum(m[key] for key in ("arena_bytes", "scratch_bytes", "input_bytes")) / 2**20),
                show(m["input_bytes"] / 2**20), show(m["weight_bytes"] / 2**20),
                show(m["eliminated_copy_bytes"] / 2**20)) for side, m in zip(SIDES, memory)]), "",
        "Avoided copy payload counts one copy's payload. Its logical read plus write would be twice that value.", "")

    old, new, paired, ci, slower = paired_ab(latency_files["ab-1024-1-1"])
    regression = (new["median_ms"] / old["median_ms"] - 1) * 100
    if ci[0] > 0:
        conclusion = "The fused path was slower in this repeat under the controlled one-core settings."
    elif ci[1] < 0:
        conclusion = "The earlier slowdown reversed on this repeat."
    else:
        conclusion = "The repeat leaves the direction of the difference unresolved."
    add("## 1024 single-core A/B", "",
        f"The historical report showed +14.2% for the fused graph. This run alternated execution order in {old['n']} "
        f"paired trials on CPU 4, using the same RGB tensor and native direct mode. The previous build at `{PREVIOUS[:7]}` "
        f"used folded v1 and the fused build used v2 from the same checkpoint. Previous median {old['median_ms']:.2f} ms "
        f"[{old['min_ms']:.2f}, {old['max_ms']:.2f}], fused median {new['median_ms']:.2f} ms "
        f"[{new['min_ms']:.2f}, {new['max_ms']:.2f}], median change {regression:+.1f}%. "
        f"Fused was slower in {slower}/{old['n']} pairs. The paired median difference was {paired:+.2f} ms "
        f"with a percentile bootstrap interval [{ci[0]:+.2f}, {ci[1]:+.2f}] ms. {conclusion} "
        "The A/B includes the integrated convolution, its affine epilogue, and the OpenMP regions. It cannot attribute "
        "the difference to BatchNorm folding because the previous build already folded BatchNorm.", "")

    add("## Layer and operator profiles", "",
        "The instrumentation wraps existing kernel entry points in a separate shared library. C trace boundaries cover "
        "the 20 timed stages, including fused 10–11 and 13–14. Conv+BN wall time subtracts its nested SiLU interval "
        "and includes caller validation and OpenMP regions. The graph residual is forward wall time less the sum of "
        "exclusive kernels. It includes graph dispatch, trace and timing overhead. Timing and PMU samples use separate "
        "forwards. The raw operator data covers all 45 named convolutions, their shapes, strides, useful FLOPs and timings.", "")
    layer_map = {}
    for side in SIDES:
        data = profiles["core", side, 8]
        stage_values = group([row for row in data["wall"] if row["kind"] == "layer"], ("layer",))
        layer_map[side] = {key[0]: median(row["elapsed_ns"] for row in vals) / 1e6 for key, vals in stage_values.items()}
    add(table(["Layer or fused pair", *map(str, SIDES)],
              [[key, *[show(layer_map[side][key]) for side in SIDES]] for key in layer_map[640]]), "",
        "Layer table values are median milliseconds at eight cores. Raw evidence includes one and four cores.", "")
    rankings = []
    for side in SIDES:
        ranks = sorted(layer_map[side], key=layer_map[side].get, reverse=True)
        rankings.append(f"{side} pixels per side — " + ", ".join(f"{key} ({layer_map[side][key]:.1f} ms)" for key in ranks[:5]))
    add("Slowest five stages at eight cores by input.", "", *[f"- {row}" for row in rankings], "")
    op = {(side, threads): operator_summary(profiles["core", side, threads]) for side in SIDES for threads in PROFILE_TEAMS}
    add(table(["Input", "Cores", *LABELS.values()],
              [[side, threads, *[show(op[side, threads][key]) for key in LABELS]] for side in SIDES for threads in PROFILE_TEAMS]),
        "", "Operator table values are median milliseconds summed by category within each profiled forward.", "")

    with (root / "convolution_summary.csv").open() as stream:
        focus_convs = [row for row in csv.DictReader(stream) if row["side"] == "1024" and row["threads"] == "8"]
    heavy = sorted(focus_convs, key=lambda row: float(row["median_ms"]), reverse=True)[:5]
    add(table(["1024 at 8 cores, slowest convolutions", "Cin → Cout", "Kernel / stride", "ms", "Useful FLOPs/cycle"],
              [[row["name"], f"{row['cin']} → {row['cout']}", f"{row['kernel']} / {row['stride']}",
                show(float(row["median_ms"])),
                show(float(row["median_useful_flops_per_core_cycle"])) if row["median_useful_flops_per_core_cycle"] else "NA"]
               for row in heavy]), "")
    add("## Machine-peak evidence", "")
    fmas = {threads: median(row["flops_per_cycle"] for row in peak_trials if row["threads"] == threads)
            for threads in PROFILE_TEAMS}
    add("Intel specifies one 512-bit FMA unit per core for the Silver 4208. That is 16 FP32 lanes × two FLOPs, "
        "or 32 FLOPs/core-cycle. The ece020 register-only probe used 12 independent accumulators and 384 verified "
        "ZMM FMA instructions per loop iteration. Median measured FLOPs/core-cycle were "
        + ", ".join(f"{threads}T {fmas[threads]:.2f}" for threads in PROFILE_TEAMS)
        + ". The counters cover the probe process and its pinned workers. "
        "[Intel Silver 4208 specifications](https://www.intel.com/content/www/us/en/products/sku/193390/intel-xeon-silver-4208-processor-11m-cache-2-10-ghz/specifications.html)", "",
        "Useful convolution FLOPs count two per logical multiply-add and exclude zero padding and padded RGB channels. "
        "The denominator sums user-mode hardware core cycles across the pinned worker TIDs for each Conv+BN interval, "
        "minus the nested SiLU interval. Only fully scheduled, readable groups are used. IPC, cache misses and the "
        "2.10 GHz × cycles/reference-cycles frequency estimate are whole instrumented forward readings.", "")
    cores = {(side, threads): core_summary(profiles["core", side, threads]) for side in SIDES for threads in PROFILE_TEAMS}
    core_rows = []
    for (side, threads), data in cores.items():
        rate = data["flop_cycle"]
        core_rows.append([side, threads, show(rate), f"{rate / 32:.1%}" if rate is not None else "NA",
                          f"{rate/fmas[threads]:.1%}" if rate is not None else "NA", data["valid_conv_trials"],
                          show(data["ipc"]), show(data["misses_m"]), show(data["ghz"])])
    add(table(["Input", "Cores", "Conv useful FLOPs/cycle", "% of 32", "% measured FMA",
               "Valid conv trials", "Graph IPC", "Graph misses M", "Graph GHz estimate"], core_rows), "")
    port_rows = []
    for threads in PROFILE_TEAMS:
        rows = [row for row in profiles["ports", 1024, threads]["pmu"]
                if row["kind"] == "forward" and row["counter_valid"] and row["cycles"]]
        rates = [median(row[port] / row["cycles"] for row in rows) if rows else None
                 for port in ("port_0", "port_1", "port_5")]
        port_rows.append([threads, *[show(rate, 3) for rate in rates], len(rows)])
    add(table(["1024 cores", "Port 0 dispatch/cycle", "Port 1", "Port 5", "Valid samples"], port_rows), "",
        "Port rates include non-FMA µops. They describe dispatch and cannot independently establish the limiting port. "
        "Cache miss events describe core PMU counts. Socket-wide memory-controller traffic was unavailable with the "
        "account's available perf configuration. The raw access test reported both IMC events as unsupported. "
        "Effective bandwidth uses logical tensor bytes.", "",
        f"The 16 KiB AVX-512 store ring reached {store_peak:.3f} actual 64-byte stores/core-cycle. "
        "The table below reports warmed public kernel fixtures normalized to 64-byte output stores. "
        "Large footprints are above one socket's 11 MiB LLC. They are working-set tests with possible cache reuse.", "",
        table(["Kernel", "Regime", "Fixture", "Tensor bytes", "Effective GB/s", "64 B outputs/cycle"], memory_rows), "")
    bandwidth = []
    rows = profiles["core", 2048, 8]["wall"]
    for key in ("silu", "pool", "add", "concat", "upconcat"):
        trials = group([row for row in rows if row["kind"] == key], ("trial",))
        bandwidth.append([LABELS[key], show(median(sum(row["logical_bytes"] for row in values) /
                                                sum(row["elapsed_ns"] for row in values)
                                                for values in trials.values()))])
    add(table(["2048 at 8 cores, in-graph operator", "Logical GB/s"], bandwidth), "",
        "Pooling traffic counts one source tensor read and one output write per pass. This normalization omits reuse and repeated tap loads.", "")
    focus = op[1024, 8]
    whole = focus["forward"]
    one = op[1024, 1]
    conv_part = (focus["conv1"] + focus["conv3"]) / whole
    serial_part = sum(focus[key] for key in ("silu", "pool", "add", "concat", "upconcat")) / whole
    fork_ns = float(re.search(r"empty_region_ns=([\d.]+)", (root / "profile/empty-8.log").read_text())[1])
    fwd_estimate = fork_ns * 45 / 1e6
    chosen = [(focus["conv3"] * 0.10, "Convolution scheduling"),
              ((focus["silu"] + focus["pool"]) * 0.50, "Existing SiLU and pooling wrappers"),
              (focus["concat"], "Direct destinations at layers 17 and 20"),
              (fwd_estimate, "Persistent OpenMP team")]
    ranks = sorted(chosen, reverse=True)
    ideas = {
        "Convolution scheduling": ("The measured 3×3 budget makes this the first convolution target. "
            "Vary existing task partitioning and scheduling on expensive C2f 3×3 and stride-2 calls. "
            "A 10% class improvement is the estimate below. Reuse the fused 1×1/3×3 implementations, weights and CHW16. "
            "No kernel changes in the initial sweep. If existing knobs cannot change the hotspot, isolate tile reuse "
            "and spill evidence before proposing an approved kernel edit. Risk is medium due to cache contention and worker imbalance."),
        "Existing SiLU and pooling wrappers": ("Start with vector-aligned, independent SiLU spans and CHW16 channel "
            "blocks for pooling, where the current API permits partitioning. A 2× improvement for those two classes "
            "is the estimate below. Reuse the exact SiLU and max pooling implementations, with a size threshold. "
            "No kernel edit planned. Risk is medium because splitting must preserve the arithmetic lanes, alias contracts "
            "and the three serial SPPF dependencies."),
        "Direct destinations at layers 17 and 20": ("The estimate below is the measured concat budget before any "
            "producer-side cost. Preserve skip lifetimes and check first-fit workspace aliasing. Reuse the existing "
            "concat as fallback. No kernel edit in a graph-placement prototype. Multi-region convolution would "
            "require approval. Risk is medium to high because both producers and consumers use borrowed CHW16 views."),
        "Persistent OpenMP team": ("The estimate below is 45 empty-region launches at 8T. Defer a persistent runtime "
            "until task-level evidence shows significant production synchronization overhead. A persistent team may "
            "change kernel scheduling and needs approval if a kernel edit becomes necessary. Risk is high because "
            "of lifetime, barriers and workspace concurrency."),
    }
    add("## P2 proposal for review", "",
        f"At 1024 and eight cores, Conv+BN accounts for {conv_part:.1%} of the instrumented forward. "
        f"Serial SiLU, pooling, residual add, concat and fused upconcat account for {serial_part:.1%}. "
        f"SiLU plus pooling takes {one['silu'] + one['pool']:.2f} ms at one core and "
        f"{focus['silu'] + focus['pool']:.2f} ms at eight. "
        f"The empty-region probe budgets {fwd_estimate:.2f} ms for 45 launches at eight cores. "
        "It measures launch and join in isolation. Production synchronization and imbalance remain in the convolution times. "
        "Hardware rates and scaling identify headroom. Register spills, issue limits, cache reuse and DRAM bandwidth "
        "remain hypotheses until isolated shape experiments or controller counters establish their contribution.", "",
        "Order by estimated wall-time opportunity at 1024 and eight cores. Estimates are conditional and overlap.", "")
    for savings, name in ranks:
        add(f"- **{name}** — approximately {savings:.2f} ms ({savings / whole:.1%}). {ideas[name]}")
    add("", "Keep the verified allocation-free CHW16 graph, prepacked weights, parameter archive compatibility, "
        "direct C2f/SPPF, fused upconcat, residual add, and current SiLU. Any proposal to change SiLU or another "
        "production kernel requires approval. Conv+SiLU fusion and CHW32 require separate numerical and layout evidence. "
        "For every accepted P2 change rerun the native and sanitizer suite, all boundary/output checks at all three "
        "resolutions, and isolated plus full-graph pinned measurements against this frozen baseline. "
        "P2 starts after review of this P0–P1 report.", "",
        "## Reproduction and raw evidence", "",
        "The experiment sources and commands are in [benchmarks/e2e_exp](../benchmarks/e2e_exp/README.md). "
        "The evidence bundle contains compiler and CPU metadata, raw latency and profile CSV/JSON, the A/B samples, "
        "correctness logs, perf outputs, and the upstream comparison. It excludes checkpoint and parameter payloads.")
    summary = {"latency": serialized, "convolution": [
        dict(data, side=side, threads=threads) for (side, threads), data in cores.items()],
        "regression": {"previous": old, "fused": new, "median_change_pct": regression,
                       "paired_median_delta_ms": paired, "paired_bootstrap_ms": ci, "pairs_slower": slower},
        "peak_fma_flops_per_cycle": fmas, "l1_64byte_stores_per_cycle": store_peak,
        "store_throughput": memory_rows, "layer_medians_at_8t_ms": layer_map,
        "operator_groups": [dict(data, side=side, threads=threads) for (side, threads), data in op.items()]}
    return "\n".join(blocks) + "\n", summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results
    if (root / "noise-status").read_text().strip() != "0":
        raise RuntimeError("Noise repeat runner did not finish successfully")
    comparisons = correct(root)
    latencies, latency_files = latency(root)
    profiles = profile(root, latency_files)
    peak_trials = effective_peaks(root)
    memory_rows, store_peak = memory_peak(root)
    report, summary = render(root, comparisons, latencies, latency_files, profiles, peak_trials, memory_rows, store_peak)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "YOLOV8S_P2_PROFILE_REPORT.md").write_text(report)
    print("Verified complete correctness, timing and profiling evidence and rendered the report.")


if __name__ == "__main__":
    main()
