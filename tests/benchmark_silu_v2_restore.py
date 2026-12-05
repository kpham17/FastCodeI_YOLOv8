"""Compare three SiLU libraries on real YOLOv8s P1 preactivations and forwards."""

import argparse
import csv
import ctypes as C
import json
import math
import os
from pathlib import Path
import platform
import shlex
import statistics
import struct
import sys

from benchmark_yolov8s_p1 import CoreCycles, command_output, file_digest, measure


SIZES = (640, 1024, 2048)
VARIANTS = ("current", "stock", "guarded")
SILU_TOLERANCE = (2e-6, 6e-7)
RELATIVE_THRESHOLD = 1e-5
UNWRITTEN = 0x7FC0FEED
MIN_TIMED_ELEMENTS = 1 << 20
PORT_SITES = ("model.0", "model.8.cv2", "model.21.cv2")
ERROR_COUNTS = ("violations", "nonfinite", "reference_nonfinite", "unwritten")
ERROR_MAXIMA = ("max_abs_error", "max_rel_error")
IDENTITY_COLUMNS = ("side", "variant", "site", "channels", "height", "width", "elements")
ERROR_COLUMNS = (*ERROR_COUNTS, *ERROR_MAXIMA, "passed")
TIMING_COLUMNS = ("min_ms", "median_ms", "max_ms", "core_cycle_valid_trials", "median_core_cycles")
TENSOR_COLUMNS = (*IDENTITY_COLUMNS, "input_min", "input_max", *ERROR_COLUMNS,
                  "calls_per_trial", *TIMING_COLUMNS, "elements_per_core_cycle")
TRIAL_COLUMNS = ("side", "scope", "variant", "site", "elements_per_call", "calls", "trial",
                 "elapsed_ms", "core_cycles", "counter_raw_cycles", "counter_enabled_ns",
                 "counter_running_ns", "raw_event", "raw_encoding", "counter_raw_event",
                 "port_dispatch_count")
PORT_COLUMNS = (*IDENTITY_COLUMNS, "raw_event", "raw_encoding", "calls_per_trial", "valid_trials",
                "median_dispatch_count_per_call", "dispatches_per_element", "counter_status")


class RawDispatch(CoreCycles):
    """A caller-specified Linux x86-64 raw PMU event on the same user thread."""

    def __init__(self, encoding):
        super().__init__()
        self.encoding = encoding

    def __enter__(self):
        if sys.platform != "linux" or platform.machine() != "x86_64":
            self.problem = "raw perf events require Linux x86-64"
            return self

        # PERF_TYPE_RAW with enabled/running times, user mode only.
        event = C.create_string_buffer(64)
        struct.pack_into("=IIQQQQQ", event, 0, 4, len(event), self.encoding, 0, 0, 3,
                         (1 << 5) | (1 << 6))
        syscall = C.CDLL(None, use_errno=True).syscall
        syscall.restype = C.c_long
        fd = syscall(C.c_long(298), C.byref(event), C.c_int(0), C.c_int(-1), C.c_int(-1), C.c_ulong(8))
        if fd < 0:
            self.problem = f"perf_event_open: {os.strerror(C.get_errno())}"
        else:
            self.fd = fd
        return self


def parse_event(value):
    name, separator, code = value.partition("=")
    try:
        encoding = int(code, 0)
    except ValueError:
        encoding = -1
    if not separator or not name or not 0 <= encoding < 1 << 64:
        raise argparse.ArgumentTypeError("raw event must be NAME=ENCODING, for example port_0=0x1a1")
    return name, encoding


def compare_chw16(actual, expected, tolerance):
    """Compare every logical element while bounding temporary conversions."""
    import numpy as np

    batch, channels, height, width = expected.shape
    if (batch != 1 or channels % 16 or actual.size != expected.numel()
            or actual.ctypes.data % 64):
        raise ValueError(f"invalid CHW16 span for expected shape {tuple(expected.shape)}")
    atol, rtol = tolerance
    actual = actual.reshape(channels // 16, -1, 16)
    reference = expected.contiguous().numpy().reshape(channels // 16, 16, height * width)
    counts = dict.fromkeys(ERROR_COUNTS, 0)
    maxima = dict.fromkeys(ERROR_MAXIMA, 0.0)
    for observed_block, expected_block in zip(actual, reference):
        for start in range(0, len(observed_block), 16384):
            stop = start + 16384
            got = observed_block[start:stop]
            want = expected_block[:, start:stop].T
            got_finite = np.isfinite(got)
            want_finite = np.isfinite(want)
            finite = got_finite & want_finite
            counts["unwritten"] += int(np.count_nonzero(got.view(np.uint32) == UNWRITTEN))
            counts["nonfinite"] += got.size - int(np.count_nonzero(got_finite))
            counts["reference_nonfinite"] += want.size - int(np.count_nonzero(want_finite))
            counts["violations"] += got.size - int(np.count_nonzero(finite))
            error = np.abs(np.subtract(got[finite], want[finite], dtype=np.float64))
            abs_ref = np.abs(want[finite].astype(np.float64))
            counts["violations"] += int(np.count_nonzero(error > atol + rtol * abs_ref))
            maxima["max_abs_error"] = max(maxima["max_abs_error"], float(error.max(initial=0)))
            relative = abs_ref > RELATIVE_THRESHOLD
            maximum = (error[relative] / abs_ref[relative]).max(initial=0)
            maxima["max_rel_error"] = max(maxima["max_rel_error"], float(maximum))
    return {**counts, **maxima, "passed": not any(counts.values())}


def kernel_call(kernel, source, output):
    from yolov8s_p0_reference import span

    source_ptr, count = span(source)
    output_ptr, _ = span(output)

    def run(calls=1):
        for _ in range(calls):
            kernel(source_ptr, output_ptr, count)

    return run


def timing_summary(samples, calls):
    elapsed = [row["elapsed_ms"] / calls for row in samples]
    valid_cycles = [row["core_cycles"] / calls for row in samples if row.get("core_cycles") is not None]
    return {
        "min_ms": min(elapsed), "median_ms": statistics.median(elapsed), "max_ms": max(elapsed),
        "core_cycle_valid_trials": len(valid_cycles),
        "median_core_cycles": statistics.median(valid_cycles) if len(valid_cycles) == len(samples) else None,
    }


def trials(operation, repeats, warmups, trial_count, counter, identity, scope, writer):
    samples = list(measure(operation, warmups, trial_count, counter))
    writer.writerows({"side": identity["side"], "scope": scope, "variant": identity["variant"],
                      "site": identity["site"], "elements_per_call": identity.get("elements"),
                      "calls": repeats, **sample} for sample in samples)
    return timing_summary(samples, repeats)


def probe_ports(runs, tensor_info, calls, args, writers):
    for event_name, encoding in args.port_event:
        with RawDispatch(encoding) as counter:
            for variant, run in runs.items():
                valid = []
                for sample in measure(lambda: run(calls), args.silu_warmups, args.silu_trials, counter):
                    sample.pop("core_cycles", None)
                    count = sample.pop("counter_raw_cycles", None)
                    if (count is not None and sample["counter_enabled_ns"] == sample["counter_running_ns"]
                            and sample["counter_running_ns"] > 0):
                        dispatches = count
                        valid.append(count / calls)
                    else:
                        dispatches = None
                    writers["trials"].writerow({
                        "side": tensor_info["side"], "scope": "silu_raw_port", "variant": variant,
                        "site": tensor_info["site"], "elements_per_call": tensor_info["elements"],
                        "calls": calls, "raw_event": event_name, "raw_encoding": hex(encoding),
                        "counter_raw_event": count, "port_dispatch_count": dispatches, **sample,
                    })
                median = statistics.median(valid) if len(valid) == args.silu_trials else None
                writers["ports"].writerow({
                    **tensor_info, "variant": variant, "raw_event": event_name, "raw_encoding": hex(encoding),
                    "calls_per_trial": calls, "valid_trials": len(valid),
                    "median_dispatch_count_per_call": median,
                    "dispatches_per_element": median / tensor_info["elements"] if median is not None else None,
                    "counter_status": counter.problem or "opened",
                })


def probe_tensor(activation, kernels, site, side, args, counter, writers):
    import numpy as np
    from torch.nn.functional import silu
    from yolov8s_p0_reference import aligned

    batch, channels, height, width = activation.shape
    if batch != 1 or channels % 16:
        raise ValueError(f"{site} has unexpected activation shape {tuple(activation.shape)}")
    elements = activation.numel()
    packed = aligned(elements)
    packed.reshape(-1, height, width, 16)[...] = (
        activation.contiguous().numpy().reshape(-1, 16, height, width).transpose(0, 2, 3, 1))
    output = aligned(elements)
    if packed.ctypes.data % 64 or output.ctypes.data % 64:
        raise RuntimeError("stand-alone buffers must be 64-byte aligned")
    reference = silu(activation)
    tensor_info = {"side": side, "site": site, "channels": channels, "height": height,
                   "width": width, "elements": elements}
    limits = {}
    for key, value in (("input_min", float(packed.min())), ("input_max", float(packed.max()))):
        limits[key] = value if math.isfinite(value) else None
    repeats = max(1, (MIN_TIMED_ELEMENTS + elements - 1) // elements)
    rows = []
    runs = {variant: kernel_call(kernel, packed, output) for variant, kernel in kernels.items()}
    for variant, run in runs.items():
        identity = {**tensor_info, "variant": variant}
        timing = trials(lambda: run(repeats), repeats, args.silu_warmups, args.silu_trials,
                        counter, identity, "silu", writers["trials"])
        output.view(np.uint32).fill(UNWRITTEN)
        run()
        accuracy = compare_chw16(output, reference, SILU_TOLERANCE)
        cycles = timing["median_core_cycles"]
        row = {**identity, **limits, **accuracy, "calls_per_trial": repeats, **timing,
               "elements_per_core_cycle": elements / cycles if cycles else None}
        rows.append(row)
        writers["tensors"].writerow(row)
    if site in PORT_SITES:
        probe_ports(runs, tensor_info, repeats, args, writers)
    return rows


def measure_reference(model, tensor, kernels, args, counter, writers):
    from torch.nn import SiLU
    from yolov8s_p0_reference import get_layers
    from yolov8s_p1_reference import reference_forward

    layers = get_layers(model, require_checkpoint=True)
    capture_sites = {}
    for name, wrapper in layers.items():
        if isinstance(wrapper.act, SiLU):
            capture_sites[name] = getattr(wrapper, "bn", wrapper.conv)
    if len(capture_sites) != 45 or len({id(module) for module in capture_sites.values()}) != 45:
        raise ValueError("expected 45 distinct SiLU preactivation sites in the verified non-Detect graph")

    seen, rows, hooks = set(), [], []

    def capture(name, activation):
        if name in seen:
            raise ValueError(f"unexpected repeated SiLU preactivation at {name}")
        seen.add(name)
        # Rotate the starting variant across sites while keeping the buffers identical.
        order = (len(seen) - 1) % len(VARIANTS)
        ordered = {name: kernels[name] for name in (*VARIANTS[order:], *VARIANTS[:order])}
        rows.extend(probe_tensor(activation, ordered, name, tensor.shape[-1], args, counter, writers))

    try:
        for name, module in capture_sites.items():
            def hook(_module, _inputs, activation, name=name):
                capture(name, activation)

            # The Conv wrappers may share the same activation object. Each BN
            # (or the convolution in a folded wrapper) has its own output.
            hooks.append(module.register_forward_hook(hook))
        outputs = reference_forward(model, tensor)
    finally:
        for hook in hooks:
            hook.remove()
    if seen != capture_sites.keys():
        raise ValueError(f"P1 reference skipped SiLU sites: {sorted(capture_sites.keys() - seen)}")
    return outputs, rows


def measure_graph(natives, tensor, expected, args, counter, writers):
    from yolov8s_p1_reference import DIRECT, FINAL_LAYERS, GRAPH_TOLERANCE

    side = tensor.shape[-1]
    offset = SIZES.index(side) % len(VARIANTS)
    order = (*VARIANTS[offset:], *VARIANTS[:offset])
    records = {}
    for variant in order:
        with natives[variant].workspace(side, DIRECT) as workspace:
            workspace.pack(tensor)
            timing = trials(workspace.forward, 1, args.warmups, args.trials, counter,
                            {"side": side, "variant": variant, "site": "layers_0_21"},
                            "p1_direct", writers["trials"])
            features = []
            for layer, actual, reference in zip(FINAL_LAYERS, workspace.forward(), expected):
                if actual.shape != tuple(reference.shape[1:]):
                    raise ValueError(f"{variant} layer {layer} returned unexpected shape {actual.shape}")
                channels, height, width = actual.shape
                accuracy = compare_chw16(actual.chw16(), reference, GRAPH_TOLERANCE)
                feature = {"side": side, "variant": variant, "site": f"model.{layer}",
                           "channels": channels, "height": height, "width": width,
                           "elements": actual.count, **accuracy}
                features.append(feature)
                writers["features"].writerow(feature)
            memory = {field: getattr(workspace.stats, field) for field, _ in workspace.stats._fields_}
            records[variant] = {**timing, "outputs": features, "workspace": memory,
                                "passed": all(feature["passed"] for feature in features)}
    current = records["current"]
    for record in records.values():
        if record["workspace"] != current["workspace"]:
            raise ValueError(f"expected identical P1_DIRECT workspace requirements at {side}")
        record["speedup_vs_current"] = current["median_ms"] / record["median_ms"]
        current_cycles, cycles = current["median_core_cycles"], record["median_core_cycles"]
        record["core_cycle_speedup_vs_current"] = current_cycles / cycles if current_cycles and cycles else None
    return records


def summarize_tensors(rows):
    records = {}
    for variant in VARIANTS:
        tensors = [row for row in rows if row["variant"] == variant]
        total = sum(row["elements"] for row in tensors)
        cycle_values = [row["median_core_cycles"] for row in tensors if row["median_core_cycles"] is not None]
        cycles = sum(cycle_values) if len(cycle_values) == len(tensors) else None
        counts = {field: sum(row[field] for row in tensors) for field in ERROR_COUNTS}
        records[variant] = {
            "tested_tensors": len(tensors), "elements": total, **counts,
            **{field: max(row[field] for row in tensors) for field in ERROR_MAXIMA},
            "failed_tensors": sum(not row["passed"] for row in tensors),
            "passed": not any(counts.values()), "violation_fraction": counts["violations"] / total,
            "sum_tensor_median_ms": sum(row["median_ms"] for row in tensors),
            "sum_tensor_median_core_cycles": cycles,
            "elements_per_core_cycle": total / cycles if cycles else None,
        }
    return records


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Exact verified P0 yolov8s.pt")
    parser.add_argument("--image", required=True, type=Path, help="Local bus.jpg")
    parser.add_argument("--params", required=True, type=Path, help="Verified P0 archive directory")
    for variant in VARIANTS:
        parser.add_argument(f"--{variant}", required=True, type=Path, help=f"P1 shared library with {variant} SiLU")
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    parser.add_argument("--out", required=True, type=Path, help="New directory for CSVs and summary.json")
    parser.add_argument("--warmups", type=int, default=2, help="P1_DIRECT warmups (default: 2)")
    parser.add_argument("--trials", type=int, default=5, help="P1_DIRECT timed trials (default: 5)")
    parser.add_argument("--silu-warmups", type=int, default=2, help="SiLU warmups (default: 2)")
    parser.add_argument("--silu-trials", type=int, default=7, help="SiLU timed trials (default: 7)")
    parser.add_argument("--port-event", action="append", default=[], type=parse_event, metavar="NAME=ENCODING",
                        help="Optional raw user-mode port event on the three probe sites; repeat per event")
    args = parser.parse_args()
    if min(args.warmups, args.silu_warmups) < 1 or min(args.trials, args.silu_trials) < 2:
        parser.error("use at least one warmup and two trials per scope")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("each input size must appear only once")
    if len({name for name, _ in args.port_event}) != len(args.port_event):
        parser.error("each raw event must have a unique name")
    if args.out.exists():
        parser.error("--out must be a new directory")
    files = [args.checkpoint, args.image, *(getattr(args, variant) for variant in VARIANTS),
             *(args.params / name for name in ("params.tsv", "params.f32", "provenance.json"))]
    for path in files:
        if not path.is_file():
            parser.error(f"required file not found: {path}")
    if len({getattr(args, variant).resolve() for variant in VARIANTS}) != len(VARIANTS):
        parser.error("use three separate shared libraries")
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if affinity is None or len(affinity) != 1:
        parser.error("pin the benchmark to one idle logical CPU with Linux taskset -c CPU")
    return args, files, affinity


def main():
    from contextlib import ExitStack

    args, files, affinity = parse_args()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"

    import torch
    import ultralytics
    from yolov8s_p0_reference import FLOAT_PTR
    from yolov8s_p1_reference import GRAPH_TOLERANCE, Native, ensure_archive, load_reference, make_input

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_reference(args.checkpoint)
    archive = ensure_archive(model, args.checkpoint, args.params)
    args.out.mkdir(parents=True, exist_ok=False)
    command = ["taskset", "-c", str(affinity[0]), sys.executable, *sys.argv]
    report = {
        "argv": command, "reproduction_command": shlex.join(command), "working_directory": str(Path.cwd()),
        "files_sha256": {str(path.resolve()): file_digest(path) for path in files},
        "checkpoint_sha256": archive["checkpoint_sha256"], "input": str(args.image.resolve()),
        "libraries": {variant: str(getattr(args, variant).resolve()) for variant in VARIANTS},
        "sizes": args.sizes, "warmups": args.warmups, "trials": args.trials,
        "silu_warmups": args.silu_warmups, "silu_trials": args.silu_trials,
        "silu_min_elements_per_trial": MIN_TIMED_ELEMENTS,
        "host": platform.node(), "logical_cpu_affinity": affinity, "lscpu": command_output("lscpu"),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "torch_intraop_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "graph_tolerance": dict(zip(("atol", "rtol"), GRAPH_TOLERANCE)),
        "strict_silu_tolerance": dict(zip(("atol", "rtol"), SILU_TOLERANCE)),
        "max_rel_reference_magnitude_above": RELATIVE_THRESHOLD,
        "port_events": {name: hex(encoding) for name, encoding in args.port_event},
        "port_probe_sites": PORT_SITES if args.port_event else (),
        "notes": [
            "P1 covers layers 0–21, including 45 SiLUs. Detect is outside the P1 scope.",
            "All three stand-alone calls use the same 64-byte-aligned CHW16 source and out-of-place sink.",
            "PyTorch SiLU and sentinel-based output checks run outside timing. Unwritten lanes also count as nonfinite and strict violations.",
            "The same prepacked RGB input and P1_DIRECT graph are used for whole-graph timing. Loading, packing, warmup, and final-feature accuracy checks run outside timed trials.",
            "Elapsed times and core cycles in silu_tensors.csv are per call. Raw trials.csv rows give full batch counts and times, including the Python repetition loop and ctypes call overhead.",
            "Core cycles are user-mode hardware CPU cycles for the calling thread. Missing or multiplexed counters have no derived cycle rate.",
            "Optional raw PMU codes are host-specific. Intel UOPS_DISPATCHED_PORT events count user-mode dispatch activity on a named port, including non-FP uops.",
            "Correctness is evaluated independently of timing. Only the P0 real-activation tolerance qualifies stand-alone SiLU.",
        ],
        "results": [],
    }
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        counter = stack.enter_context(CoreCycles())
        writers, streams = {}, []
        for name, filename, columns in (("tensors", "silu_tensors.csv", TENSOR_COLUMNS),
                                        ("trials", "trials.csv", TRIAL_COLUMNS),
                                        ("features", "graph_features.csv", (*IDENTITY_COLUMNS, *ERROR_COLUMNS)),
                                        ("ports", "silu_ports.csv", PORT_COLUMNS)):
            stream = stack.enter_context((args.out / filename).open("w", newline="", encoding="utf-8"))
            streams.append(stream)
            writers[name] = csv.DictWriter(stream, fieldnames=columns)
            writers[name].writeheader()
        natives = {variant: stack.enter_context(Native(getattr(args, variant), args.params)) for variant in VARIANTS}
        kernels = {variant: native.lib.silu_f32 for variant, native in natives.items()}
        for function in kernels.values():
            function.argtypes = [FLOAT_PTR, FLOAT_PTR, C.c_size_t]
            function.restype = None
        report["prepared_weight_bytes"] = {variant: native.weight_bytes for variant, native in natives.items()}
        for side in args.sizes:
            print(f"Benchmarking {side}×{side}", flush=True)
            tensor = make_input(side, args.image)
            expected, rows = measure_reference(model, tensor, kernels, args, counter, writers)
            silu = summarize_tensors(rows)
            graph = measure_graph(natives, tensor, expected, args, counter, writers)
            report["results"].append({"side": side, "silu": silu, "p1_direct": graph})
            for stream in streams:
                stream.flush()
            for variant in VARIANTS:
                scope = silu[variant]
                print(f"  {variant:7s} SiLU violations={scope['violations']}/{scope['elements']} "
                      f"P1_DIRECT {graph[variant]['median_ms']:.3f} ms "
                      f"(feature correctness {'pass' if graph[variant]['passed'] else 'fail'})", flush=True)
            del tensor, expected
        report["core_cycle_status"] = counter.problem or "opened; see per-trial validity"
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
