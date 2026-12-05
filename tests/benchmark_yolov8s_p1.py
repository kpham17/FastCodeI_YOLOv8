"""Benchmark CPU FP32 YOLOv8s layers 0–21 using the same input and checkpoint."""

import argparse
import csv
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import statistics
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


SIZES = (640, 1024, 2048)
NATIVE_MODES = (("native_baseline", 0), ("native_direct", 1))
PYTORCH = "pytorch_fused"
BODY = 22
C2F_LAYERS = (2, 4, 6, 8, 12, 15, 18, 21)
CONV_LAYERS = (0, 1, 3, 5, 7, 16, 19)
DIVISORS = (2, 4, 4, 8, 8, 16, 16, 32, 32, 32, 16, 16, 16, 8, 8, 8, 16, 16, 16, 32, 32, 32)
TRIAL_COLUMNS = ("side", "backend", "scope", "stage", "trial", "elapsed_ms", "core_cycles",
                 "counter_raw_cycles", "counter_enabled_ns", "counter_running_ns")


class CoreCycles:
    """Linux x86-64 calling-thread hardware core cycles, excluding kernel and hypervisor."""

    def __init__(self):
        self.fd = None
        self.problem = None

    def __enter__(self):
        if sys.platform != "linux" or platform.machine() != "x86_64":
            self.problem = "perf_event_open is supported by this harness on Linux x86-64"
            return self

        # perf_event_attr version 0: hardware cycles; enabled/running times;
        # exclude kernel and hypervisor. pid=0, cpu=-1 tracks the calling thread.
        event = C.create_string_buffer(64)
        struct.pack_into("=IIQQQQQ", event, 0, 0, len(event), 0, 0, 0, 3, (1 << 5) | (1 << 6))
        syscall = C.CDLL(None, use_errno=True).syscall
        syscall.restype = C.c_long
        fd = syscall(C.c_long(298), C.byref(event), C.c_int(0), C.c_int(-1), C.c_int(-1), C.c_ulong(8))
        if fd < 0:
            self.problem = f"perf_event_open: {os.strerror(C.get_errno())}"
        else:
            self.fd = fd
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.fd is not None:
            os.close(self.fd)

    def sample(self):
        if self.fd is None or self.problem is not None:
            return None
        try:
            return struct.unpack("=QQQ", os.read(self.fd, 24))
        except (OSError, struct.error) as error:
            self.problem = f"perf_event read: {error}"
            return None


def counter_delta(start, end):
    if start is None or end is None:
        return {}
    cycles, enabled, running = (last - first for first, last in zip(start, end))
    return {
        "core_cycles": cycles if cycles > 0 and enabled == running and running > 0 else None,
        "counter_raw_cycles": cycles,
        "counter_enabled_ns": enabled,
        "counter_running_ns": running,
    }


def timed(operation):
    before = perf_counter_ns()
    result = operation()
    return result, (perf_counter_ns() - before) / 1e6


def measure(operation, warmups, trials, counter):
    for _ in range(warmups):
        operation()
    for trial in range(1, trials + 1):
        start = counter.sample()
        result, elapsed_ms = timed(operation)
        end = counter.sample()
        del result
        yield {"trial": trial, "elapsed_ms": elapsed_ms, **counter_delta(start, end)}


def trace_stage(layer):
    if layer in (10, 13):
        return None
    return {11: "10-11", 14: "13-14"}.get(layer, str(layer))


TRACE_STAGES = tuple(stage for layer in range(BODY) if (stage := trace_stage(layer)) is not None)


def capture_boundaries(operation, sample):
    boundaries = []

    def trace(layer, _feature):
        if layer not in (10, 13):
            boundaries.append((layer, sample()))

    start = sample()
    operation(trace)
    if tuple(trace_stage(layer) for layer, _ in boundaries) != TRACE_STAGES:
        raise RuntimeError("Timed trace did not visit all graph stages in order")
    return start, [timestamp for _, timestamp in boundaries]


def profile_stages(operation, warmups, trials, counter):
    for _ in range(warmups):
        operation(None)
    for trial in range(1, trials + 1):
        start, stamps = capture_boundaries(operation, perf_counter_ns)
        for stage, first, last in zip(TRACE_STAGES, [start, *stamps], stamps):
            yield {"trial": trial, "stage": stage, "elapsed_ms": (last - first) / 1e6}
    if counter.fd is not None and counter.problem is None:
        for trial in range(1, trials + 1):
            start, stamps = capture_boundaries(operation, counter.sample)
            for stage, first, last in zip(TRACE_STAGES, [start, *stamps], stamps):
                yield {"trial": trial, "stage": stage, **counter_delta(first, last)}


def fold_body(wrappers):
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    for conv in wrappers.values():
        if hasattr(conv, "bn"):
            conv.conv = fuse_conv_bn_eval(conv.conv, conv.bn)
            del conv.bn
            conv.forward = conv.forward_fuse


def conv_flops(cin, cout, kernel, stride, in_side, out_side):
    """Two FLOPs per logical multiply-add, excluding zero padding and padded RGB channels."""
    pad = kernel // 2
    valid_taps = sum(
        max(0, min(in_side, i * stride - pad + kernel) - max(0, i * stride - pad))
        for i in range(out_side)
    )
    return 2 * cin * cout * valid_taps**2


def graph_accounting(side, layers, model):
    stages = {stage: {} for stage in TRACE_STAGES}
    for name, (cin, cout, kernel, stride, _) in layers.items():
        layer = int(name.split(".")[1])
        out_side = side // DIVISORS[layer]
        stage = stages[str(layer)]
        stage["useful_conv_flops"] = stage.get("useful_conv_flops", 0) + conv_flops(
            cin, cout, kernel, stride, stride * out_side, out_side
        )

    for layer in C2F_LAYERS:
        block = model.model[layer]
        # Split of the first pair of slices and concat of all produced slices.
        stages[str(layer)]["direct_eliminated_copy_bytes"] = (
            (4 + len(block.m)) * block.c * (side // DIVISORS[layer]) ** 2 * 4
        )
    stages["9"]["direct_eliminated_copy_bytes"] = 4 * 256 * (side // 32) ** 2 * 4

    for stage, channels, skip_channels, divisor in (("10-11", 512, 256, 16), ("13-14", 256, 128, 8)):
        expanded = channels * (side // divisor) ** 2 * 4
        skip = skip_channels * (side // divisor) ** 2 * 4
        source = expanded // 4
        stages[stage].update(
            direct_eliminated_copy_bytes=expanded,
            native_direct={"logical_load_bytes": source + skip, "store_bytes": expanded + skip},
            native_baseline={"logical_load_bytes": source + expanded + skip, "store_bytes": 2 * expanded + skip},
        )
    for stage, channels, divisor in (("17", 384, 16), ("20", 768, 32)):
        payload = channels * (side // divisor) ** 2 * 4
        for backend, _ in NATIVE_MODES:
            stages[stage][backend] = {"logical_load_bytes": payload, "store_bytes": payload}
    stages["input_pack"] = {
        backend: {"logical_load_bytes": 3 * side**2 * 4, "store_bytes": 16 * side**2 * 4}
        for backend, _ in NATIVE_MODES
    }
    return stages


def torch_allocations(operation, directory):
    from torch.profiler import ProfilerActivity, profile

    # Read individual allocation events from the public trace export. CPU memory
    # counters cover PyTorch allocator events, including the output tensors.
    with TemporaryDirectory(prefix=".allocations-", dir=directory) as temporary:
        trace = Path(temporary) / "trace.json"
        try:
            with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as profiler:
                output = operation()
            profiler.export_chrome_trace(str(trace))
        except (RuntimeError, OSError) as error:
            return {"allocation_count": None, "peak_new_allocated_bytes": None, "error": str(error)}
        del output
        events = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
    memory = [event["args"] for event in events if event.get("name") == "[memory]"
              and event["args"].get("Device Type") == 0]
    return {
        "allocation_count": sum(event["Bytes"] > 0 for event in memory) if memory else None,
        "peak_new_allocated_bytes": max(event["Total Allocated"] for event in memory) if memory else None,
    }


def summary_rows(rows, accounting):
    groups = {}
    for row in rows:
        key = (row["scope"], row["stage"], row["backend"])
        groups.setdefault(key, []).append(row)

    summaries = []
    medians = {
        key: statistics.median(row["elapsed_ms"] for row in group if "elapsed_ms" in row)
        for key, group in groups.items()
    }
    for (scope, stage, backend), group in groups.items():
        elapsed = [row["elapsed_ms"] for row in group if "elapsed_ms" in row]
        cycles = [row["core_cycles"] for row in group if row.get("core_cycles") is not None]
        median_ms = medians[scope, stage, backend]
        base_ms = medians.get((scope, stage, "native_baseline"))
        torch_ms = medians.get((scope, stage, PYTORCH))
        cycle_count = len(cycles)
        # Do not derive rates if any repetition had multiplexing or a missing counter.
        median_cycles = statistics.median(cycles) if cycle_count == len(elapsed) else None
        stage_work = accounting.get(stage, {})
        record = {
            "side": group[0]["side"], "backend": backend, "scope": scope, "stage": stage,
            "min_ms": min(elapsed), "median_ms": median_ms, "max_ms": max(elapsed),
            "speedup_vs_native_baseline": base_ms / median_ms if base_ms else None,
            "speedup_vs_pytorch_fused": torch_ms / median_ms if torch_ms else None,
            "core_cycle_valid_trials": cycle_count,
            "median_core_cycles": median_cycles,
        }
        if stage_work and backend != PYTORCH:
            record["eliminated_copy_bytes"] = (
                stage_work.get("direct_eliminated_copy_bytes", 0) if backend == "native_direct" else 0
            )
        if "useful_conv_flops" in stage_work:
            record["useful_conv_flops"] = stage_work["useful_conv_flops"]
            if stage in {str(index) for index in CONV_LAYERS} and median_cycles:
                record["useful_conv_flop_per_stage_cycle"] = stage_work["useful_conv_flops"] / median_cycles
        if backend in stage_work:
            traffic = stage_work[backend]
            record.update(traffic)
            record["logical_bandwidth_gb_s"] = sum(traffic.values()) / (1e6 * median_ms)
            record["store_bytes_per_core_cycle"] = traffic["store_bytes"] / median_cycles if median_cycles else None
        summaries.append(record)
    return summaries


def add_rows(rows, side, backend, scope, samples):
    rows.extend({"side": side, "backend": backend, "scope": scope, "stage": "all", **sample}
                for sample in samples)


def benchmark_size(side, native, model, tensor, forward, accounting, args, counter):
    rows, memory = [], []
    warmups, trials = args.warmups, args.trials
    for backend, mode in NATIVE_MODES:
        start = perf_counter_ns()
        with native.workspace(side, mode) as workspace:
            setup_ms = (perf_counter_ns() - start) / 1e6
            stats = workspace.stats
            expected_copies = sum(stage.get("direct_eliminated_copy_bytes", 0) for stage in accounting.values()) if mode else 0
            if stats.eliminated_copy_bytes != expected_copies:
                raise RuntimeError(f"{backend} reported {stats.eliminated_copy_bytes} eliminated copy bytes, expected {expected_copies}")
            _, initial_pack_ms = timed(lambda: workspace.pack(tensor))
            memory.append({
                "side": side, "backend": backend, "workspace_setup_ms": setup_ms,
                "initial_pack_ms": initial_pack_ms, "prepared_weight_bytes": native.weight_bytes,
                "arena_bytes": stats.arena_bytes, "scratch_bytes": stats.scratch_bytes,
                "packed_rgb_bytes": stats.input_bytes,
                "peak_workspace_bytes": stats.arena_bytes + stats.scratch_bytes + stats.input_bytes,
                "eliminated_copy_bytes": stats.eliminated_copy_bytes,
                "allocation_count": 0,
            })

            def rgb_to_features():
                workspace.pack(tensor)
                return workspace.forward()

            add_rows(rows, side, backend, "graph", measure(workspace.forward, warmups, trials, counter))
            add_rows(rows, side, backend, "rgb_to_features", measure(rgb_to_features, warmups, trials, counter))
            add_rows(rows, side, backend, "layer_profile", profile_stages(workspace.forward, warmups, trials, counter))
            packing = measure(lambda: workspace.pack(tensor), warmups, trials, counter)
            add_rows(rows, side, backend, "pack_only", ({**row, "stage": "input_pack"} for row in packing))

    def pytorch_forward(trace=None):
        return forward(model, tensor, trace=trace)

    for scope in ("graph", "rgb_to_features"):
        add_rows(rows, side, PYTORCH, scope, measure(pytorch_forward, warmups, trials, counter))
    add_rows(rows, side, PYTORCH, "layer_profile", profile_stages(pytorch_forward, warmups, trials, counter))
    memory.append({
        "side": side, "backend": PYTORCH,
        "prepared_weight_bytes": sum(p.numel() * p.element_size() for layer in model.model[:BODY] for p in layer.parameters()),
        **torch_allocations(pytorch_forward, args.out),
    })
    return rows, memory


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def command_output(*command):
    try:
        return subprocess.check_output(command, text=True, timeout=5, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local pretrained YOLOv8s checkpoint")
    parser.add_argument("--image", type=Path, help="Input image. Omit for a seeded synthetic RGB input.")
    parser.add_argument("--library", type=Path, required=True, help="Built P1 shared library")
    parser.add_argument("--params", type=Path, required=True, help="Exported P0 parameter archive directory")
    parser.add_argument("--sizes", type=int, choices=SIZES, nargs="+", default=SIZES)
    parser.add_argument("--out", type=Path, required=True, help="New directory for trials.csv and summary.json")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if args.warmups < 1 or args.trials < 2:
        parser.error("use at least one warmup and two trials")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("each input size must appear only once")
    if args.out.exists():
        parser.error("--out must be a new directory")
    files = [args.checkpoint, args.library, *(args.params / name for name in ("params.tsv", "params.f32", "provenance.json"))]
    if args.image is not None:
        files.append(args.image)
    for path in files:
        if not path.is_file():
            parser.error(f"required file not found: {path}")
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if affinity is not None and len(affinity) != 1:
        parser.error("pin this process to one idle logical CPU with taskset -c CPU")

    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"
    import torch
    import ultralytics
    from yolov8s_p0_reference import LAYERS, get_layers
    from yolov8s_p1_reference import Native, load_reference, make_input, reference_forward

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    digests = {str(path.resolve()): file_digest(path) for path in files}
    archive = json.loads((args.params / "provenance.json").read_text(encoding="utf-8"))
    if archive["checkpoint_sha256"] != digests[str(args.checkpoint.resolve())]:
        parser.error("parameter archive checkpoint SHA-256 disagrees with --checkpoint")

    args.out.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, *sys.argv]
    if affinity:
        command = ["taskset", "-c", str(affinity[0]), *command]
    report = {
        "argv": command, "reproduction_command": shlex.join(command), "working_directory": str(Path.cwd()),
        "files_sha256": digests, "checkpoint_sha256": archive["checkpoint_sha256"],
        "input": str(args.image) if args.image else "seeded synthetic RGB from make_input",
        "sizes": args.sizes, "warmups": args.warmups, "trials": args.trials,
        "host": platform.node(), "platform": platform.platform(), "logical_cpu_affinity": affinity,
        "lscpu": command_output("lscpu"), "gcc_version": command_output("gcc", "--version"),
        "git_head": command_output("git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"),
        "python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "torch_intraop_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_mkldnn_enabled": torch.backends.mkldnn.enabled,
        "features": [15, 18, 21],
        "scopes": {
            "graph": "Layers 0–21. Native starts with packed RGB and returns CHW16 views. PyTorch takes and returns NCHW tensors.",
            "rgb_to_features": "Contiguous normalized CPU RGB NCHW to features in each backend's native layout. Native packs to CHW16; PyTorch consumes NCHW directly.",
            "pack_only": "Native NCHW-to-CHW16 RGB packing into the existing workspace.",
            "layer_profile": "Incremental trace boundary timings with no tensor copies. Wall and PMU runs are separate. Python callback overhead is included. Adjacent 10–11 and 13–14 each form one stage.",
        },
        "measurement_notes": [
            "Each trial is one forward after warmup. Loading, folding/packing weights, workspace setup, image preprocessing and feature unpacking are outside forward timing.",
            "PyTorch folds BN into each convolution in the 22-layer prefix before timing. All backend scopes stop before Detect.",
            "Allocation counts describe warmed forward. Native counts come from the C allocation regression contract. PyTorch counts visible CPU allocator events from one separate profiled forward. Backend-private allocations may be outside these events.",
            "Native peak workspace is the sum of arena, shared scratch and packed RGB storage. Weights are separate. Eliminated copy bytes count payload once, or twice for the corresponding logical read and write.",
            "Logical memory traffic counts one read per source element per operation and all payload stores. It is independent of DRAM traffic and cache write allocation.",
            "Core cycles use PERF_COUNT_HW_CPU_CYCLES for the measuring thread. A repetition is valid when the counter ran whenever enabled. Missing and multiplexed counters have no derived cycle rate.",
            "Useful convolution FLOPs exclude spatial padding and padded RGB channels and count two FLOPs per multiply-add. Single-convolution stage rates include bias/SiLU and trace overhead. The Xeon Silver 4208 has a 32 FP32 FLOP/core-cycle FMA peak. Full-network stage mixtures have no corresponding FMA ceiling comparison.",
        ],
        "setup_ms": {}, "memory": [], "summaries": [],
    }
    with torch.inference_mode(), CoreCycles() as counter, (args.out / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRIAL_COLUMNS)
        writer.writeheader()
        model, report["setup_ms"]["pytorch_checkpoint_load"] = timed(lambda: load_reference(args.checkpoint))
        wrappers = get_layers(model, require_checkpoint=True)
        _, report["setup_ms"]["pytorch_conv_bn_fold"] = timed(lambda: fold_body(wrappers))
        start = perf_counter_ns()
        with Native(args.library, args.params) as native:
            report["setup_ms"]["native_load_and_prepare"] = (perf_counter_ns() - start) / 1e6
            for side in args.sizes:
                print(f"Benchmarking {side}×{side}", flush=True)
                tensor, report["setup_ms"][f"input_{side}"] = timed(lambda: make_input(side, args.image))
                accounting = graph_accounting(side, LAYERS, model)
                rows, memory = benchmark_size(side, native, model, tensor, reference_forward, accounting, args, counter)
                writer.writerows(rows)
                stream.flush()
                report["memory"].extend(memory)
                summaries = summary_rows(rows, accounting)
                report["summaries"].extend(summaries)
                for summary in summaries:
                    if summary["scope"] in ("graph", "rgb_to_features"):
                        print(f"  {summary['backend']:16s} {summary['scope']:15s} "
                              f"{summary['median_ms']:9.3f} ms median "
                              f"[{summary['min_ms']:.3f}, {summary['max_ms']:.3f}]", flush=True)
                del tensor
        report["core_cycle_status"] = counter.problem or "opened; see valid trial counts"
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
