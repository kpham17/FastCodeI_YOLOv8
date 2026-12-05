"""Measure uninstrumented YOLOv8s CPU forwards on a pinned ece020 CPU team."""
import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns, sleep

from benchmark_yolov8s_p1 import fold_body
from yolov8s_p0_reference import get_layers
from yolov8s_p1_reference import DIRECT, FINAL_LAYERS, LAYER_SHAPES, Native
from yolov8s_p1_reference import load_reference, make_input, reference_forward
import torch


SYS_CPU = Path("/sys/devices/system/cpu")


def cpu_stat():
    return {int(fields[0][3:]): list(map(int, fields[1:]))
            for line in Path("/proc/stat").read_text().splitlines()
            if (fields := line.split()) and fields[0][3:].isdigit() and fields[0].startswith("cpu")}


def busy_fraction(before, after, cpu):
    deltas = [end - start for start, end in zip(before[cpu][:8], after[cpu][:8])]
    total = sum(deltas)
    return (total - deltas[3] - deltas[4]) / total if total else None


def thread_snapshot():
    threads = {}
    for task in Path("/proc/self/task").iterdir():
        try:
            stat = (task / "stat").read_text().rsplit(")", 1)[1].split()
            tid = int(task.name)
            threads[tid] = {"ticks": int(stat[11]) + int(stat[12]), "cpu": int(stat[36]),
                            "affinity": sorted(os.sched_getaffinity(tid))}
        except (FileNotFoundError, ProcessLookupError):
            continue
    return threads


def numa_pages():
    pages = Counter()
    for line in Path("/proc/self/numa_maps").read_text().splitlines():
        attributes = line.split()
        if "heap" in attributes or any(value.startswith("anon=") for value in attributes):
            for value in attributes:
                key, sep, count = value.partition("=")
                if sep and key.startswith("N") and key[1:].isdigit():
                    pages[key] += int(count)
    return dict(pages)


def physical_team(cpus):
    topology = []
    for cpu in cpus:
        base = SYS_CPU / f"cpu{cpu}" / "topology"
        socket = int((base / "physical_package_id").read_text())
        core = int((base / "core_id").read_text())
        sibling_text = (base / "thread_siblings_list").read_text().strip()
        siblings = set()
        for part in sibling_text.split(","):
            first, _, last = part.partition("-")
            siblings.update(range(int(first), int(last or first) + 1))
        topology.append({"cpu": cpu, "core": core, "socket": socket,
                         "siblings": sorted(siblings - {cpu})})
    if len({entry["socket"] for entry in topology}) != 1 or len({entry["core"] for entry in topology}) != len(cpus):
        raise RuntimeError(f"Expected distinct physical cores on one socket: {topology}")
    return topology


def native_team(native, cpus):
    native.lib.omp_set_num_threads(len(cpus))
    if native.lib.omp_get_max_threads() != len(cpus):
        raise RuntimeError("Unexpected OpenMP limit")
    probe_file = Path(__file__).resolve().parent / "team.so"
    probe = ctypes.CDLL(str(probe_file))
    array_type = ctypes.c_int * len(cpus)
    actual, tids = array_type(), array_type()
    observed = probe.e2e_team(actual, tids, len(cpus))
    if observed != len(cpus) or sorted(actual) != sorted(cpus):
        raise RuntimeError(f"OpenMP team of {observed} on CPUs {list(actual)}, expected {cpus}")
    snapshot = thread_snapshot()
    if any(snapshot[tid]["affinity"] != [cpu] for tid, cpu in zip(tids, actual)):
        raise RuntimeError(f"Unexpected native affinity: {snapshot}")
    return dict(zip(tids, actual))


def native_case(native, workspace, tensor, cpus):
    workspace.pack(tensor)
    team = native_team(native, cpus)
    features = workspace.forward()
    side = tensor.shape[-1]
    expected = [(LAYER_SHAPES[layer][0], side // LAYER_SHAPES[layer][1],
                 side // LAYER_SHAPES[layer][1]) for layer in FINAL_LAYERS]
    if [feature.shape for feature in features] != expected:
        raise RuntimeError("Wrong native feature shapes")
    memory = {key: getattr(workspace.stats, key) for key, _ in workspace.stats._fields_}
    memory["weight_bytes"] = native.weight_bytes

    def rgb_to_features():
        workspace.pack(tensor)
        return workspace.forward()

    return {"graph": workspace.forward, "rgb_to_features": rgb_to_features,
            "pack_only": lambda: workspace.pack(tensor)}, {
                "team": team, "shapes": expected, "memory": memory, "layout": f"CHW{native.channel_block}",
                "hashes": [hashlib.sha256(feature.blocked()).hexdigest() for feature in features],
            }


def timed(operation):
    start = perf_counter_ns()
    operation()
    return (perf_counter_ns() - start) / 1e6


def torch_case(args):
    model = load_reference(args.checkpoint)
    fold_body(get_layers(model, require_checkpoint=True))

    def forward():
        return reference_forward(model, tensor)

    tensor = make_input(args.side, args.image)
    return {"graph_and_rgb_to_features": forward}, {
        "torch_version": torch.__version__, "onednn": torch.backends.mkldnn.enabled,
        "torch_intraop": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(),
        "torch_build": torch.__config__.parallel_info(), "layout": "NCHW",
        "shapes": [list(feature.shape[1:]) for feature in forward()],
    }


def measure(args, operations, topology):
    samples = []
    siblings = sorted({cpu for row in topology for cpu in row["siblings"]})
    for name, operation in operations.items():
        for _ in range(args.warmups):
            operation()
    idle_before = cpu_stat()
    sleep(0.4)
    idle_after = cpu_stat()
    first = thread_snapshot()
    pages_before = numa_pages()
    names = list(operations)
    for trial in range(args.trials):
        # Reverse the order each round to distribute any drift across cases.
        for name in names if trial % 2 == 0 else reversed(names):
            before = cpu_stat()
            elapsed = timed(operations[name])
            after = cpu_stat()
            samples.append({"side": args.side, "threads": len(topology), "backend": args.backend,
                            "trial": trial + 1, "scope": name, "elapsed_ms": elapsed,
                            "sibling_busy": {cpu: busy_fraction(before, after, cpu) for cpu in siblings}})
    last = thread_snapshot()
    return {"samples": samples, "threads_before": first, "threads_after": last,
            "numa_pages_before": pages_before, "numa_pages_after": numa_pages(),
            "sibling_idle_probe_busy": {cpu: busy_fraction(idle_before, idle_after, cpu) for cpu in siblings}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["native", "pytorch", "ab"])
    parser.add_argument("side", type=int, choices=[640, 1024, 2048])
    parser.add_argument("cpus", type=lambda text: [int(cpu) for cpu in text.split(",")])
    for name in ("checkpoint", "image", "library", "params", "old-library", "old-params", "out"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--require-equivalent", action="store_true")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    topology = physical_team(args.cpus)
    torch.set_num_threads(len(args.cpus) if args.backend == "pytorch" else 1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        if args.backend == "pytorch":
            operations, metadata = torch_case(args)
            result = measure(args, operations, topology)
        else:
            tensor = make_input(args.side, args.image)
            with Native(args.library, args.params) as native, native.workspace(args.side, DIRECT) as workspace:
                operations, metadata = native_case(native, workspace, tensor, args.cpus)
                if args.backend == "ab":
                    with Native(args.old_library, args.old_params) as old, old.workspace(args.side, DIRECT) as prior:
                        prior.pack(tensor)
                        old_hashes = [hashlib.sha256(feature.blocked()).hexdigest() for feature in prior.forward()]
                        metadata["old_hashes"] = old_hashes
                        if args.require_equivalent and old_hashes != metadata["hashes"]:
                            raise RuntimeError("A/B results differ bitwise")
                        result = measure(args, {"fused_graph": workspace.forward, "previous_graph": prior.forward}, topology)
                else:
                    result = measure(args, operations, topology)
    result.update(metadata, topology=topology, hostname=os.uname().nodename,
                  environment={key: os.getenv(key) for key in ("OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES",
                               "OMP_NUM_THREADS", "OMP_WAIT_POLICY", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for scope in dict.fromkeys(row["scope"] for row in result["samples"]):
        values = [row["elapsed_ms"] for row in result["samples"] if row["scope"] == scope]
        print(args.backend, args.side, len(args.cpus), scope, f"{median(values):.3f} ms", flush=True)


if __name__ == "__main__":
    main()
