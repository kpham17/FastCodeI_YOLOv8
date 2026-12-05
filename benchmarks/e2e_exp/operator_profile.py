"""Collect separate native operation, layer, and aggregate PMU profiles."""
import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import struct

from benchmark_yolov8s_p1 import TRACE_STAGES, conv_flops
from latency import native_team, physical_team
from yolov8s_p0_reference import LAYERS
from yolov8s_p1_reference import DIRECT, Feature, Native, make_input
import torch


KINDS = ("layer", "conv_bn", "silu", "pool", "add", "concat", "upconcat", "forward")
METRICS = {
    "core": ((0, 0, "cycles"), (0, 1, "instructions"), (0, 3, "cache_misses"), (0, 9, "ref_cycles")),
    "ports": ((0, 0, "cycles"), (4, 0x01a1, "port_0"), (4, 0x02a1, "port_1"), (4, 0x20a1, "port_5")),
}
CAPACITY = 192


class Event(C.Structure):
    _fields_ = ([(field, C.c_int) for field in ("kind", "layer", "cin", "cout", "kernel", "stride", "side")]
                + [(field, C.c_uint64) for field in ("ns", "bytes", "enabled", "running")]
                + [("metric", C.c_uint64 * 4), ("errors", C.c_uint)])


def counter_group(stack, tid, metrics):
    if os.uname().machine != "x86_64":
        raise OSError("perf_event_open syscall number is for Linux x86-64")
    libc = C.CDLL(None, use_errno=True)
    libc.syscall.restype = C.c_long
    leader = -1
    for event_type, config, name in metrics:
        data = C.create_string_buffer(64)
        # Read group values plus time enabled/running. Count user mode only.
        struct.pack_into("=IIQQQQQ", data, 0, event_type, len(data), config, 0, 0, 11, (1 << 5) | (1 << 6))
        fd = libc.syscall(C.c_long(298), C.byref(data), C.c_int(tid), C.c_int(-1),
                          C.c_int(leader), C.c_ulong(8))
        if fd < 0:
            raise OSError(f"{name} for TID {tid}: {os.strerror(C.get_errno())}")
        stack.callback(os.close, fd)
        if leader < 0:
            leader = fd
    return leader


def stage(layer):
    return {10: "10-11", 11: "10-11", 13: "13-14", 14: "13-14"}.get(layer, str(layer))


def profile_once(profile, native, workspace, side, fds, metrics, trial):
    events, features = (Event * CAPACITY)(), (Feature * 3)()
    count = profile(native.model, workspace.handle, features, events, CAPACITY, fds if len(fds) else None, len(fds))
    if count <= 0:
        raise RuntimeError("Profiling forward failed")
    names = iter(LAYERS.items())
    rows = []
    for event in events[:count]:
        kind = KINDS[event.kind]
        row = {"trial": trial, "kind": kind, "layer": stage(event.layer),
               "elapsed_ns": event.ns, "logical_bytes": event.bytes}
        if kind == "forward":
            row["layer"] = "all"
        elif kind == "conv_bn":
            name, spec = next(names)
            cin, cout, kernel, stride, in_divisor = spec
            if (event.cin, event.cout, event.kernel, event.stride, event.side) != (
                    cin, cout, kernel, stride, side // in_divisor) or stage(event.layer) != name.split(".")[1]:
                raise RuntimeError(f"Unexpected native convolution at {name}: {event.layer}, {event.side}, {spec}")
            out_side = (event.side + stride - 1) // stride
            row.update(name=name, cin=cin, cout=cout, kernel=kernel, stride=stride, input_side=event.side,
                       output_side=out_side,
                       flops=conv_flops(cin, cout, kernel, stride, event.side, out_side))
        if len(fds) and kind in ("conv_bn", "silu", "forward"):
            row.update(enabled_ns=event.enabled, running_ns=event.running, read_errors=event.errors)
            valid = not event.errors and event.running > 0 and event.enabled == event.running
            row.update({name: raw for (_, _, name), raw in zip(metrics, event.metric)})
            row["counter_valid"] = valid
        rows.append(row)
    if tuple(row["layer"] for row in rows if row["kind"] == "layer") != TRACE_STAGES:
        raise RuntimeError("Incomplete layer profile")
    expected = Counter({"layer": 20, "conv_bn": 45, "silu": 45 if native.channel_block == 16 else 0,
                "pool": 3, "add": 6,
                "concat": 2, "upconcat": 2, "forward": 1})
    counts = Counter(row["kind"] for row in rows)
    if counts != expected:
        raise RuntimeError(f"Unexpected operator count: {counts}")
    features = tuple(features)
    for feature in features:
        feature.channel_block = native.channel_block
    hashes = [hashlib.sha256(feature.blocked()).hexdigest() for feature in features]
    return rows, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", type=int, choices=[640, 1024, 2048])
    parser.add_argument("cpus", type=lambda text: [int(cpu) for cpu in text.split(",")])
    parser.add_argument("--mode", choices=["core", "ports"], default="core")
    for option in ("image", "library", "params", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--wall-trials", type=int, default=3)
    parser.add_argument("--pmu-trials", type=int, default=3)
    args = parser.parse_args()
    metrics = METRICS[args.mode]
    topology = physical_team(args.cpus)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode(), Native(args.library, args.params) as native, native.workspace(args.side, DIRECT) as ws:
        ws.pack(make_input(args.side, args.image))
        team = native_team(native, args.cpus)
        for _ in range(args.warmups):
            ws.forward()
        profile = native.lib.e2e_profile
        profile.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(Feature), C.POINTER(Event),
                            C.c_size_t, C.POINTER(C.c_int), C.c_size_t]
        profile.restype = C.c_int
        reference = [hashlib.sha256(feature.blocked()).hexdigest() for feature in ws.forward()]
        walls, counters = [], []
        for trial in range(1, args.wall_trials + 1):
            rows, hashes = profile_once(profile, native, ws, args.side, (), (), trial)
            if hashes != reference:
                raise RuntimeError("Wall instrumentation changed the result")
            walls.extend(rows)
        problem = None
        with ExitStack() as stack:
            try:
                fds = [counter_group(stack, tid, metrics) for tid in team]
            except OSError as exc:
                problem = str(exc)
            else:
                leaders = (C.c_int * len(fds))(*fds)
                for trial in range(1, args.pmu_trials + 1):
                    rows, hashes = profile_once(profile, native, ws, args.side, leaders, metrics, trial)
                    if hashes != reference:
                        raise RuntimeError("PMU instrumentation changed the result")
                    counters.extend(row for row in rows if "counter_valid" in row)
        if native_team(native, args.cpus) != team:
            raise RuntimeError("The OpenMP team's TIDs or placement changed")
    result = {"side": args.side, "threads": len(args.cpus), "topology": topology, "team": team,
              "wall": walls, "pmu": counters, "counter_problem": problem, "hashes": reference,
              "mode": args.mode, "layout": f"CHW{native.channel_block}",
              "conv_scope": "Conv+BN+SiLU" if native.channel_block == 32 else "Conv+BN"}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(args.side, len(args.cpus), args.mode, len(walls), len(counters), problem or "ok", flush=True)


if __name__ == "__main__":
    main()
