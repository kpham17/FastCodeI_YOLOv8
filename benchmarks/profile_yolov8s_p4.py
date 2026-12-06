"""Collect convolution worker intervals, assigned useful FLOPs and PMU deltas."""
import argparse
import csv
import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from yolov8s_run import LAUNCH_CPUS, activation_arena, image, invoke, library, load_weights, pack, ptr, team_control
from yolov8s_weights import DIVISORS, conv_modules, load_model
from run_yolov8s_p3 import GRAPH_DISPATCH

SETS = {
    "core": ("fp512", "backend_stall_cycles", "memory_stall_cycles"),
    "cache": ("retired_l1_miss", "retired_l2_miss", "retired_l3_miss"),
    "issue": ("port0_uops", "port2_uops", "port3_uops"),
    "extra": ("undelivered_uops", "l2_lines_in", "port4_uops"),
    "basic": (),
}
COUNTERS = ("cycles", "ref_cycles", "instructions")
U64 = ct.c_uint64


class Worker(ct.Structure):
    _fields_ = [(key, U64) for key in ("start_ns", "end_ns", "cpu_ns", "enabled", "running")]
    _fields_ += [("events", U64 * 6)]
    _fields_ += [(key, ct.c_int) for key in ("cpu", "first", "last", "error", "rows")]


def inject(source, pattern, replacement, expected=1):
    result, count = re.subn(pattern, replacement, source, flags=re.MULTILINE)
    if count != expected:
        raise RuntimeError(f"{count} substitutions, expected {expected}: {pattern}")
    return result


def build(out, source):
    shutil.copytree(source / "include", out / "include")
    header = out / "include/fused_conv.h"
    content = inject(
        header.read_text(),
        r"^(        for \(int task = task_start; task < task_end; \+\+task\) \{)$",
        "        p4_counts before;\n"
        "        p4_worker worker = p4_enter(task_start, task_end, 0, &before);\n" r"\1",
        2,
    )
    content = inject(content, r"^        }\n    }\n}(?=\n(?:\n\n//|#endif))",
                     "        }\n        p4_leave(worker, before, tid);\n    }\n}", 2)
    stem_begin = content.index("void fused_conv_3x3_kernel_chw32(")
    content = content[:stem_begin] + content[stem_begin:].replace(
        "p4_enter(task_start, task_end, 0, &before)",
        "p4_enter(task_start, task_end, row_tile, &before)", 1)
    header.write_text('#include "yolov8s_p4_pmu.h"\n' + content)
    conv = (source / "kernels/chw32_conv.c").read_text()
    stem = r"(^    #pragma omp parallel for schedule\(static\) num_threads\(threads\) if\(threads>1\)\n)(.*)\n}"
    def observe_stem(match):
        body = match[2].splitlines()
        observed = "\n".join("    " + line for line in body[:-1])
        return """    #pragma omp parallel num_threads(threads) if(threads>1)
    {
        int begin = tiles, end = tiles;
        p4_counts before;
        p4_worker worker = p4_enter(tiles, tiles, band, &before);
        #pragma omp for schedule(static) nowait
""" + observed.replace("for (int i=0;i<tiles;++i) {", """for (int i=0;i<tiles;++i) {
            if (begin == tiles) begin = i;
            end = i + 1;""") + """
        }
        worker.first = begin;
        worker.last = end;
        p4_leave(worker, before, omp_get_thread_num());
    }
}"""
    conv = inject(conv, stem.replace("(.*)", r"([\s\S]*?)"), observe_stem)
    (out / "conv.c").write_text("#define _GNU_SOURCE\n" + conv)
    graph = (source / "inference/yolov8s.c").read_text()

    def observe_operation(match):
        weight_field = "weight" if match.group("legacy") else "weight_index"
        return f"""        if (op->kind==CONV) {{
            p4_op=op->{weight_field};
            p4_op_start[p4_op]=p4_clock(CLOCK_MONOTONIC_RAW);
        }}
{match.group()}
        if (op->kind==CONV) p4_op_end[p4_op]=p4_clock(CLOCK_MONOTONIC_RAW);"""

    graph = inject(graph, GRAPH_DISPATCH, observe_operation)
    (out / "graph.c").write_text('#define _GNU_SOURCE\n#include "yolov8s_p4_pmu.h"\n' + graph.replace("#define _GNU_SOURCE\n", "", 1))
    subprocess.run(["gcc", "-std=c11", "-O3", "-march=native",
                    "-fno-fast-math", "-ffp-contract=off", "-fopenmp", "-shared", "-fPIC",
                    "-I" + str(out / "include"), "-I" + str(ROOT / "benchmarks"),
                    str(out / "graph.c"), str(out / "conv.c"),
                    str(ROOT / "benchmarks/yolov8s_p4_pmu.c"),
                    str(source / "kernels/chw32_memory.c"), str(source / "kernels/residual_add.c"),
                    "-lm", "-o", str(out / "profile.so")], check=True)


@lru_cache(maxsize=None)
def assigned_flops(hin, hout, ci, co, k, stride, ingress, height, first, last):
    if k == 1:
        pixels = hout * hout
        strips = (pixels + 23) // 24
        return sum(2 * min(24, pixels - 24 * (i % strips)) * ci * 32 for i in range(first, last))
    taps = [0]
    for coord in range(hout):
        taps.append(taps[-1] + sum(0 <= stride * coord + d < hin for d in (-1, 0, 1)))
    if ingress == "rgb" and ci == 3:
        return 2 * ci * co * (taps[min(hout, height * last)] - taps[min(hout, height * first)]) * taps[-1]
    width = 18 if stride == 1 else 12
    row_tiles = (hout + height - 1) // height
    strips = (hout + width - 2) // width if hout > 1 else 1
    useful = 0
    for i in range(first, last):
        s = (i % (strips * row_tiles)) // row_tiles
        y = (i % row_tiles) * height
        x = 1 + s * width if s else 0
        useful += (taps[min(hout, y + height)] - taps[y]) * (taps[min(hout, 1 + (s + 1) * width)] - taps[x])
    return 2 * ci * 32 * useful


def collect(args):
    os.environ["Y8_PMU_SET"] = args.events
    if len(LAUNCH_CPUS) != args.threads:
        raise ValueError("launch affinity must match threads")
    native = library(args.lib)
    workers = ((Worker * 8) * 64).in_dll(native, "p4_workers")
    starts = (U64 * 64).in_dll(native, "p4_op_start")
    ends = (U64 * 64).in_dll(native, "p4_op_end")
    model = load_model(args.checkpoint)
    team_control(native, args.threads)
    names = {id(m): name for name, m in model.model.named_modules()}
    convolutions = list(conv_modules(model))
    if len(convolutions) != 45:
        raise RuntimeError("unexpected model convolution count")
    hwc = image(args.size, args.image)
    with load_weights(native, args.weights) as (weights, _), \
            activation_arena(native, weights, args.size, 15) as (ctx, info, _), \
            args.out.open("x", newline="") as f:
        packed = pack(native, hwc)[0] if args.ingress == "packed" else hwc
        for _ in range(3):
            invoke(native, ctx, ptr(packed), args.threads, direct=args.ingress == "rgb")
        writer = None
        valid_trials = 0
        for trial in range(args.repeats * 2):
            records = []
            valid = True
            invoke(native, ctx, ptr(packed), args.threads, direct=args.ingress == "rgb")
            total_flops = 0
            for idx, module in enumerate(convolutions):
                path = names[id(module)]
                hout = args.size // DIVISORS[int(path.split(".")[0])]
                c = module.conv
                k, stride = c.kernel_size[0], c.stride[0]
                hin, ci, co = stride * hout, c.in_channels, c.out_channels
                used_cpus = set()
                for tid in range(args.threads):
                    w = workers[idx][tid]
                    sample_valid = (w.cpu in LAUNCH_CPUS and w.cpu not in used_cpus
                                    and starts[idx] <= w.start_ns <= w.end_ns <= ends[idx])
                    if not sample_valid:
                        print(f"trial {trial} op {path} thread {tid} cpu {w.cpu} used {used_cpus} "
                              f"interval {starts[idx], w.start_ns, w.end_ns, ends[idx]}",
                              file=sys.stderr, flush=True)
                        valid = False
                    used_cpus.add(w.cpu)
                    flops = assigned_flops(hin, hout, ci, co, k, stride, args.ingress,
                                           w.rows, w.first, w.last)
                    total_flops += flops
                    row = dict(size=args.size, threads=args.threads, ingress=args.ingress,
                               counters=args.events, trial=trial, op=idx, path=path, hin=hin, hout=hout,
                               ci=ci, co=co, k=k, stride=stride, tid=tid, cpu=w.cpu,
                               tasks=w.last-w.first, row_tile=w.rows, useful_flops=flops,
                               op_ns=ends[idx]-starts[idx], start_ns=w.start_ns-starts[idx],
                               end_ns=w.end_ns-starts[idx], cpu_ns=w.cpu_ns,
                               pmu_enabled_ns=w.enabled, pmu_running_ns=w.running, pmu_error=w.error)
                    for i, event in enumerate(COUNTERS + SETS[args.events]):
                        row[event] = w.events[i] if w.running and not w.error else ""
                    records.append(row)
            if total_flops != info.conv_flops:
                raise RuntimeError(f"assigned FLOPs {total_flops} != graph total {info.conv_flops}")
            for row in records:
                row["valid_trial"] = int(valid)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(records)
            f.flush()
            valid_trials += int(valid)
            if valid_trials == args.repeats:
                return
        raise RuntimeError(f"only {valid_trials} of {args.repeats} trials met the worker checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--size", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--events", choices=SETS, default="core")
    parser.add_argument("--ingress", choices=("packed", "rgb"), default="packed")
    args = parser.parse_args()
    if args.build:
        args.out.mkdir()
        build(args.out, args.source)
    else:
        if not (args.lib and args.checkpoint and args.weights and args.size and args.threads):
            parser.error("collection needs lib, checkpoint, weights, size and threads")
        collect(args)


if __name__ == "__main__":
    main()
