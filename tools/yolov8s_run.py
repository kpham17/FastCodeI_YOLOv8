"""Run, validate, or profile the FP32 YOLOv8s backbone and neck."""
import argparse
from contextlib import ExitStack, contextmanager
import csv
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
from statistics import median, stdev
import time

# PyTorch's OpenMP runtime can narrow the original taskset mask at import time.
LAUNCH_CPUS = os.sched_getaffinity(0)

import numpy as np
import torch
from PIL import Image

from yolov8s_weights import CHANNELS, DIVISORS, JOINS, checkpoint_sha, load_model


FINAL = (15, 18, 21)
GRAPH_LAYERS = 22
PROFILE_BLOCKS = (("backbone", 0, 10), ("top_down", 10, 16), ("bottom_up", 16, GRAPH_LAYERS))
KERNEL_NAMES = ("conv_bn_silu", "add", "concat", "maxpool", "upsample", "upconcat")
F32 = ct.POINTER(ct.c_float)
TRACE = ct.CFUNCTYPE(ct.c_int, ct.c_int, F32, ct.c_int, ct.c_int, ct.c_void_p)
ATOL, RTOL = 0.005, 0.001
NRMSE, COSINE = 0.0005, 0.9999998


class BufferInfo(ct.Structure):
    _fields_ = [
        ("arena_bytes", ct.c_size_t),
        ("peak_live_bytes", ct.c_size_t),
        ("input_bytes", ct.c_size_t),
        ("avoided_copy_bytes", ct.c_size_t),
        ("conv_flops", ct.c_double),
    ]


class Profile(ct.Structure):
    _fields_ = [
        ("layer_ms", ct.c_double * GRAPH_LAYERS),
        ("kernel_ms", ct.c_double * len(KERNEL_NAMES)),
        ("calls", ct.c_int * len(KERNEL_NAMES)),
    ]


def library(path):
    # PyTorch can bind the main thread while importing its OpenMP runtime.
    # Give the newly loaded C runtime the complete taskset mask.
    os.sched_setaffinity(0, LAUNCH_CPUS)
    lib = ct.CDLL(str(Path(path).resolve()), use_errno=True)
    bindings = {
        "y8_load": (ct.c_void_p, [ct.c_char_p]),
        "y8_unload": (None, [ct.c_void_p]),
        "y8_create": (ct.c_void_p, [ct.c_void_p, ct.c_int, ct.c_uint]),
        "y8_destroy": (None, [ct.c_void_p]),
        "y8_info": (ct.c_int, [ct.c_void_p, ct.POINTER(BufferInfo)]),
        "y8_run": (ct.c_int, [ct.c_void_p, F32, ct.c_int, TRACE, ct.c_void_p, ct.POINTER(Profile)]),
        "y8_feature": (F32, [ct.c_void_p, ct.c_int]),
        "chw32_pack_rgb": (None, [F32, ct.c_int, ct.c_int, F32]),
    }
    if hasattr(lib, "y8_run_rgb"):
        bindings["y8_run_rgb"] = bindings["y8_run"]
    if hasattr(lib, "chw32_pack_rgb_omp"):
        bindings["chw32_pack_rgb_omp"] = (None, [F32, ct.c_int, ct.c_int, F32, ct.c_int])
    if hasattr(lib, "y8_openmp_control"):
        bindings["y8_openmp_control"] = (
            ct.c_int, [ct.c_int, ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(ct.c_double)]
        )
    for name, (result_type, argument_types) in bindings.items():
        function = getattr(lib, name)
        function.restype = result_type
        function.argtypes = argument_types
    if "y8_openmp_control" in bindings:
        # Initialize the C OpenMP places while the inherited mask is complete.
        lib.y8_openmp_control(1, 1, (ct.c_int * 8)(), ct.byref(ct.c_double()))
    return lib


def team_control(lib, t):
    if not hasattr(lib, "y8_openmp_control"):
        return "", ""
    # A previously loaded OpenMP runtime can leave the calling thread unbound.
    # Keep the master on its first place before checking the worker placement.
    os.sched_setaffinity(0, {min(LAUNCH_CPUS)})
    cpus, empty_region_us = (ct.c_int * 8)(), ct.c_double()
    count = lib.y8_openmp_control(t, 400, cpus, ct.byref(empty_region_us))
    worker_cpus = cpus[:max(0, count)]
    if count != t or len(set(worker_cpus)) != t or not set(worker_cpus) <= LAUNCH_CPUS:
        raise RuntimeError(f"unexpected OpenMP placement: expected {t} distinct CPUs "
                           f"in {sorted(LAUNCH_CPUS)}, got {worker_cpus}")
    return ",".join(map(str, worker_cpus)), empty_region_us.value


def milliseconds():
    return time.perf_counter_ns() * 1e-6


@contextmanager
def load_weights(lib, path):
    start = milliseconds()
    model = lib.y8_load(os.fsencode(path))
    if not model:
        raise OSError(ct.get_errno(), f"cannot load C weights {path}")
    try:
        yield model, milliseconds() - start
    finally:
        lib.y8_unload(model)


@contextmanager
def activation_arena(lib, weights, size, flags):
    start = milliseconds()
    context = lib.y8_create(weights, size, flags)
    if not context:
        raise OSError(ct.get_errno(), f"cannot build {size}px graph with flags {flags}")
    try:
        info = BufferInfo()
        if lib.y8_info(context, ct.byref(info)):
            raise RuntimeError("could not read activation allocation")
        yield context, info, milliseconds() - start
    finally:
        lib.y8_destroy(context)


def ptr(array):
    """Pass the existing NumPy storage to C without copying it."""
    return array.ctypes.data_as(F32)


def image(size, path):
    if path:
        with Image.open(path) as source:
            rgb = source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            return np.asarray(rgb, dtype=np.float32) / np.float32(255)
    return np.random.default_rng(2026).random((size, size, 3), dtype=np.float32)


def pack(lib, hwc, threads=None):
    height, width, _ = hwc.shape
    elements = height * width * 32
    storage = np.empty(elements + 16, dtype=np.float32)
    # Slice to the next aligned address while keeping the original allocation alive.
    offset = (-storage.ctypes.data % 64) // storage.itemsize
    aligned = storage[offset : offset + elements]
    start = milliseconds()
    if threads is not None and hasattr(lib, "chw32_pack_rgb_omp"):
        lib.chw32_pack_rgb_omp(ptr(hwc), height, width, ptr(aligned), threads)
    else:
        lib.chw32_pack_rgb(ptr(hwc), height, width, ptr(aligned))
    return aligned, milliseconds() - start


def torch_input(hwc):
    # from_numpy keeps the exact same RGB values in a channels-last tensor.
    return torch.from_numpy(hwc).permute(2, 0, 1).unsqueeze(0)


def torch_forward(layers, value, callback=None):
    """Replay the backbone and neck, keeping the skip tensors used by later joins."""
    saved = {}
    for index, layer in enumerate(layers):
        if index in JOINS:
            value = layer([value, saved.pop(JOINS[index])])
        else:
            value = layer(value)
        if index in FINAL or index in JOINS.values():
            saved[index] = value
        if callback:
            callback(index, value)
    return tuple(saved[index] for index in FINAL)


def invoke(lib, ctx, rgb, threads, trace=None, profile=None, direct=False):
    runner = lib.y8_run_rgb if direct else lib.y8_run
    callback = trace if trace is not None else TRACE()
    if runner(ctx, rgb, threads, callback, None, profile):
        raise RuntimeError("CHW32 inference failed")


def flattened(pointer, h, c):
    """View the native CHW32 storage while its trace or feature pointer is valid."""
    if not pointer:
        raise RuntimeError("feature tensor was unavailable")
    return np.ctypeslib.as_array(pointer, shape=(c // 32, h, h, 32))


def metrics(pointer, h, c, ref):
    blocked = flattened(pointer, h, c)
    reference = ref.reshape(c // 32, 32, h, h).transpose(0, 2, 3, 1)
    sums = np.zeros(4, np.float64)
    worst_error = np.zeros(3, np.float64)
    # Compare blocks in bounded row chunks to avoid full FP64 copies of large tensors.
    chunk_rows = max(1, 262144 // (32 * h))
    for block in range(c // 32):
        for row in range(0, h, chunk_rows):
            rows = slice(row, row + chunk_rows)
            actual = blocked[block, rows].astype(np.float64).ravel()
            expected = reference[block, rows].astype(np.float64).ravel()
            delta = np.abs(actual - expected)
            magnitude = np.abs(expected)
            worst_error = np.maximum(worst_error, [
                delta.max(),
                (delta / np.maximum(magnitude, 1e-3)).max(),
                (delta / (ATOL + RTOL * magnitude)).max(),
            ])
            sums += [np.dot(delta, delta), np.dot(actual, expected),
                     np.dot(actual, actual), np.dot(expected, expected)]
    squared_error, dot, actual_squared, expected_squared = sums
    rmse = np.sqrt(squared_error / ref.size)
    relative_rmse = np.sqrt(squared_error / max(expected_squared, 1e-300))
    cosine = (dot / np.sqrt(actual_squared * expected_squared)
              if actual_squared and expected_squared else float(actual_squared == expected_squared))
    if not np.isfinite([*worst_error, rmse, cosine]).all():
        raise ValueError("non-finite activation")
    return dict(max_abs=float(worst_error[0]), max_rel_floor_1e3=float(worst_error[1]),
                max_normalized=float(worst_error[2]), rmse=float(rmse),
                nrmse=float(relative_rmse), cosine=float(cosine))


def validate(args, lib, hwc, rgb, w):
    torch.set_num_threads(max(args.threads))
    model = load_model(args.checkpoint).to(memory_format=torch.channels_last)
    references = {}

    def save_reference(layer, activation):
        references[layer] = activation[0].numpy()

    with torch.inference_mode():
        torch_forward(model.model[:GRAPH_LAYERS], torch_input(hwc), save_reference)

    rows = []
    failed = False
    checksums = {}
    for flags in args.flags:
        with activation_arena(lib, w, args.size, flags) as (ctx, _, _):
            inputs = [("packed", rgb)]
            if args.direct_rgb:
                inputs.append(("rgb", ptr(hwc)))
            for ingress, input_ptr in inputs:
                for threads in args.threads:
                    team_control(lib, threads)
                    seen_layers = []
                    callback_errors = []

                    def compare(layer, data, side, channels, kind):
                        nonlocal failed
                        expected_side = args.size // DIVISORS[layer]
                        expected = (CHANNELS[layer], expected_side, expected_side)
                        actual = (channels, side, side)
                        if expected != actual or references[layer].shape != expected:
                            raise ValueError(f"layer {layer} shape mismatch: {actual}, expected {expected}")
                        digest = hashlib.sha256(flattened(data, side, channels)).digest()
                        if checksums.setdefault((layer, kind), digest) != digest:
                            raise ValueError(f"{kind} {layer} differs across ingress, thread counts or fusions")
                        errors = metrics(data, side, channels, references[layer])
                        ok = (errors["max_normalized"] <= 1 and errors["nrmse"] <= NRMSE
                              and errors["cosine"] >= COSINE)
                        failed |= not ok
                        rows.append(dict(size=args.size, threads=threads, flags=flags, ingress=ingress,
                                         kind=kind, layer=layer, h=side, c=channels,
                                         status="PASS" if ok else "FAIL", **errors))

                    @TRACE
                    def trace(layer, data, side, channels, _):
                        try:
                            compare(layer, data, side, channels, "layer")
                            seen_layers.append(layer)
                            return 0
                        except Exception as exc:
                            # Abort in C and re-raise on return through the ctypes boundary.
                            callback_errors.append(exc)
                            return 1

                    try:
                        invoke(lib, ctx, input_ptr, threads, trace, direct=ingress == "rgb")
                    except RuntimeError:
                        if callback_errors:
                            raise callback_errors[0]
                        raise
                    if seen_layers != list(range(GRAPH_LAYERS)):
                        raise RuntimeError("missing or duplicated layer output")
                    for layer in FINAL:
                        compare(layer, lib.y8_feature(ctx, layer), args.size // DIVISORS[layer],
                                CHANNELS[layer], "feature")
                    print(f"{args.size} threads={threads} flags={flags} ingress={ingress}: "
                          "full tensor checks complete", flush=True)
    write_csv(args.out / "correctness.csv", rows)
    if failed:
        worst = max(rows, key=lambda row: row["max_normalized"])
        raise RuntimeError(f"end-to-end tolerance failed: {worst}")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def elapsed(function):
    start = milliseconds()
    function()
    return milliseconds() - start


def _profile_graph(lib, ctx, rgb, threads, name, trials):
    profile = Profile()
    rows = []
    for trial in range(trials):
        invoke(lib, ctx, rgb, threads, profile=ct.byref(profile))
        total_ms = sum(profile.kernel_ms)
        for layer, duration in enumerate(profile.layer_ms):
            rows.append(dict(mode=name, trial=trial, kind="layer", name=layer,
                             ms=duration, share_pct=100 * duration / total_ms, calls=""))
        for block, first, end in PROFILE_BLOCKS:
            duration = sum(profile.layer_ms[first:end])
            rows.append(dict(mode=name, trial=trial, kind="block", name=block,
                             ms=duration, share_pct=100 * duration / total_ms, calls=""))
        for kernel, duration in enumerate(profile.kernel_ms):
            rows.append(dict(mode=name, trial=trial, kind="kernel", name=KERNEL_NAMES[kernel],
                             ms=duration, share_pct=100 * duration / total_ms,
                             calls=profile.calls[kernel]))
    return rows


def benchmark(args, lib, hwc, rgb, w, load_ms, pack_ms):
    threads, = args.threads
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    forwards = {}
    native_contexts = {}
    worker_cpus, team_us = team_control(lib, threads)
    with ExitStack() as stack:
        for flags in args.flags:
            ctx, info, arena_ms = stack.enter_context(activation_arena(lib, w, args.size, flags))
            name = f"chw32_{flags}"
            forwards[name] = lambda context=ctx: invoke(lib, context, rgb, threads)
            native_contexts[name] = (ctx, info, arena_ms)

        torch_load_ms = torch_prepare_ms = 0.0
        if args.checkpoint:
            start = milliseconds()
            model = load_model(args.checkpoint)
            torch_load_ms = milliseconds() - start
            start = milliseconds()
            model.fuse(verbose=False).to(memory_format=torch.channels_last)
            layers = tuple(model.model[:GRAPH_LAYERS])
            if any(type(module).__name__ == "Conv" and hasattr(module, "bn")
                   for layer in layers for module in layer.modules()):
                raise RuntimeError("PyTorch CPU timing requires fused BatchNorm")
            inputs = torch_input(hwc)
            torch_prepare_ms = milliseconds() - start
            forwards["pytorch"] = lambda: torch_forward(layers, inputs)

        timings = {name: [] for name in forwards}
        modes = list(forwards)
        with torch.inference_mode():
            for _ in range(args.warmup):
                for forward in forwards.values():
                    forward()
            # Rotate the order to spread shared-host drift across benchmark modes.
            for trial in range(args.repeats):
                offset = trial % len(modes)
                for name in modes[offset:] + modes[:offset]:
                    timings[name].append(elapsed(forwards[name]))

        profile_rows = []
        for name, (ctx, _, _) in native_contexts.items():
            profile_rows.extend(_profile_graph(lib, ctx, rgb, threads, name, min(3, args.repeats)))

        rows = []
        reference_info = next(iter(native_contexts.values()))[1]
        for name, samples in timings.items():
            duration = median(samples)
            ctx, info, arena_ms = native_contexts.get(name, (None, reference_info, 0.0))
            rows.append(dict(
                size=args.size, threads=threads, mode=name, median_ms=duration, min_ms=min(samples),
                max_ms=max(samples), stdev_ms=stdev(samples), images_s=1000 / duration,
                useful_conv_gflops=info.conv_flops / (duration * 1e6),
                weight_load_ms=load_ms if ctx else torch_load_ms,
                model_prepare_ms=0 if ctx else torch_prepare_ms,
                arena_setup_ms=arena_ms, pack_rgb_ms=pack_ms if ctx else 0,
                arena_bytes=info.arena_bytes if ctx else "",
                peak_live_bytes=info.peak_live_bytes if ctx else "",
                packed_rgb_bytes=info.input_bytes if ctx else "",
                avoided_copy_bytes=info.avoided_copy_bytes if ctx else "",
                omp_worker_cpus=worker_cpus if ctx else "",
                empty_omp_region_us=team_us if ctx else "",
            ))
            print(f"{args.size} threads={threads} {name}: {duration:.3f} ms", flush=True)
        write_csv(args.out / "latency.csv", rows)
        write_csv(args.out / "profile.csv", profile_rows)
        write_csv(args.out / "samples.csv", [
            dict(mode=name, trial=trial, ms=duration)
            for name, samples in timings.items() for trial, duration in enumerate(samples)
        ])


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("infer", "check", "bench"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--library", type=Path, default=Path("build/yolov8s/libyolov8s.so"))
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--threads", default="1")
    parser.add_argument("--flags", default="15")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--direct-rgb", action="store_true",
                        help="check both ingress paths, or use direct RGB in infer")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    args.threads = list(map(int, args.threads.split(",")))
    args.flags = list(map(int, args.flags.split(",")))
    if (not all(threads in (1, 2, 4, 8) for threads in args.threads)
            or max(args.threads) > len(LAUNCH_CPUS)
            or not 32 <= args.size <= 2048 or args.size % 32):
        parser.error("unsupported size or core count")
    if args.mode != "check" and len(args.threads) != 1:
        parser.error("infer and bench use one thread count per invocation")
    if args.mode == "infer" and len(args.flags) != 1:
        parser.error("infer uses one flags value")
    if args.direct_rgb and args.mode == "bench":
        parser.error("use the P3 benchmark for direct RGB timing")
    if args.mode == "check" and not args.checkpoint:
        parser.error("check requires --checkpoint")
    if args.repeats < 2 or args.warmup < 1:
        parser.error("need two timed calls and at least one warmup")
    return args


def main():
    args = _parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        size=args.size, threads=args.threads, flags=args.flags, cpus=sorted(LAUNCH_CPUS),
        torch=torch.__version__, mkldnn_available=torch.backends.mkldnn.is_available(),
        mkldnn_enabled=torch.backends.mkldnn.enabled, weights_sha=checkpoint_sha(args.weights),
        repeats=args.repeats, warmup=args.warmup, image=str(args.image) if args.image else None,
        checkpoint_sha=checkpoint_sha(args.checkpoint) if args.checkpoint else None,
    )
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")

    lib = library(args.library)
    hwc = image(args.size, args.image)
    threads = args.threads[0]
    direct_infer = args.mode == "infer" and args.direct_rgb
    if direct_infer:
        rgb = ptr(hwc)
        pack_ms = 0
    else:
        packed, pack_ms = pack(lib, hwc, threads=threads)
        rgb = ptr(packed)

    with load_weights(lib, args.weights) as (weights, load_ms):
        if args.mode == "check":
            validate(args, lib, hwc, rgb, weights)
        elif args.mode == "bench":
            benchmark(args, lib, hwc, rgb, weights, load_ms, pack_ms)
        else:
            with activation_arena(lib, weights, args.size, args.flags[0]) as (ctx, _, _):
                invoke(lib, ctx, rgb, threads, direct=direct_infer)
                for name, layer in zip(("P3", "P4", "P5"), FINAL):
                    feature = flattened(lib.y8_feature(ctx, layer), args.size // DIVISORS[layer],
                                        CHANNELS[layer])
                    np.save(args.out / f"{name}.npy", feature)


if __name__ == "__main__":
    main()
