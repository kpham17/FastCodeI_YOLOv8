"""Exercise the exact available CHW32 kernels on pretrained YOLOv8s shapes."""
import argparse
import csv
import ctypes as C
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import silu

from yolov8s_p0_reference import ARCHIVE_HEADERS, FLOAT_PTR, LAYERS, Layer, get_layers
from yolov8s_p1_reference import GRAPH_TOLERANCE, load_reference, make_input, reference_forward

SILU_TOLERANCE = (2e-6, 6e-7)
FUSED_TOLERANCE = (3e-4, 2e-4)


def aligned(shape):
    count = int(np.prod(shape))
    owner = np.empty(count + 16, dtype=np.float32)
    alignment = (-owner.ctypes.data % 64) // owner.itemsize
    return owner[alignment:alignment+count].reshape(shape)


def span(array):
    if not array.flags.c_contiguous or array.dtype != np.float32:
        raise ValueError("Native probes require contiguous float32 spans")
    return array.ctypes.data_as(FLOAT_PTR)


def copy_aligned(array):
    result = aligned(array.shape)
    result[...] = array
    return result


def chw32(chw):
    channels, height, width = chw.shape
    padded = ((channels + 31) // 32) * 32
    output = aligned((padded // 32, height, width, 32))
    if channels != padded:
        output.fill(0)
        for channel in range(channels):
            output[channel // 32, :, :, channel % 32] = chw[channel]
    else:
        output[...] = chw.reshape(padded // 32, 32, height, width).transpose(0, 2, 3, 1)
    return output


def oihw32(weights):
    cout, cin, kh, kw = weights.shape
    if cin == 3:
        weights = np.pad(weights, ((0, 0), (0, 29), (0, 0), (0, 0)))
    taps = kh * kw
    # 1x1 half-blocks flatten to a 32-channel pass. 3x3 runs all nine
    # taps for each 16-channel half of an input block.
    return copy_aligned(weights.reshape(cout // 32, 32, weights.shape[1] // 16, 16, taps)
                        .transpose(0, 2, 4, 3, 1).reshape(-1))


def function(lib, name, output, *inputs):
    symbol = getattr(lib, name)
    symbol.restype = output
    symbol.argtypes = inputs
    return symbol


class Probe:
    def __init__(self, library):
        lib = C.CDLL(os.fsdecode(library.resolve()))
        self.silu = function(lib, "chw32_p0_silu", None, FLOAT_PTR, FLOAT_PTR, C.c_size_t)
        self.pack_rgb = function(lib, "chw32_p0_pack_rgb", None, FLOAT_PTR, C.c_size_t, C.c_int, FLOAT_PTR)
        common = (FLOAT_PTR, C.c_int, C.c_int, C.c_int, FLOAT_PTR, FLOAT_PTR, FLOAT_PTR, C.c_int)
        self.conv1 = function(lib, "fused_conv_1x1_kernel_chw32", None, *common, FLOAT_PTR, C.c_int)
        self.conv3 = (function(lib, "fused_conv_3x3_kernel_chw32", None, *common, C.c_int, FLOAT_PTR, C.c_int)
                      if hasattr(lib, "fused_conv_3x3_kernel_chw32") else None)

    def fused(self, x, params, kernel, stride, threads):
        weights, scale, shift = params
        cin, height, width = x.shape
        cout = len(scale)
        physical_c = ((cin + 31) // 32) * 32
        packed_x = chw32(x)
        out_h, out_w = (height + stride - 1) // stride, (width + stride - 1) // stride
        blocked = aligned((cout // 32, out_h, out_w, 32))
        args = (span(packed_x), height, width, physical_c, span(weights), span(scale), span(shift), cout)
        start = time.perf_counter_ns()
        if kernel == 1:
            self.conv1(*args, span(blocked), threads)
        elif self.conv3 is not None:
            self.conv3(*args, stride, span(blocked), threads)
        else:
            raise RuntimeError("The linked library has no 3×3 kernel")
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        return blocked.transpose(0, 3, 1, 2).reshape(cout, out_h, out_w), elapsed_ms


def load_v2(directory, frozen_library):
    manifest = directory / "params.tsv"
    values = directory / "params.f32"
    header, *rows = manifest.read_text().splitlines()
    if header != ARCHIVE_HEADERS[2]:
        raise ValueError("Expected the existing v2 archive with BN scale and shift")
    raw = np.memmap(values, dtype="<f4", mode="r")
    old = C.CDLL(os.fsdecode(frozen_library.resolve()))
    load = function(old, "conv_layer_load", C.c_int, C.POINTER(Layer), C.c_char_p, C.c_char_p, C.c_char_p)
    destroy = function(old, "conv_layer_destroy", None, C.POINTER(Layer))
    params, contracts = {}, []
    for row in rows:
        name, *fields = row.split("\t")
        cin, cout, kernel, stride, pad, activation, offset, count = map(int, fields)
        if (cin, cout, kernel, stride) != LAYERS[name][:4] or activation != 1 or pad != kernel // 2:
            raise ValueError(f"Wrong v2 descriptor for {name}")
        weight_count = cout * cin * kernel**2
        if offset % 4 or count != weight_count + 2 * cout:
            raise ValueError(f"Wrong v2 offset or length for {name}")
        block = raw[offset // 4:offset // 4 + count]
        tensor = block[:weight_count].reshape(cout, cin, kernel, kernel)
        shift = copy_aligned(block[weight_count:weight_count + cout])
        scale = copy_aligned(block[weight_count + cout:])
        packed = oihw32(tensor)
        layer = Layer()
        if load(C.byref(layer), os.fsencode(manifest), os.fsencode(values), name.encode()):
            raise ValueError(f"Frozen loader rejected {name}")
        try:
            oc_blocks = cout // 32
            old_width = (16 if cin == 3 else cin) * kernel**2 * 32
            frozen = np.ctypeslib.as_array(layer.params, shape=(oc_blocks * old_width + 2 * cout,))
            old_weights = frozen[:oc_blocks*old_width].reshape(oc_blocks, old_width)
            new_weights = packed.reshape(oc_blocks, -1)
            if (not np.array_equal(new_weights[:, :old_width], old_weights)
                    or np.any(new_weights[:, old_width:])):
                raise ValueError(f"Pack order or RGB zero padding differs at {name}")
        finally:
            destroy(C.byref(layer))
        params[name] = packed, scale, shift
        contracts.append({"name": name, "cin": cin, "cout": cout, "kernel": kernel, "stride": stride,
                          "old_weight_floats": oc_blocks * old_width, "new_weight_floats": packed.size,
                          "contract": "bitwise shared weights, zero additional lanes"})
    if params.keys() != LAYERS.keys():
        raise ValueError("Parameter archive must cover every YOLOv8s convolution")
    return params, contracts


def accuracy(actual, expected, preactivation, tolerance):
    actual, expected, preactivation = (x.reshape(-1) for x in (actual, expected, preactivation))
    violations = nonfinite = 0
    peak, index = -1.0, 0
    for start in range(0, actual.size, 1 << 20):
        sl = slice(start, start + (1 << 20))
        a, b = actual[sl], expected[sl]
        finite = np.isfinite(a) & np.isfinite(b)
        error = np.where(finite, np.abs(a-b), np.inf)
        violations += int(np.count_nonzero(error > tolerance[0] + tolerance[1] * np.abs(b)))
        nonfinite += int(np.count_nonzero(~finite))
        point = int(error.argmax())
        if error[point] > peak:
            peak, index = float(error[point]), start + point
    return {"elements": actual.size, "violations": violations, "nonfinite": nonfinite,
            "max_abs": peak, "preactivation_min": float(preactivation.min()),
            "preactivation_max": float(preactivation.max()), "worst_flat_index": index,
            "worst_preactivation": float(preactivation[index]),
            "worst_actual": float(actual[index]), "worst_expected": float(expected[index])}


def write_rows(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)



def validate_model(args, probe, model, params):
    rows = []
    wrappers = get_layers(model, require_checkpoint=True)
    pending, hooks = {}, []
    side, fixture = 0, ""
    observed = set()

    def capture(name, inputs):
        pending[name] = inputs[0]

    def check(name, preactivation):
        if name in observed:
            raise RuntimeError(f"Repeated convolution {name}")
        observed.add(name)
        source = pending.pop(name)
        c_in, c_out, kernel, stride, divisor = LAYERS[name]
        spatial = side // divisor
        output_side = (spatial + stride - 1) // stride
        if tuple(source.shape) != (1, c_in, spatial, spatial) or tuple(preactivation.shape) != (1, c_out, output_side, output_side):
            raise RuntimeError(f"Shape mismatch at {name}")
        pre = preactivation.numpy()[0]
        target = silu(preactivation).numpy()[0]
        x = copy_aligned(pre)
        actual = aligned(pre.shape)
        probe.silu(span(x), span(actual), actual.size)
        common = {"side": side, "input": fixture, "name": name, "cin": c_in, "cout": c_out,
                  "kernel": kernel, "stride": stride, "ih": spatial, "iw": spatial, "oh": output_side,
                  "ow": output_side, "threads": args.threads}
        rows.append({**common, "test": "silu", "status": "measured",
                     **accuracy(actual, target, pre, SILU_TOLERANCE)})
        del x, actual
        if kernel == 3 and probe.conv3 is None:
            rows.append({**common, "test": "fused", "status": "unavailable"})
            return
        actual, elapsed = probe.fused(source.numpy()[0], params[name], kernel, stride, args.threads)
        rows.append({**common, "test": "fused", "status": "measured", "elapsed_ms": elapsed,
                     **accuracy(actual, target, pre, FUSED_TOLERANCE)})

    try:
        for name, wrapper in wrappers.items():
            hooks.append(wrapper.conv.register_forward_pre_hook(lambda _, args, n=name: capture(n, args)))
            hooks.append(wrapper.bn.register_forward_hook(lambda _, args, out, n=name: check(n, out)))
        for side in args.sizes:
            for fixture, image in (("random", None), ("image", args.image)):
                observed.clear()
                reference_forward(model, make_input(side, image))
                if observed != LAYERS.keys() or pending:
                    raise RuntimeError(f"Wrong coverage at {side} {fixture}")
                write_rows(args.out / "ops.csv", rows)
                print(f"{side} {fixture}: checked {len(observed)} preactivations and available fused calls", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    return rows


def range_probe(probe, path):
    values = np.concatenate((np.linspace(-120, 120, 16384, dtype=np.float32),
                             [-np.inf, np.inf, np.nan, -95.1725, -90.0, -0.0, 0.0, 1.0])).astype(np.float32)
    x = aligned((((values.size + 31) // 32) * 32,))
    x.fill(0)
    x[:values.size] = values
    output = aligned(x.shape)
    probe.silu(span(x), span(output), x.size)
    reference = silu(torch.from_numpy(x)).numpy()[:values.size]
    rows = [{"x": float(a), "actual": float(b), "expected": float(c)}
            for a, b, c in zip(x[:values.size], output, reference)]
    write_rows(path, rows)
    actual = output[:values.size]
    finite = np.isfinite(values)
    mismatched = np.count_nonzero(~np.isclose(actual[finite], reference[finite],
                                             atol=SILU_TOLERANCE[0], rtol=SILU_TOLERANCE[1]))
    nonfinite = ~finite
    special = np.count_nonzero(~(actual[nonfinite] == reference[nonfinite])
                              & ~(np.isnan(actual[nonfinite]) & np.isnan(reference[nonfinite])))
    return int(mismatched + special)


def rgb_packing(args, probe):
    old = C.CDLL(os.fsdecode(args.frozen_library.resolve()))
    frozen_pack = function(old, "conv2d_pack_chw16", C.c_int, C.c_int, C.c_int, C.c_int, FLOAT_PTR,
                           C.c_size_t, FLOAT_PTR, C.c_size_t)
    rows = []
    for side in args.sizes:
        x = make_input(side, args.image).numpy()[0]
        pixels = side * side
        for block, label in ((16, "frozen"), (16, "prototype"), (32, "prototype")):
            output = aligned((pixels, block))
            if label == "frozen":
                def pack():
                    status = frozen_pack(3, side, side, span(x), x.size, span(output), output.size)
                    if status:
                        raise RuntimeError(f"Frozen RGB pack failed with status {status}")
            else:
                def pack():
                    probe.pack_rgb(span(x), pixels, block, span(output))
            for _ in range(2):
                pack()
            for trial in range(1, 6):
                start = time.perf_counter_ns()
                pack()
                rows.append({"side": side, "block": block, "implementation": label, "trial": trial,
                             "elapsed_ms": (time.perf_counter_ns()-start)/1e6, "packed_bytes": output.nbytes})
            flat = x.reshape(3, pixels)
            if not np.array_equal(output[:, :3].T, flat) or np.any(output[:, 3:]):
                raise RuntimeError("RGB pack channel mapping or zero padding failed")
    write_rows(args.out / "rgb_packing.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("library", "frozen-library", "params", "checkpoint", "image", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sizes", type=int, nargs="+", choices=(640, 1024, 2048), default=[640, 1024, 2048])
    parser.add_argument("--skip-packing-benchmark", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(f"Host {os.uname().nodename}, affinity {sorted(os.sched_getaffinity(0))}, requested threads {args.threads}")
    probe = Probe(args.library)
    range_failures = range_probe(probe, args.out / "silu-range.csv")
    print(f"Standalone range/special failures: {range_failures}", flush=True)
    with torch.inference_mode():
        model = load_reference(args.checkpoint)
        params, contracts = load_v2(args.params, args.frozen_library)
        write_rows(args.out / "packing_contracts.csv", contracts)
        rows = validate_model(args, probe, model, params)
        if not args.skip_packing_benchmark:
            rgb_packing(args, probe)
    failed = [row for row in rows if row.get("violations", 0) or row.get("nonfinite", 0)]
    unavailable = [row for row in rows if row["status"] == "unavailable"]
    print(f"{len(rows)} records, {len(failed)} numerical failures and {len(unavailable)} unavailable")
    for row in sorted(failed, key=lambda row: row["max_abs"], reverse=True)[:8]:
        print(row, flush=True)
    return int(bool(range_failures or failed or unavailable))


if __name__ == "__main__":
    raise SystemExit(main())
