"""Time the first RGB convolution and isolated C2f/SPPF with PyTorch input views."""
import argparse
import csv
import ctypes as C
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e_exp"))
from latency import native_team, physical_team
from yolov8s_p0_reference import FLOAT_PTR, Layer, aligned, check_status, span
from yolov8s_p1_reference import C2F, DIRECT, SPPF, Native, _reference_layers, load_reference, make_input


def test(side, args, native, workspace, torch_model):
    tensor = make_input(side, args.image)
    rows = []

    def measure(name, forward):
        for _ in range(2):
            forward()
        for trial in range(1, 6):
            start = perf_counter_ns()
            forward()
            rows.append({"side": side, "threads": len(args.cpus), "layout": f"CHW{native.channel_block}",
                         "test": name, "trial": trial, "elapsed_ms": (perf_counter_ns() - start) / 1e6})
        print(side, name, f"{median(row['elapsed_ms'] for row in rows[-5:]):.3f} ms", flush=True)

    pack = getattr(native.lib, f"conv2d_pack_chw{native.channel_block}")
    pack.argtypes = [C.c_int, C.c_int, C.c_int, FLOAT_PTR, C.c_size_t, FLOAT_PTR, C.c_size_t]
    pack.restype = C.c_int
    x = tensor.numpy()[0].reshape(-1)
    blocked, result = aligned(native.channel_block * side * side), aligned(32 * (side // 2) ** 2)
    check_status(pack(3, side, side, *span(x), *span(blocked)))
    native.lib.conv_layer_load.argtypes = [C.POINTER(Layer), C.c_char_p, C.c_char_p, C.c_char_p]
    native.lib.conv_layer_load.restype = C.c_int
    native.lib.conv_layer_destroy.argtypes = [C.POINTER(Layer)]
    native.lib.conv_layer_destroy.restype = None
    native.lib.conv_layer_forward.argtypes = [C.POINTER(Layer), C.c_int, C.c_int,
                                              FLOAT_PTR, C.c_size_t, FLOAT_PTR, C.c_size_t]
    native.lib.conv_layer_forward.restype = C.c_int
    first = Layer()
    check_status(native.lib.conv_layer_load(C.byref(first), os.fsencode(args.params / "params.tsv"),
                                            os.fsencode(args.params / "params.f32"), b"model.0"))
    try:
        def first_forward():
            check_status(native.lib.conv_layer_forward(C.byref(first), side, side, *span(blocked), *span(result)))
        measure("RGB 3x3 stride 2", first_forward)
    finally:
        native.lib.conv_layer_destroy(C.byref(first))
    del x, blocked, result

    block = native.channel_block
    for layer, source, expected in _reference_layers(torch_model, tensor):
        if layer not in C2F and layer != SPPF:
            continue
        _, _, h, w = source.shape
        packed, output = aligned(source.numel()), aligned(expected.numel())
        packed.reshape(-1, h, w, block)[...] = source.numpy().reshape(-1, block, h, w).transpose(0, 2, 3, 1)
        measure(f"{'SPPF' if layer == SPPF else 'C2f'} layer {layer}", lambda: workspace.block(layer, packed, output))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpus", type=lambda text: [int(cpu) for cpu in text.split(",")])
    for name in ("checkpoint", "image", "params", "library", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    physical_team(args.cpus)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = []
    with torch.inference_mode(), Native(args.library, args.params) as native:
        torch_model = load_reference(args.checkpoint)
        native_team(native, args.cpus)
        for side in (640, 1024, 2048):
            with native.workspace(side, DIRECT) as workspace:
                rows.extend(test(side, args, native, workspace, torch_model))
            with args.out.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
