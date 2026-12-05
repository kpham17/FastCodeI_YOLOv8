"""Export YOLOv8s layers 0–21 and verify kernels against CPU PyTorch."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ultralytics
from ultralytics import YOLO
from ultralytics.nn.modules import Conv


LAYER_DEF = Path(__file__).resolve().parents[1] / "include" / "yolov8s_p0_layers.def"
LAYER_PATTERN = re.compile(r"P0_CONV\((model\.[\w.]+), (\d+), (\d+), (\d+), (\d+), (\d+)\)")
LAYERS = {
    name: tuple(map(int, values))
    for name, *values in LAYER_PATTERN.findall(LAYER_DEF.read_text(encoding="utf-8"))
}
FOCUSED = ("model.0", "model.4.cv1", "model.4.m.0.cv1", "model.9.cv2", "model.12.cv1")
FLOAT_PTR = C.POINTER(C.c_float)
ARCHIVE_HEADERS = {1: "fastcode-yolov8s-p0-v1", 2: "fastcode-yolov8s-p0-v2"}


class Spec(C.Structure):
    _fields_ = [(key, C.c_int) for key in ("cin", "cout", "kernel", "stride")]


class Layer(C.Structure):
    _fields_ = [("spec", Spec), ("activation", C.c_int), ("params", FLOAT_PTR)]


def get_layers(model, require_checkpoint):
    top = list(model.model)
    if len(top) != 23 or top[-1].__class__.__name__ != "Detect":
        raise ValueError("Expected the standard 23-layer YOLOv8s detection topology")
    if require_checkpoint and model.yaml.get("scale") not in ("", None, "s"):
        raise ValueError("Checkpoint configuration is not YOLOv8s")
    ops = {
        f"model.{i}" + (f".{name}" if name else ""): module
        for i, layer in enumerate(top[:22])
        for name, module in layer.named_modules()
        if isinstance(module, Conv)
    }
    if len(LAYERS) != 45 or ops.keys() != LAYERS.keys():
        raise ValueError("Checkpoint does not have the 45 expected non-Detect convolutions")
    for name, (cin, cout, k, stride, _) in LAYERS.items():
        wrapper = ops[name]
        conv = wrapper.conv
        if (conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                conv.padding, conv.groups, conv.dilation, conv.padding_mode) != (
                cin, cout, (k, k), (stride, stride), (k // 2, k // 2), 1, (1, 1), "zeros"):
            raise ValueError(f"{name} has unexpected convolution parameters")
        if not isinstance(wrapper.act, (nn.SiLU, nn.Identity)):
            raise ValueError(f"{name} has unsupported activation {type(wrapper.act).__name__}")
        bn = getattr(wrapper, "bn", None)
        if bn is not None and (
                not isinstance(bn, nn.BatchNorm2d) or bn.training or
                bn.num_features != cout or not bn.affine or bn.running_mean is None):
            raise ValueError(f"{name} has unsupported batch normalization")
    return ops


def export(ops, model, checkpoint, destination, archive_version=2):
    if destination.exists():
        raise FileExistsError(f"Export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".p0-export-", dir=destination.parent) as staging:
        archive = Path(staging) / "archive"
        archive.mkdir()
        provenance = write_archive(ops, model, checkpoint, archive, archive_version)
        archive.rename(destination)
    return provenance


def write_archive(ops, model, checkpoint, destination, archive_version=2):
    manifest = [ARCHIVE_HEADERS[archive_version]]
    bn_epsilons = {}
    with (destination / "params.f32").open("wb") as binary:
        for name, (cin, cout, k, stride, _) in LAYERS.items():
            wrapper = ops[name]
            weights = wrapper.conv.weight.detach()
            bias = wrapper.conv.bias
            bias = torch.zeros(cout, dtype=torch.float32) if bias is None else bias.detach()
            bn = getattr(wrapper, "bn", None)
            scale = torch.ones_like(bias)
            if bn is not None:
                scale = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
                bias = bn.bias.detach() + scale * (bias - bn.running_mean)
                bn_epsilons[name] = bn.eps
            if archive_version == 1 and bn is not None:
                weights = weights * scale.reshape(-1, 1, 1, 1)
            values = (weights, bias, scale) if archive_version == 2 else (weights, bias)
            if not all(torch.isfinite(value).all() for value in values):
                raise ValueError(f"Nonfinite parameters in {name}")
            activation = int(isinstance(wrapper.act, nn.SiLU))
            fields = (name, cin, cout, k, stride, k // 2, activation,
                      binary.tell(), sum(value.numel() for value in values))
            manifest.append("\t".join(map(str, fields)))
            for value in values:
                value.contiguous().numpy().astype("<f4", copy=False).tofile(binary)
    (destination / "params.tsv").write_text("\n".join(manifest) + "\n", encoding="ascii")
    sha256 = None
    if checkpoint:
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        sha256 = digest.hexdigest()
    provenance = {
        "archive_version": archive_version,
        "checkpoint": checkpoint.name if checkpoint else None,
        "checkpoint_sha256": sha256,
        "synthetic": checkpoint is None,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "config": {
            "verified_scale": "s",
            **{key: value for key, value in model.yaml.items()
               if key in ("scale", "scales", "nc", "depth_multiple", "width_multiple", "backbone")},
            "neck": model.yaml["head"][:-1],
        },
        "bn_epsilons_before_folding": bn_epsilons,
    }
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def get_library(path):
    lib = C.CDLL(str(path.resolve()))
    span = [FLOAT_PTR, C.c_size_t]
    layer = C.POINTER(Layer)
    lib.conv_layer_load.argtypes = [layer, C.c_char_p, C.c_char_p, C.c_char_p]
    lib.conv_layer_destroy.argtypes = [layer]
    lib.conv_layer_destroy.restype = None
    lib.conv_layer_forward.argtypes = [layer, C.c_int, C.c_int, *span, *span]
    lib.conv2d_forward.argtypes = [Spec, C.c_int, C.c_int, *span, *span, *span]
    lib.conv2d_pack_chw16.argtypes = [C.c_int, C.c_int, C.c_int, *span, *span]
    lib.conv2d_pack_oihw.argtypes = [Spec, *span, *span]
    lib.silu_f32.argtypes = [FLOAT_PTR, FLOAT_PTR, C.c_size_t]
    lib.silu_f32.restype = None
    lib.fast_maxpool2d.argtypes = [FLOAT_PTR, FLOAT_PTR] + [C.c_int] * 10
    return lib


def aligned(count):
    storage = np.empty(count + 15, dtype=np.float32)
    offset = (-storage.ctypes.data % 64) // 4
    return storage[offset:offset + count]


def span(array):
    return array.ctypes.data_as(FLOAT_PTR), array.size


def check_status(status):
    if status:
        raise RuntimeError(f"C kernel status {status}")


def check_bad_archives(lib, destination):
    manifest = destination / "params.tsv"
    parameters = destination / "params.f32"
    rows = manifest.read_text(encoding="ascii").splitlines()
    with TemporaryDirectory(dir=destination) as directory:
        invalid = Path(directory) / "invalid.tsv"
        truncated = Path(directory) / "truncated.f32"
        for column, value in ((1, "4"), (5, "0"), (6, "2"), (7, "4"), (8, "999999999999999999999")):
            fields = rows[1].split("\t")
            fields[column] = value
            invalid.write_text("\n".join([rows[0], "\t".join(fields), *rows[2:]]) + "\n")
            require_invalid_archive(lib, invalid, parameters)
        invalid.write_text("\n".join(rows[:-1]) + "\n")
        require_invalid_archive(lib, invalid, parameters)
        invalid.write_text("\n".join([*rows, rows[1]]) + "\n")
        require_invalid_archive(lib, invalid, parameters)
        truncated.write_bytes(b"\x00" * 4)
        require_invalid_archive(lib, manifest, truncated)
    print("Malformed shape, padding, activation, offset, count and archive length rejected.")


def require_invalid_archive(lib, manifest, parameters):
    layer = Layer()
    status = lib.conv_layer_load(C.byref(layer), str(manifest).encode(),
                                str(parameters).encode(), b"model.0")
    if status != -7 or layer.params:
        lib.conv_layer_destroy(C.byref(layer))
        raise ValueError("Malformed parameter archive was accepted")


def chw16(lib, tensor):
    _, channels, h, w = tensor.shape
    out = aligned(((channels + 15) // 16) * 16 * h * w)
    source = tensor.contiguous().numpy()
    check_status(lib.conv2d_pack_chw16(channels, h, w, *span(source), *span(out)))
    return out


def to_chw(out, shape):
    _, c, h, w = shape
    return out.reshape(c // 16, h, w, 16).transpose(0, 3, 1, 2).reshape(shape)


def compare(label, actual, expected, atol, rtol):
    error = np.abs(actual - expected)
    abs_ref = np.abs(expected)
    nonfinite = np.count_nonzero(~np.isfinite(actual))
    failures = np.count_nonzero(~(error <= atol + rtol * abs_ref))
    rel_max = np.max(np.divide(error, abs_ref, out=np.zeros_like(error), where=abs_ref > 1e-5))
    print(f"{label} max_abs={np.max(error):.6g} max_rel={rel_max:.6g} "
          f"violations={failures} nonfinite={nonfinite}", flush=True)
    if failures or nonfinite:
        raise ValueError(f"{label} exceeded atol={atol:g}, rtol={rtol:g}")


@torch.inference_mode()
def capture_inputs(model, ops, image, random):
    captured = {}
    shapes = {}

    def hook_for(name):
        def capture(_, inputs):
            shapes[name] = tuple(inputs[0].shape)
            if name in FOCUSED:
                captured[name] = inputs[0].detach().clone()
        return capture

    handles = [ops[name].register_forward_pre_hook(hook_for(name)) for name in LAYERS]
    try:
        model.predict(torch.rand((1, 3, image, image), generator=random), embed=[21])
    finally:
        for handle in handles:
            handle.remove()
    for name, (cin, _, _, _, divisor) in LAYERS.items():
        expected = (1, cin, image // divisor, image // divisor)
        if shapes.get(name) != expected:
            raise ValueError(f"{name} received {shapes.get(name)}, expected {expected}")
    print(f"Verified all 45 eval input shapes and captured representative activations at {image}.")
    return captured


@torch.inference_mode()
def verify(model, ops, lib, destination, sizes, all_shapes, small):
    random = torch.Generator().manual_seed(20261204)
    manifest = str(destination / "params.tsv").encode()
    parameters = str(destination / "params.f32").encode()
    check_bad_archives(lib, destination)
    tested = 0
    for image in sizes:
        cases = set()
        names = LAYERS if all_shapes else FOCUSED
        captured = capture_inputs(model, ops, image, random) if image == 640 and not small else {}
        for name in names:
            cin, cout, k, stride, divisor = LAYERS[name]
            side = image // divisor if not small else (16 if stride == 2 else 8)
            case = (cin, cout, k, stride, side)
            if case not in cases:
                x = torch.randn((1, cin, side, side), generator=random)
                w = torch.randn((cout, cin, k, k), generator=random) / (k * cin**0.5)
                ref = F.conv2d(x, w, stride=stride, padding=k // 2)
                packed = aligned(cout * ((cin + 15) // 16) * 16 * k * k)
                spec = Spec(cin, cout, k, stride)
                check_status(lib.conv2d_pack_oihw(spec, *span(w.numpy()), *span(packed)))
                out = aligned(ref.numel())
                out.fill(np.nan)
                src = chw16(lib, x)
                check_status(lib.conv2d_forward(spec, side, side, *span(src), *span(packed), *span(out)))
                compare(f"raw image={image} shape={case}", to_chw(out, ref.shape), ref.numpy(), 8e-5, 5e-5)
                cases.add(case)
                tested += 1
                del x, w, packed, out, src, ref

            if name in FOCUSED:
                wrapper = ops[name]
                x = captured.pop(name) if name in captured else torch.randn(
                    (1, cin, side, side), generator=random)
                preact = wrapper.conv(x)
                bn = getattr(wrapper, "bn", None)
                if bn is not None:
                    preact = bn(preact)
                # Ultralytics can configure the activation to mutate its input.
                ref = wrapper.act(preact.clone())
                out = aligned(ref.numel())
                out.fill(np.nan)
                src = chw16(lib, x)
                layer = Layer()
                check_status(lib.conv_layer_load(C.byref(layer), manifest, parameters, name.encode()))
                try:
                    check_status(lib.conv_layer_forward(C.byref(layer), side, side, *span(src), *span(out)))
                finally:
                    lib.conv_layer_destroy(C.byref(layer))
                compare(f"prepared image={image} layer={name}", to_chw(out, ref.shape),
                        ref.numpy(), 3e-4, 2e-4)
                if isinstance(wrapper.act, nn.SiLU):
                    activation_input = preact.contiguous().numpy()
                    out.fill(np.nan)
                    lib.silu_f32(span(activation_input)[0], span(out)[0], out.size)
                    compare(f"silu image={image} layer={name}", out.reshape(ref.shape),
                            ref.numpy(), 2e-6, 6e-7)
                del x, preact, src, ref, out
        side = image // 32
        x = -torch.rand((1, 256, side, side), generator=random)
        c_input, c_out = chw16(lib, x), aligned(x.numel())
        for stage in range(1, 4):
            x = F.max_pool2d(x, 5, 1, 2)
            c_out.fill(np.nan)
            check_status(lib.fast_maxpool2d(span(c_input)[0], span(c_out)[0],
                                           1, side, side, 256, 5, 5, 1, 1, 2, 2))
            compare(f"maxpool side={side} stage={stage}", to_chw(c_out, x.shape), x.numpy(), 0, 0)
            c_input, c_out = c_out, c_input
    print(f"Verified {tested} unique raw convolution cases across the selected image sizes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Path to a trusted, local yolov8s.pt")
    source.add_argument("--synthetic", action="store_true", help="Use the installed YOLOv8s YAML and random parameters")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the complete parameter archive")
    parser.add_argument("--archive-version", type=int, choices=(1, 2), default=2,
                        help="Use 1 for folded weights or 2 for fused BN (default)")
    parser.add_argument("--library", type=Path, help="Also compare with the given C shared library")
    parser.add_argument("--sizes", nargs="+", type=int, choices=(640, 1024, 2048), default=[640])
    parser.add_argument("--all-shapes", action="store_true", help="Check every unique production convolution shape")
    parser.add_argument("--small", action="store_true", help="Use reduced convolution sides for emulated smoke tests")
    args = parser.parse_args()
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error("--checkpoint must point to an existing, trusted local file")
    if args.small and args.all_shapes:
        parser.error("--small and --all-shapes are mutually exclusive")
    torch.manual_seed(20261204)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = str(args.checkpoint.resolve()) if args.checkpoint else "yolov8s.yaml"
    model = YOLO(config).model.cpu().float().eval()
    ops = get_layers(model, args.checkpoint is not None)
    provenance = export(ops, model, args.checkpoint, args.out, args.archive_version)
    print(json.dumps(provenance, sort_keys=True), flush=True)
    if args.library:
        verify(model, ops, get_library(args.library), args.out, args.sizes, args.all_shapes, args.small)


if __name__ == "__main__":
    if sys.byteorder != "little":
        sys.exit("YOLOv8s P0 supports little-endian systems")
    main()
