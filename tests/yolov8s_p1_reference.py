"""Validate YOLOv8s layers 0–21 and isolated blocks against the P0 checkpoint."""

import argparse
from contextlib import contextmanager
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

import yolov8s_p0_reference as p0


CHECKPOINT_SHA256 = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"
SIZES = (640, 1024, 2048)
BASELINE, DIRECT = 0, 1
FINAL_LAYERS = (15, 18, 21)
SKIPS = {11: 6, 14: 4, 17: 12, 20: 9}
RETAINED = frozenset(SKIPS.values())
C2F = {
    2: (32, 1, True), 4: (64, 2, True), 6: (128, 2, True), 8: (256, 1, True),
    12: (128, 1, False), 15: (64, 1, False), 18: (128, 1, False), 21: (256, 1, False),
}
SPPF = 9
LAYER_SHAPES = (
    (32, 2), (64, 4), (64, 4), (128, 8), (128, 8), (256, 16), (256, 16),
    (512, 32), (512, 32), (512, 32), (512, 16), (768, 16), (256, 16),
    (256, 8), (384, 8), (128, 8), (128, 16), (384, 16), (256, 16),
    (256, 32), (768, 32), (512, 32),
)
# P0 allowed atol=3e-4 and rtol=2e-4 for one prepared Conv against unfused
# PyTorch. Allow additional accumulated FP32 rounding through each block and
# the full graph, including BN folding and differences in accumulation order.
BLOCK_TOLERANCE = (1e-3, 5e-4)
GRAPH_TOLERANCE = (3e-3, 1e-3)
RELATIVE_FLOOR = 1e-5


class Feature(C.Structure):
    """Borrowed native CHW16 view with the lifetime defined in yolov8s.h."""

    _fields_ = [
        ("data", p0.FLOAT_PTR), ("count", C.c_size_t), ("channels", C.c_int), ("side", C.c_int),
    ]

    @property
    def shape(self):
        return self.channels, self.side, self.side

    channel_block = 16

    def blocked(self):
        block = self.channel_block
        if (not self.data or self.channels <= 0 or self.channels % block or self.side <= 0
                or self.count != self.channels * self.side * self.side):
            raise ValueError(f"Invalid native feature shape={self.shape} count={self.count}")
        if C.cast(self.data, C.c_void_p).value % 64:
            raise ValueError("Native feature has an unaligned address")
        array = np.ctypeslib.as_array(self.data, (self.count,)).reshape(
            self.channels // block, self.side, self.side, block)
        array.flags.writeable = False
        return array

    def chw16(self):
        if self.channel_block != 16:
            raise ValueError("Use blocked() for a CHW32 feature")
        return self.blocked()

    def chw(self):
        return self.blocked().transpose(0, 3, 1, 2).reshape(self.shape)


class Memory(C.Structure):
    _fields_ = [(key, C.c_size_t) for key in (
        "arena_bytes", "scratch_bytes", "input_bytes", "eliminated_copy_bytes",
    )]


Trace = C.CFUNCTYPE(None, C.c_void_p, C.c_int, Feature)


class Native:
    def __init__(self, library: Path, params: Path):
        self.lib = C.CDLL(str(library.resolve()))
        self.params = params.resolve()
        self.model = C.c_void_p()
        lib = self.lib
        query = getattr(lib, "yolov8s_channel_block", None)
        if query is not None:
            query.argtypes = []
            query.restype = C.c_int
        self.channel_block = query() if query is not None else 16
        if self.channel_block not in (16, 32):
            raise ValueError(f"Unknown channel block width {self.channel_block}")
        handle = C.c_void_p
        new_handle = C.POINTER(handle)
        span = [p0.FLOAT_PTR, C.c_size_t]
        signatures = {
            "model_load": (C.c_int, [new_handle, C.c_char_p, C.c_char_p]),
            "model_weight_bytes": (C.c_size_t, [handle]),
            "model_destroy": (None, [handle]),
            "workspace_size": (C.c_int, [C.c_int, C.c_int, C.POINTER(Memory)]),
            "workspace_create": (C.c_int, [new_handle, C.c_int, C.c_int]),
            "workspace_destroy": (None, [handle]),
            "pack_input": (C.c_int, [handle, *span]),
            "forward": (C.c_int, [handle, handle, C.POINTER(Feature), Trace, handle]),
            "block_forward": (C.c_int, [handle, handle, C.c_int, *span, *span, Trace, handle]),
        }
        for name, (restype, argtypes) in signatures.items():
            symbol = getattr(lib, "yolov8s_" + name)
            symbol.argtypes = argtypes
            symbol.restype = restype

    def __enter__(self):
        p0.check_status(self.lib.yolov8s_model_load(
            C.byref(self.model), os.fsencode(self.params / "params.tsv"),
            os.fsencode(self.params / "params.f32")))
        self.weight_bytes = self.lib.yolov8s_model_weight_bytes(self.model)
        return self

    def __exit__(self, *exc):
        self.lib.yolov8s_model_destroy(self.model)
        self.model = C.c_void_p()

    @contextmanager
    def workspace(self, side, mode):
        stats = Memory()
        p0.check_status(self.lib.yolov8s_workspace_size(side, mode, C.byref(stats)))
        ws = Workspace(self, side, stats)
        p0.check_status(self.lib.yolov8s_workspace_create(C.byref(ws.handle), side, mode))
        try:
            yield ws
        finally:
            self.lib.yolov8s_workspace_destroy(ws.handle)
            ws.handle = C.c_void_p()


class Workspace:
    def __init__(self, native, side, stats):
        self.native = native
        self.side = side
        self.stats = stats
        self.handle = C.c_void_p()

    def pack(self, tensor):
        if (tensor.shape != (1, 3, self.side, self.side) or tensor.device.type != "cpu"
                or tensor.dtype != torch.float32):
            raise ValueError(f"Expected a CPU FP32 tensor with shape (1, 3, {self.side}, {self.side})")
        tensor = tensor.contiguous()
        p0.check_status(self.native.lib.yolov8s_pack_input(
            self.handle, C.cast(tensor.data_ptr(), p0.FLOAT_PTR), tensor.numel()))

    def _call(self, function, trace, *args):
        callback = Trace()
        errors = []
        if trace is not None:
            def dispatch(_, index, feature):
                if not errors:
                    try:
                        feature.channel_block = self.native.channel_block
                        trace(index, feature)
                    except BaseException as exc:
                        errors.append(exc)

            callback = Trace(dispatch)
        status = function(self.native.model, self.handle, *args, callback, None)
        if errors:
            raise errors[0]
        p0.check_status(status)

    def forward(self, trace=None):
        output = (Feature * 3)()
        self._call(self.native.lib.yolov8s_forward, trace, output)
        features = tuple(output)
        for feature in features:
            feature.channel_block = self.native.channel_block
        return features

    def block(self, layer, source, output, trace=None):
        self._call(self.native.lib.yolov8s_block_forward, trace,
                   layer, *p0.span(source), *p0.span(output))


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_checkpoint(checkpoint):
    actual = _file_sha256(checkpoint)
    if actual != CHECKPOINT_SHA256:
        raise ValueError(f"{checkpoint} has SHA-256 {actual}, expected {CHECKPOINT_SHA256}")


def load_reference(checkpoint):
    _check_checkpoint(checkpoint)
    model = YOLO(str(checkpoint.resolve())).model.cpu().float().eval()
    p0.get_layers(model, require_checkpoint=True)
    routes = {index: [-1, source] for index, source in SKIPS.items()}
    routes[22] = list(FINAL_LAYERS)
    for index, layer in enumerate(model.model):
        if layer.f != routes.get(index, -1):
            raise ValueError(f"Unexpected checkpoint layer {index} routing: {layer.f}")
    for index, (hidden, depth, shortcut) in C2F.items():
        layer = model.model[index]
        if (layer.c, len(layer.m), [block.add for block in layer.m]) != (hidden, depth, [shortcut] * depth):
            raise ValueError(f"Unexpected checkpoint C2f structure at layer {index}")
    return model


def ensure_archive(model, checkpoint, destination):
    _check_checkpoint(checkpoint)
    ops = p0.get_layers(model, require_checkpoint=True)
    if not destination.exists():
        return p0.export(ops, model, checkpoint, destination)

    provenance = json.loads((destination / "provenance.json").read_text(encoding="utf-8"))
    if provenance.get("checkpoint_sha256") != CHECKPOINT_SHA256 or provenance.get("synthetic") is not False:
        raise ValueError(f"Existing archive {destination} lacks matching checkpoint provenance")
    manifest = "params.tsv"
    actual_manifest = (destination / manifest).read_text(encoding="ascii")
    header = actual_manifest.partition("\n")[0]
    archive_version = next((version for version, magic in p0.ARCHIVE_HEADERS.items() if magic == header), None)
    if archive_version is None:
        raise ValueError(f"Existing archive {destination} has unsupported header {header!r}")
    with TemporaryDirectory(prefix="yolov8s-p1-archive-") as directory:
        expected = Path(directory)
        p0.write_archive(ops, model, checkpoint, expected, archive_version)
        if (actual_manifest != (expected / manifest).read_text(encoding="ascii") or
                _file_sha256(destination / "params.f32") != _file_sha256(expected / "params.f32")):
            raise ValueError(f"Existing archive {destination} differs from the P0 export of this checkpoint")
    return provenance


def make_input(size, image=None):
    if image is None:
        return torch.rand((1, 3, size, size), generator=torch.Generator().manual_seed(20261204))
    with Image.open(image) as source:
        resized = source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        rgb = np.array(resized, dtype=np.float32)
    rgb /= 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()


def _reference_layers(model, tensor):
    retained = {}
    for index in range(22):
        source = [tensor, retained.pop(SKIPS[index])] if index in SKIPS else tensor
        tensor = model.model[index](source)
        if index in RETAINED:
            retained[index] = tensor
        yield index, source, tensor


@torch.inference_mode()
def reference_forward(model, tensor, trace=None):
    output = []
    for index, _, result in _reference_layers(model, tensor):
        if index in FINAL_LAYERS:
            output.append(result)
        if trace is not None:
            trace(index, result)
    return tuple(output)


def _layer_shape(layer, size):
    channels, divisor = LAYER_SHAPES[layer]
    return channels, size // divisor, size // divisor


def _digest(feature, shape):
    if feature.shape != shape:
        raise ValueError(f"Native feature shape {feature.shape}, expected {shape}")
    return hashlib.sha256(feature.blocked()).digest()


def _compare(label, feature, expected, tolerance):
    atol, rtol = tolerance
    if tuple(expected.shape) != (1, *feature.shape):
        raise ValueError(f"{label} native shape {feature.shape}, PyTorch shape {tuple(expected.shape)}")
    block = feature.channel_block
    actual = feature.blocked().reshape(feature.channels // block, -1, block)
    reference = expected.contiguous().numpy().reshape(feature.channels // block, block, -1)
    max_abs = max_rel = squared_error = 0.0
    violations = nonfinite = reference_nonfinite = 0
    # Compare in physical channel blocks and bounded spatial slices to avoid
    # materializing a full CHW copy or double-precision intermediates at 2048.
    for observed_block, expected_block in zip(actual, reference):
        for start in range(0, len(observed_block), 16384):
            stop = start + 16384
            got = observed_block[start:stop]
            want = expected_block[:, start:stop].T
            got_finite = np.isfinite(got)
            want_finite = np.isfinite(want)
            nonfinite += int(np.count_nonzero(~got_finite))
            reference_nonfinite += int(np.count_nonzero(~want_finite))
            finite = got_finite & want_finite
            violations += int(np.count_nonzero(~finite))
            error = np.abs(np.subtract(got[finite], want[finite], dtype=np.float64))
            abs_ref = np.abs(want[finite].astype(np.float64))
            violations += int(np.count_nonzero(error > atol + rtol * abs_ref))
            max_abs = max(max_abs, error.max(initial=0.0))
            max_rel = max(max_rel, (error / np.maximum(abs_ref, RELATIVE_FLOOR)).max(initial=0.0))
            squared_error += float(np.square(error).sum(dtype=np.float64))
    rmse = (squared_error / feature.count) ** 0.5 if not (nonfinite or reference_nonfinite) else float("nan")
    print(f"{label} shape={feature.shape} max_abs={max_abs:.6g} max_rel={max_rel:.6g} "
          f"rmse={rmse:.6g} violations={violations} nonfinite={nonfinite} "
          f"reference_nonfinite={reference_nonfinite}", flush=True)
    if violations:
        raise ValueError(f"{label} failed atol={atol:g}, rtol={rtol:g}")


@torch.inference_mode()
def _validate_graph(workspace, model, tensor, label, baseline=None):
    workspace.pack(tensor)
    traces = []
    layers = _reference_layers(model, tensor) if baseline is None else None

    def trace(index, feature):
        if index != len(traces) or index >= len(LAYER_SHAPES):
            raise ValueError(f"{label} unexpected graph trace boundary {index}")
        digest = _digest(feature, _layer_shape(index, workspace.side))
        if layers is not None:
            _, _, expected = next(layers)
            _compare(f"{label} graph {index:02d}", feature, expected, GRAPH_TOLERANCE)
        elif baseline[index] != digest:
            raise ValueError(f"{label} graph layer {index} differs bitwise from baseline")
        traces.append(digest)

    output = workspace.forward(trace)
    if len(traces) != len(LAYER_SHAPES):
        raise ValueError(f"{label} expected {len(LAYER_SHAPES)} trace boundaries, got {len(traces)}")
    if layers is not None:
        layers.close()
    for layer, feature in zip(FINAL_LAYERS, output):
        if _digest(feature, _layer_shape(layer, workspace.side)) != traces[layer]:
            raise ValueError(f"{label} returned layer {layer} differs from its trace")
    print(f"{label} final CHW shapes={[feature.shape for feature in output]}", flush=True)
    return traces


@torch.inference_mode()
def _validate_blocks(workspace, model, tensor, label, baseline=None):
    hashes = {}
    for index, source, expected in _reference_layers(model, tensor):
        if index != SPPF and index not in C2F:
            continue
        channels, side, _ = _layer_shape(index, workspace.side)
        packed = p0.aligned(source.numel())
        # The PyTorch activation is the identical input to both native modes.
        # Copy CHW into the layout of the isolated C API outside the block call.
        block = workspace.native.channel_block
        source_blocks = source.contiguous().numpy().reshape(-1, block, side, side)
        packed.reshape(-1, side, side, block)[...] = source_blocks.transpose(0, 2, 3, 1)
        output = p0.aligned(expected.numel())
        output.fill(np.nan)
        regions = []
        trace = None
        if index == SPPF:
            module = model.model[index]
            region = module.cv1(source) if baseline is None else None

            def trace(region_index, feature):
                nonlocal region
                if region_index != len(regions) or region_index >= 4:
                    raise ValueError(f"{label} unexpected SPPF region {region_index}")
                digest = _digest(feature, (256, side, side))
                if baseline is None:
                    _compare(f"{label} SPPF region {region_index}", feature, region, BLOCK_TOLERANCE)
                    if region_index < 3:
                        region = module.m(region)
                elif baseline[index][region_index] != digest:
                    raise ValueError(f"{label} SPPF region {region_index} differs bitwise from baseline")
                regions.append(digest)

        workspace.block(index, packed, output, trace)
        if index == SPPF and len(regions) != 4:
            raise ValueError(f"{label} expected four SPPF regions, got {len(regions)}")
        feature = Feature(*p0.span(output), channels, side)
        feature.channel_block = block
        digest = _digest(feature, (channels, side, side))
        if baseline is None:
            _compare(f"{label} isolated {'SPPF' if index == SPPF else 'C2f'} {index:02d}",
                     feature, expected, BLOCK_TOLERANCE)
        elif baseline[index][-1] != digest:
            raise ValueError(f"{label} isolated layer {index} differs bitwise from baseline")
        hashes[index] = (*regions, digest)
        del packed, output, source_blocks, feature
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Exact verified P0 yolov8s.pt")
    parser.add_argument("--library", required=True, type=Path, help="P1 C shared library")
    parser.add_argument("--out", required=True, type=Path, help="New or matching P0 parameter archive")
    parser.add_argument("--image", required=True, type=Path, help="Local representative RGB image")
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=[640])
    args = parser.parse_args()
    for path in (args.checkpoint, args.library, args.image):
        if not path.is_file():
            parser.error(f"Expected a local file at {path}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_reference(args.checkpoint)
    print(json.dumps(ensure_archive(model, args.checkpoint, args.out), sort_keys=True), flush=True)
    print(f"Tolerance graph={GRAPH_TOLERANCE} block={BLOCK_TOLERANCE} "
          f"max_rel denominator floor={RELATIVE_FLOOR:g}", flush=True)

    with Native(args.library, args.out) as native:
        print(f"Activation layout=CHW{native.channel_block} Prepared weight bytes={native.weight_bytes}", flush=True)
        for size in args.sizes:
            for name, image in (("random", None), ("image", args.image)):
                label = f"size={size} input={name}"
                tensor = make_input(size, image)
                with native.workspace(size, BASELINE) as ws:
                    graph = _validate_graph(ws, model, tensor, label + " baseline")
                    blocks = _validate_blocks(ws, model, tensor, label + " baseline")
                with native.workspace(size, DIRECT) as ws:
                    _validate_graph(ws, model, tensor, label + " direct", graph)
                    _validate_blocks(ws, model, tensor, label + " direct", blocks)
                print(f"{label} direct matched baseline bitwise on all graph and isolated block outputs",
                      flush=True)


if __name__ == "__main__":
    if sys.byteorder != "little":
        sys.exit("YOLOv8s P1 supports little-endian systems")
    main()
