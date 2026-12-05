"""Export the Conv and BatchNorm state from a trusted YOLOv8s checkpoint."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import tempfile

import torch
from ultralytics import YOLO


TYPES = ("Conv", "Conv", "C2f", "Conv", "C2f", "Conv", "C2f", "Conv", "C2f",
         "SPPF", "Upsample", "Concat", "C2f", "Upsample", "Concat", "C2f",
         "Conv", "Concat", "C2f", "Conv", "Concat", "C2f")
JOINS = {11: 6, 14: 4, 17: 12, 20: 9}
REPEATS = {2: 1, 4: 2, 6: 2, 8: 1, 12: 1, 15: 1, 18: 1, 21: 1}
CHANNELS = (32, 64, 64, 128, 128, 256, 256, 512, 512, 512, 512, 768,
            256, 256, 384, 128, 128, 384, 256, 256, 768, 512)
DIVISORS = (2, 4, 4, 8, 8, 16, 16, 32, 32, 32, 16, 16,
            16, 8, 8, 8, 16, 16, 16, 32, 32, 32)


def load_model(checkpoint):
    return YOLO(str(checkpoint)).model.cpu().float().eval()


def conv_modules(model):
    layers = list(model.model)
    if len(layers) != 23 or tuple(type(m).__name__ for m in layers[:22]) != TYPES:
        raise ValueError("checkpoint must match the YOLOv8s backbone and neck")
    if layers[22].f != [15, 18, 21]:
        raise ValueError("unexpected detection inputs")
    for i, m in enumerate(layers[:22]):
        if m.f != ([-1, JOINS[i]] if i in JOINS else -1):
            raise ValueError(f"unexpected inputs at layer {i}")
        kind = TYPES[i]
        if kind == "Conv":
            yield m
        elif kind == "C2f":
            if len(m.m) != REPEATS[i] or any(b.add != (i < 9) for b in m.m):
                raise ValueError(f"unexpected C2f bottlenecks at layer {i}")
            yield m.cv1
            for b in m.m:
                yield b.cv1
                yield b.cv2
            yield m.cv2
        elif kind == "SPPF":
            if m.m.kernel_size != 5 or m.m.stride != 1 or m.m.padding != 2:
                raise ValueError("unexpected SPPF pooling")
            yield m.cv1
            yield m.cv2
        elif kind == "Upsample":
            if m.scale_factor != 2 or m.mode != "nearest":
                raise ValueError("unexpected neck upsampling")
        elif kind == "Concat" and m.d != 1:
            raise ValueError("unexpected concatenation dimension")


def raw_fp32(tensor):
    t = tensor.detach().cpu().float().contiguous()
    if not torch.isfinite(t).all():
        raise ValueError("non-finite checkpoint parameter")
    return t.numpy().astype("<f4", copy=False).tobytes()


def export(model, output):
    modules = list(conv_modules(model))
    path = Path(output)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(struct.pack("<8sI", b"Y8SFP32\x01", len(modules)))
            for m in modules:
                c, b = m.conv, m.bn
                k, stride = c.kernel_size[0], c.stride[0]
                if (c.kernel_size != (k, k) or c.stride != (stride, stride)
                    or c.padding != (k//2, k//2) or c.dilation != (1, 1)
                    or c.groups != 1 or type(m.act).__name__ != "SiLU"):
                    raise ValueError("unexpected convolution attributes")
                stream.write(struct.pack("<5If", c.in_channels, c.out_channels, k,
                                         stride, c.bias is not None, b.eps))
                for value in (c.weight, b.running_mean, b.running_var, b.weight, b.bias):
                    stream.write(raw_fp32(value))
                if c.bias is not None:
                    stream.write(raw_fp32(c.bias))
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def checkpoint_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="trusted Ultralytics yolov8s.pt")
    parser.add_argument("output", help="output weights file for the C library")
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(load_model(args.checkpoint), args.output)
    print(checkpoint_sha(args.checkpoint))
