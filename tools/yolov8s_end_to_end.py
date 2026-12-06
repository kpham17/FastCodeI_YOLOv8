#!/usr/bin/env python3
"""Detect objects with the CHW32 backbone/neck and the original YOLOv8s head."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

# Capture the launch CPU mask in yolov8s_run before importing PyTorch.
from yolov8s_run import FINAL, activation_arena, flattened, invoke, library, load_weights, ptr
from yolov8s_weights import CHANNELS, DIVISORS, conv_modules

import torch
from ultralytics.data.augment import LetterBox
from ultralytics.engine.results import Results
from ultralytics.nn.modules import Detect
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

DETECT_LAYER = 22
ALL_FUSIONS = 15


def clock_ms():
    return perf_counter_ns() / 1e6


def load_pytorch(checkpoint):
    """Use the model serialized in the trusted original checkpoint."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = (state.get("ema") or state["model"]).float().eval()
    convolutions = tuple(conv_modules(model))
    if len(convolutions) != 45 or any(not hasattr(module, "bn") for module in convolutions):
        raise ValueError("expected a standard, unfused YOLOv8s checkpoint")
    head = model.model[DETECT_LAYER]
    if not isinstance(head, Detect) or getattr(head, "end2end", False):
        raise ValueError("expected the original YOLOv8s detection head")
    return model


def preprocess(encoded, resize):
    """Decode and letterbox once, then normalize the RGB values shared by both backends."""
    original = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError("could not decode the input image")
    padded = resize(image=original)
    rgb = np.ascontiguousarray(padded[:, :, ::-1], dtype=np.float32)
    rgb /= np.float32(255)
    return original, rgb


def nchw_input(rgb):
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()


def aligned_rgb(side):
    """Allocate a reusable, 64-byte-aligned CHW32 RGB buffer for the packed entry point."""
    elements = side * side * 32
    storage = np.empty(elements + 16, dtype=np.float32)
    offset = (-storage.ctypes.data % 64) // 4
    return storage[offset : offset + elements]


def pack_into(native, rgb, dest, threads):
    height, width = rgb.shape[:2]
    parallel_pack = getattr(native, "chw32_pack_rgb_omp", None)
    if parallel_pack is None:
        native.chw32_pack_rgb(ptr(rgb), height, width, ptr(dest))
    else:
        parallel_pack(ptr(rgb), height, width, ptr(dest), threads)


class NativeGraph:
    """Keep native weights and arena alive for serial batch-one inference."""

    def __init__(self, stack, native, weights, side, flags, threads):
        self.lib = native
        self.side = side
        self.threads = threads
        self.weights, self.load_ms = stack.enter_context(load_weights(native, weights))
        self.ctx, self.info, self.arena_ms = stack.enter_context(
            activation_arena(native, self.weights, side, flags))
        self.direct = hasattr(native, "y8_run_rgb")

    def run(self, values, *, direct=False):
        invoke(self.lib, self.ctx, ptr(values), self.threads, direct=direct)

    def features(self):
        """Return P3, P4, P5 in the order expected by the original detection head."""
        tensors = []
        for layer in FINAL:
            side = self.side // DIVISORS[layer]
            channels = CHANNELS[layer]
            blocked = flattened(self.lib.y8_feature(self.ctx, layer), side, channels)
            # Make one CHW32-to-NCHW copy within the arena's lifetime. PyTorch
            # shares the resulting NumPy storage and can keep it across forwards.
            owned = np.array(blocked.transpose(0, 3, 1, 2), order="C", copy=True)
            tensors.append(torch.from_numpy(owned.reshape(1, channels, side, side)))
        return tensors


def postprocess(prediction, side, original_shape, conf, iou, max_det):
    detections = non_max_suppression(prediction, conf, iou, max_det=max_det)[0]
    scale_boxes((side, side), detections[:, :4], original_shape)
    return detections


def save_result(detections, original, image, names, output, visualize):
    start = clock_ms()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for detection in detections.tolist():
        class_id = int(detection[5])
        rows.append(dict(xyxy=[float(coordinate) for coordinate in detection[:4]],
                         confidence=float(detection[4]), class_id=class_id, label=names[class_id]))
    (output / "detections.json").write_text(json.dumps(rows, indent=2) + "\n")
    timings = {"json_write_ms": clock_ms() - start}
    if visualize:
        start = clock_ms()
        annotated = Results(original, str(image), names=names, boxes=detections).plot()
        timings["plot_ms"] = clock_ms() - start
        start = clock_ms()
        if not cv2.imwrite(str(output / "detections.png"), annotated):
            raise OSError("could not write visualization")
        timings["image_write_ms"] = clock_ms() - start
    return len(rows), timings


def _parse_args(use_native):
    description = __doc__ if use_native else "Run the original PyTorch YOLOv8s detector on CPU."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="trusted YOLOv8s .pt checkpoint")
    if use_native:
        parser.add_argument("--weights", type=Path, required=True, help="FP32 export of the same checkpoint")
        parser.add_argument("--library", type=Path, default=Path("build/yolov8s/libyolov8s.so"))
    parser.add_argument("--size", type=int, choices=(640, 1024, 2048), default=640)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.conf <= 1 and 0 <= args.iou <= 1 and args.max_det > 0):
        parser.error("thresholds must be in [0, 1] and --max-det must be positive")
    return args


def main(backend="native"):
    use_native = backend == "native"
    args = _parse_args(use_native)
    torch.set_num_threads(args.threads)
    # Preprocessing is shared and bounded to one thread in both pipelines.
    cv2.setNumThreads(1)
    letterbox = LetterBox(new_shape=(args.size, args.size), auto=False, stride=32)
    encoded = args.image.read_bytes()
    start = clock_ms()
    model = load_pytorch(args.checkpoint)
    timings = {"checkpoint_ms": clock_ms() - start}
    with ExitStack() as stack, torch.inference_mode():
        if use_native:
            native = library(args.library)
            graph = NativeGraph(stack, native, args.weights, args.size, ALL_FUSIONS, args.threads)
            if not graph.direct:
                raise ValueError("the native library must support y8_run_rgb")
            timings.update(weights_ms=graph.load_ms, arena_ms=graph.arena_ms)

        start = clock_ms()
        original, rgb = preprocess(encoded, letterbox)
        if use_native:
            graph.run(rgb, direct=True)
            prediction = model.model[DETECT_LAYER](graph.features())
        else:
            prediction = model(nchw_input(rgb))
        detections = postprocess(prediction, args.size, original.shape[:2],
                                 args.conf, args.iou, args.max_det)
        timings["image_to_detection_ms"] = clock_ms() - start

    count, output_timings = save_result(detections, original, args.image, model.names,
                                        args.output, args.visualize)
    timings.update(output_timings)
    (args.output / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    print(f"{count} detections in {args.output / 'detections.json'}")


if __name__ == "__main__":
    main()
