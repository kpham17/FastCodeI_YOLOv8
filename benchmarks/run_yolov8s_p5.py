"""Time equivalent P5 inference scopes and record stage boundaries."""
import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from yolov8s_end_to_end import (NativeGraph, aligned_rgb, clock_ms, load_pytorch, nchw_input,
                               pack_into, postprocess, preprocess)
from yolov8s_run import LAUNCH_CPUS, library, team_control
from verify_yolov8s_reference import openmp_places
from run_yolov8s_p3 import numa_pages, schedstat

import cv2
import torch
from ultralytics.data.augment import LetterBox


class TorchBoundaries:
    def __init__(self, stack, model):
        head = model.model[22]
        pre = head.register_forward_pre_hook(self.before)
        post = head.register_forward_hook(self.after)
        stack.callback(pre.remove)
        stack.callback(post.remove)

    def before(self, module, args):
        self.head_start = clock_ms()

    def after(self, module, args, result):
        self.head_end = clock_ms()


def once(mode, graph, model, boundary, packed, scratch, encoded, resize, side, threads):
    start = clock_ms()
    original, rgb = preprocess(encoded, resize)
    input_start = clock_ms()
    if mode == "torch":
        x = nchw_input(rgb)
        backbone_start = clock_ms()
        prediction = model(x)
        backbone_end = boundary.head_start
        head_start, head_end = boundary.head_start, boundary.head_end
    else:
        if graph.direct:
            backbone_start = input_start
            graph.run(rgb, direct=True)
        else:
            pack_into(graph.lib, rgb, scratch, threads)
            backbone_start = clock_ms()
            graph.run(scratch)
        backbone_end = clock_ms()
        features = graph.features()
        head_start = clock_ms()
        prediction = model.model[22](features)
        head_end = clock_ms()
    post_start = clock_ms()
    result = postprocess(prediction, side, original.shape[:2], 0.25, 0.70, 300)
    end = clock_ms()
    if graph is not None and graph.direct:
        # Direct RGB and prepared modes use separate native stem entry points.
        prepare_start = clock_ms()
        graph.run(packed)
        a = clock_ms() - prepare_start
    else:
        a = backbone_end - backbone_start
    return dict(prepared_ms=a, rgb_to_features_ms=backbone_end-input_start, e2e_ms=end-start,
                preprocess_ms=input_start-start, ingress_conversion_ms=backbone_start-input_start,
                backbone_neck_ms=backbone_end-backbone_start, feature_bridge_ms=head_start-backbone_end,
                head_decode_ms=head_end-head_start, nms_scale_ms=end-post_start,
                detections=len(result))


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--library", action="append", default=[], metavar="MODE=PATH")
    parser.add_argument("--size", type=int, choices=(640, 1024, 2048), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--allow-smoke", action="store_true")
    return parser.parse_args()


def main():
    args = parse()
    if (args.repeats < 15 or args.warmups < 3) and not args.allow_smoke:
        raise ValueError("use at least 15 timed samples and three warmups")
    if len(LAUNCH_CPUS) != args.threads:
        raise ValueError("taskset mask must have one CPU per requested physical core")
    paths = dict(text.split("=", 1) for text in args.library)
    flags = {"chw32": 0, "fusion": 15, "p3": 15, "p4": 15}
    if set(paths) != set(flags):
        raise ValueError("need libraries for chw32, fusion, p3 and p4")
    args.output.mkdir()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    encoded = args.image.read_bytes()
    resize = LetterBox(new_shape=(args.size, args.size), auto=False, stride=32)
    start = clock_ms()
    model = load_pytorch(args.checkpoint)
    checkpoint_ms = clock_ms() - start
    torch_cpus = openmp_places(args.threads)
    app = {"torch": None}
    startup = {"torch": dict(checkpoint_ms=checkpoint_ms, cpus=torch_cpus)}
    with ExitStack() as stack, torch.inference_mode():
        for mode, f in flags.items():
            native = library(paths[mode])
            cpus, empty_us = team_control(native, args.threads)
            graph = NativeGraph(stack, native, args.weights, args.size, f, args.threads)
            if graph.direct != (mode in ("p3", "p4")):
                raise RuntimeError(f"unexpected RGB entry point for {mode}")
            app[mode] = graph
            startup[mode] = dict(cpus=cpus, empty_us=empty_us, checkpoint_ms=checkpoint_ms,
                                 weight_ms=graph.load_ms, arena_ms=graph.arena_ms,
                                 arena_bytes=graph.info.arena_bytes,
                                 peak_live_bytes=graph.info.peak_live_bytes,
                                 input_bytes=graph.info.input_bytes,
                                 avoided_copy_bytes=graph.info.avoided_copy_bytes,
                                 useful_flops=graph.info.conv_flops)
        packed, scratch = aligned_rgb(args.size), aligned_rgb(args.size)
        _, rgb = preprocess(encoded, resize)
        pack_into(app["p4"].lib, rgb, packed, args.threads)
        boundary = TorchBoundaries(stack, model)
        metadata = dict(size=args.size, threads=args.threads, cpus=sorted(LAUNCH_CPUS),
                        torch=torch.__version__, opencv=cv2.__version__,
                        torch_parallel=torch.__config__.parallel_info(),
                        torch_interop_threads=torch.get_num_interop_threads(),
                        mkldnn_enabled=torch.backends.mkldnn.enabled, startup=startup)
        names = list(app)
        for _ in range(args.warmups):
            for name in names:
                once(name, app[name], model, boundary, packed, scratch, encoded, resize,
                     args.size, args.threads)
        metadata["numa_warm"] = numa_pages()
        with (args.output / "samples.csv").open("w", newline="") as f:
            w = None
            for trial in range(args.repeats):
                offset = trial % len(names)
                order = names[offset:] + names[:offset]
                if (trial // len(names)) % 2:
                    order.reverse()
                for place, name in enumerate(order):
                    before = schedstat()
                    stage = once(name, app[name], model, boundary, packed, scratch,
                                 encoded, resize, args.size, args.threads)
                    after = schedstat()
                    row = dict(size=args.size, threads=args.threads, mode=name, trial=trial,
                               order=place, cpu_ms=(after[0]-before[0])/1e6, **stage)
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        w.writeheader()
                    w.writerow(row)
                f.flush()
                print(args.size, args.threads, "trial", trial+1, flush=True)
        metadata["numa_after"] = numa_pages()
        (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
