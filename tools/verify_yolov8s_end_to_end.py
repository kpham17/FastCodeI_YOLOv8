"""Compare feature tensors, original head outputs and final hybrid detections."""
import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from yolov8s_end_to_end import (NativeGraph, clock_ms, load_pytorch, nchw_input, postprocess,
                               preprocess, save_result)
from yolov8s_run import library, team_control
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy

CONF, IOU = 0.25, 0.70


def tensor_metrics(actual, expected, atol, rtol, nrmse_limit):
    if actual.shape != expected.shape or not actual.numel():
        raise ValueError(f"invalid tensor shapes {actual.shape} and {expected.shape}")
    delta = (actual - expected).abs()
    max_abs = delta.max().item()
    max_normalized = (delta / (atol + rtol * expected.abs())).max().item()
    nrmse = (torch.linalg.vector_norm(delta)
             / torch.linalg.vector_norm(expected).clamp_min(1e-12)).item()
    return dict(max_abs=max_abs, max_normalized=max_normalized, nrmse=nrmse,
                atol=atol, rtol=rtol, nrmse_limit=nrmse_limit,
                ok=max_normalized <= 1 and nrmse <= nrmse_limit)


def tensors(item, name="head"):
    if torch.is_tensor(item):
        yield name, item
    elif isinstance(item, dict):
        for key, part in item.items():
            yield from tensors(part, f"{name}.{key}")
    elif isinstance(item, (tuple, list)):
        for i, part in enumerate(item):
            yield from tensors(part, f"{name}.{i}")


def match_detections(actual, expected):
    if not len(actual) or not len(expected):
        return dict(count_native=len(actual), count_pytorch=len(expected), matched=0,
                    min_iou=None, max_box_px=None, max_conf=None, ok=len(actual)==len(expected),
                    unmatched_native=actual.tolist(), unmatched_pytorch=expected.tolist())
    overlap = box_iou(actual[:, :4], expected[:, :4])
    overlap[actual[:, 5, None] != expected[None, :, 5]] = -1
    used_a, used_b, matches = set(), set(), []
    for index in overlap.flatten().argsort(descending=True).tolist():
        i, j = divmod(index, len(expected))
        if overlap[i, j] < 0.98:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append((i, j))
    min_iou = min((overlap[i, j].item() for i,j in matches), default=None)
    max_box = max(((actual[i,:4]-expected[j,:4]).abs().max().item()
                   for i,j in matches), default=None)
    max_conf = max((abs(actual[i,4].item()-expected[j,4].item())
                    for i,j in matches), default=None)
    return dict(count_native=len(actual), count_pytorch=len(expected), matched=len(matches),
                min_iou=min_iou, max_box_px=max_box, max_conf=max_conf,
                ok=len(matches)==len(actual)==len(expected) and max_box is not None
                   and max_box <= 1 and max_conf <= 0.004,
                unmatched_native=[x for i,x in enumerate(actual.tolist()) if i not in used_a],
                unmatched_pytorch=[x for j,x in enumerate(expected.tolist()) if j not in used_b])


def candidates(native, pytorch):
    a, ia = native[0,4:].max(dim=0)
    b, ib = pytorch[0,4:].max(dim=0)
    edges = ((a>CONF) != (b>CONF)).nonzero().flatten()
    near = max((max(abs(a[i].item()-CONF),abs(b[i].item()-CONF)) for i in edges.tolist()),
               default=0.0)
    high = (a.maximum(b)>CONF) & (ia!=ib)
    agreed = (a > CONF) & (b > CONF) & (ia == ib)
    labels = ib[agreed]
    boxes_a = xywh2xyxy(native[0, :4, agreed].T)
    boxes_b = xywh2xyxy(pytorch[0, :4, agreed].T)
    crossings = 0
    margin = 0.0
    positions = torch.arange(len(labels))
    # Bound memory for images with many confident anchors before standard NMS.
    for start in range(0, len(labels), 256):
        end = start + 256
        first = box_iou(boxes_a[start:end], boxes_a)
        second = box_iou(boxes_b[start:end], boxes_b)
        pairs = (labels[start:end,None] == labels[None,:]) & (positions[start:end,None] < positions[None,:])
        changed = pairs & ((first > IOU) != (second > IOU))
        if changed.any():
            crossings += int(changed.sum())
            margin = max(margin, (first[changed]-IOU).abs().max().item(),
                         (second[changed]-IOU).abs().max().item())
    return dict(dense_class_changes=int((ia!=ib).sum()), high_conf_class_changes=int(high.sum()),
                threshold_crossings=len(edges), max_crossing_dist=near,
                agreed_candidates=len(labels), nms_pair_crossings=crossings, nms_pair_margin=margin)


def compare_one(model, graph, rgb, original_shape, side):
    capture = {}
    def grab(module, args):
        capture["features"] = tuple(args[0])
    hook = model.model[22].register_forward_pre_hook(grab)
    try:
        expected = model(nchw_input(rgb))
    finally:
        hook.remove()
    graph.run(rgb, direct=True)
    features = graph.features()
    rows = [dict(tensor=f"P{i}", **tensor_metrics(a, b, 0.0075, 0.0015, 0.0008))
            for i, (a,b) in enumerate(zip(features, capture["features"]), 3)]
    actual = model.model[22](features)
    raw_a, raw_b = dict(tensors(actual[1])), dict(tensors(expected[1]))
    if raw_a.keys() != raw_b.keys() or not raw_a:
        raise ValueError("expected matching raw detection head output tensors")
    rows.extend(dict(tensor=k, **tensor_metrics(raw_a[k], raw_b[k], 0.040, 0.003, 0.002))
                for k in raw_b)
    a, b = actual[0], expected[0]
    rows.append(dict(tensor="decoded_xywh", **tensor_metrics(a[:,:4], b[:,:4], 0.5, 0.002, 0.002)))
    rows.append(dict(tensor="dense_class_scores", **tensor_metrics(a[:,4:], b[:,4:], 0.004, 0.001, 0.003)))
    before = candidates(a,b)
    nd = postprocess(a.clone(), side, original_shape, CONF, IOU, 300)
    td = postprocess(b.clone(), side, original_shape, CONF, IOU, 300)
    after = match_detections(nd,td)
    return rows, before, after, nd, td


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(640, 1024, 2048), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    letterbox = LetterBox(new_shape=(args.size,args.size), auto=False, stride=32)
    model = load_pytorch(args.checkpoint)
    native = library(args.library)
    cpus, _ = team_control(native, args.threads)
    tests = [(im.stem, im, None) for im in args.images]
    tests += [(f"random-{seed}", None, seed) for seed in args.seed]
    rows, detections, timings = [], [], []
    with ExitStack() as stack, torch.inference_mode():
        graph = NativeGraph(stack, native, args.weights, args.size, 15, args.threads)
        for label, image, seed in tests:
            if image is None:
                rgb = np.random.default_rng(seed).random((args.size,args.size,3), dtype=np.float32)
                original = None
            else:
                original, rgb = preprocess(image.read_bytes(), letterbox)
            shape = original.shape[:2] if original is not None else rgb.shape[:2]
            metrics, before, after, a, b = compare_one(model, graph, rgb, shape, args.size)
            scope = dict(image=label, size=args.size, threads=args.threads, cpus=cpus)
            rows.extend(dict(**scope, **row) for row in metrics)
            detections.append(dict(**scope, **before, **after, native_boxes=a.tolist(), torch_boxes=b.tolist()))
            print(label, args.size, args.threads, after["count_native"], after["count_pytorch"],
                  "PASS" if after["ok"] and all(x["ok"] for x in metrics) else "FAIL", flush=True)
            if args.visualize and original is not None:
                for name, result in (("native",a), ("torch",b)):
                    _, timing = save_result(result, original, image, model.names,
                                            args.output / label / name, True)
                    timings.append(dict(**scope, mode=name, **timing))
    with (args.output/"tensors.csv").open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (args.output/"detections.json").write_text(json.dumps(detections,indent=2)+"\n")
    (args.output/"output-timing.json").write_text(json.dumps(timings,indent=2)+"\n")
    return 0 if all(r["ok"] for r in rows + detections) else 1


def compare_thread_matrix(directory):
    """Compare native end-to-end detections with the one-core run of each input."""
    cases = {}
    for path in sorted(directory.glob("*-*/detections.json")):
        for row in json.loads(path.read_text()):
            cases[row["size"],row["image"],row["threads"]] = row
    records = []
    for (size,image,threads), row in sorted(cases.items()):
        if threads == 1:
            continue
        serial = cases[size,image,1]
        actual = torch.tensor(row["native_boxes"],dtype=torch.float32).reshape(-1,6)
        expected = torch.tensor(serial["native_boxes"],dtype=torch.float32).reshape(-1,6)
        records.append(dict(size=size,image=image,threads=threads,**match_detections(actual,expected)))
    if not records:
        raise ValueError("need one-core and multicore detection records")
    (directory/"thread-consistency.json").write_text(json.dumps(records,indent=2)+"\n")
    return all(row["ok"] for row in records)


if __name__ == "__main__":
    raise SystemExit(main())
