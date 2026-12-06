"""Compare planned activation reservations with disjoint owner allocations."""
import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run_yolov8s_p3 import compile_library
from yolov8s_run import activation_arena, library, load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with TemporaryDirectory(dir=args.output.resolve().parent) as build:
        directory = Path(build)
        for name in ("include","kernels","inference"):
            shutil.copytree(ROOT/name, directory/name)
        normal = directory/"normal.so"
        compile_library(directory, normal, False)
        graph = directory/"inference/yolov8s.c"
        source = graph.read_text()
        old = "    return arena_elements;\n}"
        if source.count(old) != 1:
            raise RuntimeError("could not locate arena planner return")
        graph.write_text(source.replace(old, """    size_t disjoint = 0;
    for (int id = 1; id < ctx->tensor_count; ++id) {
        tensor *activation = &ctx->tensors[id];
        if (activation->owner != id) continue;
        activation->offset = disjoint;
        disjoint += activation->elements;
    }
    return disjoint;
}"""))
        disjoint = directory/"disjoint.so"
        compile_library(directory, disjoint, False)
        with ExitStack() as stack:
            libs = []
            for path in (normal, disjoint):
                lib = library(path)
                weights, _ = stack.enter_context(load_weights(lib, args.weights))
                libs.append((lib, weights))
            for size in (640,1024,2048):
                for flags in (0,1,2,4,8,15):
                    values = []
                    for lib, weights in libs:
                        with activation_arena(lib, weights, size, flags) as (_, info, _):
                            values.append(info)
                    normal_info, other = values
                    if not normal_info.peak_live_bytes == other.peak_live_bytes or \
                            normal_info.arena_bytes > other.arena_bytes:
                        raise RuntimeError("inconsistent arena planning result")
                    rows.append(dict(size=size, flags=flags, arena_bytes=normal_info.arena_bytes,
                                     disjoint_owner_bytes=other.arena_bytes,
                                     peak_live_bytes=normal_info.peak_live_bytes,
                                     avoided_copy_bytes=normal_info.avoided_copy_bytes))
    with args.output.open("x", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
