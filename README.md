# FastCodeI YOLOv8s

This project runs pretrained YOLOv8s at FP32 and batch size 1. The native
OpenMP implementation runs backbone and neck layers 0–21 in CHW32 and
feeds their feature maps to the original PyTorch detection head.
The standard reference runs the complete unmodified PyTorch model.
Both detectors use the same Ultralytics letterbox, decoding, and NMS.

## Build and export weights

Run these commands from the repository root. The validated target is
ece020 with Linux, Intel Xeon Silver 4208, GCC 8.5, OpenMP, and Python 3.11.
The build uses AVX-512 and compiles for the host CPU. Install a C/C++
compiler, GNU Make, and `taskset` from util-linux. The full sanitizer
suite also uses Clang 20, LLVM OpenMP, and Archer.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p assets results
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt -o assets/yolov8s.pt
curl -fL https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg -o assets/bus.jpg
make -j2
python tools/yolov8s_weights.py assets/yolov8s.pt assets/yolov8s.weights
```

Use a trusted checkpoint and use the same checkpoint for weight export
and both detectors. The tested files and their SHA-256 digests are recorded in
the [validation provenance](docs/yolov8s_p5/provenance.txt).

## Detect objects

Set `SIZE` to 640, 1024, or 2048 and `THREADS` to 1, 2, 4, or 8.
Use one logical CPU per physical core on the same socket.
The ece020 socket-0 masks for those thread counts are `0`, `0,2`,
`0,2,4,6`, and `0,2,4,6,8,10,12,14`. On other hosts use
`lscpu -e=CPU,CORE,SOCKET` to choose the mask.

```sh
SIZE=640
THREADS=8
CPUS=0,2,4,6,8,10,12,14
export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE

taskset -c "$CPUS" python tools/yolov8s_end_to_end.py \
    --image assets/bus.jpg --checkpoint assets/yolov8s.pt \
    --weights assets/yolov8s.weights --size "$SIZE" --threads "$THREADS" \
    --output results/native --visualize

taskset -c "$CPUS" python tools/yolov8s_pytorch_reference.py \
    --image assets/bus.jpg --checkpoint assets/yolov8s.pt \
    --size "$SIZE" --threads "$THREADS" --output results/pytorch --visualize
```

Each command writes `detections.json` and `timings.json`. The JSON
detections include original-image `[x1,y1,x2,y2]` coordinates, COCO class
IDs, labels, and confidence scores. `--visualize` also saves `detections.png`.
Defaults are confidence 0.25, IoU 0.70, and at most 300 detections.

To export the native backbone and neck features, use
`tools/yolov8s_run.py infer --help`. That feature CLI uses square bilinear
resize. The two detector CLIs use fixed-square letterbox. The native
interface, packing, and feature map order are in the [CHW32 guide](docs/chw32.md).

## Test and reproduce on ece020

Set `Y8_PYTHON` and download the validation fixtures.

```sh
export Y8_PYTHON="$PWD/.venv/bin/python"
export Y8_CHECK_CPUS=0,2,4,6,8,10,12,14
curl -fL https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg -o assets/zidane.jpg
curl -fL https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/fruits.jpg -o assets/fruits.jpg

make test CHW32_CPUS="$Y8_CHECK_CPUS"
bash benchmarks/run_yolov8s_p4_checks.sh results/native-check \
    assets/yolov8s.pt assets/yolov8s.weights assets/bus.jpg assets/zidane.jpg assets/fruits.jpg
bash benchmarks/check_yolov8s_p5.sh results/detector-check \
    assets/yolov8s.pt assets/yolov8s.weights build/yolov8s/libyolov8s.so \
    assets/bus.jpg assets/zidane.jpg assets/fruits.jpg
```

The native checks run the kernel tests, full feature comparisons, and
ASan/UBSan and TSan/Archer tests. Set `Y8_ARCHER_LIBRARY` if Clang
does not locate `libarcher.so`. The detector checks cover three photos
and a seeded random input at all resolutions and thread counts. The
scripts create their output directories. Use a new output path for each run.

Clone the full Git repository to run timing comparisons that extract
pinned historical revisions. The submission ZIP is sufficient to build,
run both detectors, and run correctness tests.

```sh
bash benchmarks/run_yolov8s_p5.sh results/p5-timing \
    assets/yolov8s.pt assets/yolov8s.weights assets/bus.jpg
bash benchmarks/check_yolov8s_p6_performance.sh results/p6-timing \
    assets/yolov8s.pt assets/yolov8s.weights assets/bus.jpg
```

See the [P5 reproduction commands](docs/YOLOV8S_P5_FINAL_REPORT.md#reproduction)
for operator profiles, fusion and memory ablations, and figure generation.
The [submission summary](docs/YOLOV8S_P6_SUBMISSION.md) indexes the
measurements, validation evidence, and archive tags.
