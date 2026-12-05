#!/usr/bin/env bash
set -u
if (( $# != 6 )); then
    echo "Usage: $0 PYTHON IMAGE PARAMS SERIAL_LIB PARALLEL_LIB OUT" >&2
    exit 2
fi
python=$1
image=$2
params=$3
serial=$4
parallel=$5
out=$6
mkdir -p "$out" || exit
cpus=4,6,8,10,12,14,0,2
export PYTHONPATH="$PWD/tests" PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR="$out/ultralytics"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_WAIT_POLICY=PASSIVE
export OMP_PLACES='{4},{6},{8},{10},{12},{14},{0},{2}'
unset MKL_NUM_THREADS MKL_DYNAMIC GOMP_CPU_AFFINITY GOMP_SPINCOUNT
for side in 640 1024 2048; do
    taskset -c "$cpus" "$python" benchmarks/e2e_exp/latency.py ab "$side" "$cpus" \
        --image "$image" --params "$params" --library "$parallel" --old-library "$serial" --old-params "$params" \
        --require-equivalent --trials 7 --out "$out/pool-$side.json" || exit
done
