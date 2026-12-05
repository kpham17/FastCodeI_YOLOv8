"""Measure native startup costs separately from steady-state inference."""
import argparse
import ctypes as ct
from pathlib import Path

from yolov8s_run import library, load_weights, write_csv


class WeightInfo(ct.Structure):
    _fields_=[("file_ms",ct.c_double),("pack_ms",ct.c_double),("packed_bytes",ct.c_size_t)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--library",type=Path,default=Path("build/yolov8s/libyolov8s.so"))
    args=p.parse_args()
    lib=library(args.library)
    lib.y8_weight_stats.argtypes=[ct.c_void_p,ct.POINTER(WeightInfo)]
    lib.y8_weight_stats.restype=ct.c_int
    rows=[]
    for trial in range(5):
        with load_weights(lib,args.weights) as (weights,ms):
            info=WeightInfo()
            if lib.y8_weight_stats(weights,ct.byref(info)):
                raise RuntimeError("could not retrieve startup timings")
            rows.append(dict(trial=trial,load_ms=ms,file_ms=info.file_ms,
                             pack_and_bn_ms=info.pack_ms,packed_bytes=info.packed_bytes))
    write_csv(args.out,rows)


if __name__=="__main__":
    main()
