"""Verify the worker placement and fused PyTorch comparison on ece020."""
import argparse
import ctypes as ct
import os
from pathlib import Path


from yolov8s_run import (
    ATOL, COSINE, DIVISORS, LAUNCH_CPUS, NRMSE, TRACE, activation_arena, image,
    invoke, library, load_weights, metrics, pack, ptr, torch_forward, torch_input,
    write_csv,
)
from yolov8s_weights import load_model

import torch


def openmp_places(threads):
    if len(LAUNCH_CPUS) != threads:
        raise ValueError("pin the verifier to exactly the requested physical CPUs")
    runtime, = (Path(torch.__file__).parent/"lib").glob("libgomp*.so*")
    omp=ct.CDLL(str(runtime))
    sched=ct.CDLL(None)
    thread=ct.CFUNCTYPE(None,ct.c_void_p)
    omp.GOMP_parallel.argtypes=[thread,ct.c_void_p,ct.c_uint,ct.c_uint]
    omp.GOMP_parallel.restype=None
    omp.omp_get_thread_num.restype=ct.c_int
    workers={}
    os.sched_setaffinity(0,{min(LAUNCH_CPUS)})

    @thread
    def record(_):
        workers[omp.omp_get_thread_num()] = (sched.sched_getcpu(),os.sched_getaffinity(0))

    omp.GOMP_parallel(record,None,threads,0)
    if len(workers)!=threads or {cpu for cpu,_ in workers.values()}!=LAUNCH_CPUS:
        raise RuntimeError(f"unexpected PyTorch worker placement: {workers}")
    if any(allowed!={cpu} for cpu,allowed in workers.values()):
        raise RuntimeError(f"PyTorch worker lacks a single-core binding: {workers}")
    return ",".join(str(workers[i][0]) for i in range(threads))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if "ATen parallel backend: OpenMP" not in torch.__config__.parallel_info():
        raise RuntimeError("expected the ece020 OpenMP PyTorch build")
    hwc=image(args.size,args.image)
    lib=library(args.library)
    context=load_model(args.checkpoint).fuse(verbose=False).to(memory_format=torch.channels_last)
    refs={}
    with torch.inference_mode():
        torch_forward(context.model[:22],torch_input(hwc),
                      lambda i,z: refs.update({i:z[0].numpy()}))
    cpus=openmp_places(args.threads)
    packed,_=pack(lib,hwc)
    rows=[]

    @TRACE
    def callback(layer,data,h,c,_):
        try:
            info=metrics(data,h,c,refs[layer])
            ok=info["max_normalized"]<=1 and info["nrmse"]<=NRMSE and info["cosine"]>=COSINE
            rows.append(dict(size=args.size,threads=args.threads,layer=layer,torch_worker_cpus=cpus,
                             status="PASS" if ok else "FAIL",**info))
            return 0
        except Exception:
            return 1

    with load_weights(lib,args.weights) as (w,_), activation_arena(lib,w,args.size,15) as (ctx,_,_):
        invoke(lib,ctx,ptr(packed),args.threads,callback)
    if [r["layer"] for r in rows]!=list(range(22)) or any(r["status"]!="PASS" for r in rows):
        raise RuntimeError(f"fused PyTorch comparison failed at the {ATOL} absolute threshold")
    write_csv(args.out,rows)
    print(f"{args.size} threads={args.threads} fused PyTorch + CPUs {cpus}: PASS",flush=True)


if __name__=="__main__":
    main()
