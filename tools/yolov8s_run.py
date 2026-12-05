"""Run, validate, or profile the FP32 YOLOv8s backbone and neck."""
import argparse
from contextlib import contextmanager
import ctypes as ct
import hashlib
import csv
import json
import os
from pathlib import Path
from statistics import median
import time

LAUNCH_CPUS = os.sched_getaffinity(0)

import numpy as np
import torch
from PIL import Image

from yolov8s_weights import CHANNELS, DIVISORS, JOINS, checkpoint_sha, load_model


FINAL = (15, 18, 21)
KERNEL_NAMES = ("conv_bn_silu", "add", "concat", "maxpool", "upsample", "upconcat")
F32 = ct.POINTER(ct.c_float)
TRACE = ct.CFUNCTYPE(ct.c_int, ct.c_int, F32, ct.c_int, ct.c_int, ct.c_void_p)
ATOL, RTOL = 0.005, 0.001
NRMSE, COSINE = 0.0005, 0.9999998


class BufferInfo(ct.Structure):
    _fields_ = [(name, ct.c_size_t) for name in
                ("arena_bytes", "peak_live_bytes", "input_bytes", "avoided_copy_bytes")]
    _fields_.append(("conv_flops", ct.c_double))


class Profile(ct.Structure):
    _fields_ = [("layer_ms", ct.c_double*22), ("kernel_ms", ct.c_double*6),
                ("calls", ct.c_int*6)]


def library(path):
    # PyTorch can bind the main thread while importing its OpenMP runtime.
    # Give the newly loaded C runtime the complete taskset mask.
    os.sched_setaffinity(0, LAUNCH_CPUS)
    lib = ct.CDLL(str(Path(path).resolve()), use_errno=True)
    bindings = {
        "y8_load": (ct.c_void_p, [ct.c_char_p]),
        "y8_unload": (None, [ct.c_void_p]),
        "y8_create": (ct.c_void_p, [ct.c_void_p, ct.c_int, ct.c_uint]),
        "y8_destroy": (None, [ct.c_void_p]),
        "y8_info": (ct.c_int, [ct.c_void_p, ct.POINTER(BufferInfo)]),
        "y8_run": (ct.c_int, [ct.c_void_p, F32, ct.c_int, TRACE, ct.c_void_p, ct.POINTER(Profile)]),
        "y8_feature": (F32, [ct.c_void_p, ct.c_int]),
        "chw32_pack_rgb": (None, [F32, ct.c_int, ct.c_int, F32]),
    }
    if hasattr(lib,"y8_run_rgb"):
        bindings["y8_run_rgb"]=bindings["y8_run"]
    if hasattr(lib,"chw32_pack_rgb_omp"):
        bindings["chw32_pack_rgb_omp"]=(None,[F32,ct.c_int,ct.c_int,F32,ct.c_int])
    for name, (result, args) in bindings.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = result, args
    if hasattr(lib,"y8_openmp_control"):
        lib.y8_openmp_control.argtypes = [ct.c_int,ct.c_int,
                                         ct.POINTER(ct.c_int),ct.POINTER(ct.c_double)]
        lib.y8_openmp_control.restype = ct.c_int
        # Initialize the C OpenMP places while the inherited mask is complete.
        lib.y8_openmp_control(1,1,(ct.c_int*8)(),ct.byref(ct.c_double()))
    return lib


def team_control(lib,t):
    if not hasattr(lib,"y8_openmp_control"):
        return "", ""
    # A previously loaded OpenMP runtime can leave the calling thread unbound.
    # Keep the master on its first place before checking the worker placement.
    os.sched_setaffinity(0,{min(LAUNCH_CPUS)})
    cpus, us = (ct.c_int*8)(), ct.c_double()
    count=lib.y8_openmp_control(t,400,cpus,ct.byref(us))
    observed=set(cpus[:max(0,count)])
    if count!=t or len(observed)!=t or not observed<=LAUNCH_CPUS:
        raise RuntimeError(f"unexpected OpenMP placement: expected {t} distinct CPUs "
                           f"in {sorted(LAUNCH_CPUS)}, got {list(cpus[:max(count,0)])}")
    return ",".join(map(str,cpus[:t])),us.value


def milliseconds():
    return time.perf_counter_ns()*1e-6


@contextmanager
def load_weights(lib, path):
    start = milliseconds()
    model = lib.y8_load(os.fsencode(path))
    if not model:
        raise OSError(ct.get_errno(), f"cannot load C weights {path}")
    try:
        yield model, milliseconds()-start
    finally:
        lib.y8_unload(model)


@contextmanager
def activation_arena(lib, weights, size, flags):
    start = milliseconds()
    context = lib.y8_create(weights, size, flags)
    if not context:
        raise OSError(ct.get_errno(), f"cannot build {size}px graph with flags {flags}")
    try:
        info = BufferInfo()
        if lib.y8_info(context, ct.byref(info)):
            raise RuntimeError("could not read activation allocation")
        yield context, info, milliseconds()-start
    finally:
        lib.y8_destroy(context)


def ptr(array):
    return array.ctypes.data_as(F32)


def image(size, path):
    if path:
        with Image.open(path) as im:
            rgb = im.convert("RGB").resize((size,size), Image.Resampling.BILINEAR)
            return np.asarray(rgb,dtype=np.float32)/np.float32(255)
    return np.random.default_rng(2026).random((size,size,3),dtype=np.float32)


def pack(lib, hwc, threads=None):
    h, w, _ = hwc.shape
    storage = np.empty(h*w*32+16,np.float32)
    shift = (-storage.ctypes.data % 64)//4
    aligned = storage[shift:shift+h*w*32]
    start = milliseconds()
    if threads is not None and hasattr(lib,"chw32_pack_rgb_omp"):
        lib.chw32_pack_rgb_omp(ptr(hwc),h,w,ptr(aligned),threads)
    else:
        lib.chw32_pack_rgb(ptr(hwc),h,w,ptr(aligned))
    return aligned,milliseconds()-start


def torch_input(hwc):
    # from_numpy keeps the exact same RGB values in a channels-last tensor.
    return torch.from_numpy(hwc).permute(2,0,1).unsqueeze(0)


def torch_forward(layers, value, callback=None):
    saved = {}
    for i, layer in enumerate(layers):
        if i in JOINS:
            value = layer([value,saved.pop(JOINS[i])])
        else:
            value = layer(value)
        if i in FINAL or i in JOINS.values():
            saved[i] = value
        if callback:
            callback(i,value)
    return tuple(saved[i] for i in FINAL)


def invoke(lib, ctx, rgb, threads, trace=None, profile=None, direct=False):
    runner=lib.y8_run_rgb if direct else lib.y8_run
    if runner(ctx,rgb,threads,trace if trace is not None else TRACE(),None,profile):
        raise RuntimeError("CHW32 inference failed")


def flattened(pointer, h, c):
    if not pointer:
        raise RuntimeError("feature tensor was unavailable")
    return np.ctypeslib.as_array(pointer,shape=(c//32,h,h,32))


def metrics(pointer,h,c,ref):
    blocked = flattened(pointer,h,c)
    reference = ref.reshape(c//32,32,h,h).transpose(0,2,3,1)
    values = np.zeros(4,np.float64)
    error = np.zeros(3,np.float64)
    for block in range(c//32):
        rows = max(1, 262144//(32*h))
        for y in range(0,h,rows):
            a = blocked[block,y:y+rows].astype(np.float64).ravel()
            b = reference[block,y:y+rows].astype(np.float64).ravel()
            e = np.abs(a-b)
            magnitude = np.abs(b)
            error = np.maximum(error, [e.max(), (e/np.maximum(magnitude,1e-3)).max(),
                                       (e/(ATOL+RTOL*magnitude)).max()])
            values += [np.dot(e,e),np.dot(a,b),np.dot(a,a),np.dot(b,b)]
    squared,dot,aa,bb=values
    rmse=np.sqrt(squared/ref.size)
    relative_rmse=np.sqrt(squared/max(bb,1e-300))
    cosine=dot/np.sqrt(aa*bb) if aa and bb else float(aa==bb)
    if not np.isfinite([*error,rmse,cosine]).all():
        raise ValueError("non-finite activation")
    return dict(max_abs=float(error[0]),max_rel_floor_1e3=float(error[1]),
                max_normalized=float(error[2]),rmse=float(rmse),
                nrmse=float(relative_rmse),cosine=float(cosine))


def validate(args,lib,hwc,rgb,w):
    torch.set_num_threads(max(args.threads))
    model=load_model(args.checkpoint).to(memory_format=torch.channels_last)
    refs={}
    with torch.inference_mode():
        torch_forward(model.model[:22],torch_input(hwc),
                      lambda i,z: refs.update({i:z[0].numpy()}))
    rows=[]
    failed=False
    checksums={}
    for flags in args.flags:
        with activation_arena(lib,w,args.size,flags) as (ctx,_,_):
            inputs = [("packed",rgb)]
            if args.direct_rgb:
                inputs.append(("rgb",ptr(hwc)))
            for ingress,input_ptr in inputs:
                for t in args.threads:
                    team_control(lib,t)
                    seen=[]
                    errors=[]
                    def compare(i,data,h,c,kind):
                        nonlocal failed
                        expected=(CHANNELS[i],args.size//DIVISORS[i],args.size//DIVISORS[i])
                        if expected!=(c,h,h) or refs[i].shape!=expected:
                            raise ValueError(f"layer {i} shape mismatch: {c,h,h}, expected {expected}")
                        digest=hashlib.sha256(flattened(data,h,c)).digest()
                        if checksums.setdefault((i,kind),digest)!=digest:
                            raise ValueError(f"{kind} {i} differs across ingress, thread counts or fusions")
                        m=metrics(data,h,c,refs[i])
                        ok=(m["max_normalized"]<=1 and m["nrmse"]<=NRMSE and m["cosine"]>=COSINE)
                        failed |= not ok
                        rows.append(dict(size=args.size,threads=t,flags=flags,ingress=ingress,kind=kind,layer=i,
                                         h=h,c=c,status="PASS" if ok else "FAIL",**m))

                    @TRACE
                    def trace(i,data,h,c,_):
                        try:
                            compare(i,data,h,c,"layer")
                            seen.append(i)
                            return 0
                        except Exception as exc:
                            errors.append(exc)
                            return 1

                    try:
                        invoke(lib,ctx,input_ptr,t,trace,direct=ingress=="rgb")
                    except RuntimeError:
                        if errors:
                            raise errors[0]
                        raise
                    if seen!=list(range(22)):
                        raise RuntimeError("missing or duplicated layer output")
                    for i in FINAL:
                        compare(i,lib.y8_feature(ctx,i),args.size//DIVISORS[i],CHANNELS[i],"feature")
                    print(f"{args.size} threads={t} flags={flags} ingress={ingress}: full tensor checks complete",
                          flush=True)
    write_csv(args.out/"correctness.csv",rows)
    if failed:
        worst=max(rows,key=lambda r:r["max_normalized"])
        raise RuntimeError(f"end-to-end tolerance failed: {worst}")


def write_csv(path,rows):
    if not rows:
        return
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def elapsed(function):
    start=milliseconds()
    function()
    return milliseconds()-start


def benchmark(args,lib,hwc,rgb,w,load_ms,pack_ms):
    from contextlib import ExitStack
    from statistics import stdev
    t,=args.threads
    torch.set_num_threads(t)
    torch.set_num_interop_threads(1)
    functions={}
    measures={}
    worker_cpus,team_us=team_control(lib,t)
    with ExitStack() as stack:
        for flags in args.flags:
            ctx,info,arena_ms=stack.enter_context(activation_arena(lib,w,args.size,flags))
            name=f"chw32_{flags}"
            functions[name]=lambda context=ctx: invoke(lib,context,rgb,t)
            measures[name]=(ctx,info,arena_ms)
        torch_load_ms=torch_prepare_ms=0.0
        if args.checkpoint:
            start=milliseconds()
            model=load_model(args.checkpoint)
            torch_load_ms=milliseconds()-start
            start=milliseconds()
            model.fuse(verbose=False).to(memory_format=torch.channels_last)
            layers=tuple(model.model[:22])
            if any(type(m).__name__=="Conv" and hasattr(m,"bn")
                   for layer in layers for m in layer.modules()):
                raise RuntimeError("PyTorch CPU timing requires fused BatchNorm")
            x=torch_input(hwc)
            torch_prepare_ms=milliseconds()-start
            functions["pytorch"]=lambda: torch_forward(layers,x)
        timings={name:[] for name in functions}
        with torch.inference_mode():
            for _ in range(args.warmup):
                for f in functions.values():
                    f()
            order=list(functions)
            for i in range(args.repeats):
                for name in order[i%len(order):]+order[:i%len(order)]:
                    timings[name].append(elapsed(functions[name]))
        profile_rows=[]
        for name,(ctx,info,_) in measures.items():
            p=Profile()
            for trial in range(min(3,args.repeats)):
                invoke(lib,ctx,rgb,t,profile=ct.byref(p))
                total=sum(p.kernel_ms)
                for i,v in enumerate(p.layer_ms):
                    profile_rows.append(dict(mode=name,trial=trial,kind="layer",name=i,
                                             ms=v,share_pct=100*v/total,calls=""))
                for label,a,b in (("backbone",0,10),("top_down",10,16),("bottom_up",16,22)):
                    v=sum(p.layer_ms[a:b])
                    profile_rows.append(dict(mode=name,trial=trial,kind="block",name=label,
                                             ms=v,share_pct=100*v/total,calls=""))
                for i,v in enumerate(p.kernel_ms):
                    profile_rows.append(dict(mode=name,trial=trial,kind="kernel",name=KERNEL_NAMES[i],
                                             ms=v,share_pct=100*v/total,calls=p.calls[i]))
        rows=[]
        for name, samples in timings.items():
            ms=median(samples)
            ctx,info,arena_ms=measures.get(name,(None,next(iter(measures.values()))[1],0.0))
            rows.append(dict(size=args.size,threads=t,mode=name,median_ms=ms,min_ms=min(samples),
                             max_ms=max(samples),stdev_ms=stdev(samples),images_s=1000/ms,
                             useful_conv_gflops=info.conv_flops/(ms*1e6),
                             weight_load_ms=load_ms if ctx else torch_load_ms,
                             model_prepare_ms=0 if ctx else torch_prepare_ms,
                             arena_setup_ms=arena_ms,pack_rgb_ms=pack_ms if ctx else 0,
                             arena_bytes=info.arena_bytes if ctx else "",
                             peak_live_bytes=info.peak_live_bytes if ctx else "",
                             packed_rgb_bytes=info.input_bytes if ctx else "",
                             avoided_copy_bytes=info.avoided_copy_bytes if ctx else "",
                             omp_worker_cpus=worker_cpus if ctx else "",
                             empty_omp_region_us=team_us if ctx else ""))
            print(f"{args.size} threads={t} {name}: {ms:.3f} ms",flush=True)
        write_csv(args.out/"latency.csv",rows)
        write_csv(args.out/"profile.csv",profile_rows)
        write_csv(args.out/"samples.csv",[dict(mode=name,trial=i,ms=ms)
                  for name,samples in timings.items() for i,ms in enumerate(samples)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("infer","check","bench"))
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--library",type=Path,default=Path("build/yolov8s/libyolov8s.so"))
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--threads",default="1")
    p.add_argument("--flags",default="15")
    p.add_argument("--image",type=Path)
    p.add_argument("--direct-rgb",action="store_true",
                   help="check both ingress paths, or use direct RGB in infer")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--repeats",type=int,default=9)
    args=p.parse_args()
    args.threads=list(map(int,args.threads.split(",")))
    args.flags=list(map(int,args.flags.split(",")))
    allowed=LAUNCH_CPUS
    if (not all(t in (1,2,4,8) for t in args.threads)
        or max(args.threads)>len(allowed) or not 32<=args.size<=2048 or args.size%32):
        p.error("unsupported size or core count")
    if args.mode!="check" and len(args.threads)!=1:
        p.error("infer and bench use one thread count per invocation")
    if args.mode=="infer" and len(args.flags)!=1:
        p.error("infer uses one flags value")
    if args.direct_rgb and args.mode=="bench":
        p.error("use the P3 benchmark for direct RGB timing")
    if args.mode=="check" and not args.checkpoint:
        p.error("check requires --checkpoint")
    if args.repeats<2 or args.warmup<1:
        p.error("need two timed calls and at least one warmup")
    args.out.mkdir(parents=True,exist_ok=False)
    metadata=dict(size=args.size,threads=args.threads,flags=args.flags,cpus=sorted(allowed),
                  torch=torch.__version__,mkldnn_available=torch.backends.mkldnn.is_available(),
                  mkldnn_enabled=torch.backends.mkldnn.enabled,
                  weights_sha=checkpoint_sha(args.weights),
                  repeats=args.repeats,warmup=args.warmup,image=str(args.image) if args.image else None,
                  checkpoint_sha=checkpoint_sha(args.checkpoint) if args.checkpoint else None)
    (args.out/"run.json").write_text(json.dumps(metadata,indent=2)+"\n")
    lib=library(args.library)
    hwc=image(args.size,args.image)
    if args.mode=="infer" and args.direct_rgb:
        rgb=ptr(hwc)
        pack_ms=0
    else:
        packed,pack_ms=pack(lib,hwc,threads=args.threads[0])
        rgb=ptr(packed)
    with load_weights(lib,args.weights) as (w,load_ms):
        if args.mode=="check":
            validate(args,lib,hwc,rgb,w)
        elif args.mode=="bench":
            benchmark(args,lib,hwc,rgb,w,load_ms,pack_ms)
        else:
            with activation_arena(lib,w,args.size,args.flags[0]) as (ctx,_,_):
                invoke(lib,ctx,rgb,args.threads[0],direct=args.direct_rgb)
                for name,i in zip(("P3","P4","P5"),FINAL):
                    np.save(args.out/f"{name}.npy",
                            flattened(lib.y8_feature(ctx,i),args.size//DIVISORS[i],CHANNELS[i]))


if __name__=="__main__":
    main()
