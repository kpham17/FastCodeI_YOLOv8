"""Pair P3 configurations and profile each convolution with the same weights."""
import argparse
import csv
import ctypes as ct
import json
import os
import re
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from yolov8s_run import (
    Profile, activation_arena, image, invoke, library, load_weights, milliseconds,
    pack, ptr, team_control, torch_forward, torch_input, write_csv,
)
from yolov8s_weights import load_model

import torch


ROOT=Path(__file__).resolve().parents[1]
GRAPH_DISPATCH = (r"^        (?:(?P<legacy>execute\(s,op,rgb,threads(?:,interleaved)?\))"
                  r"|execute_operation\(ctx, op, rgb, threads, direct_rgb\));$")


def compile_library(source,output,profile):
    """Build each archived source with the same flags and optional profiling hook."""
    graph=source/"inference/yolov8s.c"
    inputs=[graph]
    if profile:
        instrumented=output.with_suffix(".c")
        s=graph.read_text()
        def observe(match):
            weight_field = "weight" if match.group("legacy") else "weight_index"
            return ("        const double start_conv=op->kind==CONV?p3_wall():0;\n"
                    +match.group()+"\n"
                    f"        if (op->kind==CONV) p3_conv_ms[op->{weight_field}]=p3_wall()-start_conv;")
        s,count=re.subn(GRAPH_DISPATCH,observe,s,flags=re.MULTILINE)
        if count!=1:
            raise RuntimeError("could not locate graph dispatch")
        instrumented.write_text("extern double p3_conv_ms[64],p3_wall(void);\n"+s)
        # The graph defines _GNU_SOURCE. The injected declarations include no headers.
        inputs=[instrumented,ROOT/"benchmarks/profile_y8_convs.c"]
    inputs += [source/name for name in ("kernels/chw32_conv.c","kernels/chw32_memory.c",
                                        "kernels/residual_add.c")]
    cmd=["gcc","-std=c11","-O3","-march=native","-fno-fast-math","-ffp-contract=off",
         "-fopenmp","-shared","-fPIC","-I"+str(source/"include"), *map(str,inputs),
         "-lm","-o",str(output)]
    subprocess.run(cmd,check=True)


def schedstat():
    # Sum OS scheduler runtime and queued time for this process's threads.
    totals=[0,0,0]
    for f in Path("/proc/self/task").glob("*/schedstat"):
        try:
            row=list(map(int,f.read_text().split()))
        except FileNotFoundError:
            continue
        totals=[a+b for a,b in zip(totals,row)]
    return totals


def numa_pages():
    pages={}
    for line in Path("/proc/self/numa_maps").read_text().splitlines():
        for field in line.split():
            if field.startswith("N") and "=" in field and field[1:2].isdigit():
                key,val=field.split("=")
                pages[key]=pages.get(key,0)+int(val)
    return pages


def freq(cpus):
    return {cpu:int(Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq").read_text())
            for cpu in cpus}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--image",type=Path,required=True)
    ap.add_argument("--size",type=int,required=True)
    ap.add_argument("--threads",type=int,required=True)
    ap.add_argument("--library",action="append",default=[],help="LABEL=LIBRARY")
    ap.add_argument("--profile-library",action="append",default=[],help="LABEL=LIBRARY")
    ap.add_argument("--build",action="append",default=[],help="LABEL=SOURCE_DIR")
    ap.add_argument("--repeats",type=int,default=15)
    ap.add_argument("--warmups",type=int,default=3)
    ap.add_argument("--profile-repeats",type=int,default=3)
    ap.add_argument("--no-build-profile",action="store_true")
    ap.add_argument("--no-torch",action="store_true")
    ap.add_argument("--profile-only",action="store_true")
    ap.add_argument("--skip-pack",action="store_true")
    ap.add_argument("--pack-only",action="store_true")
    ap.add_argument("--no-hwc-inference",action="store_true")
    ap.add_argument("--skip-inference",action="store_true")
    ap.add_argument("--prefer-direct",action="store_true",
                    help="time direct RGB instead of pack-plus-inference when available")
    args=ap.parse_args()
    if args.threads not in (1,2,4,8) or len(os.sched_getaffinity(0)) not in (1,args.threads):
        # At import PyTorch can bind the caller. The preserved launch mask is checked below.
        raise ValueError("run under the physical-core taskset mask")
    from yolov8s_run import F32, TRACE, LAUNCH_CPUS
    if len(LAUNCH_CPUS)!=args.threads:
        raise ValueError("launch CPU mask must match threads")
    args.out.mkdir(parents=True,exist_ok=False)
    libs=dict(x.split("=",1) for x in args.library)
    profs=dict(x.split("=",1) for x in args.profile_library)
    for spec in args.build:
        name,source=spec.split("=",1)
        builds=[(False,libs)]
        if not args.no_build_profile:
            builds.append((True,profs))
        for instrument,d in builds:
            output=(args.out/(name+("-profile" if instrument else "")+".so")).resolve()
            compile_library(Path(source).resolve(),output,instrument)
            d[name]=output
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    specs=torch.__config__.parallel_info()
    (args.out/"torch.txt").write_text(specs)
    (args.out/"run.json").write_text(json.dumps(dict(host=socket.gethostname(),
        size=args.size,threads=args.threads,cpus=sorted(LAUNCH_CPUS),repeats=args.repeats,
        warmups=args.warmups,checkpoint=str(args.checkpoint.resolve()),numa_before=numa_pages()),indent=2))
    from contextlib import ExitStack
    from yolov8s_weights import conv_modules
    import numpy as np
    hwc=image(args.size,args.image)
    input_ptr=ptr(hwc)
    teams=[]
    raw=[]
    profiles=[]
    with ExitStack() as stack:
        packed=None
        methods={}
        raw_methods={}
        for profile, paths in ((False,libs),(True,profs)):
            for name,path in paths.items():
                lib=library(path)
                w,size_load=stack.enter_context(load_weights(lib,args.weights))
                ctx,info,arena_ms=stack.enter_context(activation_arena(lib,w,args.size,15))
                cpus,empty_us=team_control(lib,args.threads)
                if packed is None:
                    packed,_=pack(lib,hwc)
                teams.append(dict(mode=name,profile=int(profile),cpus=cpus,empty_us=empty_us,
                                  arena_bytes=info.arena_bytes,flops=info.conv_flops,
                                  arena_setup_ms=arena_ms,weight_load_ms=size_load))
                if profile:
                    profiles.append((name,lib,ctx))
                    continue
                outbuf=np.empty(packed.size+16,np.float32)
                aligned=outbuf[(-outbuf.ctypes.data%64)//4:][:packed.size]
                dest=ptr(aligned)
                packed_fn=getattr(lib,"chw32_pack_rgb_omp",None)
                if packed_fn:
                    packed_fn.argtypes=[ct.POINTER(ct.c_float),ct.c_int,ct.c_int,
                                        ct.POINTER(ct.c_float),ct.c_int]
                    packed_fn.restype=None
                    convert=lambda fn=packed_fn,o=dest:fn(input_ptr,args.size,args.size,o,args.threads)
                else:
                    convert=lambda l=lib,o=dest:l.chw32_pack_rgb(input_ptr,args.size,args.size,o)
                run_prepacked=lambda l=lib,c=ctx:invoke(l,c,ptr(packed),args.threads)
                def run_hwc(f=convert,l=lib,c=ctx,o=dest):
                    f()
                    invoke(l,c,o,args.threads)
                methods[name]=run_prepacked
                raw_methods[name]=convert,run_hwc
                ingress=getattr(lib,"y8_run_rgb",None)
                if ingress:
                    ingress.argtypes=[ct.c_void_p,F32,ct.c_int,TRACE,ct.c_void_p,ct.POINTER(Profile)]
                    ingress.restype=ct.c_int
                    def direct(fn=ingress,c=ctx):
                        if fn(c,input_ptr,args.threads,TRACE(),None,None):
                            raise RuntimeError("direct RGB inference failed")
                    raw_methods[name+"_direct"]=None,direct
                    if args.prefer_direct: raw_methods[name]=convert,None
                if not args.skip_pack:
                    # Measure the first allocation touch independently of the steady-state data.
                    raw.append(dict(mode=name,kind="pack_first",trial=0,ms=milliseconds(),
                                    cpu_ms=0,queued_ms=0,timestamp=time.time()))
                    start=milliseconds()
                    convert()
                    raw[-1]["ms"]=milliseconds()-start
        if not args.no_torch and not args.profile_only:
            model=load_model(args.checkpoint).fuse(verbose=False).to(memory_format=torch.channels_last)
            layers=tuple(model.model[:22])
            x=torch_input(hwc)
            methods["pytorch"]=lambda:torch_forward(layers,x)
        if not args.profile_only:
            def measure(items,kind):
                names=list(items)
                for _ in range(args.warmups):
                    for f in items.values(): f()
                for i in range(args.repeats):
                    for name in names[i%len(names):]+names[:i%len(names)]:
                        tick=time.time()
                        a=schedstat()
                        start=milliseconds()
                        items[name]()
                        elapsed=milliseconds()-start
                        b=schedstat()
                        raw.append(dict(mode=name,kind=kind,trial=i,ms=elapsed,
                                        cpu_ms=(b[0]-a[0])*1e-6,
                                        queued_ms=(b[1]-a[1])*1e-6,timestamp=tick))
            with torch.inference_mode():
                if not (args.pack_only or args.skip_inference): measure(methods,"inference")
                if not args.skip_pack:
                    measure({n:pair[0] for n,pair in raw_methods.items() if pair[0]},"pack")
                    if not args.no_hwc_inference:
                        measure({n:pair[1] for n,pair in raw_methods.items() if pair[1]},"rgb_to_features")
        if profiles:
            from yolov8s_weights import DIVISORS
            reference=load_model(args.checkpoint)
            names={id(m):name for name,m in reference.model.named_modules()}
            convs=list(conv_modules(reference))
            if len(convs)!=45:
                raise RuntimeError("unexpected convolution count")
            for trial in range(args.profile_repeats):
                # Interleave separately instrumented libraries like the latency trials.
                turn=trial%len(profiles)
                for name,lib,ctx in profiles[turn:]+profiles[:turn]:
                    times=(ct.c_double*64).in_dll(lib,"p3_conv_ms")
                    state=Profile()
                    invoke(lib,ctx,ptr(packed),args.threads,profile=ct.byref(state))
                    for i,m in enumerate(convs):
                        path=names[id(m)]
                        layer=int(path.split(".")[0])
                        c=m.conv
                        h=args.size//DIVISORS[layer]
                        k=c.kernel_size[0]
                        stride=c.stride[0]
                        hin=h*stride
                        taps=sum(0<=y*stride+d-k//2<hin for y in range(h) for d in range(k))
                        raw.append(dict(mode=name,kind="convolution",trial=trial,ms=times[i],
                                        cpu_ms="",queued_ms="",timestamp="",op=i,layer=layer,path=path,
                                        h_in=hin,h_out=h,ci=c.in_channels,co=c.out_channels,k=k,
                                        stride=stride,flops=2*taps*taps*c.in_channels*c.out_channels))
                    for kind,ms in (("layer",state.layer_ms),("kernel",state.kernel_ms)):
                        for i,v in enumerate(ms):
                            raw.append(dict(mode=name,kind=kind,trial=trial,ms=v,cpu_ms="",
                                            queued_ms="",timestamp="",op=i,layer="",path=""))
        (args.out/"memory.json").write_text(json.dumps(dict(numa=numa_pages(),freq=freq(LAUNCH_CPUS))))
    fields=("size","threads","mode","kind","trial","ms","cpu_ms","queued_ms","timestamp",
            "op","layer","path","h_in","h_out","ci","co","k","stride","flops")
    with (args.out/"samples.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(dict(size=args.size,threads=args.threads,**r) for r in raw)
    write_csv(args.out/"teams.csv",teams)
    for mode,kind in sorted({(r["mode"],r["kind"]) for r in raw
                             if r["kind"] in ("inference","pack","rgb_to_features")}):
        data=[r["ms"] for r in raw if (r["mode"],r["kind"])==(mode,kind)]
        print(args.size,args.threads,mode,kind,round(statistics.median(data),3),flush=True)


if __name__=="__main__":
    main()
