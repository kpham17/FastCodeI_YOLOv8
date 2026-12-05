"""Aggregate one complete ece020 inference sweep into CSV reports."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


SIZES = (640, 1024, 2048)
THREADS = (1, 2, 4, 8)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path,rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--optimized",type=int,default=15)
    parser.add_argument("--ablation",type=Path,action="append",default=[])
    args=parser.parse_args()
    latency, accuracy, samples, profile = [], [], [], []
    modes={"chw32_0",f"chw32_{args.optimized}","pytorch"}
    grouped={}
    for size in SIZES:
        check=read(args.run/f"check-{size}"/"correctness.csv")
        ids={(r["flags"],r["threads"],r["kind"],r["layer"]) for r in check}
        expected={(str(f),str(t),kind,str(i)) for f in (0,args.optimized) for t in THREADS
                  for kind,layers in (("layer",range(22)),("feature",(15,18,21))) for i in layers}
        if ids!=expected or len(check)!=len(ids) or any(int(r["size"])!=size for r in check):
            raise ValueError(f"incomplete or duplicate validation rows for {size}")
        if any(r["status"]!="PASS" for r in check):
            raise ValueError(f"validation failure for {size}")
        accuracy.extend(check)
        for t in THREADS:
            key=(size,t)
            directory=args.run/f"time-{size}-{t}"
            keyed={r["mode"]:r for r in read(directory/"latency.csv")}
            if keyed.keys()!=modes:
                raise ValueError(f"incomplete timing for {key}")
            grouped[key]=keyed
            groups=defaultdict(list)
            for r in read(directory/"profile.csv"):
                groups[r["mode"],r["kind"],r["name"]].append(r)
            for (mode,kind,label), rows in groups.items():
                profile.append(dict(size=size,threads=t,mode=mode,kind=kind,name=label,
                    median_ms=median(float(r["ms"]) for r in rows),
                    median_share_pct=median(float(r["share_pct"]) for r in rows),
                    calls=rows[0]["calls"]))
            samples.extend(dict(size=size,threads=t,**r) for r in read(directory/"samples.csv"))
    for size in SIZES:
        for t in THREADS:
            group=grouped[size,t]
            torch_ms=float(group["pytorch"]["median_ms"])
            baseline_ms=float(group["chw32_0"]["median_ms"])
            for mode,r in group.items():
                ms=float(r["median_ms"])
                speedup=float(grouped[size,1][mode]["median_ms"])/ms
                row=dict(r)
                row.update(speedup_over_1t=speedup,parallel_efficiency=speedup/t,
                           relative_to_pytorch=torch_ms/ms,relative_to_chw32_baseline=baseline_ms/ms)
                latency.append(row)
    args.output.mkdir(parents=True,exist_ok=True)
    write(args.output/"yolov8s_latency.csv",latency)
    write(args.output/"yolov8s_accuracy.csv",accuracy)
    write(args.output/"yolov8s_profile.csv",profile)
    write(args.output/"yolov8s_samples.csv",samples)
    ablation=[]
    for root in args.ablation:
        for path in sorted(root.glob("time-*/latency.csv")):
            rows=read(path)
            before=float(next(r["median_ms"] for r in rows if r["mode"]=="chw32_0"))
            for row in rows:
                row["relative_to_chw32_baseline"]=before/float(row["median_ms"])
                ablation.append(row)
    if ablation:
        write(args.output/"yolov8s_ablations.csv",ablation)


if __name__=="__main__":
    main()
