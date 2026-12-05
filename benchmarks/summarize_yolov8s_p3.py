"""Summarize paired P3 ece020 samples and retain every raw observation."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, stdev


SIZES=(640,1024,2048)
THREADS=(1,2,4,8)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path,records):
    if not records:
        return
    fields=list(dict.fromkeys(k for r in records for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def median_ms(rows):
    return median(float(r["ms"]) for r in rows)


def spread(rows):
    samples=[float(r["ms"]) for r in rows]
    return dict(median_ms=median(samples),min_ms=min(samples),max_ms=max(samples),
                stdev_ms=stdev(samples) if len(samples)>1 else 0.0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--ablations",type=Path)
    ap.add_argument("--first-baseline",type=Path)
    ap.add_argument("--baseline-profile",type=Path)
    ap.add_argument("--reprofile",action="append",default=[],help="SIZE-THREADS=PROFILE_RUN")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    controls=[r for t in THREADS for r in read(args.run/f"ceiling-{t}.csv")]
    fma={int(r["threads"]):float(r["rate_giga"]) for r in controls if r["control"]=="fma"}
    reruns={case:Path(path) for case,path in (spec.split("=",1) for spec in args.reprofile)}
    group=defaultdict(list)
    raw=[]
    extra=[]
    teams=[]
    for size in SIZES:
        for t in THREADS:
            path=args.run/f"{size}-{t}"
            observed=read(path/"samples.csv")
            data=read(path/"teams.csv")
            teams.extend(dict(size=size,threads=t,**r) for r in data)
            raw.extend(observed)
            if path.name in reruns:
                kinds={"layer","kernel","convolution"}
                replacement=read(reruns[path.name]/"samples.csv")
                if any(int(r["size"])!=size or int(r["threads"])!=t or r["kind"] not in kinds for r in replacement):
                    raise ValueError(f"unmatched profile replacement for {path.name}")
                observed=[r for r in observed if r["kind"] not in kinds]+replacement
                extra.extend(replacement)
            for r in observed:
                group[size,t,r["mode"],r["kind"],r["op"]].append(r)
            for mode,kind in (("baseline","inference"),("p3","inference"),("pytorch","inference"),
                              ("baseline","pack"),("p3","pack"),("baseline","rgb_to_features"),
                              ("p3_direct","rgb_to_features")):
                if len(group[size,t,mode,kind,""])<15:
                    raise ValueError(f"missing 15 observations at {size=} {t=} {mode=} {kind=}")
            for mode in ("baseline","p3"):
                if len({r["op"] for r in observed if r["mode"]==mode and r["kind"]=="convolution"})!=45:
                    raise ValueError(f"missing convolution profiles at {size=} {t=} {mode=}")
    team_map={(r["size"],r["threads"],r["mode"]):r for r in teams if r["profile"]=="0"}
    summary=[]
    profile=[]
    for (size,t,mode,kind,op),rows in sorted(group.items()):
        times=spread(rows)
        ms=times["median_ms"]
        if kind in ("layer","kernel","convolution"):
            ref=group[size,1,mode,kind,op]
            start=median_ms(ref) if ref else 0
            rec=rows[0]
            profile.append(dict(size=size,threads=t,mode=mode,kind=kind,op=op,
                **{k:rec[k] for k in ("layer","path","h_in","h_out","ci","co","k","stride","flops")},
                **times,speedup=start/ms if ms else "",efficiency=start/ms/t if ms else "",
                gflops=float(rec["flops"])/(ms*1e6) if ms and rec["flops"] else "",
                fma_reference_pct=100*float(rec["flops"])/(ms*1e6)/fma[t] if ms and rec["flops"] else ""))
            continue
        ref=group[size,1,mode,kind,op]
        torch=group[size,t,"pytorch","inference",""]
        base=group[size,t,"baseline",kind,""]
        if mode=="pytorch" and kind=="inference":
            throughput=float(team_map[size,t,"baseline"]["flops"])/(ms*1e6)
        elif mode in ("baseline","p3","p3_direct") and kind in ("inference","rgb_to_features"):
            throughput=float(team_map[size,t,mode.removesuffix("_direct")]["flops"])/(ms*1e6)
        else:
            throughput=0
        speedup=median_ms(ref)/ms if ref else 0
        original_by_trial={r["trial"]:float(r["ms"]) for r in base}
        ratios=[original_by_trial[r["trial"]]/float(r["ms"]) for r in rows
                if r["trial"] in original_by_trial]
        summary.append(dict(size=size,threads=t,mode=mode,kind=kind,repetitions=len(rows),
            **times,images_s=1000/ms if throughput else "",gflops=throughput or "",
            speedup=speedup or "",parallel_efficiency=speedup/t if speedup else "",
            original_relative=median_ms(base)/ms if base else "",
            paired_median_relative=median(ratios) if ratios else "",
            torch_relative=median_ms(torch)/ms if throughput else "",
            measured_fma_reference_gflops=fma[t] if throughput else "",
            fma_reference_pct=100*throughput/fma[t] if throughput else "",
            median_cpu_ms=median(float(r["cpu_ms"]) for r in rows),
            median_queued_ms=median(float(r["queued_ms"]) for r in rows)))
    write(args.out/"results.csv",summary)
    write(args.out/"profiles.csv",profile)
    write(args.out/"raw_samples.csv",raw)
    write(args.out/"repeat_profile.csv",extra)
    write(args.out/"controls.csv",controls)
    write(args.out/"teams.csv",teams)
    for directory,filename,pattern in (
        (args.ablations,"ablation_samples.csv","*/samples.csv"),
        (args.first_baseline,"original_samples.csv","time-*/samples.csv"),
        (args.baseline_profile,"original_conv_profiles.csv","*/samples.csv"),
    ):
        if directory:
            raw=[dict(experiment=p.parent.name,**r) for p in sorted(directory.glob(pattern))
                 for r in read(p)]
            write(args.out/filename,raw)


if __name__=="__main__":
    main()
