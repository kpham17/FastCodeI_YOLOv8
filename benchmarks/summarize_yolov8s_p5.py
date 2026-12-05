"""Summarize P5 trials, stage breakdown, and matched fusion ablations."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

from summarize_yolov8s_p4 import operators


ROOT = Path(__file__).resolve().parents[1]
P4 = ROOT / "docs/yolov8s_p4"
SIZES = (640, 1024, 2048)
THREADS = (1, 2, 4, 8)
MODES = ("torch", "chw32", "fusion", "p3", "p4")
SCOPES = ("prepared_ms", "rgb_to_features_ms", "e2e_ms")
STAGES = ("preprocess_ms", "ingress_conversion_ms", "backbone_neck_ms",
          "feature_bridge_ms", "head_decode_ms", "nms_scale_ms")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in fields)].append(row)
    return groups


def stats(values):
    return dict(median_ms=median(values), min_ms=min(values), max_ms=max(values),
                mean_ms=mean(values), stdev_ms=stdev(values) if len(values)>1 else 0)


def load_benchmark(path):
    meta = {}
    samples = []
    for size in SIZES:
        for threads in THREADS:
            case = path / f"{size}-{threads}"
            if (case / "metadata.json").is_file():
                value = json.loads((case / "metadata.json").read_text())
                assert (value["size"], value["threads"]) == (size, threads)
                assert len(value["cpus"]) == threads
                sample = read(case / "samples.csv")
                rounds = grouped(sample, "trial")
                if len(rounds) != 15 or any({r["mode"] for r in trial} != set(MODES)
                                            or len(trial) != len(MODES)
                                            for trial in rounds.values()):
                    raise ValueError(f"incomplete timings at {case.name}")
                samples.extend(sample)
                meta[size, threads] = value
    return samples, meta


def latency(samples, meta, peak):
    groups = grouped(samples, "size", "threads", "mode")
    result = []
    for (size, threads, mode), rows in groups.items():
        s, t = int(size), int(threads)
        flops = meta[s,t]["startup"]["p4"]["useful_flops"]
        reference = groups[size, threads, "torch"]
        serial = groups.get((size,"1",mode))
        for scope in SCOPES:
            values = [float(r[scope]) for r in rows]
            baseline = {r["trial"]:float(r[scope]) for r in reference}
            fields = stats(values)
            gflops = flops / (fields["median_ms"]*1e6) if scope != "e2e_ms" else None
            ratio = median(float(r[scope]) for r in serial)/fields["median_ms"] if serial else None
            result.append(dict(size=s, threads=t, mode=mode, scope=scope, samples=len(values),
                               **fields, gflops=gflops, scaling=ratio,
                               efficiency=ratio/t if ratio else None,
                               fma_ref_pct=100*gflops/peak[t] if gflops is not None and mode=="p4" else None,
                               paired_speedup=median(baseline[r["trial"]]/float(r[scope]) for r in rows),
                               wins=sum(float(r[scope])<baseline[r["trial"]] for r in rows)))
    return result


def stages(samples):
    result = []
    for (size,threads,mode), rows in grouped(samples,"size","threads","mode").items():
        for stage in STAGES:
            values = [float(r[stage]) for r in rows]
            result.append(dict(size=size,threads=threads,mode=mode,stage=stage,
                               samples=len(values),**stats(values)))
    return result


def fusion_pairs(path):
    files = sorted(path.glob("fusion-*-*.csv")) + sorted(path.glob("split-*-*.csv"))
    samples = [r for file in files for r in read(file)]
    output = []
    for (size,threads,pair), rows in grouped(samples, "size","threads","pair").items():
        old = [float(r["standalone_ms"]) for r in rows]
        new = [float(r["fused_ms"]) for r in rows]
        output.append(dict(size=size, threads=threads, pair=pair, samples=len(rows),
                           separate_ms=median(old), fused_ms=median(new),
                           paired_speedup=median(a/b for a,b in zip(old,new)), wins=sum(b<a for a,b in zip(old,new)),
                           logical_bytes_avoided=rows[0]["logical_bytes_avoided"],
                           temp_bytes_avoided=rows[0]["temp_bytes_avoided"]))
    return samples,output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ablations", type=Path)
    parser.add_argument("--operators", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    samples, metadata = load_benchmark(args.benchmark)
    if len(metadata) != 12 and not args.allow_partial:
        raise ValueError(f"expected 12 benchmark cases, found {len(metadata)}")
    references = {(r["kind"],r["tier"],r["threads"]):float(r["median_giga_per_second"])
                  for r in read(P4/"diagnostics-ceilings.csv") if r["median_giga_per_second"]}
    peak = {t:references["fma","register",str(t)] for t in THREADS}
    write(args.out/"timing-samples.csv", samples)
    write(args.out/"latency.csv", latency(samples, metadata, peak))
    write(args.out/"stages.csv", stages(samples))
    startup = [dict(size=s, threads=t, mode=mode, **value)
               for (s,t), meta in metadata.items() for mode,value in meta["startup"].items()]
    write(args.out/"startup.csv", startup)
    metas = {f"{s}-{t}":row for (s,t),row in metadata.items()}
    (args.out/"metadata.json").write_text(json.dumps(metas,indent=2)+"\n")
    if args.ablations:
        raw, aggregate = fusion_pairs(args.ablations)
        write(args.out/"fusion-samples.csv", raw)
        write(args.out/"fusions.csv", aggregate)
        write(args.out/"graph-flags.csv", [r for p in sorted(args.ablations.glob("flags-*/latency.csv"))
                                          for r in read(p)])
        write(args.out/"graph-flag-samples.csv",
              [dict(size=p.parent.name.split("-")[1],**r)
               for p in sorted(args.ablations.glob("flags-*/samples.csv")) for r in read(p)])
        write(args.out/"graph-flag-profiles.csv",
              [dict(size=p.parent.name.split("-")[1],**r)
               for p in sorted(args.ablations.glob("flags-*/profile.csv")) for r in read(p)])
    if args.operators:
        rows = [r for p in sorted(args.operators.glob("*-core-packed.csv")) for r in read(p)]
        write(args.out/"operator-samples.csv", rows)
        write(args.out/"operators.csv", list(operators(rows, references)))


if __name__ == "__main__":
    main()
