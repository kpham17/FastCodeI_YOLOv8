"""Combine raw ece020 timings, calibration controls, and correctness checks."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def tier(bytes_, threads):
    for name, capacity in (("L1", 16*1024*threads), ("L2", 512*1024*threads),
                           ("L3", 11*1024*1024)):
        if bytes_ <= capacity:
            return name
    return "DRAM"


def tensor_shapes(row):
    hin, hout = int(row["Hin"]), int(row["Hout"])
    cin, cout = int(row["Cin"]), int(row["Cout"])
    kernel, case = row["kernel"], row["case"]
    shape = lambda h,c: "{}x{}x{}".format(h,h,c)
    inputs, outputs = [shape(hin,cin)], [shape(hout,cout)]
    if kernel == "add":
        inputs *= 2
    if kernel == "concat":
        if case.startswith(("top_join_", "bottom_join_")):
            inputs.append(shape(hin,cout-cin))
        else:
            inputs *= cout//cin
    if kernel == "upconcat":
        inputs.append(shape(hout,cout-cin))
    if kernel == "split":
        outputs = [shape(hout,cout//2)]*2
    return " + ".join(inputs), " + ".join(outputs)


def limiting_factor(row):
    kernel = row["kernel"]
    if row["case"] in ("stem", "conv_only_3x3_s2"):
        return "Shallow reduction and wide RGB activation traffic"
    if kernel in ("fused1x1", "conv1x1"):
        return ("FMA throughput and partial-output traffic" if int(row["Cin"])>128
                else "FMA throughput and per-tile overhead")
    if kernel in ("fused3x3", "conv3x3"):
        return "FMA throughput, border and tail work, and partial-output traffic"
    return {
        "bn": "Read and write bandwidth with an affine FMA",
        "silu": "Range reduction, dependent FMAs, reciprocal, and large-array bandwidth",
        "maxpool": "Vector comparisons, overlapping-window loads, and boundary handling",
        "split": "Constant-time view creation and call overhead",
        "concat": "Contiguous read and store bandwidth and OpenMP startup",
        "upsample": "Four destination pixels per source pixel and store bandwidth",
        "upconcat": "Upsample stores, skip-copy traffic, and OpenMP startup",
        "add": "Two read streams and one store stream",
    }[kernel]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("checks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    threads = (1, 2, 4, 8)
    control = {(r["control"], r["tier"], t): float(r["rate_giga"])
               for t in threads for r in read(args.run / "ceiling-{}.csv".format(t))}
    checked = set()
    for line in args.checks.read_text().splitlines():
        if line.startswith("PASS,"):
            _, image, case, t = line.split(",")
            checked.add((int(image), case, int(t)))
    rows = []
    for first in sorted(args.run.glob("chw32-*-1.csv")):
        image = int(first.stem.split("-")[1])
        original = {r["case"]: r for r in read(args.run / "main-{}.csv".format(image))}
        original_mt = {}
        for t in (2, 4, 8):
            path = args.run / "main-{}-{}.csv".format(image,t)
            original_mt[t] = {r["case"]: r["median_us"] for r in read(path)} if path.exists() else {}
        final = {t: {r["case"]: r for r in read(args.run / "chw32-{}-{}.csv".format(image,t))}
                 for t in threads}
        for name, one in final[1].items():
            kernel = one["kernel"]
            base = original.get(name)
            row = {k: one[k] for k in ("image","case","kernel","Hin","Cin","Hout","Cout",
                                       "stride","bytes","flops")}
            row["Win"], row["Wout"] = one["Hin"], one["Hout"]
            row["input_HxWxC"], row["output_HxWxC"] = tensor_shapes(row)
            row["likely_bottleneck"] = limiting_factor(row)
            row["main_1t_us"] = base["median_us"] if base else ""
            if base and kernel == "fused3x3":
                row["main_layout"] = "CHW32 with one-line compile repair"
            elif base:
                row["main_layout"] = "CHW16" if kernel in ("upconcat","bn","maxpool") else "CHW32-compatible"
            elif kernel == "fused3x3":
                row["main_layout"] = "CHW32 build error"
            else:
                row["main_layout"] = "no equivalent timed"
            row["core_cycles_1t_mean"] = one["mean_core_cycles"]
            base_time = float(one["median_us"])
            work, footprint = float(one["flops"]), float(one["bytes"])
            row["peak_32flop_cycle_pct_1t"] = ""
            if work and float(one["mean_core_cycles"]):
                row["peak_32flop_cycle_pct_1t"] = round(100*work/(32*float(one["mean_core_cycles"])),2)
            row["rate_unit"] = "GFLOP/s" if work else ("GB/s" if footprint else "")
            for t in threads:
                r = final[t][name]
                us = float(r["median_us"])
                speedup = base_time/us
                row["correct_{}t".format(t)] = "PASS" if (image,name,t) in checked else "UNVERIFIED"
                row["us_{}t".format(t)] = r["median_us"]
                row["min_us_{}t".format(t)] = r["min_us"]
                if t > 1:
                    row["main_{}t_us".format(t)] = original_mt[t].get(name, "")
                row["speedup_{}t".format(t)] = round(speedup,4)
                row["efficiency_pct_{}t".format(t)] = round(100*speedup/t,2)
                ceiling = rate = None
                level = tier(footprint,t) if footprint else ""
                if work:
                    rate = work/us/1000
                    ceiling = control["fma","register",t]
                elif footprint:
                    rate = footprint/us/1000
                    ceiling = control["add" if kernel=="add" else "copy",level,t]
                row["footprint_tier_{}t".format(t)] = level
                row["rate_{}t".format(t)] = round(rate,4) if rate else ""
                row["ceiling_{}t".format(t)] = ceiling or ""
                row["ceiling_pct_{}t".format(t)] = round(100*rate/ceiling,2) if rate else ""
            rows.append(row)
    if not rows:
        parser.error("no timing rows")
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("wrote {} workload rows".format(len(rows)))


if __name__ == "__main__":
    main()
