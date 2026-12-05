"""Summarize the P4 latency, ceiling and per-worker CSV files."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def latency(path):
    rows = [r for p in sorted(path.glob("*-*/samples.csv")) for r in read(p)]
    keys = ("size", "threads", "mode", "kind", "op")
    sets = groups(rows, keys)
    output = []
    for key, samples in sets.items():
        size, threads, mode, kind, op = key
        elapsed = [float(r["ms"]) for r in samples]
        typical = median(elapsed)
        if typical <= 0:
            continue
        ref = sets.get((size, "1", mode, kind, op))
        base = sets.get((size, threads, "baseline_direct" if mode.endswith("_direct")
                         else "baseline", kind, op), [])
        baseline_ms = {r["trial"]: float(r["ms"]) for r in base}
        paired = [baseline_ms[r["trial"]] / float(r["ms"]) for r in samples if r["trial"] in baseline_ms]
        output.append(dict(zip(keys, key), path=samples[0]["path"], repetitions=len(samples),
                           median_ms=typical, min_ms=min(elapsed), max_ms=max(elapsed),
                           speedup=median(float(r["ms"]) for r in ref) / typical if ref else "",
                           paired_speedup=median(paired) if paired else "",
                           paired_wins=sum(r > 1 for r in paired) if paired else ""))
    return rows, output


def ceilings(path):
    rows = [r for p in sorted(path.glob("ceilings-*.csv")) for r in read(p)]
    keys = ("kind", "tier", "threads")
    output = []
    for key, samples in groups(rows, keys).items():
        rates = [int(r["work"]) / int(r["elapsed_ns"]) for r in samples]
        comparable = [r for r in samples if r["cycles"] and int(r["cycles"]) > 0
                      and int(r["pmu_running_ns"]) >= 0.95 * int(r["pmu_enabled_ns"])]
        value = median(rates)
        output.append(dict(zip(keys, key), working_set_bytes=samples[0]["working_set_bytes"],
                           repetitions=len(samples), median_ns_per_barrier=(1/value if key[1]=="team" else ""),
                           median_giga_per_second=(value if key[1]!="team" else ""),
                           min_giga_per_second=(min(rates) if key[1]!="team" else ""),
                           max_giga_per_second=(max(rates) if key[1]!="team" else ""),
                           median_work_per_core_cycle=median(int(r["work"]) / int(r["cycles"])
                               for r in comparable) if comparable and key[1] != "team" else "",
                           effective_ghz=median(2.1 * int(r["cycles"]) / int(r["ref_cycles"])
                               for r in comparable) if comparable else ""))
    return rows, output


def per_trial(workers):
    total = lambda key: sum(int(r[key]) for r in workers)
    slowest = max(int(r["end_ns"]) for r in workers)
    ms = int(workers[0]["op_ns"]) / 1e6
    n = len(workers)
    work = total("useful_flops")
    row = dict(work=work, workers=n, ms=ms, useful_gflops=work/ms/1e6,
               heaviest_over_mean=max(int(r["useful_flops"]) for r in workers)*n/work,
               average_completion_spread_ms=(slowest-total("end_ns")/n)/1e6,
               max_completion_spread_ms=(slowest-min(int(r["end_ns"]) for r in workers))/1e6)
    if all(r["cycles"] and int(r["pmu_running_ns"]) >= 0.95*int(r["pmu_enabled_ns"])
           for r in workers):
        cyc = total("cycles")
        ref = total("ref_cycles")
        ghz = 2.1 * cyc/ref
        floor_ms = work / (32*n*ghz*1e6)
        active_ms = cyc/(n*ghz*1e6)
        row.update(effective_ghz=ghz, useful_flops_core_cycle=work/cyc,
                   ipc=total("instructions")/cyc, fma_floor_ms=floor_ms,
                   active_excess_ms=active_ms-floor_ms, inactive_ms=ms-active_ms)
        for key in ("fp512", "backend_stall_cycles", "memory_stall_cycles",
                    "undelivered_uops", "retired_l1_miss", "retired_l2_miss",
                    "retired_l3_miss", "l2_lines_in", "port0_uops", "port2_uops",
                    "port3_uops", "port4_uops"):
            if key in workers[0] and workers[0][key]:
                row[key] = total(key)
                row[key+"_per_cycle"] = total(key)/cyc
        if "l2_lines_in" in row:
            row["l2_fill_gbytes_s"] = 64*row["l2_lines_in"]/ms/1e6
    return row


def median_fields(samples):
    return {k: median(r[k] for r in samples if k in r)
            for k in dict.fromkeys(key for r in samples for key in r)}


def operators(raw, references):
    keys = ("size", "threads", "ingress", "counters", "op", "path", "hin", "hout",
            "ci", "co", "k", "stride")
    by_case = {}
    valid = (r for r in raw if r.get("valid_trial", "1") == "1")
    for key, workers in groups(valid, keys + ("trial",)).items():
        if len(workers) == int(key[1]):
            row = per_trial(workers)
            by_case.setdefault(key[:-1], []).append(row)
    for key, samples in by_case.items():
        size, threads, ingress, events, _, _, hin, hout, ci, co, k, _ = key
        row = median_fields(samples)
        ref_key = (size, "1", ingress, events) + key[4:]
        serial = by_case.get(ref_key)
        h, out, ci, co, k = map(int, (hin, hout, ci, co, k))
        pixel_bytes = 12 if ci == 3 and ingress == "rgb" else 64 if ci == 3 else ci*4
        minimum = pixel_bytes*h*h + 4*co*(out*out + ci*k*k + 2)
        passes = (ci+127)//128 if k == 1 else (ci+15)//16
        row.update(timed_repetitions=len(samples),
                   counter_repetitions=sum("effective_ghz" in r for r in samples),
                   minimum_unique_bytes=minimum, arithmetic_intensity=row["work"]/minimum,
                   partial_output_logical_bytes=2*(passes-1)*out*out*co*4,
                   compute_core_cycle_pct=100*row["useful_flops_core_cycle"]/32
                   if "useful_flops_core_cycle" in row else "")
        if serial:
            speedup = median(r["ms"] for r in serial)/row["ms"]
            row.update(speedup=speedup, parallel_efficiency=speedup/int(threads))
        fma = references.get(("fma", "register", threads))
        if fma:
            row["control_fma_pct"] = 100*row["useful_gflops"]/fma
        dram = references.get(("copy", "DRAM", threads))
        if dram:
            row["dram_streaming_roof_gflops"] = min(fma, dram*row["arithmetic_intensity"]) if fma else ""
        yield dict(zip(keys, key), **row)



def kernels(raw, references):
    keys = ("size", "threads", "mode", "kind", "op")
    for (size, threads, mode, _, op), samples in groups(
            (r for r in raw if r["kind"] == "kernel"), keys).items():
        side = int(size)
        elements = lambda divisor, c: (side//divisor)**2 * c
        # The benchmark uses fusion flags 15. These counts mirror graph().
        add = sum(elements(d, c)*n for d,c,n in ((4,32,1),(8,64,2),(16,128,2),(32,256,1)))
        concat = elements(16,256) + elements(32,512)
        pool = 3 * elements(32,256)
        upcat = sum(elements(d,c) for d,c in (
            (32,512),(16,256),(16,768),(16,256),(8,128),(8,384)))
        metrics = (("conv_bn_silu", 0), ("add", 12*add), ("concat", 8*concat),
                   ("maxpool", 8*pool), ("upsample", 0), ("upconcat", 4*upcat))
        name, traffic = metrics[int(op)]
        ms = median(float(r["ms"]) for r in samples)
        if ms <= 0:
            continue
        row = dict(size=size, threads=threads, mode=mode, kernel=name,
                   repetitions=len(samples), median_ms=ms, logical_bytes=traffic or "",
                   logical_gbytes_s=traffic/(ms*1e6) if traffic else "")
        kind = "add" if name=="add" else "copy"
        if traffic:
            for tier in ("L1","L2","L3","DRAM"):
                ref=references.get((kind, tier, threads))
                if ref:
                    row[tier.lower()+"_control_pct"] = 100*traffic/(ms*1e6*ref)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw, timings = latency(args.latency)
    write(args.out / "timings.csv", timings)
    write(args.out / "timing-samples.csv", raw)
    if args.diagnostics:
        raw_ceil, refs = ceilings(args.diagnostics)
        write(args.out / "ceilings.csv", refs)
        write(args.out / "ceiling-samples.csv", raw_ceil)
        reference = {(r["kind"], r["tier"], r["threads"]): r["median_giga_per_second"] for r in refs}
        traces = [r for path in sorted(args.diagnostics.glob("[0-9]*-*.csv")) for r in read(path)]
        write(args.out / "convolutions.csv", list(operators(traces, reference)))
        write(args.out / "workers.csv", traces)
        write(args.out / "kernels.csv", list(kernels(raw, reference)))


if __name__ == "__main__":
    main()
