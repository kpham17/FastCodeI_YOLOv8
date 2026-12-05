"""Repeat latency cases with sample CV above 8 percent."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    for name in ("image", "checkpoint", "params"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    for path in sorted(args.results.glob("*-1.json")):
        record = json.loads(path.read_text())
        samples = record["samples"]
        side, threads, backend = (samples[0][key] for key in ("side", "threads", "backend"))
        if backend == "ab":
            continue
        scopes = {row["scope"] for row in samples} - {"pack_only"}
        groups = [[row["elapsed_ms"] for row in samples if row["scope"] == scope] for scope in scopes]
        if all(stdev(values) / mean(values) <= 0.08 for values in groups):
            continue
        output = args.results / f"{backend}-{side}-{threads}-repeat.json"
        if output.exists():
            continue
        cpus = ",".join(str(row["cpu"]) for row in record["topology"])
        command = ["taskset", "-c", cpus, sys.executable, "benchmarks/e2e_exp/latency.py",
                   backend, str(side), cpus, "--out", str(output), "--trials", "8",
                   "--library", "build/p1/libyolov8s.so",
                   "--image", args.image, "--checkpoint", args.checkpoint, "--params", args.params]
        env = {**os.environ, "PYTHONPATH": str(Path("tests").resolve()), "PYTHONUNBUFFERED": "1"}
        for key, value in record["environment"].items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        env.pop("GOMP_CPU_AFFINITY", None)
        env.pop("GOMP_SPINCOUNT", None)
        print(f"Repeating {backend} {side} {threads}T", flush=True)
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
