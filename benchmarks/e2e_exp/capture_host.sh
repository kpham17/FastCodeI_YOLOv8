#!/usr/bin/env bash
set -eu
if (( $# != 5 )); then
    echo "Usage: $0 PYTHON CHECKPOINT IMAGE V1_PARAMS RESULTS" >&2
    exit 2
fi
python=$1
checkpoint=$2
image=$3
legacy=$4
out=$5
base=0db39bafcd7a8f2b443bbb9e9eea692e467a45d3
mkdir -p "$out"
git log --left-right --oneline "$base"...origin/main > "$out/upstream-commits.log"
git diff --stat "$base" origin/main > "$out/upstream-diff.log"
git diff --name-status "$base" origin/main > "$out/upstream-files.tsv"
{
    hostname -f
    date -Is
    uname -srmo
    gcc --version
    clang --version
    lscpu
    lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
    cat /proc/sys/kernel/perf_event_paranoid
    perf --version
    perf list
} > "$out/host.log"
sha256sum "$checkpoint" "$image" "$legacy"/params.{tsv,f32} "$out"/params-v2/params.{tsv,f32} \
    build/p1/libyolov8s.so build/p1/libyolov8s_profile.so > "$out/input_build_sha256.txt"
cp "$out/params-v2/provenance.json" "$out/v2-provenance.json"
"$python" - "$base" "$out/host.json" <<'PY'
from datetime import datetime
import json
from pathlib import Path
import socket
import subprocess
import sys
import torch
import ultralytics

base, output = sys.argv[1:]
def git(*args):
    return subprocess.check_output(("git", *args), text=True).strip()

ahead, behind = map(int, git("rev-list", "--left-right", "--count", f"{base}...origin/main").split())
data = {"base": base, "upstream": git("rev-parse", "origin/main"), "ahead": ahead, "behind": behind,
        "date": datetime.now().astimezone().date().isoformat(), "host": socket.getfqdn(),
        "torch": str(torch.__version__), "ultralytics": ultralytics.__version__,
        "python": sys.version, "torch_parallel": torch.__config__.parallel_info()}
Path(output).write_text(json.dumps(data, indent=2) + "\n")
PY
