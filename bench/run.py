"""Benchmark ferrolink against Splink (DuckDB) on the same synthetic data.

Usage: python bench/run.py WORK_DIR ROWS [--large] [--skip-splink] [--threads N]

Generates ROWS records (if not already there), runs both tools end to end
(train, predict, cluster), records wall time and peak memory of each process,
scores both against the ground truth, and appends one JSON line per tool to
WORK_DIR/results.jsonl.
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FERROLINK = os.path.join(ROOT, "target", "release", "ferrolink")

parser = argparse.ArgumentParser()
parser.add_argument("work_dir")
parser.add_argument("rows", type=int)
parser.add_argument("--large", action="store_true")
parser.add_argument("--skip-splink", action="store_true")
parser.add_argument("--threads", type=int, default=os.cpu_count())
args = parser.parse_args()
os.makedirs(args.work_dir, exist_ok=True)


def measured(cmd):
    """Runs cmd; returns (stdout, wall seconds, peak resident memory in GB)."""
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    stdout = proc.stdout.read()
    _, status, usage = os.wait4(proc.pid, 0)
    if os.waitstatus_to_exitcode(status) != 0:
        sys.exit(f"failed: {' '.join(cmd)}")
    return stdout.decode(), time.perf_counter() - start, usage.ru_maxrss / 1e6


def last_json(text):
    return json.loads(text.strip().splitlines()[-1])


data = os.path.join(args.work_dir, f"people_{args.rows}.parquet")
if not os.path.exists(data):
    measured([FERROLINK, "generate", "--rows", str(args.rows), "--output", data])
config = "people_large" if args.large else "people"

runs = {}
out = os.path.join(args.work_dir, f"ferrolink_{args.rows}")
os.makedirs(out, exist_ok=True)
runs["ferrolink"] = (out, [
    FERROLINK, "--threads", str(args.threads), "run",
    "--settings", os.path.join(ROOT, "examples", f"{config}.yaml"),
    "--input", data,
    "--output", f"{out}/pairs.parquet",
    "--clusters", f"{out}/clusters.parquet",
    "--model", f"{out}/model.json",
])
if not args.skip_splink:
    out = os.path.join(args.work_dir, f"splink_{args.rows}")
    runs["splink"] = (out, [
        sys.executable, os.path.join(HERE, "splink_pipeline.py"), data, out, "--threads", str(args.threads),
    ] + (["--large"] if args.large else []))

for tool, (out, cmd) in runs.items():
    stdout, wall, peak_gb = measured(cmd)
    accuracy, _, _ = measured([
        sys.executable, os.path.join(HERE, "evaluate.py"), data, f"{out}/pairs.parquet", f"{out}/clusters.parquet",
    ])
    result = {
        "tool": tool, "rows": args.rows, "config": config, "threads": args.threads,
        "wall_seconds": round(wall, 2), "peak_memory_gb": round(peak_gb, 2),
        "stages": last_json(stdout), **last_json(accuracy),
    }
    print(json.dumps(result), flush=True)
    with open(os.path.join(args.work_dir, "results.jsonl"), "a") as f:
        f.write(json.dumps(result) + "\n")
