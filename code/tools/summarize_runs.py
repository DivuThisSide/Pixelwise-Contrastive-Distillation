#!/usr/bin/env python
"""Table of linear-probe results, one row per config, mean +- std over seeds (final-epoch top-1, not best).

    python tools/summarize_runs.py runs
Run dirs are named <preset>_e<epochs>_s<seed>; anything else is listed as its own config.
"""
import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict

runs_dir = sys.argv[1] if len(sys.argv) > 1 else "runs"
groups = defaultdict(list)
for f in sorted(glob.glob(os.path.join(runs_dir, "*", "linear_probe.json"))):
    name = os.path.basename(os.path.dirname(f))
    m = re.match(r"(.+)_s(\d+)$", name)
    cfg = m.group(1) if m else name
    r = json.load(open(f))
    groups[(cfg, r["protocol"])].append((name, r["final_top1"]))

print(f"{'config':28s} {'probe':20s} {'n':>2s} {'top1 mean':>9s} {'std':>5s}  runs")
for (cfg, proto), rows in sorted(groups.items()):
    vals = [v for _, v in rows]
    sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
    print(f"{cfg:28s} {proto:20s} {len(vals):2d} {statistics.mean(vals):9.2f} {sd:5.2f}  "
          + ", ".join(f"{n}={v:.2f}" for n, v in rows))
for d in sorted(glob.glob(os.path.join(runs_dir, "*", ""))):
    if os.path.exists(os.path.join(d, "stdout.txt")) and not os.path.exists(os.path.join(d, "DONE")):
        last = [l for l in open(os.path.join(d, "stdout.txt"), errors="ignore") if "epoch:" in l][-1:]
        print("in progress:", os.path.basename(d.rstrip("/")), last[0].strip()[:140] if last else "")
