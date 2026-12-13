"""Median restore throughput of the C++ engine (native/restore_engine) from its raw CSVs.

    python scripts/make_restore_table.py results/raw/restore_<jobid>
"""
import csv
import glob
import os
import re
import statistics as st
import sys
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

rows = []
for path in sorted(glob.glob(os.path.join(sys.argv[1], "restore_b*_t*.csv"))):
    bpt, tokens = map(int, re.search(r"restore_b(\d+)_t(\d+)", path).groups())
    runs = defaultdict(list)
    for r in csv.DictReader(open(path)):
        runs[(r["mode"], int(r["threads"]))].append(float(r["gb_per_s"]))
    for (mode, threads), v in sorted(runs.items(), reverse=True):
        rows.append(dict(bytes_per_token=bpt, tokens=tokens, mode=mode, threads=threads, reps=len(v),
                         gb_per_s=round(st.median(v), 3)))
with open(os.path.join(ROOT, "results", "tables", "restore_engine.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
