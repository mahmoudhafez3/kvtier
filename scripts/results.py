"""Shared reading of results/tables/summary_all.csv."""
import csv
import os
import statistics as st
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def per_seed(metrics):
    """{(scenario, system): {seed: {metric: value}}}. Repeated runs of one seed are averaged, not overwritten."""
    runs = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "tables", "summary_all.csv"))):
        runs[(r["scenario"], r["system"], int(r["seed"]))].append(r)
    out = defaultdict(dict)
    for (sc, system, seed), rs in runs.items():
        vals = {}
        for m in metrics:
            v = [float(r[m]) for r in rs if r[m] != ""]
            vals[m] = st.mean(v) if v else None
        out[(sc, system)][seed] = vals
    return out
