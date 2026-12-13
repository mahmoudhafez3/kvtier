"""Main figure and result tables from results/tables/summary_all.csv (written by scripts/analyze.py).

    python scripts/analyze.py "results/raw/base_s*" --out results/tables/summary_all.csv
    python scripts/make_figures.py [--summary results/tables/summary_all.csv]

Outputs results/figures/main_p95.png (p95 TTFT per scenario and system, mean over seeds with 95% t-interval) and
results/tables/main_table.csv. With a single seed no interval is drawn. Generated workloads, not production traces.
"""
import argparse, csv, os, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ORDER = ["noreuse", "gpulru", "lmcache_cpu", "lmcache_disk", "policy_disk", "policy_disk_quota_v1"]
NAMES = {"noreuse": "no reuse", "gpulru": "GPU-only LRU", "lmcache_cpu": "LMCache CPU", "lmcache_disk": "LMCache CPU+disk",
         "policy_disk": "value policy", "policy_disk_quota_v1": "value policy + quota"}
SCEN = {"s1": "S1 popular long\nvs many short", "s2": "S2 uniform short\n(caching loses)", "s3": "S3 burst", "s4": "S4 noisy neighbour"}
T95 = {1: float("nan"), 2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78}


def ci(vals):
    v = np.asarray(vals, float)
    if len(v) < 2:
        return 0.0
    return T95.get(len(v), 2.0) * v.std(ddof=1) / np.sqrt(len(v))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join(ROOT, "results", "tables", "summary_all.csv"))
    ap.add_argument("--metric", default="ttft_p95")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.summary)))
    d = defaultdict(list)
    for r in rows:
        d[(r["scenario"], r["system"])].append(r)
    scen = sorted({k[0] for k in d})
    systems = [s for s in ORDER if any((sc, s) in d for sc in scen)]
    fig, axs = plt.subplots(1, len(scen), figsize=(2.3 * len(scen) + 1.2, 3.1), sharey=False)
    axs = np.atleast_1d(axs)
    colors = ["#999999", "#6baed6", "#2171b5", "#08306b", "#d94801", "#7f2704"]
    table, seen = [], set()
    for ax, sc in zip(axs, scen):
        for i, s in enumerate(systems):
            rs = d.get((sc, s), [])
            if not rs:
                continue
            v = [float(r[a.metric]) for r in rs]
            ax.bar(i, np.mean(v), yerr=ci(v), color=colors[ORDER.index(s)], capsize=2, label=None if s in seen else NAMES[s])
            seen.add(s)
            table.append(dict(scenario=sc, system=s, seeds=len(v), **{a.metric + "_mean": round(float(np.mean(v)), 4), a.metric + "_ci95": round(ci(v), 4),
                              "jain_mean": round(float(np.mean([float(r["jain_ttft"]) for r in rs])), 3),
                              "hit_rate_mean": round(float(np.mean([float(r["hit_rate"]) for r in rs])), 3)}))
        ax.set_title(SCEN.get(sc, sc), fontsize=7)
        ax.set_xticks([])
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel(a.metric.replace("_", " ") + " (s)", fontsize=8)
    fig.legend(loc="lower center", ncol=3, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    os.makedirs(os.path.join(ROOT, "results", "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "results", "figures", "main_p95.png"), dpi=200)
    with open(os.path.join(ROOT, "results", "tables", "main_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    print(f"{len(table)} rows from {len(rows)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
