"""Measured restore-vs-recompute per tier and prefix length (bench/tier_sweep.py) with the measured crossover.

    python scripts/make_sweep_fig.py results/raw/extra_<jobid>
Writes results/figures/tier_sweep.png and results/tables/tier_sweep_crossover.csv.
"""
import csv
import glob
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load(path):
    d = defaultdict(lambda: ([], []))
    for r in csv.DictReader(open(path)):
        if int(r["rep"]) == 0:      # first repetition includes one-off warm-up costs
            continue
        d[(r["model"], r["tier"], int(r["length"]))][0].append(float(r["cold_s"]))
        d[(r["model"], r["tier"], int(r["length"]))][1].append(float(r["restore_s"]))
    return {k: (st.median(v[0]), st.median(v[1])) for k, v in d.items()}


def crossover(lengths, cold, rest):
    """First length where restoring is faster, linearly interpolated on the (cold - restore) gap."""
    prev = None
    for p, c, r in zip(lengths, cold, rest):
        if r < c:
            if prev is None:
                return p
            p0, g0 = prev
            g1 = c - r
            return p0 + (p - p0) * (-g0) / (g1 - g0)
        prev = (p, c - r)
    return float("nan")


def main() -> int:
    src = sys.argv[1]
    data = {}
    for f in sorted(glob.glob(os.path.join(src, "sweep_*.csv"))):
        data.update(load(f))
    combos = sorted({(m, t) for m, t, _ in data})
    fig, axes = plt.subplots(1, len(combos), figsize=(3.4 * len(combos), 2.6), sharey=True)
    rows = []
    for ax, (m, t) in zip(axes, combos):
        ps = sorted(p for mm, tt, p in data if (mm, tt) == (m, t))
        cold = [data[(m, t, p)][0] * 1e3 for p in ps]
        rest = [data[(m, t, p)][1] * 1e3 for p in ps]
        ax.plot(ps, cold, "o-", label="recompute")
        ax.plot(ps, rest, "s--", label="restore")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{m} / {t}", fontsize=8)
        ax.set_xlabel("prefix tokens")
        x = crossover(ps, cold, rest)
        rows.append({"model": m, "tier": t, "measured_crossover_tokens": f"{x:.0f}"})
        if x == x:
            ax.axvline(x, color="gray", lw=0.8, ls=":")
    axes[0].set_ylabel("time (ms)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "results", "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "results", "figures", "tier_sweep.png"), dpi=200)
    with open(os.path.join(ROOT, "results", "tables", "tier_sweep_crossover.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
