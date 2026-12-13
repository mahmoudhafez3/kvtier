"""Disk-capacity sweep (figure), per-tier hit rates and bytes (table), and the spread between repeated runs.

    python scripts/make_capacity.py [--out ../paper/generated]
Reads results/tables/summary_all.csv; writes results/figures/capacity.png, results/tables/capacity.csv and
results/tables/tiers.csv (and tiers.tex with --out).
"""
import argparse
import csv
import math
import os
import statistics as st
from collections import defaultdict

from results import ROOT, per_seed
from style import BLUE, COLUMN, GRAY, ORANGE, plt, save

SIZES = [2, 4, 8, 16, 32, 64]
SYSTEMS = [("lmcache_disk", "LMCache", "o-", BLUE), ("policy_disk", "value policy", "s--", ORANGE)]
T95 = {2: 12.706, 3: 4.303, 4: 3.182}
BS = chr(92)


def ci(v):
    return T95[len(v)] * st.stdev(v) / math.sqrt(len(v)) if len(v) in T95 else 0.0


def write_csv(name, rows):
    with open(os.path.join(ROOT, "results", "tables", name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def sweep():
    d = per_seed(["ttft_mean", "ttft_p95"])
    rows = []
    for sc in ["s1", "s4"]:
        for system, *_ in SYSTEMS:
            for gb in SIZES:
                seeds = d.get((sc if gb == 64 else f"{sc}_d{gb}", system), {})     # 64 GB is the default (unsuffixed) setup
                if not seeds:
                    continue
                m = [v["ttft_mean"] for v in seeds.values()]
                p = [v["ttft_p95"] for v in seeds.values()]
                rows.append(dict(scenario=sc, system=system, disk_gb=gb, seeds=len(m), ttft_mean=st.mean(m),
                                 ttft_mean_ci=ci(m), ttft_p95=st.mean(p), ttft_p95_ci=ci(p)))
    write_csv("capacity.csv", rows)
    # figure: paired per-seed change of the value policy against LMCache (the seed-to-seed spread of the absolute
    # values would hide the comparison; absolute values are in capacity.csv)
    fig, ax = plt.subplots(figsize=(COLUMN, 1.7))
    for i, (sc, label, color, style) in enumerate([("s1", "S1, popular long", BLUE, "o-"), ("s4", "S4, noisy neighbour", ORANGE, "s--")]):
        xs, ys, es = [], [], []
        for gb in SIZES:
            key = sc if gb == 64 else f"{sc}_d{gb}"
            base, ours = d.get((key, "lmcache_disk"), {}), d.get((key, "policy_disk"), {})
            seeds = sorted(set(base) & set(ours))
            if not seeds:
                continue
            ch = [100 * (ours[k]["ttft_mean"] / base[k]["ttft_mean"] - 1) for k in seeds]
            xs.append(gb * (0.97 if i == 0 else 1.03)), ys.append(st.mean(ch)), es.append(ci(ch))
        ax.errorbar(xs, ys, yerr=es, fmt=style, color=color, label=label, capsize=1.5)
    ax.axhline(0, color=GRAY, lw=0.9)
    ax.axvline(29, color=GRAY, lw=0.8, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES, [str(s) for s in SIZES])
    ax.minorticks_off()
    ax.set_xlabel("disk tier (GB)")
    ax.set_ylabel("mean TTFT vs LMCache (%)")
    ax.text(31, ax.get_ylim()[0] * 0.95, "S1 working set", rotation=90, va="bottom", fontsize=6, color=GRAY)
    ax.legend(loc="upper left")
    fig.tight_layout(pad=0.3)
    save(fig, "capacity")


def tiers(out):
    """GPU / LMCache hit fractions and bytes restored from host RAM and disk, for runs that logged disk reads."""
    d = per_seed(["hit_gpu", "hit_lmcache", "host_restore_gb", "disk_read_gb"])
    rows = []
    for sc in ["s1", "s4"]:
        for gb in SIZES:
            for system, label, *_ in SYSTEMS:
                key = f"{sc}_d{gb}"
                seeds = [v for v in d.get((key, system), {}).values() if v["disk_read_gb"] is not None]
                if seeds:
                    rows.append(dict(scenario=sc, disk_gb=gb, system=label, seeds=len(seeds),
                                     **{k: st.mean(v[k] for v in seeds) for k in seeds[0]}))
    if not rows:
        return
    write_csv("tiers.csv", rows)
    if out:
        tex = [BS + "begin{tabular}{@{}llrrrr@{}}", BS + "toprule",
               "Config. & System & Hit GPU & Hit host+disk & Host GB & Disk GB " + BS * 2, BS + "midrule"]
        tex += [f"{r['scenario'].upper()}, {r['disk_gb']} GB & {r['system']} & {r['hit_gpu']:.2f} & {r['hit_lmcache']:.2f} & "
                f"{r['host_restore_gb']:.0f} & {r['disk_read_gb']:.0f} " + BS * 2 for r in rows if r["disk_gb"] in (4, 16)]
        tex += [BS + "bottomrule", BS + "end{tabular}"]
        open(os.path.join(out, "tiers.tex"), "w", newline="\n").write("\n".join(tex) + "\n")


def repeats():
    """Largest relative difference in mean TTFT between two runs of the identical configuration and seed."""
    runs = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "tables", "summary_all.csv"))):
        runs[(r["scenario"], r["system"], r["seed"])].append(float(r["ttft_mean"]))
    diffs = [100 * (max(v) - min(v)) / st.mean(v) for v in runs.values() if len(v) > 1]
    if diffs:
        print(f"repeated runs: {len(diffs)} configurations, mean TTFT differs by median {st.median(diffs):.1f}%, max {max(diffs):.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sweep()
    tiers(a.out)
    repeats()


if __name__ == "__main__":
    main()
