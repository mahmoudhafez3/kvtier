"""Constrained-regime results (small disk tier, bandwidth-limited disk): LMCache vs the value policy, mean over seeds.

    python scripts/make_regime_table.py [--out ../paper/generated]
Reads results/tables/summary_all.csv; writes results/tables/regimes.csv and, with --out, regimes.tex.
"""
import argparse
import csv
import math
import os
import statistics as st

from results import ROOT, per_seed

T95 = {1: 0.0, 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
BS = chr(92)
REGIMES = [("s1_d2", "S1, disk 2 GB"), ("s3_d2", "S3, disk 2 GB"), ("s4_d2", "S4, disk 2 GB"), ("s1_d8", "S1, disk 8 GB"),
           ("s4_d8", "S4, disk 8 GB"), ("s1_thr0.1", "S1, 0.1 GB/s"), ("s1_thr0.05", "S1, 0.05 GB/s")]


def ci(v):
    return T95.get(len(v), 2.0) * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = per_seed(["ttft_p95", "ttft_mean", "hit_rate"])
    out, tex = [], [BS + "begin{tabular}{@{}lrrrrrr@{}}", BS + "toprule",
                    "& " + BS + "multicolumn{2}{c}{p95 (s)} & " + BS + "multicolumn{2}{c}{change (" + BS + "%)} & " + BS + "multicolumn{2}{c}{hit} " + BS * 2,
                    BS + "cmidrule(lr){2-3}" + BS + "cmidrule(lr){4-5}" + BS + "cmidrule(lr){6-7}", "Regime & LMCache & ours & p95 & mean & LMCache & ours " + BS * 2, BS + "midrule"]
    for sc, name in REGIMES:
        L, P = d.get((sc, "lmcache_disk")), d.get((sc, "policy_disk"))
        if not L or not P:
            continue
        seeds = sorted(set(L) & set(P))
        if not seeds:
            continue
        f = lambda dd, k: [dd[s][k] for s in seeds]
        lp, pp, lm, pm_, lh, ph = f(L, "ttft_p95"), f(P, "ttft_p95"), f(L, "ttft_mean"), f(P, "ttft_mean"), f(L, "hit_rate"), f(P, "hit_rate")
        dp = [100 * (p / l - 1) for p, l in zip(pp, lp)]       # paired per-seed change
        dm = [100 * (p / l - 1) for p, l in zip(pm_, lm)]
        r = dict(regime=sc, seeds=len(seeds), lmcache_p95=st.mean(lp), policy_p95=st.mean(pp), d_p95_pct=st.mean(dp), d_p95_ci=ci(dp),
                 d_mean_pct=st.mean(dm), d_mean_ci=ci(dm), hit_lmcache=st.mean(lh), hit_policy=st.mean(ph))
        out.append(r)
        pm = lambda m, c: f"{m:+.0f}" + (f"$" + BS + f"pm${c:.0f}" if len(seeds) > 1 else "")
        a_, b_ = f"{r['lmcache_p95']:.2f}", f"{r['policy_p95']:.2f}"
        a_, b_ = [BS + "textbf{" + x + "}" if float(x) == min(float(a_), float(b_)) else x for x in (a_, b_)]
        tex.append(f"{name} & {a_} & {b_} & {pm(r['d_p95_pct'], r['d_p95_ci'])} & "
                   f"{pm(r['d_mean_pct'], r['d_mean_ci'])} & {r['hit_lmcache']:.2f} & {r['hit_policy']:.2f} " + BS * 2)
    tex += [BS + "bottomrule", BS + "end{tabular}"]
    p = os.path.join(ROOT, "results", "tables", "regimes.csv")
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in out)
    for r in out:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, "regimes.tex"), "w", newline="\n").write("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
