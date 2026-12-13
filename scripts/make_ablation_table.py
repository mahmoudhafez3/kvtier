"""Ablation table: mean TTFT of each variant relative to the full value policy, paired by seed.

Writes results/tables/ablation.csv (and ablation.tex with --out).
"""
import argparse
import csv
import os
import statistics as st

from results import ROOT, per_seed

SETTINGS = [("s4_d4", "S4, 4 GB disk"), ("s1_thr0.05", "S1, 0.05 GB/s"), ("s1_q15", "S1, Qwen1.5")]
VARIANTS = [("policy_disk_noadmit", "without admission"),
            ("policy_disk_norestore", "without restore check"),
            ("policy_disk_lruevict", "LRU eviction"),
            ("policy_disk_alltiers", "admission over host and disk"),
            ("lmcache_disk", "LMCache (reference)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    data = per_seed(["ttft_mean"])

    def change(scenario, system):
        full = data.get((scenario, "policy_disk"), {})
        other = data.get((scenario, system), {})
        seeds = sorted(set(full) & set(other))
        if not seeds:
            return None
        return st.mean(100 * (other[s]["ttft_mean"] / full[s]["ttft_mean"] - 1) for s in seeds)

    full_row = [st.mean(v["ttft_mean"] for v in data[(sc, "policy_disk")].values()) for sc, _ in SETTINGS]
    rows = [[label] + [change(sc, system) for sc, _ in SETTINGS] for system, label in VARIANTS]

    with open(os.path.join(ROOT, "results", "tables", "ablation.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["variant"] + [sc for sc, _ in SETTINGS])
        w.writerow(["full policy (mean TTFT, s)"] + [f"{v:.3f}" for v in full_row])
        w.writerows([[r[0]] + ["" if v is None else f"{v:+.1f}%" for v in r[1:]] for r in rows])

    if a.out:
        tex = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
               "Variant & " + " & ".join(name for _, name in SETTINGS) + r" \\", r"\midrule",
               "Full policy (s) & " + " & ".join(f"{v:.2f}" for v in full_row) + r" \\", r"\midrule"]
        for r in rows:
            if r[0].startswith("LMCache"):
                tex.append(r"\midrule")
            cells = ["--" if v is None else f"${v:+.0f}$\\%" for v in r[1:]]
            tex.append(r[0][0].upper() + r[0][1:] + " & " + " & ".join(cells) + r" \\")
        tex += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(a.out, "ablation.tex"), "w", newline="\n") as fh:
            fh.write("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
