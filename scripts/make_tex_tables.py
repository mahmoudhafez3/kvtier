"""Write the paper's LaTeX tables from the result CSVs, so that no number in the paper is typed by hand.

    python scripts/make_tex_tables.py --out ../paper/generated
Reads results/tables/main_table.csv (scripts/make_figures.py) and results/tables/tier_roofline.csv (scripts/make_roofline.py).
"""
import argparse
import csv
import statistics as st
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
from results import per_seed

ORDER = ["noreuse", "gpulru", "lmcache_cpu", "lmcache_disk", "policy_disk", "policy_disk_quota_v1"]
NAMES = {"noreuse": "No reuse", "gpulru": "GPU-only LRU", "lmcache_cpu": "LMCache (CPU)", "lmcache_disk": "LMCache (CPU+disk)",
         "policy_disk": "Value policy", "policy_disk_quota_v1": "Value policy + quota"}
BS = chr(92)          # a backslash, to keep LaTeX out of Python escapes
EOL = BS * 2 + "\n"


def write(path, lines):
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main_table(out):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "tables", "main_table.csv"))))
    d = {(r["scenario"], r["system"]): r for r in rows}

    def cell(sc, s):
        r = d.get((sc, s))
        if not r:
            return "--"
        prec = 3 if sc == "s2" else 2
        v, c = float(r["ttft_p95_mean"]), float(r.get("ttft_p95_ci95") or 0)
        return f"{v:.{prec}f}" + (f"${BS}pm${c:.{prec}f}" if c > 0 else "")

    def num(sc, s, key):
        r = d.get((sc, s))
        return f"{float(r[key]):.2f}" if r and r.get(key) not in (None, "") else "--"

    tail = per_seed(["ttft_p99", "queue_s", "tenant_p95_max"])

    def extra(sc, system, metric):
        v = tail.get((sc, "policy_disk" if system == "policy_disk" else system), {})
        return f"{st.mean(x[metric] for x in v.values()):.2f}" if v and system != "policy_disk_quota_v1" else "--"

    lines = [BS + "begin{tabular}{@{}l*{11}{r}@{}}", BS + "toprule",
             "& " + BS + "multicolumn{4}{c}{p95 TTFT (s)} & " + BS + "multicolumn{2}{c}{p99 (s)} & queue (s) & "
             + BS + "multicolumn{2}{c}{worst tenant p95} & hit & Jain " + BS * 2,
             "".join(BS + "cmidrule(lr){" + c + "}" for c in ("2-5", "6-7", "8-8", "9-10", "11-11", "12-12")),
             "System & S1 & S2 & S3 & S4 & S1 & S4 & S1 & S1 & S4 & S1 & S4 " + BS * 2, BS + "midrule"]
    table = []
    for s in ORDER:
        if not any((sc, s) in d for sc in ("s1", "s2", "s3", "s4")):
            continue
        cells = [cell(sc, s) for sc in ("s1", "s2", "s3", "s4")]
        cells += [extra("s1", s, "ttft_p99"), extra("s4", s, "ttft_p99"), extra("s1", s, "queue_s"),
                  extra("s1", s, "tenant_p95_max"), extra("s4", s, "tenant_p95_max"),
                  num("s1", s, "hit_rate_mean"), num("s4", s, "jain_mean")]
        table.append((NAMES[s], cells))
    # bold the best value of each column (lowest, except hit rate and Jain's index); ties are all bold
    for col in range(11):
        value = lambda c: float(c.split("$")[0])
        vals = [value(cells[col]) for _, cells in table if cells[col] != "--"]
        best = max(vals) if col >= 9 else min(vals)
        for _, cells in table:
            if cells[col] != "--" and value(cells[col]) == best:
                mean, sep, interval = cells[col].partition("$")
                cells[col] = BS + "textbf{" + mean + "}" + sep + interval
    lines += [name + " & " + " & ".join(cells) + " " + BS * 2 for name, cells in table]
    lines += [BS + "bottomrule", BS + "end{tabular}"]
    write(os.path.join(out, "main_table.tex"), lines)
    seeds = max(int(r["seeds"]) for r in rows if r["system"] == "noreuse")
    write(os.path.join(out, "seeds.tex"), [BS + "newcommand{" + BS + "nseeds}{" + str(seeds) + "}"])


def roofline_table(out):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "tables", "tier_roofline.csv"))))
    lines = [BS + "begin{tabular}{@{}llrrrr@{}}", BS + "toprule",
             "Model & Tier & GB/s & Ridge & $P^{*}$ & $P^{*}_{50}$ " + BS * 2, BS + "midrule"]
    last = None
    for r in rows:
        m = "Qwen2.5-1.5B" if "2.5" in r["model"] else "Qwen1.5-1.8B"
        tier = r["tier"].replace("pinned host RAM (PCIe)", "host RAM").replace("local disk (ext4)", "local disk") \
            .replace("NVMe-class (emulated)", "NVMe (emul.)")
        lines.append(f"{m if m != last else ''} & {tier} & {float(r['bandwidth_GBps']):.1f} & {float(r['ridge_flop_per_byte']):.0f} & "
                     f"{r['breakeven_tokens']} & {r['breakeven_50ms_tokens']} " + BS * 2)
        last = m
    lines += [BS + "bottomrule", BS + "end{tabular}"]
    write(os.path.join(out, "roofline_table.tex"), lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    main_table(a.out)
    roofline_table(a.out)
    print("wrote", os.listdir(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
