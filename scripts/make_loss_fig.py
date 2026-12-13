"""Figure: where caching loses (scenario S2, low load, short prefixes).

(a) paired TTFT difference to the no-reuse run of the same request, by prefix-length bin (median, IQR);
(b) TTFT CDF per system.  Pools every S2 seed found under results/raw.   python scripts/make_loss_fig.py
Policy runs are labelled by their recorded config (gated vs not), as in scripts/analyze.py.
"""
import csv, glob, json, os, re, sys
from collections import defaultdict

import numpy as np
from style import BLUE, COLUMN, GRAY, ORANGE, VIOLET, plt, save

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
STYLE = {"noreuse": (GRAY, "-", "o", "no reuse"), "lmcache_disk": (BLUE, "-", "o", "LMCache"),
         "policy_disk": (ORANGE, "--", "s", "value policy"), "policy_disk_nogate": (VIOLET, ":", "^", "policy without admission")}


def load():
    data = defaultdict(dict)   # (seed, system) -> {req_id: (prefix_len, ttft)}
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "base_s2_seed*_*"))):
        m = re.search(r"seed(\d+)", d)
        if not m or "quick" in d:
            continue
        for f in glob.glob(os.path.join(d, "replay_*.csv")):
            sysn = os.path.basename(f)[7:-4]
            cfg = os.path.join(d, "policy_cfg.json")
            if sysn.startswith("policy") and os.path.exists(cfg) and (lambda c: not (c.get("min_gain_s", 0) > 0 or c.get("overhead_s_per_token", 0) > 0 or c.get("overhead_s0", 0) > 0))(json.load(open(cfg))):
                sysn += "_nogate"
            data[(int(m.group(1)), sysn)] = {int(r["req_id"]): (int(r["prefix_len"]), float(r["ttft"])) for r in csv.DictReader(open(f))}
    return data


def main() -> int:
    data = load()
    systems = [s for s in STYLE if s != "noreuse" and any(k[1] == s for k in data)]
    bins = [(0, 200), (200, 300), (300, 400), (400, 520)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLUMN, 1.9))
    for si, s in enumerate(systems):
        color, _, marker, label = STYLE[s]
        med, lo, hi = [], [], []
        for lo_b, hi_b in bins:
            dl = []
            for (seed, sn), rows in data.items():
                if sn != s or (seed, "noreuse") not in data:
                    continue
                base = data[(seed, "noreuse")]
                dl += [(t - base[r][1]) * 1e3 for r, (p, t) in rows.items() if lo_b <= p < hi_b and r in base]
            q = np.percentile(dl, [25, 50, 75]) if dl else (np.nan,) * 3
            lo.append(q[0]); med.append(q[1]); hi.append(q[2])
        x = np.arange(len(bins)) + (si - (len(systems) - 1) / 2) * 0.22
        a.errorbar(x, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt=marker, capsize=1.5, lw=0.9, color=color, label=label)
    a.axhline(0, color=GRAY, lw=0.8)
    a.set_xticks(range(len(bins)), ["<200", "200-\n300", "300-\n400", "400+"], fontsize=6.5)
    a.set_xlabel("prefix length (tokens)")
    a.set_ylabel("TTFT vs no reuse (ms)")
    a.set_title("(a) per-request change")
    for s, (color, ls, _, label) in STYLE.items():
        v = [t for (_, sn), rows in data.items() if sn == s for _, t in rows.values()]
        if v:
            v = np.sort(v) * 1e3
            b.plot(v, np.arange(1, len(v) + 1) / len(v), color=color, ls=ls, label=label)
    b.set_xlim(35, 130)
    b.set_xlabel("TTFT (ms)")
    b.set_title("(b) TTFT CDF")
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, columnspacing=0.8, handletextpad=0.3, fontsize=6.3)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    save(fig, "loss_s2")
    print({k: len(v) for k, v in data.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
