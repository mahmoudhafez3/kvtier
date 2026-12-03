"""Figure: where caching loses (scenario S2, low load, short prefixes).

(a) paired TTFT difference to the no-reuse run of the same request, by prefix-length bin (median, IQR);
(b) TTFT CDF per system.  Pools every S2 seed found under results/raw.   python scripts/make_loss_fig.py
Policy runs are labelled by their recorded config (gated vs not), as in scripts/analyze.py.
"""
import csv, glob, json, os, re, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COL = {"noreuse": "#999999", "lmcache_cpu": "#2171b5", "lmcache_disk": "#08306b", "policy_disk": "#d94801", "policy_disk_nogate": "#fdae6b"}
NAME = {"noreuse": "no reuse", "lmcache_cpu": "LMCache CPU", "lmcache_disk": "LMCache CPU+disk", "policy_disk": "value policy (gated)",
        "policy_disk_nogate": "value policy, no gate"}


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
    systems = [s for s in COL if s != "noreuse" and any(k[1] == s for k in data)]
    bins = [(0, 200), (200, 300), (300, 400), (400, 520)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for si, s in enumerate(systems):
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
        x = np.arange(len(bins)) + (si - (len(systems) - 1) / 2) * 0.2
        a.errorbar(x, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt="o", ms=3, capsize=2, color=COL[s], label=NAME[s])
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(range(len(bins)))
    a.set_xticklabels([f"{l}-{h}" for l, h in bins], fontsize=7)
    a.set_xlabel("prefix length (tokens)", fontsize=8)
    a.set_ylabel("TTFT change vs no reuse (ms)", fontsize=8)
    a.set_title("(a) paired per-request delta", fontsize=8)
    a.legend(fontsize=6)
    for s in COL:
        v = np.sort(np.concatenate([[t for _, t in rows.values()] for (seed, sn), rows in data.items() if sn == s] or [[]])) * 1e3
        if len(v):
            b.plot(v, np.arange(1, len(v) + 1) / len(v), color=COL[s], label=NAME[s], lw=1.2)
    b.set_xlim(35, 130)
    b.set_xlabel("TTFT (ms)", fontsize=8)
    b.set_ylabel("CDF", fontsize=8)
    b.set_title("(b) TTFT distribution", fontsize=8)
    for ax in (a, b):
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "figures", "loss_s2.png"), dpi=200)
    print({k: len(v) for k, v in data.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
