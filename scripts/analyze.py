"""Summarise replay results: one row per (scenario, seed, system) with TTFT statistics, tenant fairness and restore traffic.

    python scripts/analyze.py results/raw/base_s*_seed0_* policy_* --out results/tables/summary.csv

Metrics
  ttft_*          mean / p50 / p95 / p99 of TTFT measured from the scheduled arrival (open loop).
  tenant_p95_max  worst per-tenant p95 TTFT; tenant_p95_min the best.
  jain_ttft       Jain's index over per-tenant mean *speed* (1 / mean TTFT): 1 = every tenant served equally fast.
  hit_rate        cached prompt tokens / prompt tokens (vLLM num_cached_tokens: GPU + connector hits).
  hit_gpu / hit_lmcache  the same, split into GPU prefix-cache hits and tokens LMCache restored (host or disk).
  disk_read_gb    bytes read from the disk tier (runs with the read log); host_restore_gb the rest of restore_gb.
  restore_gb      bytes restored from LMCache tiers (retrieved tokens x KV bytes/token); restore_gbps their mean rate.
  queue_s         mean (TTFT - model-predicted prefill time of the uncached tokens), clipped at 0: queueing + restore + scheduling.
Generated workloads, not production traces.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kvtier.models import QWEN1_5_1_8B, QWEN2_5_1_5B  # noqa: E402
from kvtier.policy.costmodel import PrefillModel  # noqa: E402



def prefill_model(path):
    rows = list(csv.DictReader(open(path)))
    pts = [(int(r["length"]), float(r["seconds"])) for r in rows if r["kind"] == "prefill"]
    xs = sorted({p for p, _ in pts})
    return PrefillModel.fit(xs, [float(np.median([s for p, s in pts if p == x])) for x in xs])


def jain(x):
    x = np.asarray(x, dtype=float)
    return float(x.sum() ** 2 / (len(x) * (x ** 2).sum())) if len(x) and (x ** 2).sum() > 0 else float("nan")


def summarise(csv_path, pm, kv_b, retr_path=None, disk_path=None):
    rows = list(csv.DictReader(open(csv_path)))
    ttft = np.array([float(r["ttft"]) for r in rows])
    ok = ~np.isnan(ttft)
    tenant = np.array([int(r["tenant"]) for r in rows])
    cached = np.array([max(0, int(r["cached_tokens"])) for r in rows])
    plen = np.array([int(r["prompt_len"]) for r in rows])
    out = dict(n=len(rows), ttft_mean=np.nanmean(ttft), ttft_p50=np.nanpercentile(ttft, 50),
               ttft_p95=np.nanpercentile(ttft, 95), ttft_p99=np.nanpercentile(ttft, 99))
    p95, speed = [], []
    for t in sorted(set(tenant)):
        m = (tenant == t) & ok
        if m.sum() >= 3:
            p95.append(np.percentile(ttft[m], 95))
            speed.append(1.0 / ttft[m].mean())
    out.update(n_tenants=len(p95), tenant_p95_max=max(p95), tenant_p95_min=min(p95), jain_ttft=jain(speed))
    out["hit_rate"] = cached.sum() / max(1, plen.sum())
    ideal = np.array([pm.time(max(1, p - c)) for p, c in zip(plen, cached)])
    out["queue_s"] = float(np.nanmean(np.clip(ttft - ideal, 0, None)))
    gb = gbps = tokens = 0.0
    if retr_path and os.path.exists(retr_path) and os.path.getsize(retr_path):
        r = [ln.split(",") for ln in open(retr_path).read().split("\n") if ln.count(",") == 3]
        tok = np.array([float(x[1]) for x in r])
        ms = np.array([float(x[3]) for x in r])
        tokens = tok.sum()
        gb = tokens * kv_b / 1e9
        gbps = tokens * kv_b / max(1e-9, ms.sum() / 1e3) / 1e9
    out.update(restore_gb=gb, restore_gbps=gbps)
    # per-tier split: cached_tokens covers GPU hits plus LMCache restores; the disk read log covers the disk tier alone
    out.update(hit_gpu=max(0.0, cached.sum() - tokens) / max(1, plen.sum()), hit_lmcache=min(tokens, cached.sum()) / max(1, plen.sum()))
    disk = ""
    if disk_path and os.path.exists(disk_path):
        disk = int(open(disk_path).read().split(",")[1]) / 1e9
    out.update(disk_read_gb=disk, host_restore_gb="" if disk == "" else max(0.0, gb - disk))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="result directories (globs allowed)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cal = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")
    models = {m: (prefill_model(os.path.join(cal, f"prefill_{f}.csv")), facts.kv_bytes_per_token)
              for m, f, facts in (("", "qwen2.5-1.5b", QWEN2_5_1_5B), ("_q15", "qwen1.5-1.8b", QWEN1_5_1_8B))}
    dirs = sorted({d for pat in a.dirs for d in glob.glob(pat) if os.path.isdir(d)})
    table = []
    for d in dirs:
        m = re.search(r"base_(s\d(?:_q15)?(?:_thr[\d.]+)?(?:_d[\d.]+)?)(?:_[a-zA-Z]\w*?)?_seed(\d+)", os.path.basename(d))
        if not m:
            continue
        for f in sorted(glob.glob(os.path.join(d, "replay_*.csv"))):
            system = os.path.basename(f)[len("replay_"):-4]
            cfgp = os.path.join(d, "policy_cfg.json")
            if system.startswith("policy") and os.path.exists(cfgp):   # name the policy variant from its recorded config
                c = json.load(open(cfgp))
                ev = c.get("overhead_s_per_token", 0) > 0 or c.get("overhead_s0", 0) > 0
                tag = ("" if ev else "_gate50ms" if c.get("min_gain_s", 0) > 0 else "_nogate") + ("_quota" if c.get("quota_fraction", 0) > 0 else "")
                if "lookup_bypass" not in c:
                    tag += "_v1"                                          # original policy: no bypass, no link awareness, no tail-first
                else:
                    tag += "".join(n for k, n in (("lookup_bypass", "_nobypass"), ("link_aware", "_nolink"), ("tail_first", "_notail")) if not c.get(k))
                tag += ("_noadmit" if not c.get("admission", True) else "") + ("_norestore" if not c.get("restore_decision", True) else "")
                tag += "_lruevict" if c.get("eviction") == "lru" else ""
                tag += "_alltiers" if c.get("disk_capacity_tokens", 0) > 0 else ""
                if "_thr" not in m.group(1) and c.get("disk_bw", 0.9e9) not in (0, 0.9e9):
                    tag += "_recal"                                       # disk bandwidth re-measured for this model
                label = system + tag
            else:
                label = system
            row = dict(scenario=m.group(1), seed=int(m.group(2)), system=label, job=os.path.basename(d).split("_")[-1])
            pm, kv_b = models["_q15" if "_q15" in m.group(1) else ""]
            row.update(summarise(f, pm, kv_b, os.path.join(d, f"lmcache_retrievals_{system}.csv"), os.path.join(d, f"disk_reads_{system}.csv")))
            table.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cols = list(table[0].keys())
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in table:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    show = ["scenario", "system", "ttft_mean", "ttft_p95", "ttft_p99", "tenant_p95_max", "jain_ttft", "hit_rate", "restore_gb", "queue_s"]
    print(" ".join(f"{c:>13s}" for c in show))
    for r in table:
        print(" ".join(f"{(round(r[c], 3) if isinstance(r[c], float) else r[c]):>13}" for c in show))
    return 0


if __name__ == "__main__":
    sys.exit(main())
