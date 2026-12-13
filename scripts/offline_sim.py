"""Trace-driven prefix-cache simulator for policy design (not a headline result; real runs are).

Models three tiers: GPU (LRU, free restore), host RAM and disk, at prefix granularity, with exclusive demotion
host -> disk. Reports compute time saved net of restore time. Used to find the regimes in which policies differ
(capacity pressure, slow tiers) before spending cluster time.

    python scripts/offline_sim.py data/traces/s1_popular_long_vs_many_short_seed0 --host-gb 4 --disk-gb 8
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import OrderedDict, defaultdict

KVB = 28672
T0, A, C = 0.01158518194489826, 4.1918585700675454e-05, 4.3342112870942505e-08


def prefill(p):
    return T0 + A * p + C * p * p


class Tier:
    def __init__(self, name, cap_tokens, bw, lat):
        self.name, self.cap, self.bw, self.lat = name, cap_tokens, bw, lat
        self.items = OrderedDict()           # pid -> length
        self.used = 0

    def restore(self, p):
        return self.lat + p * KVB / self.bw


def load(d):
    pre = {int(r["prefix_id"]): (int(r["length"]), int(r["owner"])) for r in csv.DictReader(open(os.path.join(d, "prefixes.csv")))}
    reqs = [(float(r["arrival_s"]), int(r["tenant"]), int(r["prefix_id"])) for r in csv.DictReader(open(os.path.join(d, "requests.csv")))]
    reqs.sort()
    return pre, reqs


def next_use_table(reqs):
    nxt, last = [math.inf] * len(reqs), {}
    for i in range(len(reqs) - 1, -1, -1):
        pid = reqs[i][2]
        nxt[i] = last.get(pid, math.inf)
        last[pid] = i
    return nxt


def simulate(pre, reqs, host_gb, disk_gb, gpu_tok, evict, admit, host_bw, disk_bw, tau=300.0, ovh=(0.00093, 3.1e-6), decline=True, qaware=False):
    link_free = [0.0]
    gpu = Tier("gpu", gpu_tok, 1e18, 0.0)
    host = Tier("host", int(host_gb * 1e9 / KVB), host_bw, 0.002)
    disk = Tier("disk", int(disk_gb * 1e9 / KVB), disk_bw, 0.005)
    rate, last_t = defaultdict(float), {}
    nxt = next_use_table(reqs)
    nextuse = {}
    saved = recompute_total = 0.0
    hit_tok = tot_tok = 0
    seen, repeats = set(), 0
    stores = 0

    def decayed(pid, now):
        if pid not in last_t:
            return 0.0
        return rate[pid] * math.exp(-(now - last_t[pid]) / tau)

    infl = [0.0]
    freq = defaultdict(int)
    hval = {}

    def score(pid, length, now, tier):
        if evict == "gdsf":
            return hval.get(pid, 0.0)
        if evict == "oracle":
            nu = nextuse.get(pid, math.inf)
            return 0.0 if nu == math.inf else 1.0 / (1.0 + (nu - now))     # sooner reuse = higher
        gain = max(0.0, prefill(length) - tier.restore(length))
        return decayed(pid, now) * gain / (length * KVB)

    def make_room(tier, need, now, below=None):
        """Evict from tier until `need` tokens fit; returns list of (pid, length) evicted."""
        out = []
        while tier.used + need > tier.cap and tier.items:
            if evict == "lru":
                pid = next(iter(tier.items))
            else:
                pid = min(tier.items, key=lambda q: score(q, tier.items[q], now, tier))
            l = tier.items.pop(pid)
            if evict == "gdsf":
                infl[0] = max(infl[0], hval.get(pid, 0.0))
            tier.used -= l
            out.append((pid, l))
        return out

    def put(tier, pid, length, now):
        if length > tier.cap:
            return False
        for v, l in make_room(tier, length, now):
            if tier is host and disk.cap > 0:
                put(disk, v, l, now)
        tier.items[pid] = length
        tier.used += length
        return True

    for i, (t, ten, pid) in enumerate(reqs):
        length = pre[pid][0]
        nextuse[pid] = nxt[i]
        tot_tok += length
        recompute_total += prefill(length)
        if pid in seen:
            repeats += 1
        p_reuse = (repeats + 1.0) / (i + 2.0)
        where = next((tr for tr in (gpu, host, disk) if pid in tr.items), None)
        if where is not None:
            for tr in (gpu, host, disk):
                if pid in tr.items:
                    tr.items.move_to_end(pid) if tr is gpu else None
            if where is gpu:
                saved += prefill(length)
                hit_tok += length
            else:
                wait = max(0.0, link_free[0] - t) if where is disk else 0.0     # shared disk link, FIFO
                t_rest = where.restore(length)
                believed = t_rest + (wait if qaware else 0.0)
                if not (decline and prefill(length) - believed <= 0):
                    saved += prefill(length) - (t_rest + wait)                   # realised, may be negative if blind
                    hit_tok += length
                    if where is disk:
                        link_free[0] = max(t, link_free[0]) + t_rest
            if where is not gpu:
                # promote into GPU (vLLM keeps what it just used); host copy stays (inclusive)
                put(gpu, pid, length, t)
        else:
            admit_ok = True
            if admit == "ev":
                g = prefill(length) - host.restore(length)
                admit_ok = p_reuse * g > ovh[0] + ovh[1] * length
            if admit_ok:
                stores += 1
                put(gpu, pid, length, t)
                put(host, pid, length, t)
            else:
                put(gpu, pid, length, t)
        seen.add(pid)
        freq[pid] += 1
        gdsf_gain = max(0.0, prefill(length) - disk.restore(length))
        hval[pid] = infl[0] + freq[pid] * gdsf_gain / (length * KVB)
        rate[pid] = decayed(pid, t) + 1.0
        last_t[pid] = t
    return dict(saved_s=saved, saved_frac=saved / recompute_total, hit_tok=hit_tok / tot_tok, stores=stores)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--host-gb", type=float, default=4)
    ap.add_argument("--disk-gb", type=float, default=64)
    ap.add_argument("--gpu-tokens", type=int, default=100000)
    ap.add_argument("--host-bw", type=float, default=10.9e9)
    ap.add_argument("--disk-bw", type=float, default=0.9e9)
    ap.add_argument("--tau", type=float, default=300.0)
    ap.add_argument("--restore-modes", action="store_true", help="compare blind / aware / queue-aware restore decisions")
    a = ap.parse_args()
    pre, reqs = load(a.trace)
    ws = sum(l for l, _ in pre.values()) * KVB / 1e9
    print(f"{len(reqs)} requests, {len(pre)} prefixes, working set {ws:.1f} GB")
    print(f"{'evict':8s}{'admit':6s}{'saved_frac':>11s}{'hit_tok':>9s}{'stores':>8s}")
    for ev, ad in [("lru", "all"), ("value", "all"), ("gdsf", "all"), ("value", "ev")]:
        r = simulate(pre, reqs, a.host_gb, a.disk_gb, a.gpu_tokens, ev, ad, a.host_bw, a.disk_bw, tau=a.tau)
        print(f"{ev:8s}{ad:6s}{r['saved_frac']:11.3f}{r['hit_tok']:9.3f}{r['stores']:8d}")
    if a.restore_modes:
        print("restore decision (value eviction):  mode          saved_frac   hit_tok")
        for name, dec, qa in [("blind", False, False), ("aware", True, False), ("queue-aware", True, True)]:
            r = simulate(pre, reqs, a.host_gb, a.disk_gb, a.gpu_tokens, "value", "all", a.host_bw, a.disk_bw, tau=a.tau, decline=dec, qaware=qa)
            print(f"                                    {name:12s}{r['saved_frac']:11.3f}{r['hit_tok']:10.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
