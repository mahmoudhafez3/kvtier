"""Per-request cost of the policy engine itself (pure Python, no GPU): on_request + may_hit + should_restore.

    python bench/engine_overhead.py --out results/tables/engine_overhead.csv
Prompts are 128-12288 tokens; the engine hashes only the first 256 tokens, so cost is independent of prompt length.
"""
import argparse
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kvtier.runtime.engine import EngineConfig, PolicyEngine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="")
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--prefixes", type=int, default=1580)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cfg:
        c = EngineConfig(**json.load(open(a.cfg)))
    else:
        c = EngineConfig(kv_bytes_per_token=28672, prefill_t0=0.0116, prefill_a=4.19e-5, prefill_c=4.33e-8, host_bw=10.9e9,
                         host_lat=0.002, host_capacity_tokens=139508, disk_bw=0.9e9, disk_lat=0.005, tau_s=300.0,
                         overhead_s0=0.00093, overhead_s_per_token=3.1e-6, lookup_bypass=True, link_aware=True)
    e = PolicyEngine(c)
    rnd = random.Random(0)
    lens = [rnd.choice([rnd.randint(128, 512), rnd.randint(4096, 12288)]) for _ in range(a.prefixes)]
    prompts = [[1000 * (i + 1) + k for k in range(L)] for i, L in enumerate(lens)]
    w = [1.0 / (i + 1) for i in range(a.prefixes)]
    picks = rnd.choices(range(a.prefixes), weights=w, k=a.n)
    ts = []
    now = 0.0
    for p in picks:
        now += 0.5
        t0 = time.perf_counter()
        e.may_hit(prompts[p])
        e.on_request(prompts[p], p % 8, now)
        e.should_restore(prompts[p], 0, min(len(prompts[p]), 4096), now)
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    row = dict(n=a.n, mean_us=round(st.mean(ts), 1), p50_us=round(ts[len(ts) // 2], 1), p99_us=round(ts[int(.99 * len(ts))], 1),
               max_us=round(ts[-1], 1))
    print(row)
    if a.out:
        Path(a.out).write_text(",".join(row) + "\n" + ",".join(str(v) for v in row.values()) + "\n")


if __name__ == "__main__":
    main()
