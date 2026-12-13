"""Write the policy-engine JSON from MEASURED numbers (prefill fit, restore bandwidths).

Prefill: quadratic fit to the median prefill timings of the calibration sweep (bench/prefill_sweep.py).
Restore: effective throughput of LMCache's host tier and local-disk tier as measured through LMCache itself (retrieval
log lines, `scripts/restore_stats.py`), plus a small fixed latency. Defaults below come from the smoke runs.
"""
import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kvtier.models import MODELS  # noqa: E402
from kvtier.policy.costmodel import PrefillModel  # noqa: E402


def overhead_fit(path):
    if not Path(path).exists():
        return {}
    sys.path.insert(0, str(Path(__file__).parent))
    from fit_overhead import fit
    _, _, s0, s1 = fit(list(csv.DictReader(open(path))))
    return dict(overhead_s0=s0, overhead_s_per_token=s1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill-csv", required=True)
    ap.add_argument("--model", default="qwen2.5-1.5b-instruct")
    ap.add_argument("--cpu-gb", type=float, required=True)
    ap.add_argument("--host-gbps", type=float, default=10.9)
    ap.add_argument("--host-lat-s", type=float, default=0.002)
    ap.add_argument("--disk-gbps", type=float, default=0.9)
    ap.add_argument("--disk-lat-s", type=float, default=0.005)
    ap.add_argument("--no-disk", action="store_true")
    ap.add_argument("--tau", type=float, default=300.0)
    ap.add_argument("--quota", type=float, default=0.0)
    ap.add_argument("--min-gain", type=float, default=0.0, help="decline a restore that saves less than this many seconds")
    ap.add_argument("--overhead-csv", default="data/calibration/store_overhead.csv",
                    help="bench/overhead_micro.py data; its fit s0+s1*P drives expected-value admission (missing file = no gate)")
    ap.add_argument("--v1", action="store_true", help="disable lookup bypass, link-aware restore and tail-first (original policy)")
    ap.add_argument("--no-bypass", action="store_true")
    ap.add_argument("--no-link-aware", action="store_true")
    ap.add_argument("--no-tail-first", action="store_true")
    ap.add_argument("--disk-gb", type=float, default=0.0, help="admit against host + this much disk (default: host tier alone)")
    ap.add_argument("--no-admission", action="store_true", help="ablation: store every prefix")
    ap.add_argument("--no-restore-check", action="store_true", help="ablation: restore every hit")
    ap.add_argument("--lru-eviction", action="store_true", help="ablation: LMCache keeps its LRU eviction")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = defaultdict(list)
    for r in csv.DictReader(open(a.prefill_csv)):
        if r["kind"] == "prefill":
            d[int(r["length"])].append(float(r["seconds"]))
    xs = sorted(d)
    pm = PrefillModel.fit(xs, [st.median(d[x]) for x in xs])
    kv = MODELS[a.model].kv_bytes_per_token
    cfg = dict(kv_bytes_per_token=kv, prefill_t0=pm.t0, prefill_a=pm.a, prefill_c=pm.c, host_bw=a.host_gbps * 1e9,
               host_lat=a.host_lat_s, host_capacity_tokens=int(a.cpu_gb * 1e9 / kv),
               disk_bw=0.0 if a.no_disk else a.disk_gbps * 1e9, disk_lat=a.disk_lat_s, tau_s=a.tau,
               quota_fraction=a.quota, min_gain_s=a.min_gain,
               lookup_bypass=not (a.v1 or a.no_bypass), link_aware=not (a.v1 or a.no_link_aware),
               tail_first=not (a.v1 or a.no_tail_first),
               admission=not a.no_admission, restore_decision=not a.no_restore_check,
               disk_capacity_tokens=int(a.disk_gb * 1e9 / kv) if not a.no_disk else 0,
               eviction="lru" if a.lru_eviction else "value",
               **overhead_fit(a.overhead_csv))
    Path(a.out).write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg))


if __name__ == "__main__":
    main()
