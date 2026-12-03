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
    ap.add_argument("--min-gain", type=float, default=0.05,
                    help="skip caching/restoring when one hit saves less than this many seconds (fixed connector cost)")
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
               quota_fraction=a.quota, min_gain_s=a.min_gain)
    Path(a.out).write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg))


if __name__ == "__main__":
    main()
