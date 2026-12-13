"""Calibrate scenario arrival rates from MEASURED prefill timings.

For each scenario trace, the mean no-reuse service time of a request = T_prefill(prompt_len) + n_out x t_decode,
using a piecewise-linear interpolation of the measured median prefill times. The arrival rate that puts the
no-reuse system at target utilisation rho is  rate = rho / mean_service_time  (single-server view; decode batching
makes it slightly conservative). Prints the rate and the factor relative to the scenario's current base rate.
"""
import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kvtier.workload.generate import load_trace  # noqa: E402


def curve(csv_path):
    d = defaultdict(list)
    dec = None
    for r in csv.DictReader(open(csv_path)):
        if r["kind"] == "prefill":
            d[int(r["length"])].append(float(r["seconds"]))
        else:
            dec = st.median(float(x) for x in [r["seconds"]]) if dec is None else dec
    xs = sorted(d)
    ys = [st.median(d[x]) for x in xs]
    decs = [float(r["seconds"]) for r in csv.DictReader(open(csv_path)) if r["kind"] == "decode33"]
    t_dec = (st.median(decs) - np.interp(1024, xs, ys)) / 32
    return xs, ys, t_dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill-csv", required=True)
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--rho", type=float, default=0.6)
    a = ap.parse_args()
    xs, ys, t_dec = curve(a.prefill_csv)
    print(f"decode {t_dec*1e3:.1f} ms/token; prefill(8192)={np.interp(8192, xs, ys):.2f}s")
    for t in a.traces:
        tr = load_trace(t)
        plen = np.array([len(tr.prefix(int(p))) for p in tr.prefix_id]) + tr.suffix_len
        svc = np.interp(plen, xs, ys) + tr.output_len * t_dec
        dur = tr.scenario.duration_s
        cur = tr.n_requests / dur
        mean_svc = float(svc.mean())
        rate = a.rho / mean_svc
        print(f"{Path(t).name:42s} n={tr.n_requests:5d} current={cur:5.2f} rps  mean_service={mean_svc:6.3f}s  "
              f"current_util={cur*mean_svc:5.2f}  rate_for_rho{a.rho}={rate:5.2f} rps  (x{rate/cur:4.2f})")


if __name__ == "__main__":
    main()
