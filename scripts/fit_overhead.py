"""Fit overhead(P) = s0 + s1*P from bench/overhead_micro.py output (connector 'lmcache' minus connector 'none').

    python scripts/fit_overhead.py raw1.csv [raw2.csv ...] --out data/calibration/store_overhead.csv
Writes the pooled raw rows plus a header-commented fit; make_policy_cfg.py reads the same file.
"""
import argparse, csv, statistics as st, sys
from collections import defaultdict

import numpy as np


def fit(rows):
    d = defaultdict(lambda: defaultdict(list))
    for r in rows:
        d[r["connector"]][int(r["length"])].append(float(r["seconds"]))
    lens = sorted(set(d["lmcache"]) & set(d["none"]))
    P = np.array(lens, float)
    delta = np.array([st.median(d["lmcache"][n]) - st.median(d["none"][n]) for n in lens])
    A = np.stack([np.ones_like(P), P], axis=1)
    s0, s1 = np.linalg.lstsq(A, delta, rcond=None)[0]
    return lens, delta, max(0.0, float(s0)), max(0.0, float(s1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for f in a.raw for r in csv.DictReader(open(f))]
    lens, delta, s0, s1 = fit(rows)
    for n, dl in zip(lens, delta):
        print(f"P={n:5d}  overhead {dl*1e3:7.2f} ms   fit {1e3*(s0+s1*n):7.2f} ms")
    print(f"s0={s0:.5f} s  s1={s1:.3e} s/token")
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["connector", "length", "rep", "seconds"])
        w.writerows([[r["connector"], r["length"], r["rep"], r["seconds"]] for r in rows])
    return 0


if __name__ == "__main__":
    sys.exit(main())
