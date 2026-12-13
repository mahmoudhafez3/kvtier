"""Measured (not datasheet) GPU-side bandwidths and FP16 GEMM throughput. Writes a CSV.

Rows: test, size_bytes, gbps_median, gbps_p10, gbps_p90, reps. For the copy tests GB/s is bytes moved per
second as the application sees it (D2D counts read + write = 2 x bytes, like STREAM copy). Run it twice under
`numactl --cpunodebind=N --membind=M` to expose NUMA-local vs NUMA-remote pinned-memory bandwidth.
"""
import argparse
import csv
import statistics
import sys
import time

import torch

SIZES = [1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20, 1 << 30]


def timed(fn, reps, warm=3):
    """Per-call seconds measured with CUDA events (synchronised)."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e) / 1e3)
    return out


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    rows = []

    def add(test, size, secs, scale=1.0, unit=1e9):
        rates = [scale * size / s / unit for s in secs]
        rows.append([a.tag, test, size, round(statistics.median(rates), 3), round(q(rates, 0.1), 3),
                     round(q(rates, 0.9), 3), len(secs)])
        print(f"{test:14s} {size/2**20:8.0f} MiB  {rows[-1][3]:9.2f}  (p10 {rows[-1][4]:.2f} p90 {rows[-1][5]:.2f})", flush=True)

    for n in SIZES:
        g1 = torch.empty(n, dtype=torch.uint8, device=dev)
        g2 = torch.empty(n, dtype=torch.uint8, device=dev)
        g1.fill_(1)
        pin = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        pin.fill_(2)
        pag = torch.empty(n, dtype=torch.uint8)
        pag.fill_(3)
        add("d2d_copy", n, timed(lambda: g2.copy_(g1), a.reps), scale=2.0)           # read + write traffic
        add("h2d_pinned", n, timed(lambda: g1.copy_(pin, non_blocking=True), a.reps))
        add("d2h_pinned", n, timed(lambda: pin.copy_(g1, non_blocking=True), a.reps))
        add("h2d_pageable", n, timed(lambda: g1.copy_(pag), a.reps))
        add("d2h_pageable", n, timed(lambda: pag.copy_(g1), a.reps))
        del g1, g2, pin, pag
        torch.cuda.empty_cache()

    # FP16 tensor-core GEMM and FP32 reference: the measured P_max candidates for the roofline
    for dt, name in ((torch.float16, "gemm_fp16"), (torch.float32, "gemm_fp32")):
        for m in (2048, 4096, 8192):
            x = torch.randn(m, m, device=dev, dtype=dt)
            y = torch.randn(m, m, device=dev, dtype=dt)
            secs = timed(lambda: x @ y, 20)
            add(name, m, secs, scale=2.0 * m ** 3 / m, unit=1e12)  # size field = m; value = TFLOP/s
            del x, y
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "test", "size_bytes_or_m", "median", "p10", "p90", "reps"])
        w.writerows(rows)
    print("device:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
