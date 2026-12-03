"""Kernel roofline and tier roofline from the committed calibration data (data/calibration/*).

    python scripts/make_roofline.py            # writes results/figures/{kernel,tier}_roofline.png, results/tables/*.csv

Tier roofline (instructor's form  P = min(P_max, I * b_S)):
  P_max  achieved prefill FLOP/s (best measured over the prefill sweep, analytical FLOPs / measured time)
  I      FLOP saved per KV byte restored = prefill_flops(P) / kv_bytes(P)       (grows with prefix length P)
  b_S    achieved bandwidth of storage tier S; ridge(S) = P_max / b_S.  A tier pays (bandwidth-wise) when I > ridge.
Break-even length adds each tier's fixed latency: smallest P with T_prefill(P) > latency + P*bytes_per_token/b_S.
Tier bandwidths are MEASURED (pinned H2D, local ext4 O_DIRECT, /dpc); "NVMe-class" is an emulated, labelled what-if.
"""
from __future__ import annotations

import csv
import math
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from kvtier.models import QWEN1_5_1_8B, QWEN2_5_1_5B  # noqa: E402
from kvtier.policy.costmodel import PrefillModel, Roofline, Tier, breakeven_tokens  # noqa: E402

CAL = os.path.join(ROOT, "data", "calibration")
FIG, TAB = os.path.join(ROOT, "results", "figures"), os.path.join(ROOT, "results", "tables")
HBM_GBPS = 779.0  # measured D2D copy


def read(path):
    return list(csv.DictReader(open(os.path.join(CAL, path))))


def disk_bw(label):
    v = [float(r["MB_per_s"]) for r in read("disk.csv") if r["label"] == label and r["mode"] == "seqread" and int(r["threads"]) <= 4]
    return max(v) / 1e3  # GB/s, best configuration with <= 4 threads (a restore is a few streams; 32-thread /dpc numbers are server-cache upper bounds)


def prefill_points(path):
    d = defaultdict(list)
    for r in read(path):
        if r["kind"] == "prefill":
            d[int(r["length"])].append(float(r["seconds"]))
    xs = sorted(d)
    return xs, [st.median(d[x]) for x in xs]


def main() -> int:
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    h2d = max(float(r["median"]) for r in read("gpu_numa_local.csv") if r["test"] == "h2d_pinned")
    tiers_gbps = {"pinned host RAM (PCIe)": (h2d, 0.002), "local disk (ext4)": (disk_bw("local_ext4"), 0.005),
                  "/dpc (network FS)": (disk_bw("dpc"), 0.005), "NVMe-class (emulated)": (3.5, 0.0001)}
    kern = read("kernel_micro.csv")
    peak_gemm = max(float(r["TFLOPs"]) for r in kern if r["kernel"] == "gemm_mlp_up")

    # ---------------- kernel roofline ----------------
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ai = np.logspace(-0.5, 4, 200)
    ax.loglog(ai, np.minimum(peak_gemm, ai * HBM_GBPS / 1e3), "k-", lw=1.4, label=f"roof: {peak_gemm:.0f} TFLOP/s, {HBM_GBPS:.0f} GB/s HBM")
    marks = {"gemm_mlp_up": "o", "sdpa_efficient": "s", "sdpa_math": "^", "decode_gemv": "D"}
    for k, m in marks.items():
        pts = [(float(r["TFLOPs"]) * 1e3 / float(r["GBs"]), float(r["TFLOPs"])) for r in kern if r["kernel"] == k]
        if pts:
            ax.scatter(*zip(*pts), marker=m, s=22, label=k)
    ax.set_xlabel("arithmetic intensity (FLOP/byte of HBM traffic)")
    ax.set_ylabel("achieved TFLOP/s")
    ax.set_title("Kernel roofline, V100-PCIe-32GB (measured)", fontsize=9)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "kernel_roofline.png"), dpi=200)
    plt.close(fig)

    # ---------------- tier roofline + break-even ----------------
    rows, models = [], [(QWEN2_5_1_5B, "prefill_qwen2.5-1.5b.csv"), (QWEN1_5_1_8B, "prefill_qwen1.5-1.8b.csv")]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3))
    cols = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for mi, (mf, pcsv) in enumerate(models):
        rl = Roofline(mf)
        xs, ts = prefill_points(pcsv)
        pm = PrefillModel.fit(xs, ts)
        achieved = [rl.prefill_flops(x) / t for x, t in zip(xs, ts)]
        pmax = max(achieved)
        ax = axs[0]
        ivals = np.logspace(2, 6, 300)
        for ci, (name, (gbps, lat)) in enumerate(tiers_gbps.items()):
            tier = Tier(name, gbps * 1e9, lat, math.inf)
            if mi == 0:
                ax.loglog(ivals, np.minimum(pmax, ivals * gbps * 1e9) / 1e12, color=cols[ci], lw=1.2, label=f"{name} {gbps:.2g} GB/s")
            be = breakeven_tokens(pm, tier, mf.kv_bytes_per_token)
            be50 = breakeven_tokens(pm, Tier(name, gbps * 1e9, lat + 0.05, math.inf), mf.kv_bytes_per_token)  # saves >= 50 ms
            ridge = rl.ridge(pmax, tier)
            rows.append(dict(model=mf.name, tier=name, bandwidth_GBps=round(gbps, 2), latency_ms=lat * 1e3,
                             kv_bytes_per_token=mf.kv_bytes_per_token, Pmax_TFLOPs=round(pmax / 1e12, 2),
                             ridge_flop_per_byte=round(ridge, 1),
                             intensity_at_8k=round(rl.intensity(8192), 1),
                             pays_at_8k_bandwidth_only=rl.pays_in_bandwidth(8192, pmax, tier),
                             breakeven_tokens=("never" if math.isinf(be) else round(be)),
                             breakeven_50ms_tokens=("never" if math.isinf(be50) else round(be50))))
            axs[1].plot(xs, [max(1e-4, lat + x * mf.kv_bytes_per_token / (gbps * 1e9)) for x in xs],
                        color=cols[ci], ls="-" if mi == 0 else "--", lw=1.0)
        axs[1].plot(xs, ts, "k-" if mi == 0 else "k--", lw=1.6)
        # measured points of this model on the intensity axis
        ax.scatter([rl.intensity(x) for x in xs], [a / 1e12 for a in achieved], marker="ox"[mi], s=16, color="k",
                   label=f"{mf.name}: measured prefill")
    axs[0].set_xlabel("I = prefill FLOP saved per KV byte restored")
    axs[0].set_ylabel("P = min(P_max, I·b_S)  [TFLOP/s]")
    axs[0].set_title("Tier roofline (points: P_max at each prefix length)", fontsize=7)
    axs[0].legend(fontsize=5.5)
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("prefix length (tokens)")
    axs[1].set_ylabel("seconds")
    axs[1].set_title("Recompute (black) vs restore (solid Qwen2.5, dashed Qwen1.5)", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "tier_roofline.png"), dpi=200)
    plt.close(fig)
    with open(os.path.join(TAB, "tier_roofline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
