"""Kernel roofline and tier roofline from the committed calibration data (data/calibration/*).

    python scripts/make_roofline.py            # writes results/figures/roofline.{pdf,png}, results/tables/tier_roofline.csv

Tier roofline (instructor's form  P = min(P_max, I * b_S)):
  P_max  achieved prefill FLOP/s (best measured over the prefill sweep, analytical FLOPs / measured time)
  I      FLOP saved per KV byte restored = prefill_flops(P) / kv_bytes(P)       (grows with prefix length P)
  b_S    achieved bandwidth of storage tier S; ridge(S) = P_max / b_S.  A tier pays (bandwidth-wise) when I > ridge.
Break-even length adds each tier's fixed latency: smallest P with T_prefill(P) > latency + P*bytes_per_token/b_S.
Tier bandwidths are MEASURED (pinned H2D, local ext4 O_DIRECT, network FS); "NVMe-class" is an emulated, labelled what-if.
"""
from __future__ import annotations

import csv
import math
import os
import statistics as st
import sys
from collections import defaultdict

import numpy as np
from style import AQUA, BLUE, ORANGE, TEXT, VIOLET, plt, save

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
    return max(v) / 1e3  # GB/s, best configuration with <= 4 threads (a restore is a few streams; 32-thread network FS numbers are server-cache upper bounds)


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
                  "network FS": (disk_bw("dpc"), 0.005), "NVMe-class (emulated)": (3.5, 0.0001)}
    kern = read("kernel_micro.csv")
    peak_gemm = max(float(r["TFLOPs"]) for r in kern if r["kernel"] == "gemm_mlp_up")

    fig, (ka, ta, tb) = plt.subplots(1, 3, figsize=(TEXT, 1.9))
    # (a) kernel roofline
    ai = np.logspace(-0.5, 4, 200)
    ka.loglog(ai, np.minimum(peak_gemm, ai * HBM_GBPS / 1e3), "k-", lw=1.0)
    for k, m, c, label in [("gemm_mlp_up", "o", BLUE, "MLP matmul"), ("sdpa_efficient", "s", ORANGE, "attention (SDPA)"),
                           ("sdpa_math", "^", AQUA, "attention (math)"), ("decode_gemv", "D", VIOLET, "decode GEMV")]:
        pts = [(float(r["TFLOPs"]) * 1e3 / float(r["GBs"]), float(r["TFLOPs"])) for r in kern if r["kernel"] == k]
        ka.scatter(*zip(*pts), marker=m, s=14, color=c, label=label)
    ka.text(9, 9, f"{HBM_GBPS:.0f} GB/s", rotation=33, fontsize=6.5)
    ka.text(250, peak_gemm * 1.3, f"{peak_gemm:.0f} TFLOP/s", fontsize=6.5)
    ka.set_ylim(0.2, 2000)
    ka.set_xlabel("FLOP per byte of HBM traffic")
    ka.set_ylabel("TFLOP/s")
    ka.set_title("(a) kernel roofline")
    ka.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1, fontsize=6)

    # (b) tier roofline, (c) recompute against restore
    rows, models = [], [(QWEN2_5_1_5B, "prefill_qwen2.5-1.5b.csv", "Qwen2.5"), (QWEN1_5_1_8B, "prefill_qwen1.5-1.8b.csv", "Qwen1.5")]
    colors = dict(zip(tiers_gbps, [BLUE, ORANGE, AQUA, VIOLET]))
    short = dict(zip(tiers_gbps, ["host RAM", "local disk", "network FS", "NVMe (emul.)"]))
    lines = dict(zip(tiers_gbps, ["-", "--", "-.", ":"]))
    crossover = {(r["model"][:7], r["tier"]): float(r["measured_crossover_tokens"])
                 for r in csv.DictReader(open(os.path.join(TAB, "tier_sweep_crossover.csv")))}
    for mi, (mf, pcsv, model) in enumerate(models):
        rl = Roofline(mf)
        xs, ts = prefill_points(pcsv)
        pm = PrefillModel.fit(xs, ts)
        achieved = [rl.prefill_flops(x) / t for x, t in zip(xs, ts)]
        pmax = max(achieved)
        ivals = np.logspace(2, 6, 300)
        for name, (gbps, lat) in tiers_gbps.items():
            tier = Tier(name, gbps * 1e9, lat, math.inf)
            if mi == 0:
                ta.loglog(ivals, np.minimum(pmax, ivals * gbps * 1e9) / 1e12, color=colors[name], ls=lines[name],
                          label=f"{short[name]}, {gbps:.2g} GB/s")
            be = breakeven_tokens(pm, tier, mf.kv_bytes_per_token)
            be50 = breakeven_tokens(pm, Tier(name, gbps * 1e9, lat + 0.05, math.inf), mf.kv_bytes_per_token)  # saves >= 50 ms
            rows.append(dict(model=mf.name, tier=name, bandwidth_GBps=round(gbps, 2), latency_ms=lat * 1e3,
                             kv_bytes_per_token=mf.kv_bytes_per_token, Pmax_TFLOPs=round(pmax / 1e12, 2),
                             ridge_flop_per_byte=round(rl.ridge(pmax, tier), 1),
                             intensity_at_8k=round(rl.intensity(8192), 1),
                             pays_at_8k_bandwidth_only=rl.pays_in_bandwidth(8192, pmax, tier),
                             breakeven_tokens=("never" if math.isinf(be) else round(be)),
                             breakeven_50ms_tokens=("never" if math.isinf(be50) else round(be50))))
        ta.scatter([rl.intensity(x) for x in xs], [a / 1e12 for a in achieved], marker="ox"[mi], s=11, color="k",
                   label=f"{model} prefill")
        tb.plot(xs, ts, color="k", ls="-" if mi == 0 else "--", label="recompute" if mi == 0 else None)
        for name, key, color in [("local disk (ext4)", "disk", ORANGE), ("pinned host RAM (PCIe)", "cpu", BLUE)]:
            gbps, lat = tiers_gbps[name]
            tb.plot(xs, [lat + x * mf.kv_bytes_per_token / (gbps * 1e9) for x in xs], color=color,
                    ls="-" if mi == 0 else "--", label=f"restore, {short[name]}" if mi == 0 else None)
            # measured: restoring through LMCache first beats recomputing at this length
            p = crossover[(model, key)]
            tb.plot([p], [float(np.interp(p, xs, ts))], marker="o" if mi == 0 else "x", color=color, ms=5, ls="none")
    ta.set_ylim(0.001, 100)
    ta.set_xlabel("FLOP saved per KV byte restored")
    ta.set_title("(b) tier roofline")
    ta.legend(loc="lower right", fontsize=6, labelspacing=0.2)
    tb.set_xscale("log")
    tb.set_yscale("log")
    tb.set_ylim(1e-3, 3e3)
    tb.set_xlabel("prefix length (tokens)")
    tb.set_ylabel("seconds")
    tb.set_title("(c) recompute against restore")
    tb.plot([], [], color="0.5", ls="-", label="solid: Qwen2.5")
    tb.plot([], [], color="0.5", ls="--", label="dashed: Qwen1.5")
    tb.legend(loc="upper left", fontsize=6, labelspacing=0.2)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, "roofline")
    with open(os.path.join(TAB, "tier_roofline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
