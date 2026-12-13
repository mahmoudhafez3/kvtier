"""Kernel-level measurements for the kernel roofline (no profiler counters are available to normal users here).

For each kernel we report achieved TFLOP/s and GB/s from analytical FLOP/byte counts and CUDA-event timing:
  * dense GEMM (Qwen2.5-1.5B MLP up-projection shape) for several token counts M  -> compute-side ceiling
  * causal attention via torch SDPA (efficient and math backends), heads=12, head_dim=128  -> attention ceiling
  * batch-1 decode GEMV (weight streaming)  -> HBM-side behaviour of decode
"""
import argparse
import csv
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def bench(fn, reps=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) / 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, rows = "cuda", []

    def add(kernel, shape, secs, flops, nbytes):
        rows.append([kernel, shape, round(secs * 1e3, 4), round(flops / secs / 1e12, 3), round(nbytes / secs / 1e9, 1)])
        print(f"{kernel:14s} {shape:26s} {secs*1e3:9.3f} ms  {flops/secs/1e12:8.2f} TFLOP/s  {nbytes/secs/1e9:8.1f} GB/s", flush=True)

    K, N = 1536, 8960
    w = torch.randn(K, N, device=dev, dtype=torch.float16)
    for M in (16, 128, 512, 2048, 8192, 16384):
        x = torch.randn(M, K, device=dev, dtype=torch.float16)
        t = bench(lambda: x @ w)
        add("gemm_mlp_up", f"M={M} K={K} N={N}", t, 2.0 * M * K * N, 2.0 * (M * K + K * N + M * N))
    H, D = 12, 128
    for P in (512, 2048, 4096, 8192):
        q, k, v = (torch.randn(1, H, P, D, device=dev, dtype=torch.float16) for _ in range(3))
        flops = 2.0 * H * D * P * P                 # causal: QK^T and AV each H*D*P^2 FLOPs (half of the full square)
        nbytes = 4.0 * H * P * D * 2                # read q,k,v and write o once
        for name, be in (("sdpa_efficient", SDPBackend.EFFICIENT_ATTENTION), ("sdpa_math", SDPBackend.MATH)):
            try:
                with sdpa_kernel(be):
                    t = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), reps=10, warm=3)
                add(name, f"P={P} H={H} D={D}", t, flops, nbytes)
            except Exception as ex:  # backend unavailable for this shape/arch
                print(f"{name} P={P}: unavailable ({type(ex).__name__}: {str(ex)[:80]})", flush=True)
    x1 = torch.randn(1, K, device=dev, dtype=torch.float16)
    t = bench(lambda: x1 @ w, reps=50)
    add("decode_gemv", f"M=1 K={K} N={N}", t, 2.0 * K * N, 2.0 * K * N)  # streams the weight matrix once
    with open(a.out, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["kernel", "shape", "ms", "TFLOPs", "GBs"])
        cw.writerows(rows)
    print("device", torch.cuda.get_device_name(0), "torch", torch.__version__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
