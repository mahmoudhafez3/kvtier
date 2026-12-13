"""Measure prefill (TTFT of a fresh prompt) versus prompt length, and decode time per token.

Prefix caching is OFF here, so every request is a full prefill. One CSV row per repetition:
model, kind, length, rep, seconds. `kind` is "prefill" (max_tokens=1) or "decode33" (33 new tokens at length 1024;
per-token decode time = (decode33 - prefill at 1024) / 32). These timings calibrate PrefillModel (cost model) and
give the measured points for the kernel roofline. Latency is end to end for one request (single request in flight).
"""
import argparse
import csv
import random
import sys
import time

LENGTHS = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=16384 + 256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--graphs", action="store_true")
    a = ap.parse_args()

    import vllm
    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, revision=a.revision, dtype="float16", seed=0, gpu_memory_utilization=0.7,
              max_model_len=a.max_len, enable_prefix_caching=False, enforce_eager=not a.graphs)
    rng = random.Random(1)

    def fresh(n):  # unique random token ids: no accidental sharing between requests
        return {"prompt_token_ids": [rng.randrange(1000, 50000) for _ in range(n)]}

    one, many = SamplingParams(temperature=0.0, max_tokens=1), SamplingParams(temperature=0.0, max_tokens=33, ignore_eos=True)
    llm.generate([fresh(512)], one)                       # warm-up: kernels, allocator, autotune
    llm.generate([fresh(4096)], one)
    rows = []
    for n in LENGTHS:
        if n + 40 > a.max_len:
            continue
        for rep in range(a.reps):
            t0 = time.perf_counter()
            llm.generate([fresh(n)], one)
            rows.append([a.model, "prefill", n, rep, round(time.perf_counter() - t0, 5)])
        print(f"prefill {n:6d}: {sorted(r[4] for r in rows if r[2] == n and r[1] == 'prefill')}", flush=True)
    for rep in range(a.reps):
        t0 = time.perf_counter()
        llm.generate([fresh(1024)], many)
        rows.append([a.model, "decode33", 1024, rep, round(time.perf_counter() - t0, 5)])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "kind", "length", "rep", "seconds"])
        w.writerows(rows)
    print("vllm", vllm.__version__, "graphs" if a.graphs else "eager", "wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
