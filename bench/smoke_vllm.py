"""Milestone 0/1 smoke test: does vLLM serve the model on this GPU, and does prefix caching change latency?

Sends one long prompt (cold), then the same prefix with different suffixes (warm), prints one RESULT line.
Latency of a max_tokens=1 call is used as a TTFT proxy here (the real harness records per-request TTFT).
"""
import argparse
import json
import random
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    ap.add_argument("--prefix-len", type=int, default=8192)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--graphs", action="store_true", help="allow CUDA graphs / compile (default: eager, fewer failure modes)")
    a = ap.parse_args()

    import vllm
    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, revision=a.revision, dtype="float16", seed=0, gpu_memory_utilization=0.6,
              max_model_len=a.prefix_len + 512, enable_prefix_caching=not a.no_prefix_cache,
              enforce_eager=not a.graphs)
    rng = random.Random(0)
    prefix = [rng.randrange(1000, 50000) for _ in range(a.prefix_len)]

    def prompt(k: int):
        sfx = [rng.randrange(1000, 50000) for _ in range(48)]
        return {"prompt_token_ids": prefix[:a.prefix_len - 1] + [k + 100] + sfx}

    sp = SamplingParams(temperature=0.0, max_tokens=1)
    llm.generate([{"prompt_token_ids": [1000 + i for i in range(64)]}], sp)  # warm-up (kernels, allocator)
    times = []
    for k in range(4):  # k = 0 cold prefix; k >= 1 same prefix (hit when caching is on)
        t0 = time.perf_counter()
        llm.generate([prompt(0 if k == 0 else 1)], sp)
        times.append(time.perf_counter() - t0)
    print("RESULT " + json.dumps({"vllm": vllm.__version__, "prefix_cache": not a.no_prefix_cache,
                                  "prefix_len": a.prefix_len, "latency_s": [round(t, 4) for t in times],
                                  "cold_over_warm": round(times[0] / min(times[1:]), 2)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
