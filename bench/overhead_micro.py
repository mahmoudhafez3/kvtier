"""Store-path overhead of the LMCache connector, measured without any workload trace.

Every request is a unique random prompt (always a miss; with the connector on it is also stored). At batch size 1 and
max_tokens=1 we time the request for prompt lengths P, with the connector OFF (reference) and ON (CPU tier). The median
difference is overhead(P), fitted as s0 + s1*P by scripts/fit_overhead.py and used by the policy's admission rule.
Requests are spaced by --gap seconds so that asynchronous stores finish between requests, as at moderate load.
"""
import argparse, csv, os, random, sys, time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--connector", choices=["none", "lmcache", "lmcache_nosave"], required=True)
    ap.add_argument("--lengths", type=int, nargs="*", default=[128, 256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--gap", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    a = ap.parse_args()
    kw = {}
    if a.connector.startswith("lmcache"):
        os.environ.update(LMCACHE_CHUNK_SIZE="256", LMCACHE_LOCAL_CPU="True", LMCACHE_MAX_LOCAL_CPU_SIZE="24", PYTHONHASHSEED="0")
        from vllm.config import KVTransferConfig
        kw["kv_transfer_config"] = KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, revision=a.revision, dtype="float16", seed=0, gpu_memory_utilization=0.6,
              max_model_len=max(a.lengths) + 64, enable_prefix_caching=False, enforce_eager=True, **kw)
    extra = {"kv_transfer_params": {"lmcache.skip_save": True}} if a.connector == "lmcache_nosave" else None   # lookup only
    sp = SamplingParams(temperature=0.0, max_tokens=1, extra_args=extra)
    rng = random.Random(11)
    for n in (256, 2048):   # warm-up
        llm.generate([{"prompt_token_ids": [rng.randrange(1000, 50000) for _ in range(n)]}], sp, use_tqdm=False)
    rows = []
    for rep in range(a.reps):
        for n in a.lengths:
            toks = [rng.randrange(1000, 50000) for _ in range(n)]
            t0 = time.perf_counter()
            llm.generate([{"prompt_token_ids": toks}], sp, use_tqdm=False)
            rows.append([a.connector, n, rep, round(time.perf_counter() - t0, 5)])
            time.sleep(a.gap)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["connector", "length", "rep", "seconds"]); w.writerows(rows)
    print("done", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
