"""Measured restore-vs-recompute per tier and prefix length (validates the tier roofline directly).

For each prefix length P: a cold request (full prefill, KV stored) and then a request that restores the same prefix from the
chosen tier, at batch size 1 with max_tokens=1. For the disk tier the host copy is first evicted by sending filler prompts
(small CPU staging buffer), so the restore really reads the disk (O_DIRECT in LMCache, plus the page-cache dropper).
The number of restored tokens (num_cached_tokens) is recorded, so a failed restore is visible. One CSV row per repetition.
"""
import argparse, csv, math, os, random, sys, time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--kv-bytes-per-token", type=int, required=True)
    ap.add_argument("--tier", choices=["cpu", "disk"], required=True)
    ap.add_argument("--lengths", type=int, nargs="*", default=[256, 512, 1024, 2048, 3072, 4096, 6144])
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=7168)
    ap.add_argument("--disk-path", default="/tmp/kv_tier_sweep")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cpu_gb = 1.0 if a.tier == "disk" else 12.0
    os.environ.update(LMCACHE_CHUNK_SIZE="256", LMCACHE_LOCAL_CPU="True", PYTHONHASHSEED="0",
                      LMCACHE_MAX_LOCAL_CPU_SIZE=str(cpu_gb))
    if a.tier == "disk":
        os.makedirs(a.disk_path, exist_ok=True)
        os.environ.update(LMCACHE_LOCAL_DISK="file://" + a.disk_path, LMCACHE_MAX_LOCAL_DISK_SIZE="48")
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    llm = LLM(model=a.model, revision=a.revision, dtype="float16", seed=0, gpu_memory_utilization=0.7, max_model_len=a.max_len,
              enable_prefix_caching=False, enforce_eager=True,
              kv_transfer_config=KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both"))
    if a.tier == "disk":
        sys.path.insert(0, os.path.dirname(__file__))
        import threading
        from replay import start_cache_dropper
        start_cache_dropper(a.disk_path, threading.Event())
    sp = SamplingParams(temperature=0.0, max_tokens=1)
    rng = random.Random(5)

    def run(toks):
        t0 = time.perf_counter()
        o = llm.generate([{"prompt_token_ids": toks}], sp, use_tqdm=False)[0]
        return time.perf_counter() - t0, (o.num_cached_tokens or 0)

    def uniq(n):
        return [rng.randrange(1000, 50000) for _ in range(n)]
    run(uniq(256)); run(uniq(2048))
    filler_n = math.ceil(1.6 * cpu_gb * 1e9 / (1024 * a.kv_bytes_per_token))
    rows = []
    for rep in range(a.reps):
        for n in a.lengths:
            toks = uniq(n)
            cold, _ = run(toks)
            time.sleep(2.0)
            if a.tier == "disk":                      # push the host copy out so the restore reads the disk
                for _ in range(filler_n):
                    run(uniq(1024))
                time.sleep(3.0)
            rest, cached = run(toks)
            rows.append([a.model.split("/")[-1], a.tier, n, rep, round(cold, 5), round(rest, 5), cached])
            print(rows[-1], flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "tier", "length", "rep", "cold_s", "restore_s", "cached_tokens"]); w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
