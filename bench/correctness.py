"""Correctness: a prefix restored from an LMCache tier must give the same answer as a full recompute.

For each prefix length, the same prompt is submitted (1) cold -> full prefill, KV stored; (2) again -> KV restored from the
tier (vLLM's own prefix cache is OFF, so any hit comes from LMCache). Compared at batch size 1, greedy decoding:
  * generated token ids must be identical (exact),
  * top-5 logprob of every generated position: max |delta| reported (FP16 kernels; restored KV is bit-identical, so the
    expected difference is only the different attention split between cached and new tokens).
Writes one CSV row per (tier, prefix_len) and prints a RESULT line. Exit code 1 if any token sequence differs.
"""
import argparse, csv, json, os, random, sys, time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu", "disk", "none"], default="cpu")
    ap.add_argument("--max-batched", type=int, default=0, help="vLLM max_num_batched_tokens (0 = default); controls prefill chunking")
    ap.add_argument("--dump", default="", help="write generated tokens and top-5 logprobs of both runs to this JSON file")
    ap.add_argument("--lengths", type=int, nargs="*", default=[512, 1024, 4096, 8192, 12288])
    ap.add_argument("--new-tokens", type=int, default=24)
    ap.add_argument("--out", required=True)
    ap.add_argument("--disk-path", default="/tmp/kv_correct_disk")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    a = ap.parse_args()
    os.environ.update(LMCACHE_CHUNK_SIZE="256", LMCACHE_LOCAL_CPU="True", PYTHONHASHSEED="0",
                      LMCACHE_MAX_LOCAL_CPU_SIZE="8" if a.mode == "cpu" else "1")
    if a.mode == "disk":
        os.makedirs(a.disk_path, exist_ok=True)
        os.environ.update(LMCACHE_LOCAL_DISK="file://" + a.disk_path, LMCACHE_MAX_LOCAL_DISK_SIZE="32")
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    kw = dict(kv_transfer_config=KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")) if a.mode != "none" else {}
    if a.max_batched:
        kw["max_num_batched_tokens"] = a.max_batched
    llm = LLM(model=a.model, revision=a.revision, dtype="float16", seed=0, gpu_memory_utilization=0.6,
              max_model_len=max(a.lengths) + 256, enable_prefix_caching=False, enforce_eager=True, **kw)
    sp = SamplingParams(temperature=0.0, max_tokens=a.new_tokens, logprobs=5, ignore_eos=True)
    rng, rows, bad, dump = random.Random(7), [], 0, {}

    def run(toks):
        t0 = time.perf_counter()
        o = llm.generate([{"prompt_token_ids": toks}], sp, use_tqdm=False)[0].outputs[0]
        lp = [{k: v.logprob for k, v in d.items()} for d in o.logprobs]
        return list(o.token_ids), lp, time.perf_counter() - t0

    run([1000 + i for i in range(64)])
    for n in a.lengths:
        toks = [rng.randrange(1000, 50000) for _ in range(n)]
        t1, l1, s1 = run(toks)
        time.sleep(2.0)                      # let the asynchronous store finish (disk: files are written)
        t2, l2, s2 = run(toks)
        same = t1 == t2
        dmax = max((abs(l1[i][t] - l2[i][t]) for i in range(min(len(l1), len(l2))) for t in l1[i] if t in l2[i]), default=float("nan"))
        bad += 0 if same else 1
        dump[str(n)] = dict(run1=dict(tokens=t1, logprobs=l1), run2=dict(tokens=t2, logprobs=l2))
        rows.append(dict(tier=a.mode, prefix_len=n, tokens_identical=int(same), max_abs_logprob_delta=round(dmax, 6),
                         cold_s=round(s1, 4), restored_s=round(s2, 4)))
        print(rows[-1], flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    if a.dump:
        json.dump(dump, open(a.dump, "w"))
    print("RESULT " + json.dumps(dict(tier=a.mode, all_tokens_identical=bad == 0, worst_logprob_delta=max(r["max_abs_logprob_delta"] for r in rows))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
