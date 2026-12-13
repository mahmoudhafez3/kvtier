"""Open-loop replay of a generated workload trace against vLLM (optionally with LMCache tiers).

Every request is submitted at its scheduled arrival time (arrival_s x time_scale) whether or not earlier requests
have finished, so queueing delay appears in TTFT exactly as it would for a shared service. TTFT is measured from
the SCHEDULED arrival to the first generated token. One CSV row per request.

Systems (--system):
  noreuse      vLLM prefix caching off (every prompt is fully prefilled)
  gpulru       vLLM automatic prefix caching, GPU KV cache only (LRU over blocks)
  lmcache_cpu  GPU prefix cache + LMCache host-RAM tier
  lmcache_disk GPU prefix cache + LMCache host-RAM staging + LMCache local-disk tier
The GPU KV capacity is set explicitly (--gpu-kv-tokens) so that the working set exceeds it by a known factor.
Generated workload, not a production trace.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import sys
import time

import numpy as np


def load(trace_dir):
    rows = [ln.split(",") for ln in open(os.path.join(trace_dir, "requests.csv"), encoding="utf-8").read().strip().split("\n")[1:]]
    req = [dict(req_id=int(r[0]), arrival=float(r[1]), tenant=int(r[2]), prefix_id=int(r[3]), suffix_len=int(r[4]),
                output_len=int(r[5])) for r in rows]
    pt, po = np.load(os.path.join(trace_dir, "prefix_tokens.npy")), np.load(os.path.join(trace_dir, "prefix_offsets.npy"))
    st, so = np.load(os.path.join(trace_dir, "suffix_tokens.npy")), np.load(os.path.join(trace_dir, "suffix_offsets.npy"))
    return req, pt, po, st, so


def configure_env(a):
    if a.system.startswith(("lmcache", "policy")):
        os.environ["LMCACHE_CHUNK_SIZE"] = str(a.chunk)
        os.environ["LMCACHE_LOCAL_CPU"] = "True"
        os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = str(a.cpu_gb)
        os.environ["PYTHONHASHSEED"] = "0"
        if a.system.startswith("policy"):
            os.environ["LMCACHE_CACHE_POLICY"] = "VALUE"
        if a.system in ("lmcache_disk", "policy_disk"):
            os.makedirs(a.disk_path, exist_ok=True)
            os.environ["LMCACHE_LOCAL_DISK"] = "file://" + a.disk_path
            os.environ["LMCACHE_MAX_LOCAL_DISK_SIZE"] = str(a.disk_gb)
        for kv in a.lmcache_env:
            k, v = kv.split("=", 1)
            os.environ[k] = v


def start_cache_dropper(path, stop):
    """Disk-tier realism: LMCache writes its files through the page cache, and the node has hundreds of GB of RAM, so
    'disk' reads would otherwise be served from memory. This thread fsyncs each finished file and tells the kernel to drop
    its clean pages (posix_fadvise DONTNEED), so a later restore really reads the disk."""
    import threading
    done = {}

    def loop():
        while not stop.is_set():
            try:
                for name in os.listdir(path):
                    fp = os.path.join(path, name)
                    try:
                        st = os.stat(fp)
                        if done.get(fp) == (st.st_size, st.st_mtime_ns) or time.time() - st.st_mtime < 1.0:
                            continue
                        fd = os.open(fp, os.O_RDONLY)
                        try:
                            os.fsync(fd)
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        finally:
                            os.close(fd)
                        done[fp] = (st.st_size, st.st_mtime_ns)
                    except OSError:
                        continue
            except OSError:
                pass
            stop.wait(0.5)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


async def run(a):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM
    req, pt, po, st, so = load(a.trace)
    if a.max_requests:
        req = req[:a.max_requests]
    kw = dict(model=a.model, revision=a.revision, dtype="float16", seed=0, max_model_len=a.max_len,
              gpu_memory_utilization=a.gpu_util, enforce_eager=True,
              enable_prefix_caching=a.system != "noreuse", disable_log_stats=False)
    if a.gpu_kv_tokens:
        kw["num_gpu_blocks_override"] = a.gpu_kv_tokens // 16
    if a.system.startswith("lmcache"):
        from vllm.config import KVTransferConfig
        kw["kv_transfer_config"] = KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")
    elif a.system.startswith("policy"):
        from vllm.config import KVTransferConfig
        kw["kv_transfer_config"] = KVTransferConfig(
            kv_connector="PolicyConnector", kv_role="kv_both", kv_connector_module_path="kvtier.runtime.connector",
            kv_connector_extra_config={"kvtier_cfg": a.policy_cfg})
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kw))
    import threading
    stop_drop = threading.Event()
    if a.system in ("lmcache_disk", "policy_disk") and not a.keep_page_cache:
        start_cache_dropper(a.disk_path, stop_drop)

    def prompt_for(i):
        r = req[i]
        pre = pt[po[r["prefix_id"]]:po[r["prefix_id"] + 1]]
        suf = st[so[r["req_id"]]:so[r["req_id"] + 1]]  # suffix_offsets is indexed by request id
        return [int(x) for x in pre] + [int(x) for x in suf], len(pre)

    # warm-up with unrelated random tokens (kernel/autotune warm-up; keeps the cache content trace-only)
    rng = random.Random(123)
    for n in (256, 2048):
        sp = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True, output_kind=RequestOutputKind.FINAL_ONLY)
        async for _ in engine.generate({"prompt_token_ids": [rng.randrange(1000, 50000) for _ in range(n)]}, sp, f"warm{n}"):
            pass

    results = [None] * len(req)
    t0 = time.perf_counter()

    async def one(i):
        r = req[i]
        due = r["arrival"] * a.time_scale
        await asyncio.sleep(max(0.0, due - (time.perf_counter() - t0)))
        toks, plen = prompt_for(i)
        sp = SamplingParams(temperature=0.0, max_tokens=r["output_len"], ignore_eos=True,
                            output_kind=RequestOutputKind.DELTA)
        t_sub = time.perf_counter() - t0
        t_first = n_out = cached = None
        n_out = 0
        async for out in engine.generate({"prompt_token_ids": toks}, sp, f"r{r['req_id']}_t{r['tenant']}"):
            now = time.perf_counter() - t0
            if t_first is None and out.outputs and out.outputs[0].token_ids:
                t_first = now
            n_out += len(out.outputs[0].token_ids) if out.outputs else 0
            if getattr(out, "num_cached_tokens", None) is not None:
                cached = out.num_cached_tokens
        results[i] = dict(req_id=r["req_id"], tenant=r["tenant"], prefix_id=r["prefix_id"], prefix_len=plen,
                          prompt_len=len(toks), output_len=n_out, t_due=due, t_submit=t_sub,
                          t_first=t_first if t_first is not None else float("nan"), t_done=now,
                          cached_tokens=cached if cached is not None else -1)

    await asyncio.gather(*(one(i) for i in range(len(req))))
    wall = time.perf_counter() - t0
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()) + ["ttft"])
        w.writeheader()
        for r in results:
            r["ttft"] = r["t_first"] - r["t_due"]
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    ttft = np.array([r["ttft"] for r in results])
    cached = np.array([r["cached_tokens"] for r in results])
    plen = np.array([r["prompt_len"] for r in results])
    print("RESULT " + json.dumps({"system": a.system, "n": len(results), "wall_s": round(wall, 1),
          "ttft_mean": round(float(np.nanmean(ttft)), 4), "ttft_p50": round(float(np.nanpercentile(ttft, 50)), 4),
          "ttft_p95": round(float(np.nanpercentile(ttft, 95)), 4), "ttft_p99": round(float(np.nanpercentile(ttft, 99)), 4),
          "token_hit_rate": round(float(cached[cached >= 0].sum() / max(1, plen[cached >= 0].sum())), 4)}), flush=True)
    stop_drop.set()
    engine.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--system", required=True, choices=["noreuse", "gpulru", "lmcache_cpu", "lmcache_disk", "policy_cpu", "policy_disk"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    ap.add_argument("--max-len", type=int, default=14336)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--gpu-kv-tokens", type=int, default=0, help="GPU KV cache capacity in tokens (0 = use all free memory)")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--max-requests", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--cpu-gb", type=float, default=8)
    ap.add_argument("--disk-gb", type=float, default=64)
    ap.add_argument("--disk-path", default="/tmp/kv_lmc_replay")
    ap.add_argument("--policy-cfg", default="")
    ap.add_argument("--keep-page-cache", action="store_true")
    ap.add_argument("--lmcache-env", nargs="*", default=[], help="extra LMCACHE_* settings as KEY=VALUE")
    a = ap.parse_args()
    configure_env(a)
    asyncio.run(run(a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
