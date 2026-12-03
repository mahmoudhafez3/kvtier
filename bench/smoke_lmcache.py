"""Can vLLM + LMCache serve a prefix from LMCache's CPU tier on this GPU?

vLLM's own GPU prefix cache is switched OFF, so any speed-up of the repeated prompt can only come from
LMCache storing the KV on the host and restoring it. Prints one RESULT line. LMCache's configuration API has
changed across releases; the connector name and settings are overridable so that this script can be adapted
from the installed version's own package once we know what it provides.
"""
import argparse
import json
import os
import random
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    ap.add_argument("--prefix-len", type=int, default=8192)
    ap.add_argument("--connector", default="LMCacheConnectorV1")
    ap.add_argument("--cpu-gb", default="16")
    ap.add_argument("--mode", choices=["cpu", "disk"], default="cpu")
    ap.add_argument("--disk-path", default="/tmp/kv_lmc_disk")
    a = ap.parse_args()
    # classic in-process configuration (environment variables); ignored by releases that use another mechanism
    os.environ.setdefault("LMCACHE_CHUNK_SIZE", "256")
    if a.mode == "cpu":
        os.environ.setdefault("LMCACHE_LOCAL_CPU", "True")
        os.environ.setdefault("LMCACHE_MAX_LOCAL_CPU_SIZE", a.cpu_gb)
    else:  # disk tier (a small CPU buffer is still needed as the staging area)
        os.makedirs(a.disk_path, exist_ok=True)
        os.environ.setdefault("LMCACHE_LOCAL_CPU", "True")
        os.environ.setdefault("LMCACHE_MAX_LOCAL_CPU_SIZE", "1")
        os.environ.setdefault("LMCACHE_LOCAL_DISK", "file://" + a.disk_path)
        os.environ.setdefault("LMCACHE_MAX_LOCAL_DISK_SIZE", "64")

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    llm = LLM(model=a.model, revision=a.revision, dtype="float16", seed=0, gpu_memory_utilization=0.6,
              max_model_len=a.prefix_len + 512, enable_prefix_caching=False, enforce_eager=True,
              kv_transfer_config=KVTransferConfig(kv_connector=a.connector, kv_role="kv_both"))
    rng = random.Random(0)
    prefix = [rng.randrange(1000, 50000) for _ in range(a.prefix_len)]
    sp = SamplingParams(temperature=0.0, max_tokens=1)

    def prompt(k):
        return {"prompt_token_ids": prefix + [rng.randrange(1000, 50000) for _ in range(48)] + [k]}

    llm.generate([{"prompt_token_ids": [1000 + i for i in range(64)]}], sp)
    times = []
    for k in range(4):
        t0 = time.perf_counter()
        llm.generate([prompt(k)], sp)
        times.append(time.perf_counter() - t0)
        time.sleep(1.0)  # give asynchronous stores time to finish before the next request
    print("RESULT " + json.dumps({"vllm": vllm.__version__, "connector": a.connector, "mode": a.mode, "prefix_len": a.prefix_len,
                                  "latency_s": [round(t, 4) for t in times],
                                  "cold_over_warm": round(times[0] / min(times[1:]), 2)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
