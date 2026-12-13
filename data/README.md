# Workload traces

The traces are **generated workloads, not production traces**. Text comes from two public datasets; arrival times,
popularity and tenants come from a seeded generator (`src/kvtier/workload/`).

| Scenario | Prefixes | Arrivals | What it tests |
|---|---|---|---|
| S1 | 80 long (4k-12k tokens, LongBench) ranked above 1500 short (128-512, WikiText) | Poisson, 0.40 req/s | popular long against many short |
| S2 | 8000 short, near-uniform popularity | Poisson, 1.43 req/s | little reuse: caching loses |
| S3 | S1's prefix pool | 20 s bursts, 40 s quiet | burst |
| S4 | tenant 0 sends half the requests and owns 70% of private prefixes | Poisson, 0.38 req/s | noisy neighbour |

Each trace is 1800 s long. Suffixes are 24-96 tokens and outputs 16-32 tokens. The exact parameters are in
`configs/scenarios/`. Rates were set so that serving without reuse runs at about 78% utilisation of the measured
prefill throughput (`scripts/calibrate_rates.py`). Qwen1.5-1.8B runs replay the same token traces.

## Regenerate and check

```
make traces
```

This downloads the datasets at the revisions in `datasets.lock.json` and writes `data/traces/<scenario>_seed<n>/` for
seeds 0-2. Each file in `manifests/` records, for one trace, the scenario parameters, seed, dataset and tokenizer
hashes, and the SHA-256 of the generated `requests.csv` and `prefixes.csv`; compare them with your output.
