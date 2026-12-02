"""Deterministic, seeded multi-tenant request-trace generator.

Everything produced here is a GENERATED workload built from public documents with controllable prefix
popularity, length mix, arrival bursts and tenant structure. It is not a production trace.

Output directory (all files deterministic for a given scenario + seed + corpus + tokenizer):
  requests.csv        one row per request (arrival time, tenant, prefix id, suffix/output lengths)
  prefixes.csv        one row per prefix (length, class, source, owner tenant or shared, provenance)
  prefix_tokens.npy   all prefix token ids (int32), concatenated;  prefix_offsets.npy: int64 offsets
  suffix_tokens.npy   all per-request suffix token ids (int32);    suffix_offsets.npy: int64 offsets
  manifest.json       scenario, seed, dataset/tokenizer revisions, content SHA-256, summary statistics
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..models import MODELS
from . import spec as specmod
from .corpus import Corpus, RealCorpus, SyntheticCorpus
from .rng import Rng, sample_cdf, zipf_cdf

GENERATOR_VERSION = "1.0"
LABEL = "generated workload from public documents; NOT a production trace"


@dataclasses.dataclass
class Trace:
    scenario: specmod.Scenario
    prefix_tokens: np.ndarray
    prefix_offsets: np.ndarray
    prefixes: list[dict]
    arrival_s: np.ndarray
    tenant: np.ndarray
    prefix_id: np.ndarray
    suffix_len: np.ndarray
    output_len: np.ndarray
    suffix_tokens: np.ndarray
    suffix_offsets: np.ndarray
    corpus_desc: dict

    @property
    def n_requests(self) -> int:
        return len(self.arrival_s)

    def prefix(self, pid: int) -> np.ndarray:
        return self.prefix_tokens[self.prefix_offsets[pid]:self.prefix_offsets[pid + 1]]

    def suffix(self, i: int) -> np.ndarray:
        return self.suffix_tokens[self.suffix_offsets[i]:self.suffix_offsets[i + 1]]

    def prompt(self, i: int) -> np.ndarray:
        return np.concatenate([self.prefix(int(self.prefix_id[i])), self.suffix(i)])


# ---------------------------------------------------------------------------------------------------
def _assign_ranks(sc: specmod.Scenario, rng: Rng) -> list[specmod.PrefixClass]:
    """Return, for popularity rank r = 0..N-1, the class of the prefix at that rank."""
    n = sum(c.count for c in sc.classes)
    slot: list[specmod.PrefixClass | None] = [None] * n
    front, back = 0, n
    for c in sc.classes:
        if c.rank == "top":
            for _ in range(c.count):
                slot[front] = c
                front += 1
    for c in sc.classes:
        if c.rank == "tail":
            for _ in range(c.count):
                back -= 1
                slot[back] = c
    middle = [c for c in sc.classes if c.rank == "random" for _ in range(c.count)]
    middle = rng.shuffled(middle)
    for i, c in enumerate(middle):
        slot[front + i] = c
    assert all(s is not None for s in slot)
    return slot  # type: ignore[return-value]


def _build_prefixes(sc: specmod.Scenario, corpus: Corpus):
    n = sum(c.count for c in sc.classes)
    rank_class = _assign_ranks(sc, Rng(sc.seed, "rank_assign"))
    len_rng, own_rng = Rng(sc.seed, "prefix_len"), Rng(sc.seed, "ownership")
    ws_cdf = np.cumsum(sc.tenant_ws_weights)
    ws_cdf = ws_cdf / ws_cdf[-1]
    perms: dict[str, list[int]] = {}
    ptr: dict[str, int] = {}
    wrap_rng = Rng(sc.seed, "wrap_offset")
    sep = corpus.separator()
    chunks, offsets, rows, seen_heads = [], [0], [], {}
    for r in range(n):
        c = rank_class[r]
        length = len_rng.log_uniform_int(*c.tokens)
        u_shared, u_owner = own_rng.u(), own_rng.u()  # always drawn, so the streams stay aligned
        owner = -1 if u_shared < c.shared_fraction else sample_cdf(ws_cdf, u_owner)
        if c.source not in perms:
            perms[c.source] = Rng(sc.seed, f"docperm:{c.source}").shuffled(range(corpus.doc_count(c.source)))
            ptr[c.source] = 0
        pieces, total, used = [], 0, []
        while total < length:
            k = ptr[c.source]
            wrapped = k >= len(perms[c.source])
            idx = perms[c.source][k % len(perms[c.source])]
            ptr[c.source] = k + 1
            doc = corpus.doc_tokens(c.source, idx)
            if wrapped and len(doc) > length:  # corpus exhausted: reuse a document at a random offset
                off = int(wrap_rng.u() * (len(doc) - length))
                doc = doc[off:]
            if pieces:
                pieces.append(sep)
                total += len(sep)
            pieces.append(doc)
            total += len(doc)
            used.append(corpus.doc_id(c.source, idx))
        toks = np.concatenate(pieces)[:length].astype(np.int32)
        head = hashlib.sha1(toks[:min(256, length)].tobytes()).hexdigest()
        if head in seen_heads:
            raise ValueError(f"prefixes {seen_heads[head]} and {r} share their first {min(256, length)} tokens; "
                             "distinct prefixes must diverge early (corpus too small for this scenario?)")
        seen_heads[head] = r
        chunks.append(toks)
        offsets.append(offsets[-1] + length)
        rows.append({"prefix_id": r, "length": length, "class": c.name, "source": c.source, "owner": owner,
                     "docs": "|".join(used)})
    return np.concatenate(chunks).astype(np.int32), np.asarray(offsets, dtype=np.int64), rows


def _arrival_times(sc: specmod.Scenario) -> np.ndarray:
    a, D = sc.arrivals, sc.duration_s
    segs, t = [], 0.0
    if a.process == "poisson":
        segs.append((0.0, D, a.rate_rps))
    else:
        while t < D:
            segs.append((t, min(t + a.on_s, D), a.rate_rps * a.on_mult))
            t += a.on_s
            if t < D:
                segs.append((t, min(t + a.off_s, D), a.rate_rps * a.off_mult))
                t += a.off_s
    rng, out = Rng(sc.seed, "arrivals"), []
    for lo, hi, rate in segs:
        if rate <= 0:
            continue
        x = lo
        while True:
            x += rng.exp_gap(rate)
            if x >= hi:
                break
            out.append(round(x, 6))
    return np.asarray(out, dtype=np.float64)


def build_trace(sc: specmod.Scenario, corpus: Corpus) -> Trace:
    ptoks, poffs, prows = _build_prefixes(sc, corpus)
    N = len(prows)
    shared = [r["prefix_id"] for r in prows if r["owner"] == -1]
    private = {t: [r["prefix_id"] for r in prows if r["owner"] == t] for t in range(sc.n_tenants)}
    t_cdf = np.cumsum(sc.tenant_weights)
    t_cdf = t_cdf / t_cdf[-1]
    for t in range(sc.n_tenants):
        if sc.tenant_weights[t] > 0 and not shared and not private[t]:
            raise ValueError(f"tenant {t} has no prefixes to request (no shared pool and no private prefixes)")
    cdf_shared = zipf_cdf(len(shared), sc.zipf_s) if shared else None
    cdf_priv = {t: zipf_cdf(len(v), sc.zipf_s) for t, v in private.items() if v}

    arrival = _arrival_times(sc)
    n = len(arrival)
    u_t = Rng(sc.seed, "tenant_mark").u_array(n)
    u_c = Rng(sc.seed, "pool_coin").u_array(n)
    u_p = Rng(sc.seed, "prefix_pick").u_array(n)
    u_s = Rng(sc.seed, "suffix_len").u_array(n)
    u_o = Rng(sc.seed, "output_len").u_array(n)
    tenant = np.zeros(n, dtype=np.int16)
    prefix_id = np.zeros(n, dtype=np.int32)
    for i in range(n):
        t = sample_cdf(t_cdf, u_t[i])
        use_shared = (not private[t]) or (shared and u_c[i] < sc.shared_prob)
        pool, cdf = (shared, cdf_shared) if use_shared else (private[t], cdf_priv[t])
        tenant[i], prefix_id[i] = t, pool[sample_cdf(cdf, u_p[i])]
    lo, hi = sc.suffix_tokens
    suffix_len = (lo + np.floor(u_s * (hi - lo + 1))).astype(np.int32)
    lo, hi = sc.output_tokens
    output_len = (lo + np.floor(u_o * (hi - lo + 1))).astype(np.int32)
    srng = Rng(sc.seed, "suffix_text")
    parts = [corpus.span_tokens(int(L), srng) for L in suffix_len]
    soffs = np.concatenate([[0], np.cumsum(suffix_len, dtype=np.int64)])
    stoks = np.concatenate(parts).astype(np.int32) if parts else np.zeros(0, dtype=np.int32)
    return Trace(sc, ptoks, poffs, prows, arrival, tenant, prefix_id, suffix_len, output_len, stoks, soffs,
                 corpus.describe())


# ---------------------------------------------------------------------------------------------------
def _csv_requests(tr: Trace) -> bytes:
    lines = ["req_id,arrival_s,tenant,prefix_id,suffix_len,output_len,suffix_offset"]
    for i in range(tr.n_requests):
        lines.append(f"{i},{tr.arrival_s[i]:.6f},{tr.tenant[i]},{tr.prefix_id[i]},{tr.suffix_len[i]},"
                     f"{tr.output_len[i]},{tr.suffix_offsets[i]}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _csv_prefixes(tr: Trace) -> bytes:
    lines = ["prefix_id,length,class,source,owner,docs"]
    lines += [f"{r['prefix_id']},{r['length']},{r['class']},{r['source']},{r['owner']},{r['docs']}"
              for r in tr.prefixes]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _array_bytes(a: np.ndarray, dtype: str) -> bytes:
    return np.ascontiguousarray(a, dtype=dtype).tobytes()


def content_digest(tr: Trace) -> str:
    """SHA-256 over canonical little-endian bytes (independent of file formats and library versions)."""
    h = hashlib.sha256()
    for b in (_csv_requests(tr), _csv_prefixes(tr), _array_bytes(tr.prefix_tokens, "<i4"),
              _array_bytes(tr.prefix_offsets, "<i8"), _array_bytes(tr.suffix_tokens, "<i4"),
              _array_bytes(tr.suffix_offsets, "<i8")):
        h.update(hashlib.sha256(b).digest())
    return h.hexdigest()


def summarize(tr: Trace) -> dict:
    sc = tr.scenario
    lens = np.asarray([r["length"] for r in tr.prefixes])
    plen_req = lens[tr.prefix_id]
    seen, first = set(), np.zeros(tr.n_requests, dtype=bool)
    for i, p in enumerate(tr.prefix_id.tolist()):
        first[i] = p not in seen
        seen.add(p)
    touched = sorted(seen)
    ws_tokens = int(lens[touched].sum()) if touched else 0
    by_class: dict[str, dict] = {}
    for r in tr.prefixes:
        by_class.setdefault(r["class"], {"prefixes": 0, "tokens": 0, "requests": 0})
        by_class[r["class"]]["prefixes"] += 1
        by_class[r["class"]]["tokens"] += r["length"]
    cls_of = [r["class"] for r in tr.prefixes]
    for p in tr.prefix_id.tolist():
        by_class[cls_of[p]]["requests"] += 1
    per_tenant = np.bincount(tr.tenant, minlength=sc.n_tenants).tolist() if tr.n_requests else [0] * sc.n_tenants
    q = (lambda a, p: float(np.percentile(a, p))) if tr.n_requests else (lambda a, p: 0.0)
    return {
        "n_requests": tr.n_requests, "n_prefixes": len(tr.prefixes), "n_prefixes_touched": len(touched),
        "requests_per_tenant": per_tenant,
        "prefix_len_quantiles_over_requests": {k: q(plen_req, p) for k, p in (("p10", 10), ("p50", 50), ("p90", 90), ("p99", 99))},
        "mean_prompt_tokens": float((plen_req + tr.suffix_len).mean()) if tr.n_requests else 0.0,
        "compulsory_miss_fraction": float(first.mean()) if tr.n_requests else 0.0,
        "reusable_token_fraction_upper_bound": float(1 - plen_req[first].sum() / plen_req.sum()) if tr.n_requests else 0.0,
        "working_set_tokens_touched": ws_tokens,
        "working_set_bytes_touched": {m.name: ws_tokens * m.kv_bytes_per_token for m in MODELS.values()},
        "classes": by_class,
        "max_arrival_s": float(tr.arrival_s.max()) if tr.n_requests else 0.0,
    }


def _git_info(root: Path) -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except Exception:  # not a git checkout
        return {"commit": None, "dirty": None}


def write_trace(tr: Trace, out: Path, root: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files = {"requests.csv": _csv_requests(tr), "prefixes.csv": _csv_prefixes(tr)}
    for name, b in files.items():
        (out / name).write_bytes(b)
    np.save(out / "prefix_tokens.npy", tr.prefix_tokens.astype("<i4"))
    np.save(out / "prefix_offsets.npy", tr.prefix_offsets.astype("<i8"))
    np.save(out / "suffix_tokens.npy", tr.suffix_tokens.astype("<i4"))
    np.save(out / "suffix_offsets.npy", tr.suffix_offsets.astype("<i8"))
    manifest = {
        "label": LABEL, "generator_version": GENERATOR_VERSION, "scenario": tr.scenario.to_dict(),
        "content_sha256": content_digest(tr), "corpus": tr.corpus_desc, "summary": summarize(tr),
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.csv"))},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "git": _git_info(root) if root else None,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_trace(directory: str | Path) -> Trace:
    d = Path(directory)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    sc = specmod.from_dict(_scenario_dict_to_yaml_form(man["scenario"]))
    rows = [ln.split(",", 5) for ln in (d / "requests.csv").read_text(encoding="utf-8").strip().split("\n")[1:]]
    prow = [ln.split(",", 5) for ln in (d / "prefixes.csv").read_text(encoding="utf-8").strip().split("\n")[1:]]
    return Trace(
        sc, np.load(d / "prefix_tokens.npy"), np.load(d / "prefix_offsets.npy"),
        [{"prefix_id": int(a), "length": int(b), "class": c, "source": s, "owner": int(o), "docs": dd}
         for a, b, c, s, o, dd in prow],
        np.asarray([float(r[1]) for r in rows]), np.asarray([int(r[2]) for r in rows], dtype=np.int16),
        np.asarray([int(r[3]) for r in rows], dtype=np.int32), np.asarray([int(r[4]) for r in rows], dtype=np.int32),
        np.asarray([int(r[5].split(",")[0]) for r in rows], dtype=np.int32),
        np.load(d / "suffix_tokens.npy"), np.load(d / "suffix_offsets.npy"), man["corpus"])


def _scenario_dict_to_yaml_form(d: dict) -> dict:
    """Invert Scenario.to_dict() into the YAML schema accepted by spec.from_dict."""
    return {"name": d["name"], "description": d["description"], "seed": d["seed"], "duration_s": d["duration_s"],
            "tenants": {"n": d["n_tenants"], "weights": d["tenant_weights"], "ws_weights": d["tenant_ws_weights"]},
            "arrivals": d["arrivals"],
            "prefixes": {"zipf_s": d["zipf_s"], "shared_prob": d["shared_prob"], "classes": [
                {**c, "tokens": list(c["tokens"])} for c in d["classes"]]},
            "suffix_tokens": list(d["suffix_tokens"]), "output_tokens": list(d["output_tokens"]),
            "extra": d.get("extra", {})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scenario", help="scenario YAML")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--seed", type=int, help="override the scenario seed")
    ap.add_argument("--tokenizer", default="qwen2.5-1.5b-instruct", choices=["qwen2.5-1.5b-instruct", "qwen1.5-1.8b"])
    ap.add_argument("--synthetic", action="store_true", help="use the synthetic test corpus (no datasets needed)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3]), help="repository root")
    a = ap.parse_args(argv)
    sc = specmod.load(a.scenario)
    if a.seed is not None:
        sc = dataclasses.replace(sc, seed=a.seed)
    root = Path(a.root)
    corpus: Corpus = SyntheticCorpus(sc.seed) if a.synthetic else RealCorpus(root, a.tokenizer)
    tr = build_trace(sc, corpus)
    man = write_trace(tr, Path(a.out), root)
    s = man["summary"]
    print(f"{sc.name} seed={sc.seed}: {s['n_requests']} requests, {s['n_prefixes']} prefixes "
          f"({s['n_prefixes_touched']} touched), compulsory-miss {s['compulsory_miss_fraction']:.3f}, "
          f"working set {s['working_set_tokens_touched']:,} tokens; sha256 {man['content_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
