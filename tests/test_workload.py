"""Generator tests. Synthetic corpus: no datasets needed. Real-data checks skip when data/raw is absent."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from kvtier.models import MODELS, QWEN1_5_1_8B, QWEN2_5_1_5B, kv_bytes_per_token_from_config
from kvtier.workload import generate as gen
from kvtier.workload import spec as specmod
from kvtier.workload.corpus import RealCorpus, SyntheticCorpus
from kvtier.workload.rng import Rng, zipf_cdf

ROOT = Path(__file__).resolve().parents[1]

BASE = {
    "name": "t", "seed": 7, "duration_s": 200,
    "tenants": {"n": 4, "weights": "equal", "ws_weights": "equal"},
    "arrivals": {"process": "poisson", "rate_rps": 3.0},
    "prefixes": {"zipf_s": 1.0, "shared_prob": 0.5, "classes": [
        {"name": "long", "count": 6, "tokens": [2000, 6000], "source": "longbench", "rank": "top", "shared_fraction": 0.5},
        {"name": "short", "count": 60, "tokens": [128, 512], "source": "wikitext", "rank": "tail", "shared_fraction": 0.5}]},
    "suffix_tokens": [24, 48], "output_tokens": [8, 16],
}
# Digest of BASE with SyntheticCorpus(7). If a NumPy upgrade changes it, reproducibility has silently broken:
# regenerate on purpose, inspect why, and record it in the changelog.
GOLDEN = "50588f7be1924e091b29438e9417dd7162a71af0a717384cece11720c202aeed"  # recorded on Windows, numpy 2.5.5


def make(**over):
    d = copy.deepcopy(BASE)
    for k, v in over.items():
        d[k] = v
    return specmod.from_dict(d)


def build(sc):
    return gen.build_trace(sc, SyntheticCorpus(sc.seed))


def test_same_seed_same_trace():
    a, b = build(make()), build(make())
    assert gen.content_digest(a) == gen.content_digest(b)


def test_different_seed_different_trace():
    assert gen.content_digest(build(make())) != gen.content_digest(build(make(seed=8)))


def test_golden_digest():
    if GOLDEN is None:
        pytest.skip("golden digest not recorded yet")
    assert gen.content_digest(build(make())) == GOLDEN


def test_streams_are_independent():
    """Changing tenants or the arrival rate must not change the prefix pool."""
    base = build(make())
    more_tenants = build(make(tenants={"n": 9, "weights": "equal", "ws_weights": "equal"}))
    faster = build(make(arrivals={"process": "poisson", "rate_rps": 7.0}))
    for other in (more_tenants, faster):
        assert np.array_equal(base.prefix_tokens, other.prefix_tokens)
        assert [r["length"] for r in base.prefixes] == [r["length"] for r in other.prefixes]


def test_rng_primitives():
    r = Rng(1, "x")
    xs = [r.randint(3, 5) for _ in range(3000)]
    assert set(xs) == {3, 4, 5}
    assert sorted(Rng(1, "y").shuffled(range(50))) == list(range(50))
    assert Rng(1, "z").u() == Rng(1, "z").u() != Rng(2, "z").u()


def test_poisson_arrival_count():
    tr = build(make(duration_s=1000, arrivals={"process": "poisson", "rate_rps": 5.0}))
    assert abs(tr.n_requests - 5000) < 5 * np.sqrt(5000)
    assert np.all(np.diff(tr.arrival_s) >= 0) and tr.arrival_s.max() < 1000


def test_onoff_burst_ratio():
    a = {"process": "onoff", "rate_rps": 2.0, "on_s": 10, "off_s": 20, "on_mult": 8.0, "off_mult": 0.5}
    tr = build(make(duration_s=3000, arrivals=a))
    phase = tr.arrival_s % 30.0
    on, off = int((phase < 10).sum()), int((phase >= 10).sum())
    expect_on, expect_off = 16.0 * 10 * 100, 1.0 * 20 * 100
    assert abs(on - expect_on) < 5 * np.sqrt(expect_on) and abs(off - expect_off) < 5 * np.sqrt(expect_off)


def test_zipf_rank_frequency_slope():
    d = copy.deepcopy(BASE)
    d.update(duration_s=8000)
    d["tenants"] = {"n": 1, "weights": "equal", "ws_weights": "equal"}
    d["arrivals"] = {"process": "poisson", "rate_rps": 5.0}
    d["prefixes"] = {"zipf_s": 1.0, "shared_prob": 1.0, "classes": [
        {"name": "p", "count": 200, "tokens": [128, 256], "source": "wikitext", "rank": "top", "shared_fraction": 1.0}]}
    tr = build(specmod.from_dict(d))
    counts = np.bincount(tr.prefix_id, minlength=200)[:40].astype(float)
    slope = np.polyfit(np.log(np.arange(1, 41)), np.log(counts), 1)[0]
    assert abs(slope + 1.0) < 0.12, slope


def test_rank_placement_top_and_tail():
    tr = build(make())
    cls = [r["class"] for r in tr.prefixes]
    assert cls[:6] == ["long"] * 6 and cls[6:] == ["short"] * 60
    # Zipf skew must concentrate traffic on the top-ranked (long) class far beyond its 6/66 prefix share
    d = copy.deepcopy(BASE)
    d["prefixes"]["zipf_s"] = 0.0
    uniform = build(specmod.from_dict(d))
    share_long, share_uniform = np.mean(tr.prefix_id < 6), np.mean(uniform.prefix_id < 6)
    assert abs(share_uniform - 6 / 66) < 0.04
    assert share_long > 2.5 * share_uniform


def test_prefix_lengths_exact_and_in_range():
    tr = build(make())
    for r in tr.prefixes:
        c = next(c for c in tr.scenario.classes if c.name == r["class"])
        assert c.tokens[0] <= r["length"] <= c.tokens[1]
        assert len(tr.prefix(r["prefix_id"])) == r["length"]


def test_private_prefixes_only_requested_by_owner():
    tr = build(make())
    owner = np.asarray([r["owner"] for r in tr.prefixes])
    own = owner[tr.prefix_id]
    ok = (own == -1) | (own == tr.tenant)
    assert ok.all()


def test_duplicate_prefix_heads_are_rejected():
    class Dup(SyntheticCorpus):
        def doc_tokens(self, source, idx):  # every document identical -> distinct prefixes would share heads
            return super().doc_tokens(source, 0)
    with pytest.raises(ValueError, match="share their first"):
        gen.build_trace(make(), Dup(7))


def test_write_load_roundtrip(tmp_path):
    tr = build(make())
    man = gen.write_trace(tr, tmp_path / "t", ROOT)
    back = gen.load_trace(tmp_path / "t")
    assert gen.content_digest(back) == gen.content_digest(tr) == man["content_sha256"]
    assert np.array_equal(back.prompt(3), tr.prompt(3))
    assert "NOT a production trace" in man["label"]


def test_spec_validation():
    with pytest.raises(ValueError):
        make(tenants={"n": 3, "weights": [1, 2], "ws_weights": "equal"})
    with pytest.raises(ValueError):
        make(duration_s=-1)


def test_shipped_scenarios_parse():
    for p in sorted((ROOT / "configs" / "scenarios").glob("*.yaml")):
        sc = specmod.load(p)
        assert sc.name == p.stem or sc.name.startswith("s")


def test_kv_bytes_per_token():
    assert QWEN2_5_1_5B.kv_bytes_per_token == 28672
    assert QWEN1_5_1_8B.kv_bytes_per_token == 196608
    cfg = {"num_hidden_layers": 28, "num_attention_heads": 12, "num_key_value_heads": 2, "hidden_size": 1536}
    assert kv_bytes_per_token_from_config(cfg) == MODELS["qwen2.5-1.5b-instruct"].kv_bytes_per_token


# ---- tests that need the downloaded datasets ----------------------------------------------------
needs_data = pytest.mark.skipif(not (ROOT / "data" / "raw" / "longbench" / "data.zip").exists(),
                                reason="run scripts/fetch_data.py first")


@needs_data
def test_qwen_tokenizers_agree_on_real_text():
    a, b = RealCorpus(ROOT, "qwen2.5-1.5b-instruct"), RealCorpus(ROOT, "qwen1.5-1.8b")
    for src in ("longbench", "wikitext"):
        for i in (0, 1, 2, 3):
            assert np.array_equal(a.doc_tokens(src, i), b.doc_tokens(src, i))


@needs_data
def test_real_corpus_smoke():
    d = copy.deepcopy(BASE)
    d["duration_s"] = 60
    tr = gen.build_trace(specmod.from_dict(d), RealCorpus(ROOT))
    assert tr.n_requests > 50
    assert all(len(tr.prefix(r["prefix_id"])) == r["length"] for r in tr.prefixes)
    assert len(set(tr.prefix(0)[:16].tolist())) > 4
