"""Text sources for prefixes and suffixes.

A corpus exposes ordered, deduplicated documents per source ("longbench", "wikitext") plus a way to draw
unique request suffixes. `RealCorpus` reads the pinned public datasets in data/raw (see
scripts/fetch_data.py); `SyntheticCorpus` is a fully deterministic stand-in used only by unit tests.
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Protocol

import numpy as np

from .rng import Rng

# English LongBench subsets used as long "document" prefixes (Chinese and code subsets are excluded;
# passage_count/passage_retrieval are excluded because they are synthetic paragraph shuffles).
LONGBENCH_EN = ["2wikimqa", "gov_report", "hotpotqa", "multifieldqa_en", "musique",
                "narrativeqa", "qasper", "qmsum", "multi_news"]
_TITLE = re.compile(r"^ = [^=].* = \n$")  # level-1 wikitext heading = article boundary


class Corpus(Protocol):
    def doc_count(self, source: str) -> int: ...
    def doc_tokens(self, source: str, idx: int) -> np.ndarray: ...
    def separator(self) -> np.ndarray: ...
    def span_tokens(self, length: int, rng: Rng) -> np.ndarray: ...
    def describe(self) -> dict: ...


class RealCorpus:
    def __init__(self, root: str | Path, tokenizer: str = "qwen2.5-1.5b-instruct"):
        from tokenizers import Tokenizer  # imported lazily so tests do not need the data
        self.root = Path(root)
        raw = self.root / "data" / "raw"
        self.lock = json.loads((self.root / "data" / "datasets.lock.json").read_text(encoding="utf-8"))
        self.tokenizer_name = tokenizer
        self.tokenizer_lock = self.lock[{"qwen2.5-1.5b-instruct": "tokenizer_qwen2_5_1_5b",
                                         "qwen1.5-1.8b": "tokenizer_qwen1_5_1_8b"}[tokenizer]]
        self.tok = Tokenizer.from_file(str(raw / self.tokenizer_lock["local"]))
        self._raw = raw
        self._lb: list[tuple[str, str]] | None = None  # (doc_id, text)
        self._wt: list[str] | None = None
        self._cache: dict[tuple[str, int], np.ndarray] = {}

    # ---- loading -----------------------------------------------------------------------------
    def _load_longbench(self) -> list[tuple[str, str]]:
        z = zipfile.ZipFile(self._raw / self.lock["longbench_data_zip"]["local"])
        docs, seen = [], set()
        for name in LONGBENCH_EN:
            body = z.read(f"data/{name}.jsonl").decode("utf-8")
            rows = [json.loads(line) for line in body.split("\n") if line.strip()]  # NOT splitlines()
            for r in sorted(rows, key=lambda r: r["_id"]):
                h = hashlib.sha1(r["context"].encode("utf-8")).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                docs.append((f"{name}:{r['_id']}", r["context"]))
        return docs

    def _load_wikitext(self) -> list[str]:
        import pyarrow.parquet as pq
        lines = pq.read_table(self._raw / self.lock["wikitext103_train_0"]["local"]).column("text").to_pylist()
        arts, cur = [], []
        for ln in lines:
            if _TITLE.match(ln) and cur:
                arts.append("".join(cur))
                cur = []
            cur.append(ln)
        if cur:
            arts.append("".join(cur))
        out, seen = [], set()
        for a in arts:
            if len(a) < 3000:  # too short to supply a 512-token prefix
                continue
            h = hashlib.sha1(a[:600].encode("utf-8")).hexdigest()  # WikiText-103 contains duplicated articles
            if h not in seen:
                seen.add(h)
                out.append(a)
        return out

    def _docs(self, source: str):
        if source == "longbench":
            if self._lb is None:
                self._lb = self._load_longbench()
            return self._lb
        if source == "wikitext":
            if self._wt is None:
                self._wt = self._load_wikitext()
            return self._wt
        raise ValueError(f"unknown source {source!r}")

    # ---- Corpus interface -----------------------------------------------------------------------
    def doc_count(self, source: str) -> int:
        return len(self._docs(source))

    def doc_tokens(self, source: str, idx: int) -> np.ndarray:
        key = (source, idx)
        if key not in self._cache:
            d = self._docs(source)[idx]
            text = d[1] if source == "longbench" else d
            self._cache[key] = np.asarray(self.tok.encode(text, add_special_tokens=False).ids, dtype=np.int32)
            if len(self._cache) > 256:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def doc_id(self, source: str, idx: int) -> str:
        d = self._docs(source)[idx]
        return d[0] if source == "longbench" else f"wikitext103-train0:article{idx}"

    def separator(self) -> np.ndarray:
        return np.asarray(self.tok.encode("\n\n", add_special_tokens=False).ids, dtype=np.int32)

    def span_tokens(self, length: int, rng: Rng) -> np.ndarray:
        """Random contiguous span of WikiText (a unique-looking user suffix)."""
        arts = self._docs("wikitext")
        need = int(length * 8) + 64
        while True:
            a = arts[int(rng.u() * len(arts))]
            if len(a) < need + 2:
                continue
            off = int(rng.u() * (len(a) - need))
            while off < len(a) and not a[off].isspace():  # start at a word boundary
                off += 1
            ids = self.tok.encode(a[off:off + need], add_special_tokens=False).ids
            if len(ids) >= length:
                return np.asarray(ids[:length], dtype=np.int32)

    def describe(self) -> dict:
        import tokenizers
        return {"kind": "real", "tokenizer": self.tokenizer_name, "tokenizers_version": tokenizers.__version__,
                "tokenizer_sha256": self.tokenizer_lock["sha256"],
                "longbench": {k: self.lock["longbench_data_zip"][k] for k in ("repo", "revision", "sha256")},
                "longbench_subsets": LONGBENCH_EN,
                "wikitext103": {k: self.lock["wikitext103_train_0"][k] for k in ("repo", "revision", "sha256")}}


class SyntheticCorpus:
    """Deterministic fake corpus for tests: documents are pseudo-random token ids."""

    def __init__(self, seed: int = 0, n_docs: int = 400, vocab: int = 50000):
        self.seed, self.n, self.vocab = seed, n_docs, vocab

    def _rng(self, *key) -> Rng:
        return Rng(self.seed, "synthetic:" + ":".join(map(str, key)))

    def doc_count(self, source: str) -> int:
        return self.n

    def doc_tokens(self, source: str, idx: int) -> np.ndarray:
        r = self._rng(source, idx)
        length = 800 + int(r.u() * 20000)
        return np.floor(r.u_array(length) * self.vocab).astype(np.int32)

    def doc_id(self, source: str, idx: int) -> str:
        return f"synthetic:{source}:{idx}"

    def separator(self) -> np.ndarray:
        return np.asarray([self.vocab - 1], dtype=np.int32)

    def span_tokens(self, length: int, rng: Rng) -> np.ndarray:
        return np.floor(rng.u_array(length) * self.vocab).astype(np.int32)

    def describe(self) -> dict:
        return {"kind": "synthetic", "seed": self.seed, "n_docs": self.n, "vocab": self.vocab}
