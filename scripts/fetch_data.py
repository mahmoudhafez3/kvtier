#!/usr/bin/env python3
"""Download the pinned public datasets and tokenizer files into data/raw/ and verify them.

Every file is fetched from an exact Hugging Face commit SHA. Where Hugging Face publishes a SHA-256
(LFS files, header X-Linked-Etag) the download is checked against it; the SHA-256 of every file is
also written to data/datasets.lock.json, and later runs check the lock. Standard library only.

Usage: python scripts/fetch_data.py            (downloads what is missing, verifies everything)
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOCK = ROOT / "data" / "datasets.lock.json"
HF = "https://huggingface.co"

# name -> (repo type, repo id, commit sha, path in repo, local path under data/raw)
PINS = {
    "longbench_data_zip": ("datasets", "zai-org/LongBench", "5e628be450b7e67fb7ae6e201bd6d8f7056f7672",
                           "data.zip", "longbench/data.zip"),
    "wikitext103_train_0": ("datasets", "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
                            "wikitext-103-raw-v1/train-00000-of-00002.parquet", "wikitext103/train-00000-of-00002.parquet"),
    "wikitext103_validation": ("datasets", "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
                               "wikitext-103-raw-v1/validation-00000-of-00001.parquet", "wikitext103/validation.parquet"),
    "tokenizer_qwen2_5_1_5b": ("", "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                               "tokenizer.json", "tokenizers/qwen2.5-1.5b-instruct.tokenizer.json"),
    "tokenizer_qwen1_5_1_8b": ("", "Qwen/Qwen1.5-1.8B", "7846de7ed421727b318d6605a0bfab659da2c067",
                               "tokenizer.json", "tokenizers/qwen1.5-1.8b.tokenizer.json"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def url_for(kind: str, repo: str, sha: str, path: str) -> str:
    prefix = f"{HF}/{kind}/{repo}" if kind else f"{HF}/{repo}"
    return f"{prefix}/resolve/{sha}/{path}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # keep the first response so its headers stay visible
        return None


def published_sha256(url: str) -> str | None:
    """SHA-256 that Hugging Face publishes for an LFS file (X-Linked-Etag on the un-redirected response)."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "kvtier-fetch/0.1"})
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        resp = opener.open(req, timeout=60)
        headers = resp.headers
    except urllib.error.HTTPError as e:  # 302 surfaces here
        headers = e.headers
    etag = (headers.get("X-Linked-Etag") or "").strip('"')
    return etag if len(etag) == 64 else None


def download(url: str, dest: Path) -> None:
    """Download to dest via a .part file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "kvtier-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, part.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            done += len(b)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    part.replace(dest)


def main() -> int:
    lock = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else {}
    ok = True
    for name, (kind, repo, sha, path, local) in PINS.items():
        dest = RAW / local
        url = url_for(kind, repo, sha, path)
        if not dest.exists():
            print(f"fetching {name}")
            download(url, dest)
        published = published_sha256(url)
        digest = sha256_file(dest)
        entry = lock.get(name)
        if published and published != digest:
            print(f"ERROR {name}: sha256 {digest} != Hugging Face published {published}")
            ok = False
        if entry and entry["sha256"] != digest:
            print(f"ERROR {name}: sha256 {digest} != lock {entry['sha256']}")
            ok = False
        lock[name] = {"repo": repo, "revision": sha, "path_in_repo": path, "local": local,
                      "bytes": dest.stat().st_size, "sha256": digest,
                      "verified_against_huggingface": bool(published)}
        print(f"ok   {name:26s} {digest[:16]}  {'(HF-verified)' if lock[name]['verified_against_huggingface'] else '(locked on first fetch)'}")
    LOCK.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
