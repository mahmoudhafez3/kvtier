"""Scenario specification: a small, validated, YAML-backed description of a generated workload."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


def _range(v, name: str) -> tuple[int, int]:
    if isinstance(v, int):
        return (v, v)
    if isinstance(v, (list, tuple)) and len(v) == 2 and 0 < v[0] <= v[1]:
        return (int(v[0]), int(v[1]))
    raise ValueError(f"{name}: expected an int or [lo, hi] with 0 < lo <= hi, got {v!r}")


@dataclass
class PrefixClass:
    name: str
    count: int
    tokens: tuple[int, int]          # prefix length range (log-uniform)
    source: str = "longbench"        # longbench | wikitext
    rank: str = "random"             # top | tail | random: where the class sits in the popularity order
    shared_fraction: float = 0.5     # fraction of the class usable by every tenant (rest is tenant-private)


@dataclass
class Arrivals:
    rate_rps: float
    process: str = "poisson"         # poisson | onoff
    on_s: float = 20.0
    off_s: float = 40.0
    on_mult: float = 4.0
    off_mult: float = 0.25


@dataclass
class Scenario:
    name: str
    description: str
    seed: int
    duration_s: float
    n_tenants: int
    tenant_weights: list[float]      # request share per tenant (normalised)
    tenant_ws_weights: list[float]   # share of the private prefix pool owned by each tenant
    arrivals: Arrivals
    zipf_s: float
    shared_prob: float               # P(request targets the shared pool) when the tenant also has private prefixes
    classes: list[PrefixClass]
    suffix_tokens: tuple[int, int] = (24, 96)
    output_tokens: tuple[int, int] = (16, 32)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _weights(v, n: int, name: str) -> list[float]:
    if v in (None, "equal"):
        w = [1.0] * n
    elif isinstance(v, str) and v.startswith("zipf:"):
        s = float(v.split(":")[1])
        w = [(i + 1) ** -s for i in range(n)]
    elif isinstance(v, (list, tuple)) and len(v) == n and all(x >= 0 for x in v) and sum(v) > 0:
        w = [float(x) for x in v]
    else:
        raise ValueError(f"{name}: expected 'equal', 'zipf:<s>' or a list of {n} non-negative weights")
    t = sum(w)
    return [x / t for x in w]


def from_dict(d: dict) -> Scenario:
    n = int(d["tenants"]["n"])
    arr = d["arrivals"]
    a = Arrivals(rate_rps=float(arr["rate_rps"]), process=arr.get("process", "poisson"),
                 **{k: float(arr[k]) for k in ("on_s", "off_s", "on_mult", "off_mult") if k in arr})
    if a.process not in ("poisson", "onoff") or a.rate_rps <= 0:
        raise ValueError("arrivals: process must be poisson|onoff and rate_rps > 0")
    classes = []
    for c in d["prefixes"]["classes"]:
        pc = PrefixClass(name=c["name"], count=int(c["count"]), tokens=_range(c["tokens"], f"class {c['name']}"),
                         source=c.get("source", "longbench"), rank=c.get("rank", "random"),
                         shared_fraction=float(c.get("shared_fraction", 0.5)))
        if pc.count <= 0 or pc.rank not in ("top", "tail", "random") or pc.source not in ("longbench", "wikitext") \
                or not 0.0 <= pc.shared_fraction <= 1.0:
            raise ValueError(f"invalid prefix class {c!r}")
        classes.append(pc)
    sc = Scenario(
        name=d["name"], description=d.get("description", ""), seed=int(d["seed"]), duration_s=float(d["duration_s"]),
        n_tenants=n, tenant_weights=_weights(d["tenants"].get("weights"), n, "tenants.weights"),
        tenant_ws_weights=_weights(d["tenants"].get("ws_weights"), n, "tenants.ws_weights"), arrivals=a,
        zipf_s=float(d["prefixes"]["zipf_s"]), shared_prob=float(d["prefixes"].get("shared_prob", 0.5)),
        classes=classes, suffix_tokens=_range(d.get("suffix_tokens", [24, 96]), "suffix_tokens"),
        output_tokens=_range(d.get("output_tokens", [16, 32]), "output_tokens"), extra=d.get("extra", {}))
    if sc.duration_s <= 0 or not 0.0 <= sc.shared_prob <= 1.0 or sc.zipf_s < 0 or n <= 0:
        raise ValueError("invalid scenario: duration_s>0, 0<=shared_prob<=1, zipf_s>=0, tenants.n>0 required")
    return sc


def load(path: str | Path) -> Scenario:
    return from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
