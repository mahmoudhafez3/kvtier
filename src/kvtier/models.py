"""Model facts used by the cost model and by working-set accounting.

KV bytes per token = 2 (K and V) * layers * kv_heads * head_dim * bytes_per_element (FP16 = 2).
Values were computed from each model's config.json at the pinned revision (see data/datasets.lock.json
for tokenizer revisions); `kv_bytes_per_token_from_config` reproduces them from a config dict.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFacts:
    name: str
    hf_repo: str
    revision: str
    layers: int
    kv_heads: int
    head_dim: int
    attn_heads: int
    hidden: int
    max_positions: int
    license: str
    intermediate: int = 0

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * 2  # FP16

    @property
    def attn_dim(self) -> int:
        """Width of the attention output (heads x head_dim): sets the attention FLOPs per token pair."""
        return self.attn_heads * self.head_dim

    @property
    def nonembedding_params(self) -> int:
        """Weight matrices that each token multiplies through (q,k,v,o and gate/up/down per layer)."""
        attn = 2 * self.hidden * self.attn_dim + 2 * self.hidden * self.kv_heads * self.head_dim
        return self.layers * (attn + 3 * self.hidden * self.intermediate)


QWEN2_5_1_5B = ModelFacts("qwen2.5-1.5b-instruct", "Qwen/Qwen2.5-1.5B-Instruct",
                          "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", 28, 2, 128, 12, 1536, 32768, "apache-2.0", 8960)
QWEN1_5_1_8B = ModelFacts("qwen1.5-1.8b", "Qwen/Qwen1.5-1.8B",
                          "7846de7ed421727b318d6605a0bfab659da2c067", 24, 16, 128, 16, 2048, 32768, "tongyi-qianwen", 5504)

MODELS = {m.name: m for m in (QWEN2_5_1_5B, QWEN1_5_1_8B)}


def kv_bytes_per_token_from_config(cfg: dict, bytes_per_element: int = 2) -> int:
    heads = cfg["num_attention_heads"]
    kv = cfg.get("num_key_value_heads", heads)
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    return 2 * cfg["num_hidden_layers"] * kv * head_dim * bytes_per_element
