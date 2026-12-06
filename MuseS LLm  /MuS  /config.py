from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class MuseGlimmerConfig:
    """Text-only Muse Glimmer configuration scaled for TinyStories.

    The upstream 30B model uses a 3 local : 1 global attention rhythm. Local
    layers use RoPE while global layers are NoPE. The vision tower is outside
    this configuration because TinyStories has no image inputs.
    """

    vocab_size: int = 8192
    hidden_size: int = 384
    intermediate_size: int = 1152
    num_hidden_layers: int = 24
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    head_dim: int = 64
    max_position_embeddings: int = 256
    sliding_window: int = 128
    rope_theta: float = 500_000.0
    qk_scale_factor: float = 3.87
    final_logit_softcapping: float = 20.0
    output_multiplier: float | None = None
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    initializer_range: float = 0.02
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = False
    gradient_checkpointing: bool = True

    def __post_init__(self) -> None:
        positive_dimensions = {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "max_position_embeddings": self.max_position_embeddings,
        }
        invalid = [name for name, value in positive_dimensions.items() if value <= 0]
        if invalid:
            raise ValueError(f"configuration dimensions must be positive: {', '.join(invalid)}")
        if self.num_hidden_layers <= 0 or self.num_hidden_layers % 4:
            raise ValueError(
                "num_hidden_layers must be a positive multiple of four to preserve "
                "Muse Glimmer's local/local/local/global rhythm"
            )
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for rotary position embeddings")
        if self.sliding_window <= 0:
            raise ValueError("sliding_window must be positive")
        if self.sliding_window > self.max_position_embeddings:
            raise ValueError("sliding_window cannot exceed max_position_embeddings")
        if self.output_multiplier is None:
            self.output_multiplier = math.sqrt(256.0 / self.hidden_size)
        elif self.output_multiplier <= 0:
            raise ValueError("output_multiplier must be positive")

    @property
    def query_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def key_value_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def estimated_parameter_count(self) -> int:
        embedding = self.vocab_size * self.hidden_size
        output = 0 if self.tie_word_embeddings else embedding
        attention = (
            self.hidden_size * self.query_size
            + 2 * self.hidden_size * self.key_value_size
            + self.hidden_size * self.query_size
            + self.query_size * self.hidden_size
        )
        feedforward = 3 * self.hidden_size * self.intermediate_size
        layer_norms = 4 * self.hidden_size
        final_norm = self.hidden_size
        return embedding + output + self.num_hidden_layers * (
            attention + feedforward + layer_norms
        ) + final_norm

    def attention_type(self, layer_index: int) -> str:
        if not 0 <= layer_index < self.num_hidden_layers:
            raise IndexError(f"layer index {layer_index} is out of range")
        return "global" if layer_index % 4 == 3 else "local"

    def uses_rope(self, layer_index: int) -> bool:
        return self.attention_type(layer_index) == "local"

    @classmethod
    def from_json(cls, path: str | Path) -> "MuseGlimmerConfig":
        with Path(path).open(encoding="utf-8") as handle:
            return cls(**json.load(handle))

    def to_dict(self) -> dict:
        return asdict(self)
