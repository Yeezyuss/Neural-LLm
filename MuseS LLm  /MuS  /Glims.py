from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import MuseGlimmerConfig


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class RMSNorm(nn.Module):
    """Standard RMSNorm, optionally without a learned scale."""

    def __init__(self, size: int, eps: float, with_scale: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size)) if with_scale else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = hidden_states.float() * torch.rsqrt(
            hidden_states.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        if self.weight is not None:
            normalized = normalized * self.weight.float()
        return normalized.to(hidden_states.dtype)


class CenteredRMSNorm(nn.Module):
    """Gemma-style centered RMSNorm used around both Muse sublayers."""

    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = hidden_states.float() * torch.rsqrt(
            hidden_states.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        return (normalized * (1.0 + self.weight.float())).to(hidden_states.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        position_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        frequencies = torch.einsum(
            "bt,d->btd",
            position_ids.float(),
            self.inv_freq.float(),
        )
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        return embedding.cos().to(dtype), embedding.sin().to(dtype)


def rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    first, second = hidden_states.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cosine = cosine.unsqueeze(1)
    sine = sine.unsqueeze(1)
    return (
        query * cosine + rotate_half(query) * sine,
        key * cosine + rotate_half(key) * sine,
    )


def repeat_key_values(hidden_states: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return hidden_states
    batch, heads, sequence, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(
        batch,
        heads,
        groups,
        sequence,
        head_dim,
    )
    return expanded.reshape(batch, heads * groups, sequence, head_dim)


class MuseGlimmerAttention(nn.Module):
    """Gated GQA with local RoPE layers and global NoPE layers."""

    def __init__(self, config: MuseGlimmerConfig, layer_index: int) -> None:
        super().__init__()
        self.config = config
        self.layer_index = layer_index
        self.attention_type = config.attention_type(layer_index)
        self.uses_rope = config.uses_rope(layer_index)
        self.scaling = config.head_dim**-0.5

        self.q_proj = nn.Linear(config.hidden_size, config.query_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.key_value_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.key_value_size, bias=False)
        self.gate_proj = nn.Linear(config.hidden_size, config.query_size, bias=False)
        self.o_proj = nn.Linear(config.query_size, config.hidden_size, bias=False)
        self.qk_norm = RMSNorm(config.head_dim, config.rms_norm_eps, with_scale=False)
        self.rotary = RotaryEmbedding(config.head_dim, config.rope_theta)

    def _project(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, sequence, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(
            batch,
            sequence,
            self.config.num_attention_heads,
            self.config.head_dim,
        ).transpose(1, 2)
        key = self.k_proj(hidden_states).view(
            batch,
            sequence,
            self.config.num_key_value_heads,
            self.config.head_dim,
        ).transpose(1, 2)
        value = self.v_proj(hidden_states).view(
            batch,
            sequence,
            self.config.num_key_value_heads,
            self.config.head_dim,
        ).transpose(1, 2)

        query = self.qk_norm(query) * self.config.qk_scale_factor
        key = self.qk_norm(key)
        if self.uses_rope:
            cosine, sine = self.rotary(position_ids, query.dtype)
            query, key = apply_rope(query, key, cosine, sine)
        return query, key, value

    def _local_mask(self, sequence: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(sequence, device=device)
        query_positions = positions[:, None]
        key_positions = positions[None, :]
        return (
            (key_positions <= query_positions)
            & (key_positions > query_positions - self.config.sliding_window)
        ).view(1, 1, sequence, sequence)

    def _finish(self, attention: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, _, sequence, _ = attention.shape
        attention = attention.transpose(1, 2).reshape(batch, sequence, self.config.query_size)
        gate = torch.sigmoid(self.gate_proj(hidden_states))
        return self.o_proj(attention * gate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        query, key, value = self._project(hidden_states, position_ids)
        key = repeat_key_values(key, self.config.num_key_value_groups)
        value = repeat_key_values(value, self.config.num_key_value_groups)
        dropout = self.config.attention_dropout if self.training else 0.0

        if self.attention_type == "local":
            attention = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=self._local_mask(hidden_states.size(1), hidden_states.device),
                dropout_p=dropout,
                scale=self.scaling,
            )
        else:
            attention = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=dropout,
                is_causal=True,
                scale=self.scaling,
            )
        return self._finish(attention, hidden_states)

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        position: int,
        cache: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        position_ids = torch.full(
            (hidden_states.size(0), 1),
            position,
            device=hidden_states.device,
            dtype=torch.long,
        )
        query, key, value = self._project(hidden_states, position_ids)
        if cache is not None:
            key = torch.cat((cache["key"], key), dim=2)
            value = torch.cat((cache["value"], value), dim=2)
        if self.attention_type == "local" and key.size(2) > self.config.sliding_window:
            key = key[:, :, -self.config.sliding_window :]
            value = value[:, :, -self.config.sliding_window :]

        next_cache = {"key": key, "value": value}
        repeated_key = repeat_key_values(key, self.config.num_key_value_groups)
        repeated_value = repeat_key_values(value, self.config.num_key_value_groups)
        attention = F.scaled_dot_product_attention(
            query,
            repeated_key,
            repeated_value,
            scale=self.scaling,
        )
        return self._finish(attention, hidden_states), next_cache


class SwiGLU(nn.Module):
    def __init__(self, config: MuseGlimmerConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(self, config: MuseGlimmerConfig, layer_index: int) -> None:
        super().__init__()
        self.self_attn = MuseGlimmerAttention(config, layer_index)
        self.mlp = SwiGLU(config)
        self.input_layernorm = CenteredRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(
            config.hidden_size,
            config.post_norm_eps,
        )
        self.pre_feedforward_layernorm = CenteredRMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
        )
        self.post_feedforward_layernorm = CenteredRMSNorm(
            config.hidden_size,
            config.post_norm_eps,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        attention = self.self_attn(self.input_layernorm(hidden_states), position_ids)
        hidden_states = residual + self.post_attention_layernorm(attention)

        residual = hidden_states
        feedforward = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        return residual + self.post_feedforward_layernorm(feedforward)

    def forward_step(
        self,
        hidden_states: torch.Tensor,
        position: int,
        cache: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        residual = hidden_states
        attention, next_cache = self.self_attn.forward_step(
            self.input_layernorm(hidden_states),
            position,
            cache,
        )
        hidden_states = residual + self.post_attention_layernorm(attention)
        residual = hidden_states
        feedforward = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        hidden_states = residual + self.post_feedforward_layernorm(feedforward)
        return hidden_states, next_cache


class MuseGlimmerForCausalLM(nn.Module):
    def __init__(self, config: MuseGlimmerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embedding_norm = RMSNorm(config.hidden_size, config.rms_norm_eps, with_scale=False)
        self.layers = nn.ModuleList(
            [
                MuseGlimmerDecoderLayer(config, layer_index)
                for layer_index in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._initialize_weights)

    def _initialize_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def _softcap_logits(self, logits: torch.Tensor) -> torch.Tensor:
        scale = self.config.final_logit_softcapping
        logits = logits * float(self.config.output_multiplier)
        return torch.tanh(logits / scale) * scale

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> CausalLMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.size(1) > self.config.max_position_embeddings:
            raise ValueError(
                f"sequence length {input_ids.size(1)} exceeds configured maximum "
                f"{self.config.max_position_embeddings}"
            )

        hidden_states = self.embedding_norm(self.token_embedding(input_ids))
        position_ids = torch.arange(
            input_ids.size(1),
            device=input_ids.device,
            dtype=torch.long,
        ).unsqueeze(0).expand(input_ids.size(0), -1)

        for layer in self.layers:
            if self.training and self.config.gradient_checkpointing:
                hidden_states = checkpoint(
                    layer,
                    hidden_states,
                    position_ids,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(hidden_states, position_ids)

        logits = self._softcap_logits(self.lm_head(self.final_norm(hidden_states)))
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                labels.reshape(-1),
            )
        return CausalLMOutput(logits=logits, loss=loss)

    def forward_step(
        self,
        input_ids: torch.Tensor,
        cache: dict | None = None,
    ) -> tuple[torch.Tensor, dict]:
        if input_ids.shape[1:] != (1,):
            raise ValueError("forward_step expects exactly one token per batch")
        if cache is None:
            cache = {
                "position": 0,
                "layers": [None] * self.config.num_hidden_layers,
            }
        position = int(cache["position"])
        if position >= self.config.max_position_embeddings:
            raise ValueError("decode cache exceeded max_position_embeddings")

        hidden_states = self.embedding_norm(self.token_embedding(input_ids))
        next_layer_caches = []
        for layer, layer_cache in zip(self.layers, cache["layers"], strict=True):
            hidden_states, next_cache = layer.forward_step(
                hidden_states,
                position,
                layer_cache,
            )
            next_layer_caches.append(next_cache)
        logits = self._softcap_logits(self.lm_head(self.final_norm(hidden_states)))
        return logits, {
            "position": position + 1,
            "layers": next_layer_caches,
        }

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 50,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must contain at least one token")
        if input_ids.size(0) != 1:
            raise ValueError("cached generation currently supports batch size one")

        was_training = self.training
        self.eval()
        generated = input_ids
        cache = None
        logits = None
        for position in range(input_ids.size(1)):
            logits, cache = self.forward_step(input_ids[:, position : position + 1], cache)

        for _ in range(max_new_tokens):
            assert logits is not None
            next_logits = logits[:, -1]
            if temperature <= 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if 0 < top_k < next_logits.size(-1):
                    values, indices = torch.topk(next_logits, top_k, dim=-1)
                    probabilities = F.softmax(values, dim=-1)
                    sampled = torch.multinomial(probabilities, num_samples=1)
                    next_token = indices.gather(-1, sampled)
                else:
                    next_token = torch.multinomial(
                        F.softmax(next_logits, dim=-1),
                        num_samples=1,
                    )
            generated = torch.cat((generated, next_token), dim=1)
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break
            logits, cache = self.forward_step(next_token, cache)

        if was_training:
            self.train()
        return generated

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
