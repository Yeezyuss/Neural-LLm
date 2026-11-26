# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import json
import math
import os
import re
import types
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, EnumMeta
from pathlib import Path
from typing import (TYPE_CHECKING, Annotated, Any, Callable, ClassVar, Dict,
                    List, Literal, NamedTuple, NoReturn, Optional, Set, Tuple,
                    Type, TypeAlias, TypeVar, Union, get_args, get_origin)

import torch
import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict
from pydantic import Field as PydanticField
from pydantic import (NonNegativeFloat, NonNegativeInt, PositiveInt,
                      PrivateAttr, StrictInt, TypeAdapter, field_validator,
                      model_validator)
from strenum import StrEnum
from transformers import PreTrainedTokenizerBase

from tensorrt_llm.checkpoint_format import CheckpointFormat

try:
    from ray.util.placement_group import PlacementGroup
except ImportError:
    PlacementGroup = None

from tensorrt_llm._torch.peft.lora.config import (
    LoraConfig, get_default_trtllm_modules_to_hf_modules)
from tensorrt_llm.bindings.internal.batch_manager import LinearCacheType

from .._errors import ConfigInputError
from .._utils import (_str_to_torch_dtype_dict, is_sm_100f, mpi_rank,
                      prefer_pinned)

# yapf: disable
# isort: off
from ..bindings.executor import (CacheTransceiverBackendType as _CacheTransceiverBackendType,
                                 CacheTransceiverConfig as _CacheTransceiverConfig,
                                 CapacitySchedulerPolicy as _CapacitySchedulerPolicy,
                                 ContextChunkingPolicy as _ContextChunkingPolicy,
                                 DecodingConfig,
                                 DynamicBatchConfig as _DynamicBatchConfig,
                                 KvCacheConfig as _KvCacheConfig,
                                 PeftCacheConfig as _PeftCacheConfig,
                                 SchedulerConfig as _SchedulerConfig) # isort: skip
from ..bindings.internal.algorithms import AgentTreeConfig as _AgentTreeConfig  # isort: skip
# isort: on

# yapf: enable
from ..logger import logger
from ..mapping import CpType, Mapping
from ..models.modeling_utils import QuantAlgo, QuantConfig
from ..sampling_params import BatchedLogitsProcessor
from ..tokenizer import TOKENIZER_ALIASES  # noqa: F401
from ..tokenizer import load_custom_tokenizer
from ..usage.config import UsageContext  # noqa: F401
from ..usage.config import TelemetryConfig, TelemetryField
from ..watermark.config import WatermarkConfig
from .tokenizer import TokenizerBase, tokenizer_factory
from .utils import (StrictBaseModel, generate_api_docs_as_docstring,
                    get_type_repr)

TypeBaseModel = TypeVar("T", bound=BaseModel)

# Serving input aliases are shared by runtime construction and editor schemas.
SERVE_CONFIG_ALIASES = {"hf_revision": "revision"}
SERVE_CLI_CONFIG_FIELDS = {
    "kv_cache_config": {
        "free_gpu_memory_fraction": "free_gpu_memory_fraction",
        "kv_cache_dtype": "dtype",
    },
    "multimodal_config": {
        "video_pruning_rate": "video_pruning_rate"
    },
}

if TYPE_CHECKING:
    # Runtime methods import QSA params locally to avoid loading the sparse
    # backend while llm_args is defining its public configuration models.
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.attention.backends.sparse.qsa import (
        QSASparseMetadataParams, QSASparseParams)
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import MoEImplRequest
    from tensorrt_llm._torch.virtual_memory import \
        RestoreMode as _VirtualMemoryRestoreMode
else:
    # RestoreMode is also used as a runtime base class below; the QSA names
    # appear only in quoted annotations and need no runtime placeholders.
    _VirtualMemoryRestoreMode = Enum


def Field(default: Any = ...,
          *,
          status: Optional[Literal["prototype", "beta", "deprecated"]] = None,
          telemetry: Optional[Union[bool, Dict[str, Any],
                                    TelemetryField]] = None,
          **kwargs: Any) -> Any:
    """Custom Field wrapper that adds status and telemetry metadata.

    Args:
        default: The default value for the field
        status: Optional status indicator that gets added to json_schema_extra.
            - None: Stable.
            - "beta": Recommended for use per the latest documentation.
            - "prototype": Not yet stable and subject to breaking changes; intended for experimentation only.
        telemetry: Optional field-local telemetry override for LLM API config
            capture. Type-safe fields (categorical/numeric) auto-enroll; pass
            telemetry=TelemetryField.categorical(...) to opt an otherwise unsafe
            categorical branch in with exact allowed values, or telemetry=False
            to opt a type-safe field out.
        **kwargs: All other arguments passed to the original Pydantic Field.
            json_schema_extra must be a dict when status or telemetry is set.

    Returns:
        A Pydantic FieldInfo object with extra metadata added to
        json_schema_extra if provided.
    """
    telemetry_explicit_exclude = telemetry is False
    telemetry_requested = telemetry is not None and not telemetry_explicit_exclude

    if status is not None or telemetry_requested or telemetry_explicit_exclude:
        trtllm_schema_extra: dict[str, Any] = {}
        json_schema_extra = kwargs.get('json_schema_extra')
        if json_schema_extra is None:
            json_schema_extra = {}
        if status is not None:
            trtllm_schema_extra['status'] = status
        if telemetry_explicit_exclude:
            # Honored opt-out sentinel: excludes a type-safe-but-sensitive field
            # from capture. Consumed by build_capture_manifest's selection rule.
            trtllm_schema_extra['telemetry'] = {"exclude": True}
        elif telemetry_requested:
            if isinstance(telemetry, TelemetryField):
                telemetry_metadata = telemetry.as_json_schema_extra()
            elif telemetry is True:
                telemetry_metadata = {}
            elif isinstance(telemetry, dict):
                telemetry_metadata = dict(telemetry)
            else:
                raise TypeError(
                    "telemetry must be bool, dict, or TelemetryField")
            trtllm_schema_extra['telemetry'] = telemetry_metadata
        if not isinstance(json_schema_extra, dict):
            raise TypeError(
                "json_schema_extra must be a dict when status or telemetry metadata is set"
            )
        kwargs['json_schema_extra'] = {
            **json_schema_extra,
            **trtllm_schema_extra
        }

    return PydanticField(default, **kwargs)


def _get_trtllm_json_schema_extra(field_info: Any) -> dict[str, Any]:
    json_schema_extra = getattr(field_info, "json_schema_extra", None)
    return json_schema_extra if isinstance(json_schema_extra, dict) else {}


class BaseCudaGraphConfig(StrictBaseModel):
    """Common configuration for CUDA graphs."""
    # List of batch sizes to create CUDA graphs for.
    batch_sizes: Optional[List[int]] = Field(
        default=None,
        description="List of batch sizes to create CUDA graphs for.")

    max_batch_size: NonNegativeInt = Field(
        default=0, description="Maximum batch size for CUDA graphs.")

    enable_padding: bool = Field(
        default=False,
        description=
        "If true, batches are rounded up to the nearest cuda_graph_batch_size. This is usually a net win for performance."
    )

    @model_validator(mode='after')
    def validate_base_cuda_graph_config(self) -> 'BaseCudaGraphConfig':
        """Validate CUDA graph configuration.

        Ensures that:
        1. If batch_sizes is provided, max_batch_size is derived as max(batch_sizes).
           If max_batch_size was already set it must be compatible (equal to max(batch_sizes));
           otherwise an error is raised.
        2. If only max_batch_size is provided, batch_sizes is generated from it.
        3. If neither is provided, a default max_batch_size of 128 is used.
        """
        if self.batch_sizes:
            self.batch_sizes = sorted(self.batch_sizes)
            derived_max = max(self.batch_sizes)
            if self.max_batch_size == 0:
                self.max_batch_size = derived_max
            elif self.max_batch_size != derived_max:
                raise ValueError(
                    "CudaGraphConfig.max_batch_size is incompatible with "
                    "CudaGraphConfig.batch_sizes. When both are provided, "
                    "max_batch_size must equal max(batch_sizes).\n"
                    f"CudaGraphConfig.batch_sizes: {self.batch_sizes}, "
                    f"max(batch_sizes): {derived_max}, "
                    f"CudaGraphConfig.max_batch_size: {self.max_batch_size}")
        else:
            max_batch_size = self.max_batch_size or 128
            generated_sizes = self._generate_cuda_graph_batch_sizes(
                max_batch_size, self.enable_padding)
            self.batch_sizes = generated_sizes
            self.max_batch_size = max_batch_size

        return self

    @staticmethod
    def _generate_cuda_graph_batch_sizes(max_batch_size: int,
                                         enable_padding: bool) -> List[int]:
        """Generate a list of batch sizes for CUDA graphs.

        Args:
            max_batch_size: Maximum batch size to generate up to
            enable_padding: Whether padding is enabled, which affects the batch size distribution

        Returns:
            List of batch sizes to create CUDA graphs for
        """
        if enable_padding:
            # Start with [1, 2, 4, 8, 16, 24, ..., 128] (multiples of 8)
            batch_sizes = [1, 2, 4] + [i * 8 for i in range(1, 17)]
            # Sliding 64: extend by increments of 64 up to max_batch_size
            while batch_sizes[-1] + 64 <= max_batch_size:
                batch_sizes.append(batch_sizes[-1] + 64)
        else:
            batch_sizes = list(range(1, 32)) + [32, 64, 128]
            # Add powers of 2 up to max_batch_size
            batch_sizes += [
                2**i for i in range(8, math.ceil(math.log(max_batch_size, 2)))
            ]

        # Filter and sort batch sizes for both branches
        batch_sizes = sorted(
            [size for size in batch_sizes if size <= max_batch_size])

        # Add max_batch_size if not already included
        if not batch_sizes or max_batch_size != batch_sizes[-1]:
            batch_sizes.append(max_batch_size)

        return batch_sizes


class DecodeCudaGraphConfig(BaseCudaGraphConfig):
    """CUDA graph configuration for decode requests."""

    mode: Literal["decode"] = Field(
        default="decode", description="CUDA graph configuration mode.")

    sampling_variants: Optional[List[Literal[
        "greedy", "advanced", "temperature_only"]]] = Field(
            default=None,
            min_length=1,
            description=
            "Sampling variants captured as CUDA graphs with one-engine speculative "
            "decoding. 'greedy' serves decode batches whose requests all decode "
            "greedily; 'advanced' serves batches with a sampled request, one whose "
            "temperature, top-k, top-p or min-p does not resolve to greedy decoding "
            "(a seed or a penalty alone does not); 'temperature_only' serves sampled "
            "batches whose sampled requests are unseeded and set only a temperature of at least 1e-4, where the "
            "target tokens are sampled from vocabulary-sharded logits: MTP-Eagle "
            "one-model decode with spec-decode fast paths, or with "
            "TLLM_SPEC_VOCAB_PARALLEL_TEMPERATURE=1 and an eligible vocabulary-sharded "
            "LM head. Both MTP-Eagle paths require tensor parallelism without attention DP, "
            "relaxed acceptance, guided decoding or watermark_config. Embedded "
            "DSpark drafts in the target checkpoint (the DeepSeek-V4 "
            "family) support this with tensor parallelism, or with attention DP and "
            "enable_lm_head_tp_in_adp. Both need no rejection sampling or "
            "penalties; elsewhere the first capture rejects it. By default every "
            "variant the engine supports is captured. "
            "Without 'temperature_only', temperature-only batches use "
            "'advanced'. Without 'greedy', greedy batches use the sampled graphs "
            "('temperature_only' if listed, else 'advanced') and still decode "
            "greedily, but add sampling-parameter and RNG-state uploads, take the "
            "sampled path in eager steps too, can break exact ties differently on "
            "'advanced', and lose the argmax fast paths: with rejection sampling, "
            "argmax drafting and its LM-head-TP path, and the vocabulary-sharded "
            "target argmax where the model has one (models with the spec-decode fast "
            "paths and embedded DSpark drafts keep it by listing "
            "'temperature_only', unless they use rejection sampling; DFlash with "
            "tensor parallelism keeps its shard selection "
            "without rejection sampling and with advanced_sampling_mode "
            "'no_topk_no_topp'). Without 'advanced', a sampled batch that "
            "'temperature_only' does not serve runs eagerly; under attention DP the "
            "whole step then runs eagerly on every rank.",
            status="prototype")

    @field_validator("sampling_variants")
    @classmethod
    def validate_sampling_variants(
            cls, v: Optional[List[str]]) -> Optional[List[str]]:
        """Reject a repeated variant."""
        if v is not None and len(set(v)) != len(v):
            raise ValueError("sampling_variants must not repeat a variant")
        return v

    @staticmethod
    def _merge_schedule_keys(batch_sizes: List[int],
                             schedule: dict[int, int]) -> List[int]:
        """Merge draft_len_schedule keys into batch_sizes so that each schedule threshold has a corresponding CUDA graph.

        e.g. draft_len_schedule={100:4, 200:3, 300:2} adds 100, 200, 300
        into batch_sizes.

        Args:
            batch_sizes: Sorted list of existing CUDA graph batch sizes.
            schedule: draft_len_schedule mapping batch-size thresholds to
                draft lengths.

        Returns:
            Sorted, deduplicated list of batch sizes.
        """
        max_bs = batch_sizes[-1]
        extra = sorted(bs for bs in schedule if bs <= max_bs)
        if not extra:
            return batch_sizes

        merged = []
        i, j = 0, 0
        while i < len(batch_sizes) and j < len(extra):
            if batch_sizes[i] < extra[j]:
                merged.append(batch_sizes[i])
                i += 1
            elif batch_sizes[i] > extra[j]:
                merged.append(extra[j])
                j += 1
            else:
                merged.append(batch_sizes[i])
                i += 1
                j += 1
        merged.extend(batch_sizes[i:])
        merged.extend(extra[j:])
        return merged


# Symbolic dim names allowed in EncodeExtraInputSpec.shape; a spec uses exactly
# one. "num_tokens" resolves to the padded token bucket, "batch_size" to the
# padded request count (per-request features that ignore sequence length).
_ENCODE_EXTRA_INPUT_SYMBOLIC_DIMS: Tuple[str,
                                         ...] = ("num_tokens", "batch_size")

# Encode-only inputs the encoder runner builds itself; callers cannot supply them
# as model_kwargs.
ENCODER_RUNNER_MANAGED_INPUTS: frozenset[str] = frozenset({
    "input_ids",
    "seq_lens",
    "multi_item_part_lens",
    "attn_metadata",
    "return_context_logits",
})
# Names that may not be declared as extra model inputs. position_ids may be
# passed through (the runner consumes it) but cannot name an extra input.
ENCODER_RESERVED_INPUT_NAMES: frozenset[str] = (ENCODER_RUNNER_MANAGED_INPUTS
                                                | {"position_ids"})


class EncodeExtraInputSpec(StrictBaseModel):
    """Declares an extra encoder-forward tensor kwarg for CUDA graph capture.

    One spec is required for every tensor kwarg passed to
    `LLM.encode(..., **model_kwargs)` (e.g. `token_type_ids` for BERT). The
    runner backs each with a static buffer sized at the bucket maximum, and
    warmup captures every bucket with a zero-filled stand-in so the graph sees
    the full forward signature before the first real call.

    Only tensors can be declared: a non-tensor kwarg cannot be captured and
    instead forces that `encode()` call onto the eager path. Device is not part
    of the spec: pass tensors where they already live. Each replay copies them
    into the graph's buffer asynchronously, H2D for host tensors and D2D for
    device tensors.
    """

    name: str = Field(
        description="Kwarg name as it appears in the encoder forward() "
        "signature (e.g. \"token_type_ids\").")

    shape: Tuple[Union[Literal["num_tokens", "batch_size"], PositiveInt],
                 ...] = Field(
                     description="Tensor shape. Use exactly one symbolic dim "
                     "from {\"num_tokens\", \"batch_size\"}: \"num_tokens\" "
                     "scales with the packed token bucket (e.g. "
                     "token_type_ids), \"batch_size\" scales with the request "
                     "bucket (e.g. per-request features that are independent "
                     "of sequence length). Remaining dims must be positive "
                     "integer literals (e.g. hidden_size).")

    dtype: str = Field(
        description="Tensor dtype string accepted by tensorrt_llm "
        "(e.g. \"int32\", \"float32\", \"bfloat16\"). See "
        "`tensorrt_llm._utils._str_to_torch_dtype_dict` for the full list.")

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not value or not value.isidentifier():
            raise ValueError(
                f"EncodeExtraInputSpec.name must be a non-empty Python "
                f"identifier, got {value!r}")
        if value in ENCODER_RESERVED_INPUT_NAMES:
            raise ValueError(
                f"EncodeExtraInputSpec.name {value!r} is reserved by the "
                f"encode-only path. Reserved names: "
                f"{sorted(ENCODER_RESERVED_INPUT_NAMES)}")
        return value

    @field_validator("shape")
    @classmethod
    def _validate_shape(
            cls, value: Tuple[Union[str, int],
                              ...]) -> Tuple[Union[str, int], ...]:
        if not value:
            raise ValueError(
                "EncodeExtraInputSpec.shape must contain at least one "
                "dimension")
        symbolic_count = sum(
            1 for d in value
            if isinstance(d, str) and d in _ENCODE_EXTRA_INPUT_SYMBOLIC_DIMS)
        if symbolic_count != 1:
            raise ValueError(
                f"EncodeExtraInputSpec.shape must contain exactly one "
                f"symbolic dim from {_ENCODE_EXTRA_INPUT_SYMBOLIC_DIMS} "
                f"(a tensor may use \"num_tokens\" OR \"batch_size\", never "
                f"both), got shape={value} with {symbolic_count} symbolic dims")
        return value

    @field_validator("dtype")
    @classmethod
    def _validate_dtype(cls, value: str) -> str:
        if value not in _str_to_torch_dtype_dict:
            raise ValueError(
                f"EncodeExtraInputSpec.dtype {value!r} is not supported. "
                f"Supported dtypes: {sorted(_str_to_torch_dtype_dict)}")
        return value

    def resolve_shape(self, num_tokens: int,
                      batch_size: int) -> Tuple[int, ...]:
        """Substitute the symbolic dim with the matching size, leaving literals alone.

        Each spec uses exactly one symbolic dim (validated). The caller passes
        both candidate sizes; only the one this spec actually uses is consumed.
        """
        resolved: List[int] = []
        for d in self.shape:
            if d == "num_tokens":
                resolved.append(num_tokens)
            elif d == "batch_size":
                resolved.append(batch_size)
            else:
                resolved.append(int(d))
        return tuple(resolved)

    def symbolic_dim(self) -> Tuple[str, int]:
        """Return ``(name, axis)`` of the spec's single symbolic dim.

        The shape validator guarantees exactly one symbolic dim is present.
        """
        for axis, d in enumerate(self.shape):
            if isinstance(d, str) and d in _ENCODE_EXTRA_INPUT_SYMBOLIC_DIMS:
                return d, axis
        # Unreachable: validator enforces exactly-one occurrence.
        raise ValueError(
            f"EncodeExtraInputSpec.shape={self.shape} has no symbolic dim")

    def torch_dtype(self) -> torch.dtype:
        return _str_to_torch_dtype_dict[self.dtype]


class EncodeCudaGraphConfig(BaseCudaGraphConfig):
    """CUDA graph configuration for encode-only requests (``LLM.encode()``).

    A graph is captured at startup for every feasible combination of
    ``batch_sizes``, ``num_tokens`` and ``seq_lens``. A batch runs the graph
    for its (batch size, total tokens, longest request) shape, rounded up when
    ``enable_padding`` is set, and runs eagerly if no graph matches.

    Example::

        cuda_graph_config = EncodeCudaGraphConfig(
            batch_sizes=[1, 2, 4, 8],
            num_tokens=[128, 256, 512],
            seq_lens=[64, 128],
            enable_padding=True,
            extra_model_inputs=[
                EncodeExtraInputSpec(name="token_type_ids",
                                     shape=("num_tokens",),
                                     dtype="int32"),
            ],
        )
        llm = LLM(model, encode_only=True, cuda_graph_config=cuda_graph_config)
        # token_type_ids: one value per token, prompts packed in order.
        outputs = llm.encode(prompts, token_type_ids=token_type_ids)
    """

    mode: Literal["encode"] = Field(
        default="encode", description="CUDA graph configuration mode.")

    num_tokens: Optional[List[PositiveInt]] = Field(
        default=None,
        min_length=1,
        description=
        "List of total token counts (sum of all per-request sequence lengths "
        "in a batch) to create encoder CUDA graphs for. Required for an "
        "encoder that packs a variable number of tokens per request; ignored "
        "by an encoder whose input is a fixed-shape per-request feature "
        "tensor, which derives this from the model.")

    max_num_token: NonNegativeInt = Field(
        default=0,
        description="Maximum total number of tokens for encoder CUDA graphs. If "
        "`num_tokens` is provided, must equal max(num_tokens); otherwise "
        "`num_tokens` is generated from this value. Ignored by a fixed-shape "
        "feature encoder.")

    seq_lens: Optional[List[PositiveInt]] = Field(
        default=None,
        min_length=1,
        description=
        "List of max per-request sequence lengths to create encoder CUDA "
        "graphs for. Required for an encoder that packs a variable number of "
        "tokens per request; ignored by an encoder whose input is a "
        "fixed-shape per-request feature tensor, which derives this from the "
        "model.")

    max_seq_len: NonNegativeInt = Field(
        default=0,
        description=
        "Maximum per-request sequence length for encoder CUDA graphs. If "
        "`seq_lens` is provided, must equal max(seq_lens); otherwise "
        "`seq_lens` is generated from this value. Ignored by a fixed-shape "
        "feature encoder.")

    extra_model_inputs: List[EncodeExtraInputSpec] = Field(
        default_factory=list,
        description=
        "Tensor kwargs (beyond input_ids / position_ids) that LLM.encode() "
        "passes to the encoder forward() under CUDA graphs. Each is backed "
        "by a static buffer sized along its symbolic dim at the bucket "
        "maximum (`num_tokens` → `max(num_tokens)`, `batch_size` → "
        "`max(batch_sizes)`). With encoder CUDA graphs enabled, every tensor "
        "kwarg passed to encode() must be declared here, and every declared "
        "input must be passed on every call. Tensors may be on host or "
        "device.")

    @model_validator(mode='after')
    def validate_encoder_cuda_graph_config(self) -> 'EncodeCudaGraphConfig':
        # Encoder fields — only generate defaults when the user opted in by
        # setting at least one of num_tokens / max_num_token. Leaving both at
        # the defaults keeps encoder CUDA graphs disabled. Same for seq_lens / max_seq_len.
        if self.num_tokens:
            self.num_tokens = sorted(self.num_tokens)
            derived_max_nt = max(self.num_tokens)
            if self.max_num_token == 0:
                self.max_num_token = derived_max_nt
            elif self.max_num_token != derived_max_nt:
                raise ValueError(
                    "CudaGraphConfig.max_num_token is incompatible with "
                    "CudaGraphConfig.num_tokens. When both are provided, "
                    "max_num_token must equal max(num_tokens).\n"
                    f"CudaGraphConfig.num_tokens: {self.num_tokens}, "
                    f"max(num_tokens): {derived_max_nt}, "
                    f"CudaGraphConfig.max_num_token: {self.max_num_token}")
        elif self.max_num_token > 0:
            self.num_tokens = self._generate_cuda_graph_num_tokens(
                self.max_num_token, self.enable_padding)

        if self.seq_lens:
            self.seq_lens = sorted(self.seq_lens)
            derived_max_sl = max(self.seq_lens)
            if self.max_seq_len == 0:
                self.max_seq_len = derived_max_sl
            elif self.max_seq_len != derived_max_sl:
                raise ValueError(
                    "CudaGraphConfig.max_seq_len is incompatible with "
                    "CudaGraphConfig.seq_lens. When both are provided, "
                    "max_seq_len must equal max(seq_lens).\n"
                    f"CudaGraphConfig.seq_lens: {self.seq_lens}, "
                    f"max(seq_lens): {derived_max_sl}, "
                    f"CudaGraphConfig.max_seq_len: {self.max_seq_len}")
        elif self.max_seq_len > 0:
            self.seq_lens = self._generate_cuda_graph_seq_lens(
                self.max_seq_len, self.enable_padding)

        if self.extra_model_inputs:
            seen_names: Set[str] = set()
            for spec in self.extra_model_inputs:
                if spec.name in seen_names:
                    raise ValueError(
                        f"EncodeCudaGraphConfig.extra_model_inputs contains "
                        f"duplicate name {spec.name!r}")
                seen_names.add(spec.name)

        return self

    @staticmethod
    def _generate_cuda_graph_num_tokens(max_num_token: int,
                                        enable_padding: bool) -> List[int]:
        """Generate a list of total token counts for encoder CUDA graphs.

        Args:
            max_num_token: Maximum total tokens to generate up to.
            enable_padding: Whether padding is enabled, which affects the
                size distribution.

        Returns:
            List of total token counts to create encoder CUDA graphs for.
        """
        if enable_padding:
            # Coarser: aligned with piecewise CUDA graph capture sizes.
            sizes = [2**i for i in range(8)]  # 1, 2, 4 .. 128
            sizes += list(range(256, 3073, 256))  # 256, 512, ..., 3072
        else:
            # Finer: progressively coarser steps.
            sizes = [2**i for i in range(5)]  # 1, 2, 4 .. 16
            sizes += list(range(16, 65, 16))  # 16, 32, ..., 64
            sizes += list(range(96, 257, 32))  # 96, 128, ..., 256
            sizes += list(range(384, 1025, 128))  # 384, 512, ..., 1024
            sizes += list(range(1280, 3073, 256))  # 1280, 1536, ..., 3072

        # Beyond the base range: powers of 2 up to max_num_token.
        p = 4096
        while p < max_num_token:
            sizes.append(p)
            p *= 2

        sizes = sorted(set(s for s in sizes if s <= max_num_token))
        if not sizes or sizes[-1] != max_num_token:
            sizes.append(max_num_token)

        return sizes

    @staticmethod
    def _generate_cuda_graph_seq_lens(max_seq_len: int,
                                      enable_padding: bool) -> List[int]:
        """Generate a list of max per-request sequence lengths for encoder CUDA graphs.

        Args:
            max_seq_len: Maximum per-request sequence length to generate up to.
            enable_padding: Whether padding is enabled, which affects the
                size distribution.

        Returns:
            List of max sequence lengths to create encoder CUDA graphs for.
        """
        if enable_padding:
            # Coarser buckets for rounding up.
            sizes = [2**i for i in range(7)]  # 1, 2, 4 .. 64
            sizes += list(range(128, 1025, 128))  # 128, 256, ..., 1024
        else:
            # Finer: progressive steps for exact matching.
            sizes = list(range(1, 9))  # 1 .. 8
            sizes += list(range(16, 65, 8))  # 16, 24, ..., 64
            sizes += list(range(96, 257, 32))  # 96, 128, ..., 256
            sizes += list(range(320, 513, 64))  # 320, 384, 448, 512
            sizes += list(range(640, 1025, 128))  # 640, 768, 896, 1024

        # Beyond the base range: powers of 2 up to max_seq_len.
        p = 2048
        while p < max_seq_len:
            sizes.append(p)
            p *= 2

        sizes = sorted(set[Any | int](s for s in sizes if s <= max_seq_len))
        if not sizes or sizes[-1] != max_seq_len:
            sizes.append(max_seq_len)

        return sizes


def validate_token_encoder_bucket_config(
        num_tokens: Optional[List[int]],
        seq_lens: Optional[List[int]],
        *,
        stays_eager: bool = False) -> Optional[str]:
    """Why a packed-token encoder cannot capture with these buckets, or None.

    Answers for token encoders (T5, BART) only; a fixed-shape feature encoder
    derives both dimensions from the model, so the caller establishes which
    kind it has first. Returned rather than raised because callers differ:
    encode-only warns and stays eager (`stays_eager`), the rest raise.
    """
    missing = []
    if not num_tokens:
        missing.append("num_tokens/max_num_token")
    if not seq_lens:
        missing.append("seq_lens/max_seq_len")
    if not missing:
        return None
    head = (f"Encoder CUDA graph configuration has {' and '.join(missing)} "
            "unset. This model's encoder consumes packed tokens, so it needs "
            "both dimensions")
    if stays_eager:
        return f"{head}; the encode step stays eager."
    return (f"{head}: specify e.g. EncodeCudaGraphConfig(max_batch_size=64, "
            "num_tokens=[128, 256, 512], max_seq_len=128, "
            "enable_padding=True), or drop encoder_cuda_graph_config to run "
            "the encoder eagerly.")


# For CudaGraphConfig's backward compatibility
CudaGraphConfig = DecodeCudaGraphConfig

CudaGraphConfigInput: TypeAlias = Union[DecodeCudaGraphConfig,
                                        EncodeCudaGraphConfig]
CudaGraphConfigType: TypeAlias = Annotated[
    CudaGraphConfigInput,
    Field(discriminator="mode"),
]


class MultimodalEncoderCudaGraphConfig(StrictBaseModel):
    """CUDA graph capture for multimodal vision / audio encoders.

    Set `max_batch_size` to generate capture shapes automatically. Advanced users can instead
    specify `buckets`. Replay falls back to eager when no captured shape fits the live workload.

    NOTE: enabling this will lead to higher GPU memory usage. It is usually more beneficial for
    `buckets` corresponding to lesser compute.
    """

    max_batch_size: Optional[PositiveInt] = Field(
        default=None,
        description=
        ("Maximum number of encoder contexts per CUDA graph. Automatically captures every "
         "context count from 1 to this limit, with token capacities derived from the encoder "
         "token budget. Contexts are encoder sequences, such as image or video frame groups "
         "and audio chunks; they are not concurrent requests. Mutually exclusive with buckets."
         ),
        status="prototype",
    )

    max_num_tokens: Optional[PositiveInt] = Field(
        default=None,
        description=
        ("Optional total token capacity for automatically generated graphs. Defaults to "
         "encoder_max_num_tokens, or max_num_tokens when the encoder limit is unset. The "
         "encoder adapter defines token units and layout. Larger workloads run eagerly. "
         "Mutually exclusive with buckets."),
        status="prototype",
    )

    buckets: Optional[list[tuple[PositiveInt, PositiveInt]]] = Field(
        default=None,
        min_length=1,
        description=
        ("Explicit encoder graph buckets as `(total_tokens, num_contexts)` pairs. Each pair "
         "captures one graph sized for up to `total_tokens` real encoder tokens across exactly "
         "`num_contexts` real contexts."),
        status="prototype",
    )

    enable_padding: bool = Field(
        default=True,
        description=
        ("Capture a padded variant of each bucket so partial buckets can replay. Padding works "
         "only when the request has exactly the bucket's `num_contexts` real contexts and no "
         "more than the bucket's `total_tokens` real encoder tokens. The runner appends one "
         "dummy padding context and one reserved padding token internally, so bucket values "
         "should describe only the real workload."),
        status="prototype",
    )

    warmup_steps: PositiveInt = Field(
        default=2,
        description="Warmup iterations to run per bucket before capturing.",
        status="prototype",
    )

    enable_replay_stats: bool = Field(
        default=False,
        description=
        ("Log diagnostic details for encoder CUDA graph bucket hits and misses. "
         "When enabled, each request's bucket decision is logged at INFO."),
        status="prototype",
    )

    @model_validator(mode='after')
    def _normalize(self) -> 'MultimodalEncoderCudaGraphConfig':
        if self.buckets is None:
            if self.max_batch_size is None:
                raise ValueError("Set max_batch_size or explicit buckets.")
            return self
        if self.max_batch_size is not None or self.max_num_tokens is not None:
            raise ValueError("Explicit buckets cannot be combined with "
                             "max_batch_size or max_num_tokens.")
        for total_tokens, num_contexts in self.buckets:
            if total_tokens < num_contexts:
                raise ValueError("`buckets` entries must have total_tokens >= "
                                 "num_contexts.")
        self.buckets = sorted(set(self.buckets))
        return self


_BYTE_STRING_PATTERN = re.compile(r"^\s*(\d+)\s*([kmgt]i?b|b)?\s*$",
                                  re.IGNORECASE)
_BINARY_BYTE_UNITS: dict[Optional[str], int] = {
    None: 1,
    "b": 1,
    "kb": 1024,
    "kib": 1024,
    "mb": 1024**2,
    "mib": 1024**2,
    "gb": 1024**3,
    "gib": 1024**3,
    "tb": 1024**4,
    "tib": 1024**4,
}


def _parse_binary_byte_string(value: Any) -> Any:
    if not isinstance(value, str):
        return value

    match = _BYTE_STRING_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError(
            "Byte strings must be non-negative integers with optional "
            "B/KB/MB/GB/TB or KiB/MiB/GiB/TiB suffix.")

    amount = int(match.group(1))
    unit = match.group(2)
    multiplier = _BINARY_BYTE_UNITS[unit.lower() if unit is not None else None]
    return amount * multiplier


class MultimodalEncoderSchedulingPolicy(StrEnum):
    """Selects how a model that supports item-level MM encoder scheduling runs its encoder.

    Ignored for models that do not support it (they always use legacy inline
    encode).
    """

    DISABLED = "DISABLED"
    """Legacy inline encode: the encoder runs inside the model forward, not as
    a separately scheduled step. Item scheduling and its byte budget are off."""

    DEFAULT = "DEFAULT"
    """Item scheduling (``MultimodalScheduler``): the executor encodes atomic
    MM items as a separate, budgeted step before prefill."""

    EAGER = "EAGER"
    """Item scheduling that advances encoder work for active requests before
    LLM capacity filtering (``MultimodalEagerEncoderScheduler``)."""


# Public attention backends a multimodal encoder can select.
EncoderAttentionBackend = Literal["VANILLA", "TRTLLM", "FLASHINFER"]


class MultimodalConfig(StrictBaseModel):
    """Multimodal model configuration."""

    vision_gpu_normalize: bool = Field(
        default=False,
        description=
        ("Normalize supported uint8 vision inputs on the GPU instead of the CPU. "
         "Applies only to models that opt in and whose processors preserve "
         "the required normalization settings and pixel layout. Unsupported "
         "inputs keep the existing CPU preprocessing path. False (default) "
         "disables GPU normalization."),
        status="prototype",
    )

    encoder_attention_backend: dict[str, EncoderAttentionBackend] | None = Field(
        default=None,
        description=
        ("TensorRT-LLM attention backend for each logical multimodal encoder, "
         "for example {'vision': 'FLASHINFER'}. Public values are VANILLA, TRTLLM, "
         "and FLASHINFER. Image and video share the vision encoder. Only encoders "
         "using TensorRT-LLM Attention support this option; encoders using fixed "
         "attention reject overrides at initialization. Omitted entries retain "
         "their model-specific defaults and the language model's attn_backend "
         "is unchanged. Unsupported encoders or backends raise an error."),
        status="prototype",
        telemetry=False,
    )

    encoder_cuda_graph: dict[str, MultimodalEncoderCudaGraphConfig] | None = Field(
        default=None,
        description=
        ("CUDA graph capture for multimodal encoders, keyed by modality name. "
         "This config is not applied automatically - each model must read "
         "`model_config.multimodal_config.encoder_cuda_graph` and implement capture + replay "
         "via `MultimodalEncoderCudaGraphRunner` (see "
         "`tensorrt_llm/_torch/models/multimodal_encoder_graph.py`)."),
        status="prototype",
    )

    encoder_side_stream_max_ahead: NonNegativeInt = Field(
        default=0,
        description=
        ("Maximum number of pending multimodal requests whose encoder work can be prefetched "
         "on a side CUDA stream ahead of admission. 0 disables side-stream prefetch. "
         "Incompatible with encoder_cuda_graph because graph replay uses static buffers. "
         "Can be combined with encoder_cache_max_bytes; the two memory limits are additive."
         ),
        status="prototype",
    )

    encoder_cache_max_bytes: NonNegativeInt = Field(
        default=134_217_728,  # 128 MiB.
        description=
        ("Target capacity in bytes for reusable multimodal encoder embeddings; "
         "0 disables cross-request reuse. The capacity applies per rank; ranks "
         "do not share a cache. With item scheduling, encoder outputs "
         "still use the model-owned cache and its capacity is at least one legal "
         "encoder iteration; this value can make that cache larger. String values "
         "such as '512MB' and '1GiB' use binary units. Both inline encoding and "
         "item scheduling cache individual items, including those of "
         "mixed-modality requests. "
         "Compatible with side-stream prefetch, which requires inline encoding "
         "(item scheduling rejects it)."),
        status="prototype",
    )

    encoder_scheduling_policy: MultimodalEncoderSchedulingPolicy = Field(
        default=MultimodalEncoderSchedulingPolicy.DEFAULT,
        description=(
            "MM encoder scheduling policy for models that support item-level "
            "encoder scheduling. DISABLED: legacy inline encode (item "
            "scheduling and its byte budget off). DEFAULT: item scheduling. "
            "EAGER: item scheduling that advances encoder work for active "
            "requests before LLM capacity filtering. Ignored for models that "
            "do not support item scheduling. Item scheduling does not support "
            "pipeline parallelism yet: with pipeline_parallel_size > 1, "
            "DEFAULT (explicit or unset) logs a warning and falls back to "
            "legacy inline encode, while EAGER raises an error."),
        status="prototype",
    )

    video_pruning_rate: Optional[float] = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description=
        ("Pruning rate for video frames in multimodal models for Efficient Video Sampling (EVS). "
         "NOTE: this is currently only implemented in nemotron multimodal models. "
         "None (default) disables EVS, values in [0, 1) enable pruning."),
        status="prototype",
    )

    @field_validator('encoder_cache_max_bytes', mode='before')
    @classmethod
    def parse_encoder_cache_max_bytes(cls, value):
        return _parse_binary_byte_string(value)

    @field_validator('encoder_attention_backend', mode='before')
    @classmethod
    def normalize_encoder_attention_backend(cls, value: object) -> object:
        if isinstance(value, dict):
            return {
                name: backend.upper() if isinstance(backend, str) else backend
                for name, backend in value.items()
            }
        return value

    @model_validator(mode='after')
    def validate_encoder_optimization_compatibility(self) -> 'MultimodalConfig':
        if (self.encoder_cuda_graph is not None
                and self.encoder_side_stream_max_ahead > 0):
            raise ValueError(
                "multimodal_config.encoder_cuda_graph and "
                "multimodal_config.encoder_side_stream_max_ahead > 0 are "
                "mutually exclusive. Disable side-stream MM prefetch or "
                "disable MM encoder CUDA graphs.")
        # VANILLA derives segment boundaries on the host, so graph replay
        # would reuse the captured ones. Image and video share `vision`.
        graph_encoders = {
            "vision" if name in ("image", "video") else name
            for name in self.encoder_cuda_graph or ()
        }
        vanilla_graph_encoders = sorted(
            encoder for encoder, backend in (
                self.encoder_attention_backend or {}).items()
            if backend == "VANILLA" and encoder in graph_encoders)
        if vanilla_graph_encoders:
            raise ValueError(
                "multimodal_config.encoder_attention_backend selects VANILLA "
                f"for {vanilla_graph_encoders}, which does not support "
                "multimodal_config.encoder_cuda_graph. Select TRTLLM or "
                "FLASHINFER, or disable CUDA graphs for that encoder.")
        return self


class GuidedDecodingConfig(StrictBaseModel):

    class GuidedDecodingBackend(Enum):
        XGRAMMAR = 0
        LLGUIDANCE = 1

    backend: GuidedDecodingBackend = Field(
        default=GuidedDecodingBackend.XGRAMMAR,
        description="The backend for guided decoding config.")
    encoded_vocab: Optional[List[Union[str, bytes]]] = Field(
        default=None,
        description=
        "The encoded vocab for guided decoding config: each token's text, or "
        "its raw bytes for tokenizers whose tokens need not be valid UTF-8.")
    tokenizer_str: Optional[str] = Field(
        default=None,
        description="The tokenizer string for guided decoding config.")
    stop_token_ids: Optional[List[int]] = Field(
        default=None,
        description="The stop token ids for guided decoding config.")


class SparseKvCacheOffloadConfig(StrictBaseModel):
    """Memory sizing for sparse attention KV cache offload.

    With offload, the KV history a sparse attention layer selects from lives in
    host memory, and each request keeps a GPU cache of the units its selections
    name.
    """
    gpu_cache_factor: float = Field(
        default=2.0,
        ge=1.0,
        status="prototype",
        description=
        "Size of each request's GPU cache for offloaded attention history, in "
        "selections: the cache holds this many times the units one decode step "
        "selects, plus the unit being written, rounded up to whole pages. A "
        "larger cache keeps more history on the GPU between decode steps, so "
        "fewer units are fetched from host memory, at the cost of GPU memory per "
        "request.")
    host_history_size: Optional[NonNegativeInt] = Field(
        default=None,
        status="prototype",
        description=
        "Pinned host memory in bytes, per rank, for offloaded attention history "
        "and the staging buffers that publish it to the GPU. The KV cache "
        "manager holds the history pools within it, beside the GPU KV cache "
        "quota, which it does not lower; a size too small for the batches the "
        "manager must always hold, such as one max_seq_len request, is "
        "rejected. It is separate from kv_cache_config.host_cache_size, the "
        "host tier that evicted KV cache pages move to, and the two together "
        "must fit this rank's share of available host memory and the "
        "pinned-memory limit. When unset, the history pools come first: they "
        "may take the host memory automatic sizing may pin, beside the staging "
        "buffers and, unless kv_cache_config.host_cache_size or a disk tier is "
        "set, room in the host tier for one max_seq_len request. Either way it "
        "is an upper bound: the history pools share their slot count with the "
        "GPU KV cache pools, so they pin only what the GPU quota's slots pair "
        "with. When unset, the automatic host tier takes the host memory they "
        "leave, up to the GPU KV cache quota.")


class BaseSparseAttentionConfig(StrictBaseModel):
    """Configuration for sparse attention."""
    algorithm: str

    uses_dense_kv_cache: ClassVar[bool] = False
    """Whether the algorithm changes only the attention kernel and keeps the
    dense KV cache, so it gets the KV cache manager a dense model would get."""

    def supports_backend(self, backend: str) -> bool:
        """Override if the sparse attention algorithm does not support
        a subset of the possible backends.
        """
        return True

    def get_kv_cache_offload_config(
            self) -> Optional[SparseKvCacheOffloadConfig]:
        """Return the KV cache offload sizing, or None without offload.

        Override in algorithms that can offload attention history to host memory.
        """
        return None

    def to_sparse_params(self, **kwargs):
        """Lower user-facing config into SparseParams."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement SparseParams lowering.")

    def to_sparse_metadata_params(self, **kwargs):
        """Lower user-facing config into SparseMetadataParams."""
        return None

    def _resolve_checkpoint_defaults(
        self,
        pretrained_config: object,
    ) -> "BaseSparseAttentionConfig":
        """Return a runtime copy with checkpoint-derived fields populated."""
        return self


class SeqLenAwareSparseAttentionConfig(BaseSparseAttentionConfig):
    """Sparse attention config with sequence-length dependent behavior."""

    seq_len_threshold: Optional[int] = Field(
        default=None,
        description=
        "The sequence length threshold for separating short and long sequences."
    )

    def get_indices_block_size(self) -> int:
        return 1

    def needs_separate_short_long_cuda_graphs(self) -> bool:
        """Whether to capture separate CUDA graphs for short and long sequences."""
        return False


class QSASparseAttentionConfig(SeqLenAwareSparseAttentionConfig):
    """Configuration for QSA compressed query-selected attention."""

    algorithm: Literal["qsa"] = Field(
        default="qsa",
        description="Select QSA compressed query-selected sparse attention.",
    )
    seq_len_threshold: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "The sequence length threshold separating dense and QSA attention. "
            "When omitted, it is resolved to token_topk after checkpoint "
            "geometry is loaded; an explicit value below token_topk is raised "
            "to token_topk because it cannot reduce attention work."),
    )
    enable_heuristic_topk: bool = Field(
        default=False,
        description=
        "Whether to enable the Guess-Verify-Refine (GVR) Top-K for the QSA "
        "indexer instead of the exact radix Top-K. QSA dispatches only the "
        "hint-free self-sampling engine, which requires Blackwell (SM100/103), "
        "the CUTLASS DSL, a compressed-group budget "
        "(indexer_budget / indexer_compress_ratio) in {512, 1024, 2048}, and "
        "an indexer_compress_ratio of 4. Falls back to the exact radix "
        "Top-K with a one-time warning when the prerequisites are not met.")
    index_share_for_mtp_iteration: Optional[bool] = Field(
        default=None,
        status="prototype",
        description=
        "Whether the MTP draft loop reuses the indexer selection captured by "
        "its draft-extend pass instead of re-running the indexer on every "
        "draft decode step. The query advances by at most max_draft_len "
        "positions, so the captured ranking is the one the indexer would "
        "recompute; compressed groups that complete during the loop are "
        "appended at lookup. When omitted, the checkpoint config supplies the "
        "value, defaulting to off.")
    # Index projection dimensions, compression, and selection budget are part
    # of the checkpoint contract rather than serving-time tuning knobs.
    _resolved_params: Optional["QSASparseParams"] = PrivateAttr(default=None)

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def get_indices_block_size(self) -> int:
        """Expanded QSA selections address individual tokens, not cache blocks."""
        return 1

    def needs_separate_short_long_cuda_graphs(self) -> bool:
        """Capture distinct dense and sparse decode graph families."""
        return True

    def _resolve_checkpoint_defaults(
        self,
        pretrained_config: object,
    ) -> "QSASparseAttentionConfig":
        """Populate geometry before cache allocation and graph capture."""
        params = self.to_sparse_params(pretrained_config=pretrained_config)
        resolved = self.model_copy(
            update={
                "seq_len_threshold": params.dense_seq_len_threshold,
            })
        resolved._resolved_params = params
        return resolved

    @staticmethod
    def _checkpoint_value(pretrained_config: object,
                          checkpoint_name: str) -> int:
        checkpoint_value = getattr(pretrained_config, checkpoint_name, None)
        if checkpoint_value is not None:
            return int(checkpoint_value)
        raise ValueError(
            f"QSA requires {checkpoint_name!r} in the checkpoint config")

    def to_sparse_params(self, **kwargs: object) -> "QSASparseParams":
        from tensorrt_llm._torch.attention.backends.sparse.qsa import \
            QSASparseParams

        pretrained_config = kwargs.get("pretrained_config")
        if pretrained_config is None:
            if isinstance(self._resolved_params, QSASparseParams):
                return self._resolved_params
            raise ValueError(
                "QSA sparse geometry must be resolved from a checkpoint config")
        token_topk = self._checkpoint_value(pretrained_config, "indexer_budget")
        seq_len_threshold = (token_topk if self.seq_len_threshold is None else
                             int(self.seq_len_threshold))
        return QSASparseParams(
            index_n_heads=self._checkpoint_value(pretrained_config,
                                                 "indexer_n_heads"),
            index_kv_heads=self._checkpoint_value(pretrained_config,
                                                  "indexer_kv_heads"),
            index_head_dim=self._checkpoint_value(pretrained_config,
                                                  "indexer_head_dim"),
            token_topk=token_topk,
            compress_ratio=self._checkpoint_value(pretrained_config,
                                                  "indexer_compress_ratio"),
            seq_len_threshold=seq_len_threshold,
            enable_heuristic_topk=self.enable_heuristic_topk,
            mtp_index_share=self._mtp_index_share(pretrained_config),
        )

    def _mtp_index_share(self, pretrained_config: object) -> bool:
        """Resolve the draft-loop index-share opt-in from config or checkpoint."""
        if self.index_share_for_mtp_iteration is not None:
            return bool(self.index_share_for_mtp_iteration)
        return bool(
            getattr(pretrained_config, "index_share_for_mtp_iteration", False))

    def to_sparse_metadata_params(
            self, **kwargs: object) -> "QSASparseMetadataParams":
        from tensorrt_llm._torch.attention.backends.sparse.qsa import \
            QSASparseMetadataParams

        params = self.to_sparse_params(**kwargs)
        return QSASparseMetadataParams(
            token_topk=params.token_topk,
            compress_ratio=params.compress_ratio,
            mtp_index_share=params.mtp_index_share,
        )


class MiniMaxM3SparseAttentionConfig(BaseSparseAttentionConfig):
    """Configuration for MiniMax-M3 block-sparse attention.

    Drives the two-step sparse attention used by MiniMax-M3 layers 3..N:

      1. An index attention branch projects a per-head Q vector and a single
         replicated K vector, scores main K/V cache blocks, and selects the
         top-k blocks per (num_kv_heads, q_token) pair, with init_blocks forced
         at the head and local_blocks forced at the tail.
      2. A sparse GQA attention runs only over the selected blocks.

    At runtime one of the MiniMax-M3 sparse attention backends under
    tensorrt_llm._torch.attention.backends.sparse.minimax_m3 is selected. The
    chosen backend runs on top of a MiniMaxM3KVCacheManagerV2 that allocates a
    paged side index-K cache of shape [num_slots, 1, sparse_index_dim] parallel
    to the main K/V cache. The M3 checkpoint sets disable_index_value=True on
    every sparse layer, so no index V cache is allocated.
    """

    algorithm: Literal["minimax_m3"] = "minimax_m3"
    sparse_num_index_heads: PositiveInt = Field(
        default=4,
        description=
        "Global checkpoint index-attention head count. Index heads shard with "
        "their KV-head groups in both separate and fused projections.",
    )
    sparse_index_dim: int = Field(
        default=128,
        gt=0,
        description="Per-head index Q/K dimension.",
    )
    sparse_block_size: int = Field(
        default=128,
        description="Block size used by per-block scoring + top-k selection.",
    )
    sparse_topk_blocks: int = Field(
        default=16,
        description="Number of top-k blocks per (kv_head, q_token).")
    sparse_init_blocks: int = Field(
        default=0,
        description=
        "Number of leading blocks forced into the top-k regardless of score.",
    )
    sparse_local_blocks: int = Field(
        default=1,
        description=
        "Number of trailing blocks forced into the top-k regardless of score.",
    )
    sparse_score_type: Literal["max"] = Field(
        default="max",
        description="Per-block score reduction; the M3 checkpoint sets 'max'.",
    )
    sparse_disable_index_value: bool = Field(
        default=True,
        description="If True, skip the index V branch (M3 checkpoint default).",
    )
    indexer_kv_dtype: Literal["bf16", "fp8"] = Field(
        default="bf16",
        description=
        "Storage and score-compute dtype for normalized index Q/K. 'fp8' uses "
        "unscaled E4M3 values with FP32 score accumulation and is supported only "
        "by the MSA implementation.",
        status="prototype",
    )
    fuse_qkv_index_projection: bool = Field(
        default=False,
        description=
        "Fuse Q/K/V and index-Q/index-K into one quantized projection. Index-Q "
        "is sharded with the KV heads and index-K is replicated. MSA batches "
        "also use a horizontal norm/RoPE/cache-insertion producer for prefill, "
        "mixed, and CUDA-graph decode execution. The MiniMax-M3-specific path "
        "requires the MSA implementation, indexer_kv_dtype='fp8', and an FP8 "
        "or NVFP4 main KV cache.",
        status="prototype",
    )
    num_attention_heads: Optional[int] = Field(
        default=None,
        description=
        "Global number of attention (query) heads. When unset, it falls back "
        "to pretrained_config.num_attention_heads.",
    )
    num_key_value_heads: Optional[int] = Field(
        default=None,
        description=
        "Global number of key/value heads. When unset, it falls back to "
        "pretrained_config.num_key_value_heads, then to num_attention_heads.",
    )
    implementation: Literal["triton", "msa"] = Field(
        default="triton",
        description=
        "Sparse attention implementation: 'triton' legacy reference (default) "
        "or the recommended 'msa' backend. MSA requires an SM100 or SM103 GPU, "
        "the fmha_sm100 package, and sparse_block_size == 128. NVFP4 KV cache "
        "requires 'msa'; it uses MSA prefill and Triton sparse decode kernels.",
        status="prototype",
    )

    @model_validator(mode="after")
    def _validate_msa_configuration(self):
        if self.implementation == "msa" and self.sparse_block_size != 128:
            raise ValueError(
                "MiniMax-M3 'msa' implementation requires sparse_block_size == "
                f"128, got {self.sparse_block_size}.")
        if self.indexer_kv_dtype == "fp8" and self.implementation != "msa":
            raise ValueError(
                "MiniMax-M3 indexer_kv_dtype='fp8' currently requires the "
                "'msa' implementation.")
        if self.indexer_kv_dtype == "fp8" and not self.sparse_disable_index_value:
            raise ValueError("MiniMax-M3 indexer_kv_dtype='fp8' requires "
                             "sparse_disable_index_value=True.")
        if self.fuse_qkv_index_projection and self.implementation != "msa":
            raise ValueError(
                "MiniMax-M3 fuse_qkv_index_projection=True currently requires "
                "the 'msa' implementation.")
        if self.fuse_qkv_index_projection and self.indexer_kv_dtype != "fp8":
            raise ValueError(
                "MiniMax-M3 fuse_qkv_index_projection=True currently requires "
                "indexer_kv_dtype='fp8'.")
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def get_indices_block_size(self) -> int:
        return self.sparse_block_size

    def to_sparse_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import \
            MiniMaxM3SparseParams

        return MiniMaxM3SparseParams(
            num_index_heads=self.sparse_num_index_heads,
            global_num_kv_heads=(
                self.to_sparse_metadata_params(**kwargs).global_num_kv_heads
                or None),
            sparse_index_dim=self.sparse_index_dim,
            block_size=self.sparse_block_size,
            topk=self.sparse_topk_blocks,
            init_blocks=self.sparse_init_blocks,
            local_blocks=self.sparse_local_blocks,
            score_type=self.sparse_score_type,
            disable_index_value=self.sparse_disable_index_value,
            implementation=self.implementation,
            indexer_kv_dtype=self.indexer_kv_dtype,
            fuse_qkv_index_projection=self.fuse_qkv_index_projection,
        )

    def to_sparse_metadata_params(self, **kwargs):
        """Lower into MiniMaxM3SparseMetadataParams for the attention metadata.

        Head counts resolve as this config, then pretrained_config, then a
        default; num_key_value_heads falls back to num_attention_heads. Setting
        them on the config lets tests skip building a pretrained_config.
        """
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import \
            MiniMaxM3SparseMetadataParams

        pretrained_config = kwargs.get("pretrained_config", None)

        def _value(name: str, default=None):
            value = getattr(self, name)
            if value is not None:
                return value
            if pretrained_config is not None:
                return getattr(pretrained_config, name, default)
            return default

        num_attention_heads = int(_value("num_attention_heads", 0))
        num_kv_heads = int(_value("num_key_value_heads", num_attention_heads))
        return MiniMaxM3SparseMetadataParams(
            global_num_q_heads=num_attention_heads,
            global_num_kv_heads=num_kv_heads,
            num_index_heads=self.sparse_num_index_heads,
            topk=self.sparse_topk_blocks,
        )


class RocketSparseAttentionConfig(SeqLenAwareSparseAttentionConfig):
    """Configuration for RocketKV sparse attention."""
    algorithm: Literal["rocket"] = Field(default="rocket")
    window_size: Optional[int] = Field(
        default=32, description="The window size for RocketKV.")
    kernel_size: Optional[int] = Field(
        default=63, description="The kernel size for RocketKV.")
    topr: Optional[Union[int, float]] = Field(default=128, description="Top-r")
    topk: Optional[int] = Field(default=64, description="Top-k")
    prompt_budget: Optional[int] = Field(default=2048,
                                         description="Prompt budget")
    page_size: Optional[int] = Field(default=4, description="Page size")
    kt_cache_dtype: Optional[str] = Field(default='float8_e5m2',
                                          choices=['bfloat16', 'float8_e5m2'],
                                          description="KT cache dtype",
                                          telemetry=TelemetryField.categorical(
                                              'bfloat16', 'float8_e5m2'))

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def get_indices_block_size(self) -> int:
        return self.page_size

    def to_sparse_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.rocket import \
            RocketKVParams

        def _value(name: str, default):
            value = getattr(self, name)
            return default if value is None else value

        return RocketKVParams(
            window_size=_value("window_size", 32),
            kernel_size=_value("kernel_size", 63),
            topr=_value("topr", 128),
            topk=_value("topk", 64),
            prompt_budget=_value("prompt_budget", 2048),
            page_size=_value("page_size", 4),
            kt_cache_dtype=_value("kt_cache_dtype", "float8_e5m2"),
        )

    def to_sparse_metadata_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.rocket import \
            RocketKVMetadataParams

        def _value(name: str, default):
            value = getattr(self, name)
            return default if value is None else value

        return RocketKVMetadataParams(
            prompt_budget=_value("prompt_budget", 2048),
            window_size=_value("window_size", 32),
            page_size=_value("page_size", 4),
            topk=_value("topk", 64),
        )


class DeepSeekSparseAttentionConfig(SeqLenAwareSparseAttentionConfig):
    """Configuration for DeepSeek Sparse Attention."""
    algorithm: Literal["dsa"] = Field(default="dsa")
    index_n_heads: Optional[int] = Field(
        default=Non
