"""Strict Pydantic v2 schema for LLM VRAM & Roofline deployment plans."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool


class DType(str, Enum):
    """Supported weight and KV-cache numeric precisions."""

    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8"
    INT8 = "int8"
    INT4 = "int4"


BottleneckType = Literal["VRAM_OOM", "COMPUTE_BOUND", "MEMORY_BANDWIDTH_BOUND"]
ArchitectureFamilyType = Literal["STANDARD_GQA_MHA", "MLA", "SLIDING_WINDOW", "HYBRID_SSM"]
ProvenanceType = Literal["VERIFIED", "HF_CONFIG_LIVE", "ESTIMATED"]


class DeploymentPlan(BaseModel):
    """Strict physics-validated LLM deployment plan across all 5 architecture families."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(..., min_length=1, description="Canonical LLM name or HF repo ID")
    gpu_name: str = Field(..., min_length=1, description="Canonical GPU name from specs.py")
    gpu_count: int = Field(..., ge=1, description="Number of GPUs (TP degree) in the deployment")

    weight_dtype: DType = Field(..., description="Precision of model weights")
    kv_dtype: DType = Field(..., description="Precision of KV cache tensors")

    seq_len: int = Field(..., gt=0, description="Total sequence length (prompt + generation) in tokens")
    batch_size: int = Field(..., ge=1, description="Concurrent sequences / batch size")

    num_layers: int = Field(..., gt=0, description="Number of transformer/hybrid layers (num_hidden_layers)")
    num_attention_heads: int = Field(..., gt=0, description="Number of query attention heads")
    num_kv_heads: int = Field(..., gt=0, description="Number of key/value heads reported in config.json")
    head_dim: int = Field(..., gt=0, description="Dimension per attention head")

    # Pluggable architecture router metadata (defaults preserve backward compatibility)
    architecture_family: ArchitectureFamilyType = Field(
        default="STANDARD_GQA_MHA",
        description="Routed KV/attention architecture family",
    )
    is_moe: StrictBool = Field(
        default=False,
        description="Whether the model is Mixture-of-Experts (total weights vs. active compute FLOPs)",
    )
    active_params_b: float | None = Field(
        default=None,
        gt=0.0,
        description="Active parameters per token in billions (for MoE models; defaults to total params)",
    )
    tp_kv_copies: int = Field(
        default=1,
        ge=1,
        description="KV-cache duplication factor under Tensor Parallelism when gpu_count > effective_kv_heads",
    )
    provenance: ProvenanceType = Field(
        default="VERIFIED",
        description="Spec provenance: VERIFIED (built-in), HF_CONFIG_LIVE (fetched), or ESTIMATED (proprietary/estimated)",
    )

    weight_memory_gb: float = Field(..., ge=0.0, description="Static model weight memory in base-10 GB")
    kv_cache_per_token_kb: float = Field(..., ge=0.0, description="Effective KV cache per token in base-10 KB")
    total_kv_cache_gb: float = Field(..., ge=0.0, description="Total KV/state memory (including TP copies) in base-10 GB")
    runtime_overhead_gb: float = Field(..., ge=0.0, description="CUDA context, activations & allocator overhead in GB")
    total_vram_gb: float = Field(..., ge=0.0, description="Sum of weights + KV cache + runtime overhead in GB")

    fits_on_gpu: StrictBool = Field(..., description="Whether total_vram_gb <= gpu_vram_gb * gpu_count")
    estimated_decode_tok_s: float = Field(..., gt=0.0, description="Estimated aggregate decode throughput (tok/s)")
    bottleneck: BottleneckType = Field(..., description="Primary roofline or memory bottleneck")
    reasoning: str = Field(..., min_length=1, max_length=1200, description="Concise physics justification")
