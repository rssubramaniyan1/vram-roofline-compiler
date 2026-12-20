"""Verified LLM architecture and GPU hardware specifications.

Source of truth for LLM architectures:
    Each verified entry mirrors the official Hugging Face `config.json` and is
    routed through `architectures.parse_hf_config(...)` so built-in models and
    dynamically fetched Hugging Face models share the exact same 5-family
    physics engine:
      1. Standard MHA / GQA / MQA   (Llama 3.1, Gemma 2, Llama 2, Mistral-Nemo)
      2. MLA                        (DeepSeek-V3 — `kv_lora_rank` + `qk_rope_head_dim`)
      3. Sliding Window + Global    (Mistral-7B-v0.1, gpt-oss-120b)
      4. Hybrid Linear / SSM        (Jamba-1.5-Mini)
      5. Mixture of Experts (MoE)   (Mixtral-8x7B, DeepSeek-V3, gpt-oss-120b, Jamba-1.5-Mini)

Source of truth for GPU hardware:
    Official NVIDIA architecture whitepapers and datasheets using dense
    (non-sparse) FP16/BF16 Tensor Core TFLOPS (or FP32/FP16 ceiling for
    pre-Tensor-Core Pascal GPUs) and peak HBM/GDDR memory bandwidth.

Unit convention:
    All memory calculations across this repository use consistent base-10 SI
    units: 1 KB = 1,000 bytes (1e3), 1 GB = 1,000,000,000 bytes (1e9).
"""

from __future__ import annotations

import re
from typing import Any

from architectures import (
    ModelArchitecture,
    ProvenanceType,
    calculate_kv_memory,
    parse_hf_config,
)

# ---------------------------------------------------------------------------
# Verified LLM Specifications (Source: Hugging Face `config.json`)
# ---------------------------------------------------------------------------
MODELS: dict[str, dict[str, Any]] = {
    # --- Standard GQA / MHA ---
    "Llama-3.1-8B-Instruct": {
        # HF config.json: meta-llama/Llama-3.1-8B-Instruct
        # hidden_size=4096, GQA 4:1 (32 Q heads / 8 KV heads)
        "hf_repo": "meta-llama/Llama-3.1-8B-Instruct",
        "params_b": 8.03,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 131072,
    },
    "Gemma-2-9B": {
        # HF config.json: google/gemma-2-9b
        # hidden_size=3584, explicit head_dim=256 (NOT hidden_size // 16 = 224!)
        "hf_repo": "google/gemma-2-9b",
        "params_b": 9.24,
        "num_hidden_layers": 42,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 256,
        "max_position_embeddings": 8192,
    },
    "Llama-3.1-70B": {
        # HF config.json: meta-llama/Llama-3.1-70B-Instruct
        # hidden_size=8192, GQA 8:1 (64 Q heads / 8 KV heads)
        "hf_repo": "meta-llama/Llama-3.1-70B-Instruct",
        "params_b": 70.55,
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 131072,
    },
    "Llama-3.1-405B": {
        # HF config.json: meta-llama/Llama-3.1-405B-Instruct
        # hidden_size=16384, GQA 16:1 (128 Q heads / 8 KV heads)
        "hf_repo": "meta-llama/Llama-3.1-405B-Instruct",
        "params_b": 405.85,
        "num_hidden_layers": 126,
        "num_attention_heads": 128,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 131072,
    },
    "Mistral-Nemo-12B": {
        # HF config.json: mistralai/Mistral-Nemo-Instruct-2407
        # hidden_size=5120, explicit head_dim=128, GQA 4:1 (32 Q / 8 KV)
        "hf_repo": "mistralai/Mistral-Nemo-Instruct-2407",
        "params_b": 12.25,
        "num_hidden_layers": 40,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 131072,
    },
    "Llama-3.2-3B-Instruct": {
        # HF config.json: meta-llama/Llama-3.2-3B-Instruct
        # hidden_size=3072, GQA 3:1 (24 Q heads / 8 KV heads)
        "hf_repo": "meta-llama/Llama-3.2-3B-Instruct",
        "params_b": 3.21,
        "num_hidden_layers": 28,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 131072,
    },
    "Llama-2-7B": {
        # HF config.json: meta-llama/Llama-2-7b-hf
        # Legacy Multi-Head Attention (MHA): num_key_value_heads == num_attention_heads (32)
        "hf_repo": "meta-llama/Llama-2-7b-hf",
        "params_b": 6.74,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "head_dim": 128,
        "max_position_embeddings": 4096,
    },
    # --- Family 2: Multi-Head Latent Attention (MLA) + MoE ---
    "DeepSeek-V3": {
        # HF config.json: deepseek-ai/DeepSeek-V3
        # TRAP: num_key_value_heads=128 is VESTIGIAL under MLA!
        # Actual KV cache stores L * (kv_lora_rank + qk_rope_head_dim) with NO factor of 2.
        "hf_repo": "deepseek-ai/DeepSeek-V3",
        "params_b": 671.0,
        "active_params_b": 37.0,
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "head_dim": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "max_position_embeddings": 163840,
    },
    # --- Family 3: Sliding Window + Global Layers ---
    "Mistral-7B-v0.1": {
        # HF config.json: mistralai/Mistral-7B-v0.1
        # All 32 layers use Sliding Window Attention capped at W=4096 tokens
        "hf_repo": "mistralai/Mistral-7B-v0.1",
        "params_b": 7.24,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window": 4096,
        "max_position_embeddings": 32768,
    },
    "gpt-oss-120b": {
        # HF config.json: openai/gpt-oss-120b
        # Alternating 18 sliding_attention (W=128) + 18 full_attention layers + MoE (116.8B / 5.1B active)
        "hf_repo": "openai/gpt-oss-120b",
        "params_b": 116.8,
        "active_params_b": 5.1,
        "num_hidden_layers": 36,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "sliding_window": 128,
        "layer_types": ["sliding_attention", "full_attention"] * 18,
        "num_local_experts": 128,
        "num_experts_per_tok": 4,
        "max_position_embeddings": 131072,
    },
    # --- Family 4: Hybrid Linear / SSM-Transformer + MoE ---
    "Jamba-1.5-Mini": {
        # HF config.json: ai21labs/AI21-Jamba-1.5-Mini
        # 32 layers = 4 attention layers (attn_layer_period=8, offset=4) + 28 Mamba SSM layers
        # MoE: 51.6B total params / 12.0B active params
        "hf_repo": "ai21labs/AI21-Jamba-1.5-Mini",
        "params_b": 51.6,
        "active_params_b": 12.0,
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "attn_layer_period": 8,
        "attn_layer_offset": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "mamba_d_state": 16,
        "mamba_d_conv": 4,
        "mamba_expand": 2,
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 262144,
    },
    # --- Family 5: Mixture of Experts (MoE) + Standard GQA ---
    "Mixtral-8x7B": {
        # HF config.json: mistralai/Mixtral-8x7B-Instruct-v0.1
        # 46.7B total params (all reside in VRAM), 12.9B active params per token (top-2 of 8 experts)
        "hf_repo": "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "params_b": 46.7,
        "active_params_b": 12.9,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 32768,
    },
}

# Dynamic runtime registry for live-fetched HF models or user-supplied estimated configs
DYNAMIC_MODELS: dict[str, ModelArchitecture] = {}

# Known closed-weight / proprietary model prefixes that have no public config.json
PROPRIETARY_MODEL_HINTS: tuple[str, ...] = (
    "gpt-4",
    "gpt-5",
    "o1",
    "o3",
    "claude-",
    "gemini-",
)

# ---------------------------------------------------------------------------
# Verified GPU Hardware Specifications (Dense FP16/BF16, Non-Sparse)
# ---------------------------------------------------------------------------
GPUS: dict[str, dict[str, float]] = {
    "GTX 1050 Ti 4GB": {
        # Pascal GP107, 4 GB GDDR5 (128-bit @ 7 Gbps), no Tensor Cores
        # Practical dense matmul ceiling ~2.14 TFLOPS (FP32 boost; Pascal lacks 2x FP16)
        "vram_gb": 4.0,
        "mem_bandwidth_gb_s": 112.0,
        "fp16_tflops": 2.14,
    },
    "RTX 4090 24GB": {
        # Ada Lovelace AD102, 24 GB GDDR6X (384-bit @ 21 Gbps)
        # 165.2 TFLOPS dense FP16/BF16 Tensor Core w/ FP32 accumulate (non-sparse)
        "vram_gb": 24.0,
        "mem_bandwidth_gb_s": 1008.0,
        "fp16_tflops": 165.2,
    },
    "A100-80GB": {
        # Ampere SXM4, 80 GB HBM2e, 312 TFLOPS dense FP16/BF16 Tensor Core (non-sparse)
        "vram_gb": 80.0,
        "mem_bandwidth_gb_s": 2039.0,
        "fp16_tflops": 312.0,
    },
    "H100-80GB": {
        # Hopper SXM5, 80 GB HBM3, 989 TFLOPS dense FP16/BF16 Tensor Core (non-sparse)
        "vram_gb": 80.0,
        "mem_bandwidth_gb_s": 3350.0,
        "fp16_tflops": 989.0,
    },
}

# ---------------------------------------------------------------------------
# Data Type Byte Sizes & Quantization Metadata Overhead
# ---------------------------------------------------------------------------
DTYPE_BYTES: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}

# INT4 quantization (e.g., AWQ / GPTQ group_size=128) stores FP16 scales,
# zero-points, and unquantized lm_head/norm layers -> ~10% metadata overhead.
QUANT_OVERHEAD: dict[str, float] = {
    "fp16": 0.0,
    "bf16": 0.0,
    "fp8": 0.0,
    "int8": 0.0,
    "int4": 0.10,
}

DEFAULT_INT4_OVERHEAD: float = QUANT_OVERHEAD["int4"]

# Helpful aliases for flexible prompt/plan resolution
_MODEL_ALIASES: dict[str, str] = {
    "llama-3.1-8b": "Llama-3.1-8B-Instruct",
    "llama 3.1 8b": "Llama-3.1-8B-Instruct",
    "llama-3.1-8b-instruct": "Llama-3.1-8B-Instruct",
    "llama3.1-8b": "Llama-3.1-8B-Instruct",
    "gemma-2-9b": "Gemma-2-9B",
    "gemma-2-9b-it": "Gemma-2-9B",
    "gemma 2 9b": "Gemma-2-9B",
    "llama-3.1-70b": "Llama-3.1-70B",
    "llama-3.1-70b-instruct": "Llama-3.1-70B",
    "llama 3.1 70b": "Llama-3.1-70B",
    "llama-3.1-405b": "Llama-3.1-405B",
    "llama-3.1-405b-instruct": "Llama-3.1-405B",
    "llama 3.1 405b": "Llama-3.1-405B",
    "mistral-nemo-12b": "Mistral-Nemo-12B",
    "mistral-nemo-instruct-2407": "Mistral-Nemo-12B",
    "mistral nemo 12b": "Mistral-Nemo-12B",
    "llama-3.2-3b": "Llama-3.2-3B-Instruct",
    "llama-3.2-3b-instruct": "Llama-3.2-3B-Instruct",
    "llama 3.2 3b": "Llama-3.2-3B-Instruct",
    "llama-2-7b": "Llama-2-7B",
    "llama-2-7b-hf": "Llama-2-7B",
    "llama 2 7b": "Llama-2-7B",
    "deepseek-v3": "DeepSeek-V3",
    "deepseek v3": "DeepSeek-V3",
    "deepseek-r1": "DeepSeek-V3",
    "mistral-7b": "Mistral-7B-v0.1",
    "mistral-7b-v0.1": "Mistral-7B-v0.1",
    "mistral 7b": "Mistral-7B-v0.1",
    "gpt-oss-120b": "gpt-oss-120b",
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "jamba-1.5-mini": "Jamba-1.5-Mini",
    "jamba 1.5 mini": "Jamba-1.5-Mini",
    "ai21-jamba-1.5-mini": "Jamba-1.5-Mini",
    "mixtral-8x7b": "Mixtral-8x7B",
    "mixtral-8x7b-instruct-v0.1": "Mixtral-8x7B",
    "mixtral 8x7b": "Mixtral-8x7B",
}

_GPU_ALIASES: dict[str, str] = {
    "gtx 1050 ti": "GTX 1050 Ti 4GB",
    "gtx 1050 ti 4gb": "GTX 1050 Ti 4GB",
    "1050 ti": "GTX 1050 Ti 4GB",
    "rtx 4090": "RTX 4090 24GB",
    "rtx 4090 24gb": "RTX 4090 24GB",
    "4090": "RTX 4090 24GB",
    "a100": "A100-80GB",
    "a100-80gb": "A100-80GB",
    "a100 80gb": "A100-80GB",
    "h100": "H100-80GB",
    "h100-80gb": "H100-80GB",
    "h100 80gb": "H100-80GB",
}


def _normalize_key(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def is_proprietary_model_name(name: str) -> bool:
    """Return True if a model name looks like a closed-weight / proprietary API model."""
    norm = _normalize_key(name)
    if norm in _MODEL_ALIASES or name in MODELS or name in DYNAMIC_MODELS:
        return False
    return any(norm.startswith(prefix) for prefix in PROPRIETARY_MODEL_HINTS)


def register_dynamic_model(arch: ModelArchitecture) -> ModelArchitecture:
    """Register a parsed HF `config.json` or estimated model in the runtime registry."""
    DYNAMIC_MODELS[arch.name] = arch
    return arch


def resolve_model_architecture(
    name: str,
    *,
    hf_config: dict[str, Any] | None = None,
    params_b: float | None = None,
    active_params_b: float | None = None,
    provenance: ProvenanceType | None = None,
) -> ModelArchitecture | None:
    """Resolve any built-in, dynamically registered, or ad-hoc HF `config.json` to ModelArchitecture."""
    if hf_config is not None:
        return parse_hf_config(
            hf_config,
            name=name,
            params_b=params_b,
            active_params_b=active_params_b,
            provenance=provenance or "HF_CONFIG_LIVE",
        )

    if name in DYNAMIC_MODELS:
        return DYNAMIC_MODELS[name]

    norm = _normalize_key(name)
    for dyn_name, dyn_arch in DYNAMIC_MODELS.items():
        if _normalize_key(dyn_name) == norm or (dyn_arch.hf_repo and _normalize_key(dyn_arch.hf_repo) == norm):
            return dyn_arch

    resolved = resolve_model_spec(name)
    if resolved is None:
        return None
    canonical, raw_spec = resolved
    return parse_hf_config(
        raw_spec,
        name=canonical,
        hf_repo=raw_spec.get("hf_repo"),
        params_b=raw_spec["params_b"],
        active_params_b=raw_spec.get("active_params_b"),
        provenance=provenance or "VERIFIED",
    )


def resolve_model_spec(name: str) -> tuple[str, dict[str, Any]] | None:
    """Resolve a canonical built-in model name and its spec dict, or None if unknown."""
    if name in MODELS:
        return name, MODELS[name]
    norm = _normalize_key(name)
    if norm in _MODEL_ALIASES:
        canonical = _MODEL_ALIASES[norm]
        return canonical, MODELS[canonical]
    for canonical, spec in MODELS.items():
        if _normalize_key(canonical) == norm or _normalize_key(spec.get("hf_repo", "")) == norm:
            return canonical, spec
    for alias, canonical in _MODEL_ALIASES.items():
        if alias in norm:
            return canonical, MODELS[canonical]
    return None


def resolve_gpu_spec(name: str) -> tuple[str, dict[str, float]] | None:
    """Resolve a canonical GPU name and its spec dict, or None if unknown."""
    if name in GPUS:
        return name, GPUS[name]
    norm = _normalize_key(name)
    if norm in _GPU_ALIASES:
        canonical = _GPU_ALIASES[norm]
        return canonical, GPUS[canonical]
    for canonical in GPUS:
        if _normalize_key(canonical) == norm:
            return canonical, GPUS[canonical]
    for alias, canonical in _GPU_ALIASES.items():
        if alias in norm:
            return canonical, GPUS[canonical]
    return None


def all_model_architectures() -> dict[str, dict[str, Any]]:
    """Return normalized architecture specs for all built-in + dynamically loaded models."""
    out: dict[str, dict[str, Any]] = {}
    for name in MODELS:
        arch = resolve_model_architecture(name)
        if arch:
            out[name] = arch.to_spec_dict()
    for name, arch in DYNAMIC_MODELS.items():
        out[name] = arch.to_spec_dict()
    return out


def compute_physics(
    model_name: str,
    gpu_name: str,
    gpu_count: int,
    weight_dtype: str,
    kv_dtype: str,
    seq_len: int,
    batch_size: int,
    runtime_overhead_gb: float = 1.0,
    *,
    arch_override: ModelArchitecture | None = None,
) -> dict[str, Any]:
    """Deterministically compute exact VRAM and roofline physics across all 5 architecture families."""
    arch = arch_override or resolve_model_architecture(model_name)
    g_res = resolve_gpu_spec(gpu_name)
    if arch is None:
        raise ValueError(f"Unknown model: {model_name}")
    if g_res is None:
        raise ValueError(f"Unknown GPU: {gpu_name}")

    canonical_gpu, g = g_res

    w_dtype = weight_dtype.lower()
    k_dtype = kv_dtype.lower()
    w_bytes = DTYPE_BYTES[w_dtype]
    w_overhead = QUANT_OVERHEAD[w_dtype]
    k_bytes = DTYPE_BYTES[k_dtype]

    # Weights VRAM ALWAYS uses TOTAL parameters (all experts must reside in VRAM for MoE)
    weight_memory_gb = arch.params_b * w_bytes * (1.0 + w_overhead)
    active_weight_gb = arch.active_params_b * w_bytes * (1.0 + w_overhead)

    # Pluggable 5-family KV/state memory calculator (including TP KV duplication!)
    kv_res = calculate_kv_memory(
        arch=arch,
        kv_bytes=k_bytes,
        seq_len=seq_len,
        batch_size=batch_size,
        tp_size=gpu_count,
    )

    total_vram_gb = weight_memory_gb + kv_res.total_kv_cache_gb + runtime_overhead_gb
    gpu_total_vram_gb = g["vram_gb"] * gpu_count
    fits_on_gpu = total_vram_gb <= gpu_total_vram_gb

    # Roofline physics:
    # - Decode FLOPs use ACTIVE parameters per token (2 * active_params_b * batch_size)
    # - For dense models (active == total), weight bytes read == weight_memory_gb.
    # - For MoE models, expected weight bytes read smoothly interpolates from active_weight_gb
    #   at batch=1 toward weight_memory_gb as more routed experts activate across larger batches.
    ridge_point = (g["fp16_tflops"] * 1000.0) / g["mem_bandwidth_gb_s"]
    if arch.is_moe and arch.num_experts > 1:
        hit_prob = arch.num_experts_per_tok / arch.num_experts
        extra_expert_frac = 1.0 - (1.0 - hit_prob) ** max(0, batch_size - 1)
        effective_weight_read_gb = active_weight_gb + (weight_memory_gb - active_weight_gb) * extra_expert_frac
    else:
        effective_weight_read_gb = weight_memory_gb

    active_bytes_gb = effective_weight_read_gb + kv_res.total_kv_cache_gb
    decode_ai = (2.0 * arch.active_params_b * batch_size) / active_bytes_gb

    if not fits_on_gpu:
        bottleneck = "VRAM_OOM"
    elif decode_ai >= ridge_point:
        bottleneck = "COMPUTE_BOUND"
    else:
        bottleneck = "MEMORY_BANDWIDTH_BOUND"

    bw_tok_s = (g["mem_bandwidth_gb_s"] * gpu_count * batch_size) / active_bytes_gb
    compute_tok_s = (g["fp16_tflops"] * 1000.0 * gpu_count) / (2.0 * arch.active_params_b)
    estimated_decode_tok_s = min(bw_tok_s, compute_tok_s)

    return {
        "model_name": arch.name,
        "gpu_name": canonical_gpu,
        "gpu_count": gpu_count,
        "architecture_family": arch.family,
        "provenance": arch.provenance,
        "is_moe": arch.is_moe,
        "num_experts": arch.num_experts,
        "num_experts_per_tok": arch.num_experts_per_tok,
        "weight_dtype": w_dtype,
        "kv_dtype": k_dtype,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "params_b": arch.params_b,
        "active_params_b": arch.active_params_b,
        "num_layers": arch.num_hidden_layers,
        "num_attention_heads": arch.num_attention_heads,
        "num_kv_heads": arch.num_key_value_heads,
        "head_dim": arch.head_dim,
        "kv_lora_rank": arch.kv_lora_rank,
        "qk_rope_head_dim": arch.qk_rope_head_dim,
        "sliding_window": arch.sliding_window,
        "num_global_layers": arch.num_global_layers,
        "num_sliding_layers": arch.num_sliding_layers,
        "num_attn_layers": arch.num_attn_layers,
        "num_ssm_layers": arch.num_ssm_layers,
        "ssm_state_bytes_per_layer_per_seq": arch.ssm_state_bytes_per_layer_per_seq,
        "effective_kv_heads_for_tp": arch.effective_kv_heads_for_tp,
        "tp_kv_copies": kv_res.tp_kv_copies,
        "weight_bytes": w_bytes,
        "quant_overhead": w_overhead,
        "kv_bytes": k_bytes,
        "weight_memory_gb": round(weight_memory_gb, 4),
        "active_weight_read_gb": round(effective_weight_read_gb, 4),
        "kv_cache_per_token_kb": round(kv_res.effective_kv_per_token_kb, 4),
        "total_kv_cache_gb": round(kv_res.total_kv_cache_gb, 4),
        "fixed_state_gb": round(kv_res.fixed_state_bytes / 1e9, 4),
        "runtime_overhead_gb": round(runtime_overhead_gb, 4),
        "total_vram_gb": round(total_vram_gb, 4),
        "gpu_vram_gb": g["vram_gb"],
        "gpu_total_vram_gb": gpu_total_vram_gb,
        "mem_bandwidth_gb_s": g["mem_bandwidth_gb_s"],
        "fp16_tflops": g["fp16_tflops"],
        "fits_on_gpu": fits_on_gpu,
        "ridge_point": round(ridge_point, 2),
        "decode_arithmetic_intensity": round(decode_ai, 2),
        "bottleneck": bottleneck,
        "estimated_decode_tok_s": round(estimated_decode_tok_s, 2),
        "kv_formula": kv_res.formula_expression,
        "kv_intuition": kv_res.intuition_note,
    }
