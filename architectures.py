"""Pluggable Hugging Face `config.json` parser and 5-family architecture router.

Routes any open-weight LLM from its raw Hugging Face `config.json` (most-specific
matcher first, standard GQA/MHA last) into one of five architecture families:

    1. MLA (Multi-Head Latent Attention)    — DeepSeek-V3/R1, Kimi K2, GLM-5.3
       Detected via: `kv_lora_rank`
       KV formula:   L * (kv_lora_rank + qk_rope_head_dim) * bytes * S * B   (NO factor of 2!)

    2. HYBRID_SSM (Linear / SSM-Transformer) — Jamba, Nemotron-H, Qwen3-Next
       Detected via: `attn_layer_period`, `mamba_d_state`, `hybrid_override_pattern`,
                     or `layer_types` containing mamba/linear/deltanet layers
       KV formula:   GQA on attention layers ONLY + fixed recurrent state per sequence

    3. SLIDING_WINDOW (Sliding + Global)     — Mistral 7B, gpt-oss-120b
       Detected via: `layer_types` with sliding_attention, or `sliding_window` set
       KV formula:   Full GQA on global layers + capped at min(S, W) on sliding layers

    4. STANDARD_GQA_MHA (Fallback)           — Llama 3.1, Gemma 2, Qwen, Llama 2
       Detected via: `num_attention_heads`
       KV formula:   2 * L * H_kv * d_head * bytes * S * B

    + Orthogonal MoE modifier (detected via `num_local_experts` / `n_routed_experts` / `num_experts`):
       Weights VRAM uses TOTAL parameters; decode FLOPs use ACTIVE parameters per token.

    + Multi-GPU Tensor Parallelism (TP) KV Duplication:
       When `tp_size > effective_kv_heads` (e.g. TP=8 on H_kv=4, or TP>1 on MLA's 1 shared
       latent head), KV cache is replicated `ceil(tp_size / effective_kv_heads)` times.

    + Proprietary / Closed-Weight Provenance:
       When parameter counts or configs are estimated rather than verified from `config.json`,
       `provenance` is explicitly flagged as `"ESTIMATED"`.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

ArchitectureFamily = Literal[
    "STANDARD_GQA_MHA",
    "MLA",
    "SLIDING_WINDOW",
    "HYBRID_SSM",
]

ProvenanceType = Literal["VERIFIED", "HF_CONFIG_LIVE", "ESTIMATED"]


@dataclass
class ModelArchitecture:
    """Normalized model architecture produced by parsing a HF `config.json` or spec dict."""

    name: str
    family: ArchitectureFamily
    params_b: float
    active_params_b: float
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int = 131072
    hf_repo: str | None = None
    provenance: ProvenanceType = "VERIFIED"

    # MoE parameters (orthogonal to attention family)
    is_moe: bool = False
    num_experts: int = 1
    num_experts_per_tok: int = 1

    # MLA parameters
    kv_lora_rank: int | None = None
    qk_rope_head_dim: int | None = None

    # Sliding Window parameters
    sliding_window: int | None = None
    num_global_layers: int = 0
    num_sliding_layers: int = 0

    # Hybrid SSM / Linear Attention parameters
    num_attn_layers: int = 0
    num_ssm_layers: int = 0
    ssm_state_bytes_per_layer_per_seq: int = 0

    # Extra metadata for educational UI / Formula Breakdown
    notes: list[str] = field(default_factory=list)

    @property
    def effective_kv_heads_for_tp(self) -> int:
        """Number of independently shardable KV heads under Tensor Parallelism.

        Under MLA, all query heads attend to 1 shared compressed latent vector per layer,
        so naive TP duplicates the latent KV cache across every TP rank.
        """
        if self.family == "MLA":
            return 1
        return max(1, self.num_key_value_heads)

    def tp_kv_duplication_factor(self, tp_size: int) -> int:
        """Return how many copies of the KV cache exist across `tp_size` GPUs."""
        tp = max(1, tp_size)
        eff_heads = self.effective_kv_heads_for_tp
        if tp <= eff_heads:
            return 1
        return math.ceil(tp / eff_heads)

    def to_spec_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary for APIs and the frontend."""
        return {
            "name": self.name,
            "hf_repo": self.hf_repo,
            "family": self.family,
            "provenance": self.provenance,
            "params_b": round(self.params_b, 3),
            "active_params_b": round(self.active_params_b, 3),
            "is_moe": self.is_moe,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "max_position_embeddings": self.max_position_embeddings,
            "kv_lora_rank": self.kv_lora_rank,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "sliding_window": self.sliding_window,
            "num_global_layers": self.num_global_layers,
            "num_sliding_layers": self.num_sliding_layers,
            "num_attn_layers": self.num_attn_layers,
            "num_ssm_layers": self.num_ssm_layers,
            "ssm_state_bytes_per_layer_per_seq": self.ssm_state_bytes_per_layer_per_seq,
            "effective_kv_heads_for_tp": self.effective_kv_heads_for_tp,
            "notes": self.notes,
        }


@dataclass
class KVMemoryResult:
    """Output of a family-specific KV / state memory calculator."""

    single_copy_kv_bytes: float
    total_kv_bytes: float
    fixed_state_bytes: float
    effective_kv_per_token_kb: float
    total_kv_cache_gb: float
    tp_kv_copies: int
    formula_expression: str
    intuition_note: str


# ---------------------------------------------------------------------------
# Pluggable Family Calculators (One Small Function Per Architecture Family)
# ---------------------------------------------------------------------------
def _calc_kv_standard(
    arch: ModelArchitecture,
    kv_bytes: float,
    seq_len: int,
    batch_size: int,
    tp_size: int,
) -> KVMemoryResult:
    per_tok = 2.0 * arch.num_hidden_layers * arch.num_key_value_heads * arch.head_dim * kv_bytes
    single_copy = per_tok * seq_len * batch_size
    copies = arch.tp_kv_duplication_factor(tp_size)
    total_bytes = single_copy * copies
    eff_kb = (total_bytes / (seq_len * batch_size)) / 1e3
    copy_str = f" × {copies} TP copies" if copies > 1 else ""
    expr = (
        f"2 × {arch.num_hidden_layers}L × {arch.num_key_value_heads} KV heads × "
        f"{arch.head_dim}d × {kv_bytes}B × {seq_len:,} tok × {batch_size}B{copy_str} ÷ 1e9 "
        f"= {total_bytes / 1e9:.3f} GB"
    )
    return KVMemoryResult(
        single_copy_kv_bytes=single_copy,
        total_kv_bytes=total_bytes,
        fixed_state_bytes=0.0,
        effective_kv_per_token_kb=eff_kb,
        total_kv_cache_gb=total_bytes / 1e9,
        tp_kv_copies=copies,
        formula_expression=expr,
        intuition_note=(
            "Standard MHA/GQA stores K and V tensors per layer; KV grows linearly with context × batch."
            if copies == 1
            else f"TP={tp_size} exceeds {arch.num_key_value_heads} KV heads, duplicating KV cache {copies}× across GPUs."
        ),
    )


def _calc_kv_mla(
    arch: ModelArchitecture,
    kv_bytes: float,
    seq_len: int,
    batch_size: int,
    tp_size: int,
) -> KVMemoryResult:
    latent_dim = (arch.kv_lora_rank or 0) + (arch.qk_rope_head_dim or 0)
    # NO factor of 2: MLA caches a single compressed latent vector c_KV plus decoupled RoPE key k_R
    per_tok = float(arch.num_hidden_layers * latent_dim) * kv_bytes
    single_copy = per_tok * seq_len * batch_size
    copies = arch.tp_kv_duplication_factor(tp_size)
    total_bytes = single_copy * copies
    eff_kb = (total_bytes / (seq_len * batch_size)) / 1e3
    copy_str = f" × {copies} TP copies" if copies > 1 else ""
    expr = (
        f"{arch.num_hidden_layers}L × ({arch.kv_lora_rank} + {arch.qk_rope_head_dim}) latent × "
        f"{kv_bytes}B × {seq_len:,} tok × {batch_size}B{copy_str} ÷ 1e9 = {total_bytes / 1e9:.3f} GB"
    )
    return KVMemoryResult(
        single_copy_kv_bytes=single_copy,
        total_kv_bytes=total_bytes,
        fixed_state_bytes=0.0,
        effective_kv_per_token_kb=eff_kb,
        total_kv_cache_gb=total_bytes / 1e9,
        tp_kv_copies=copies,
        formula_expression=expr,
        intuition_note=(
            "MLA compresses K+V into one low-rank latent vector per layer (no 2× factor), ignoring vestigial num_key_value_heads."
            + (
                f" Under pure TP={tp_size}, the 1 shared latent head is replicated {copies}× across ranks."
                if copies > 1
                else ""
            )
        ),
    )


def _calc_kv_sliding_window(
    arch: ModelArchitecture,
    kv_bytes: float,
    seq_len: int,
    batch_size: int,
    tp_size: int,
) -> KVMemoryResult:
    w = arch.sliding_window or seq_len
    effective_sliding_tokens = min(seq_len, w)
    per_layer_per_tok = 2.0 * arch.num_key_value_heads * arch.head_dim * kv_bytes
    global_bytes = per_layer_per_tok * arch.num_global_layers * seq_len * batch_size
    sliding_bytes = per_layer_per_tok * arch.num_sliding_layers * effective_sliding_tokens * batch_size
    single_copy = global_bytes + sliding_bytes
    copies = arch.tp_kv_duplication_factor(tp_size)
    total_bytes = single_copy * copies
    eff_kb = (total_bytes / (seq_len * batch_size)) / 1e3
    copy_str = f" × {copies} TP copies" if copies > 1 else ""
    expr = (
        f"2 × {arch.num_key_value_heads} KV × {arch.head_dim}d × {kv_bytes}B × "
        f"({arch.num_global_layers} global×{seq_len:,} + {arch.num_sliding_layers} sliding×min({seq_len:,},{w:,})) "
        f"× {batch_size}B{copy_str} ÷ 1e9 = {total_bytes / 1e9:.3f} GB"
    )
    return KVMemoryResult(
        single_copy_kv_bytes=single_copy,
        total_kv_bytes=total_bytes,
        fixed_state_bytes=0.0,
        effective_kv_per_token_kb=eff_kb,
        total_kv_cache_gb=total_bytes / 1e9,
        tp_kv_copies=copies,
        formula_expression=expr,
        intuition_note=(
            f"Sliding layers cap KV storage at window W={w:,} tokens regardless of total context; "
            f"only the {arch.num_global_layers} global layer(s) grow linearly beyond W."
        ),
    )


def _calc_kv_hybrid_ssm(
    arch: ModelArchitecture,
    kv_bytes: float,
    seq_len: int,
    batch_size: int,
    tp_size: int,
) -> KVMemoryResult:
    attn_per_tok = 2.0 * arch.num_attn_layers * arch.num_key_value_heads * arch.head_dim * kv_bytes
    attn_single = attn_per_tok * seq_len * batch_size
    copies = arch.tp_kv_duplication_factor(tp_size)
    attn_total = attn_single * copies

    # Fixed recurrent state per sequence (does NOT grow with seq_len!)
    fixed_state = float(arch.num_ssm_layers * arch.ssm_state_bytes_per_layer_per_seq * batch_size)
    single_copy = attn_single + fixed_state
    total_bytes = attn_total + fixed_state
    eff_kb = (total_bytes / (seq_len * batch_size)) / 1e3
    copy_str = f" × {copies} TP copies" if copies > 1 else ""
    expr = (
        f"[Attn: 2 × {arch.num_attn_layers}L × {arch.num_key_value_heads} KV × {arch.head_dim}d × "
        f"{kv_bytes}B × {seq_len:,} × {batch_size}B{copy_str}] + "
        f"[SSM: {arch.num_ssm_layers}L × {arch.ssm_state_bytes_per_layer_per_seq / 1e3:.1f}KB × {batch_size}B] "
        f"= {total_bytes / 1e9:.3f} GB"
    )
    return KVMemoryResult(
        single_copy_kv_bytes=single_copy,
        total_kv_bytes=total_bytes,
        fixed_state_bytes=fixed_state,
        effective_kv_per_token_kb=eff_kb,
        total_kv_cache_gb=total_bytes / 1e9,
        tp_kv_copies=copies,
        formula_expression=expr,
        intuition_note=(
            f"Only {arch.num_attn_layers}/{arch.num_hidden_layers} layers allocate token-growing KV cache; "
            f"the {arch.num_ssm_layers} Mamba/SSM layers hold a constant {fixed_state / 1e6:.2f} MB recurrent state that never grows with context length."
        ),
    )


KV_CALCULATORS: dict[
    ArchitectureFamily,
    Callable[[ModelArchitecture, float, int, int, int], KVMemoryResult],
] = {
    "MLA": _calc_kv_mla,
    "HYBRID_SSM": _calc_kv_hybrid_ssm,
    "SLIDING_WINDOW": _calc_kv_sliding_window,
    "STANDARD_GQA_MHA": _calc_kv_standard,
}


def calculate_kv_memory(
    arch: ModelArchitecture,
    kv_bytes: float,
    seq_len: int,
    batch_size: int,
    tp_size: int = 1,
) -> KVMemoryResult:
    """Dispatch KV/state memory computation to the architecture family's pluggable calculator."""
    return KV_CALCULATORS[arch.family](arch, kv_bytes, seq_len, batch_size, tp_size)


# ---------------------------------------------------------------------------
# Pluggable `config.json` Parser & Architecture Router (Most-Specific First)
# ---------------------------------------------------------------------------
def _estimate_params_from_config(cfg: dict[str, Any]) -> tuple[float, float]:
    """Estimate (total_params_b, active_params_b) from HF config.json when not supplied."""
    L = int(cfg.get("num_hidden_layers", 32))
    H = int(cfg.get("hidden_size", 4096))
    V = int(cfg.get("vocab_size", 32000))
    I = int(cfg.get("intermediate_size", H * 4))
    n_q = int(cfg.get("num_attention_heads", 32))
    n_kv = int(cfg.get("num_key_value_heads", n_q))
    d = int(cfg.get("head_dim") or cfg.get("attention_head_dim") or max(1, H // max(1, n_q)))

    tie = bool(cfg.get("tie_word_embeddings", False))
    embed_params = V * H * (1 if tie else 2)

    # Nemotron-H style sequential hybrid pattern: each character is a distinct layer ('M', '*', '-')
    hybrid_pattern = cfg.get("hybrid_override_pattern")
    if hybrid_pattern:
        n_attn = sum(1 for ch in str(hybrid_pattern) if ch == "*")
        n_mamba = sum(1 for ch in str(hybrid_pattern) if ch.upper() == "M")
        n_mlp = sum(1 for ch in str(hybrid_pattern) if ch == "-")
        attn_p = H * (n_q * d) + 2 * H * (n_kv * d) + (n_q * d) * H
        mamba_d_inner = int(
            (cfg.get("mamba_num_heads", 0) * cfg.get("mamba_head_dim", 0))
            or (H * int(cfg.get("expand", 2)))
        )
        mamba_p = 3 * H * mamba_d_inner
        mlp_mult = 2 if str(cfg.get("mlp_hidden_act", "")).lower() == "relu2" else 3
        mlp_p = mlp_mult * H * I
        total_params = embed_params + n_attn * attn_p + n_mamba * mamba_p + n_mlp * mlp_p
        est = round(total_params / 1e9, 2)
        return est, est

    # Attention projection params per layer (approximate for MLA or standard GQA)
    if cfg.get("kv_lora_rank"):
        kv_r = int(cfg["kv_lora_rank"])
        q_r = int(cfg.get("q_lora_rank") or H)
        attn_per_layer = H * q_r + q_r * n_q * d + H * kv_r + kv_r * n_q * d + n_q * d * H
    else:
        attn_per_layer = H * (n_q * d) + 2 * H * (n_kv * d) + (n_q * d) * H

    # MoE vs Dense FFN params (SwiGLU = 3 matrices), respecting first_k_dense_replace (e.g. DeepSeek-V3)
    n_experts = int(
        cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("num_experts")
        or 1
    )
    k_experts = int(cfg.get("num_experts_per_tok") or 1)
    moe_inter = int(cfg.get("moe_intermediate_size") or I)
    n_shared = int(cfg.get("n_shared_experts") or 0)
    dense_layers = min(L, int(cfg.get("first_k_dense_replace") or 0))
    moe_layers = L - dense_layers
    dense_ffn = 3 * H * I

    if n_experts > 1:
        ffn_total = dense_layers * dense_ffn + moe_layers * (3 * H * moe_inter * (n_experts + n_shared))
        ffn_active = dense_layers * dense_ffn + moe_layers * (3 * H * moe_inter * (k_experts + n_shared))
    else:
        ffn_total = L * dense_ffn
        ffn_active = ffn_total

    total_params = embed_params + L * attn_per_layer + ffn_total
    active_params = embed_params + L * attn_per_layer + ffn_active
    return round(total_params / 1e9, 2), round(active_params / 1e9, 2)


def parse_hf_config(
    config: dict[str, Any],
    *,
    name: str | None = None,
    hf_repo: str | None = None,
    params_b: float | None = None,
    active_params_b: float | None = None,
    provenance: ProvenanceType = "HF_CONFIG_LIVE",
) -> ModelArchitecture:
    """Parse any Hugging Face `config.json` and route it to one of the 5 architecture families.

    Matcher order (most-specific first):
        1. MLA (`kv_lora_rank` present)
        2. HYBRID_SSM (`attn_layer_period`, `mamba_d_state`, `hybrid_override_pattern`, or SSM `layer_types`)
        3. SLIDING_WINDOW (`layer_types` with sliding_attention, or `sliding_window` set)
        4. STANDARD_GQA_MHA (fallback)
    Plus orthogonal MoE detection (`num_local_experts` / `n_routed_experts` / `num_experts` > 1).
    """
    # Some multimodal HF configs nest LLM fields under `text_config`
    cfg = config.get("text_config", config) if isinstance(config.get("text_config"), dict) else config

    num_layers = int(cfg["num_hidden_layers"])
    num_q = int(cfg["num_attention_heads"])
    num_kv = int(cfg.get("num_key_value_heads", num_q))
    hidden_size = int(cfg.get("hidden_size", num_q * 128))
    head_dim = int(cfg.get("head_dim") or cfg.get("attention_head_dim") or (hidden_size // num_q))
    max_pos = int(cfg.get("max_position_embeddings", 131072))

    # Orthogonal MoE detection
    num_experts = int(
        cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("num_experts")
        or 1
    )
    is_moe = num_experts > 1
    experts_per_tok = int(cfg.get("num_experts_per_tok") or (2 if is_moe else 1))

    # Parameter counts (estimate from dimensions if not explicitly supplied)
    final_provenance: ProvenanceType = provenance
    if params_b is None:
        est_total, est_active = _estimate_params_from_config(cfg)
        resolved_params_b = est_total
        resolved_active_b = active_params_b if active_params_b is not None else est_active
        final_provenance = "ESTIMATED"
    else:
        resolved_params_b = float(params_b)
        if active_params_b is not None:
            resolved_active_b = float(active_params_b)
        elif is_moe:
            _, est_active = _estimate_params_from_config(cfg)
            resolved_active_b = min(resolved_params_b, est_active)
        else:
            resolved_active_b = resolved_params_b

    resolved_name = name or hf_repo or cfg.get("_name_or_path") or cfg.get("model_type", "custom-llm")
    notes: list[str] = []

    if is_moe:
        notes.append(
            f"MoE ({num_experts} experts, top-{experts_per_tok} active): "
            f"VRAM weights use {resolved_params_b}B total params; decode compute uses {resolved_active_b}B active params."
        )

    # ------------------------------------------------------------------
    # Router 1 (Most Specific): Multi-Head Latent Attention (MLA)
    # ------------------------------------------------------------------
    if cfg.get("kv_lora_rank"):
        kv_lora_rank = int(cfg["kv_lora_rank"])
        qk_rope_head_dim = int(cfg.get("qk_rope_head_dim", 64))
        notes.append(
            f"MLA detected (kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim}): "
            f"vestigial num_key_value_heads={num_kv} is ignored; no factor of 2 in KV formula."
        )
        return ModelArchitecture(
            name=resolved_name,
            hf_repo=hf_repo,
            family="MLA",
            provenance=final_provenance,
            params_b=resolved_params_b,
            active_params_b=resolved_active_b,
            is_moe=is_moe,
            num_experts=num_experts,
            num_experts_per_tok=experts_per_tok,
            num_hidden_layers=num_layers,
            num_attention_heads=num_q,
            num_key_value_heads=num_kv,
            head_dim=head_dim,
            max_position_embeddings=max_pos,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Router 2: Hybrid Linear / SSM-Transformer (Jamba, Nemotron-H, Qwen3-Next)
    # ------------------------------------------------------------------
    layer_types = cfg.get("layer_types") or []
    hybrid_pattern = cfg.get("hybrid_override_pattern")
    has_ssm_layer_types = any(
        any(tok in str(lt).lower() for tok in ("mamba", "ssm", "linear", "deltanet", "recurrent"))
        for lt in layer_types
    )
    has_mamba_fields = bool(cfg.get("attn_layer_period") or cfg.get("mamba_d_state") or hybrid_pattern)

    if has_ssm_layer_types or has_mamba_fields:
        if hybrid_pattern:
            # Nemotron-H style pattern: 'M' = Mamba, '*' = Attention, '-' = MLP
            num_attn = sum(1 for ch in str(hybrid_pattern) if ch == "*")
            num_ssm = sum(1 for ch in str(hybrid_pattern) if ch.upper() == "M")
        elif has_ssm_layer_types:
            num_ssm = sum(
                1
                for lt in layer_types
                if any(tok in str(lt).lower() for tok in ("mamba", "ssm", "linear", "deltanet", "recurrent"))
            )
            num_attn = max(0, len(layer_types) - num_ssm)
        elif cfg.get("attn_layer_period"):
            period = max(1, int(cfg["attn_layer_period"]))
            offset = int(cfg.get("attn_layer_offset", 0))
            num_attn = sum(1 for i in range(num_layers) if (i - offset) % period == 0)
            num_ssm = num_layers - num_attn
        else:
            num_attn = int(cfg.get("num_attn_layers", max(1, num_layers // 8)))
            num_ssm = num_layers - num_attn

        # Fixed recurrent state per SSM layer per sequence (vLLM Mamba FP32 state + BF16 conv buffer)
        d_state = int(cfg.get("mamba_d_state") or cfg.get("ssm_state_size") or 16)
        d_conv = int(cfg.get("mamba_d_conv") or cfg.get("conv_kernel") or 4)
        expand = int(cfg.get("mamba_expand") or cfg.get("expand") or 2)
        mamba_heads_dim = int(cfg.get("mamba_num_heads", 0)) * int(cfg.get("mamba_head_dim", 0))
        d_inner = int(cfg.get("mamba_d_inner") or mamba_heads_dim or (hidden_size * expand))
        state_bytes_per_layer = int(d_inner * d_state * 4 + d_inner * max(1, d_conv - 1) * 2)

        notes.append(
            f"Hybrid SSM-Transformer ({num_attn} attn + {num_ssm} SSM layers): "
            f"only {num_attn} layers grow KV with context; {num_ssm} SSM layers hold fixed recurrent state."
        )
        return ModelArchitecture(
            name=resolved_name,
            hf_repo=hf_repo,
            family="HYBRID_SSM",
            provenance=final_provenance,
            params_b=resolved_params_b,
            active_params_b=resolved_active_b,
            is_moe=is_moe,
            num_experts=num_experts,
            num_experts_per_tok=experts_per_tok,
            num_hidden_layers=num_layers,
            num_attention_heads=num_q,
            num_key_value_heads=num_kv,
            head_dim=head_dim,
            max_position_embeddings=max_pos,
            num_attn_layers=num_attn,
            num_ssm_layers=num_ssm,
            ssm_state_bytes_per_layer_per_seq=state_bytes_per_layer,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Router 3: Sliding Window + Global Layers (Mistral 7B, gpt-oss-120b)
    # ------------------------------------------------------------------
    # Guard against configs like Qwen2.5 that leave `sliding_window: 131072`
    # alongside `use_sliding_window: false`.
    use_sw = cfg.get("use_sliding_window")
    sliding_window = cfg.get("sliding_window")
    has_sliding_layer_types = any("sliding" in str(lt).lower() for lt in layer_types)
    sw_effective = (
        use_sw is not False
        and sliding_window is not None
        and int(sliding_window) > 0
        and (has_sliding_layer_types or int(sliding_window) < max_pos)
    )
    if sw_effective or has_sliding_layer_types:
        w = int(sliding_window or 4096)
        if layer_types:
            num_sliding = sum(1 for lt in layer_types if "sliding" in str(lt).lower())
            num_global = max(0, len(layer_types) - num_sliding)
        elif "num_sliding_layers" in cfg or "num_global_layers" in cfg:
            num_sliding = int(cfg.get("num_sliding_layers", num_layers))
            num_global = int(cfg.get("num_global_layers", max(0, num_layers - num_sliding)))
        else:
            # Uniform sliding window across all layers (e.g., Mistral-7B-v0.1)
            num_sliding = num_layers
            num_global = 0

        notes.append(
            f"Sliding Window detected (W={w:,}): {num_sliding} sliding layer(s) capped at W, "
            f"{num_global} global layer(s) scale linearly with context."
        )
        return ModelArchitecture(
            name=resolved_name,
            hf_repo=hf_repo,
            family="SLIDING_WINDOW",
            provenance=final_provenance,
            params_b=resolved_params_b,
            active_params_b=resolved_active_b,
            is_moe=is_moe,
            num_experts=num_experts,
            num_experts_per_tok=experts_per_tok,
            num_hidden_layers=num_layers,
            num_attention_heads=num_q,
            num_key_value_heads=num_kv,
            head_dim=head_dim,
            max_position_embeddings=max_pos,
            sliding_window=w,
            num_global_layers=num_global,
            num_sliding_layers=num_sliding,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Router 4 (Fallback): Standard MHA / GQA / MQA
    # ------------------------------------------------------------------
    ratio = num_q // max(1, num_kv)
    attn_label = "MHA (1:1)" if num_kv == num_q else f"GQA ({ratio}:1)"
    notes.append(f"Standard {attn_label}: {num_layers} layers, {num_kv} KV heads, head_dim={head_dim}.")
    return ModelArchitecture(
        name=resolved_name,
        hf_repo=hf_repo,
        family="STANDARD_GQA_MHA",
        provenance=final_provenance,
        params_b=resolved_params_b,
        active_params_b=resolved_active_b,
        is_moe=is_moe,
        num_experts=num_experts,
        num_experts_per_tok=experts_per_tok,
        num_hidden_layers=num_layers,
        num_attention_heads=num_q,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        max_position_embeddings=max_pos,
        notes=notes,
    )


def fetch_hf_config(repo_id: str, timeout_s: float = 10.0) -> dict[str, Any]:
    """Fetch a public (or HF_TOKEN-authorized) model's `config.json` from Hugging Face Hub."""
    clean_repo = repo_id.strip().removeprefix("https://huggingface.co/").strip("/")
    if not clean_repo or "/" not in clean_repo:
        raise ValueError(
            f"Expected a Hugging Face repo ID in 'org/model' format (e.g. 'deepseek-ai/DeepSeek-V3'), got '{repo_id}'."
        )
    url = f"https://huggingface.co/{clean_repo}/raw/main/config.json"
    headers = {"User-Agent": "vram-roofline-compiler/2.0"}
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise RuntimeError(
                f"Hugging Face returned HTTP {exc.code} for '{clean_repo}/config.json' (gated repo). "
                "Set HF_TOKEN to access gated repos, or try an ungated repo such as "
                "'deepseek-ai/DeepSeek-V3', 'openai/gpt-oss-120b', 'nvidia/Nemotron-H-8B-Base-8K', "
                "'Qwen/Qwen2.5-72B-Instruct', or 'mistralai/Mixtral-8x7B-v0.1'."
            ) from exc
        raise RuntimeError(
            f"Hugging Face returned HTTP {exc.code} for '{clean_repo}/config.json'."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch config.json from Hugging Face for '{clean_repo}': {exc}") from exc
