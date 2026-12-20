"""Comprehensive pytest suite for the 5-family VRAM & Roofline validator and HF config router."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from architectures import parse_hf_config
from specs import compute_physics
from validator import validate_plan


def _make_valid_plan_dict(
    model_name: str = "Llama-3.1-8B-Instruct",
    gpu_name: str = "RTX 4090 24GB",
    gpu_count: int = 1,
    weight_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    seq_len: int = 32768,
    batch_size: int = 1,
    runtime_overhead_gb: float = 1.2,
    reasoning: str = "Verified deterministic baseline plan.",
    arch_override=None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a physics-accurate DeploymentPlan dict and matching expected_spec."""
    p = compute_physics(
        model_name=model_name,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        weight_dtype=weight_dtype,
        kv_dtype=kv_dtype,
        seq_len=seq_len,
        batch_size=batch_size,
        runtime_overhead_gb=runtime_overhead_gb,
        arch_override=arch_override,
    )
    plan = {
        "model_name": p["model_name"],
        "gpu_name": p["gpu_name"],
        "gpu_count": p["gpu_count"],
        "weight_dtype": p["weight_dtype"],
        "kv_dtype": p["kv_dtype"],
        "seq_len": p["seq_len"],
        "batch_size": p["batch_size"],
        "num_layers": p["num_layers"],
        "num_attention_heads": p["num_attention_heads"],
        "num_kv_heads": p["num_kv_heads"],
        "head_dim": p["head_dim"],
        "architecture_family": p["architecture_family"],
        "is_moe": p["is_moe"],
        "active_params_b": p["active_params_b"],
        "tp_kv_copies": p["tp_kv_copies"],
        "provenance": p["provenance"],
        "weight_memory_gb": p["weight_memory_gb"],
        "kv_cache_per_token_kb": p["kv_cache_per_token_kb"],
        "total_kv_cache_gb": p["total_kv_cache_gb"],
        "runtime_overhead_gb": p["runtime_overhead_gb"],
        "total_vram_gb": p["total_vram_gb"],
        "fits_on_gpu": p["fits_on_gpu"],
        "estimated_decode_tok_s": p["estimated_decode_tok_s"],
        "bottleneck": p["bottleneck"],
        "reasoning": reasoning,
    }
    expected_spec = {
        "model_name": model_name,
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "weight_dtype": weight_dtype,
        "kv_dtype": kv_dtype,
        "seq_len": seq_len,
        "batch_size": batch_size,
    }
    return plan, expected_spec


# ---------------------------------------------------------------------------
# 1. Valid plans across all three bottleneck regimes
# ---------------------------------------------------------------------------
def test_valid_gqa_plan():
    """Llama-3.1-8B-Instruct BF16 @ 32K on RTX 4090 fits due to GQA 4:1."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-8B-Instruct",
        gpu_name="RTX 4090 24GB",
        gpu_count=1,
        weight_dtype="bf16",
        kv_dtype="bf16",
        seq_len=32768,
        batch_size=1,
        runtime_overhead_gb=1.2,
    )
    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is True
    assert err is None
    assert plan["fits_on_gpu"] is True
    assert plan["bottleneck"] == "MEMORY_BANDWIDTH_BOUND"


def test_valid_compute_bound_h100_burst():
    """Llama-3.1-70B INT4 + FP8 KV at batch=128 on H100 crosses ridge point into COMPUTE_BOUND."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-70B",
        gpu_name="H100-80GB",
        gpu_count=1,
        weight_dtype="int4",
        kv_dtype="fp8",
        seq_len=512,
        batch_size=128,
        runtime_overhead_gb=3.0,
    )
    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is True
    assert err is None
    assert plan["fits_on_gpu"] is True
    assert plan["bottleneck"] == "COMPUTE_BOUND"


def test_valid_oom_plan_405b():
    """Llama-3.1-405B BF16 on single A100-80GB is properly flagged as VRAM_OOM."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-405B",
        gpu_name="A100-80GB",
        gpu_count=1,
        weight_dtype="bf16",
        kv_dtype="bf16",
        seq_len=8192,
        batch_size=1,
        runtime_overhead_gb=2.0,
    )
    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is True
    assert err is None
    assert plan["fits_on_gpu"] is False
    assert plan["bottleneck"] == "VRAM_OOM"


# ---------------------------------------------------------------------------
# 2. MHA vs. GQA mismatch trap
# ---------------------------------------------------------------------------
def test_mha_vs_gqa_mismatch_trap_kv_math():
    """Plugging num_attention_heads (32) instead of num_kv_heads (8) into KV math must fail with GQA guidance."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-8B-Instruct",
        gpu_name="RTX 4090 24GB",
        seq_len=32768,
        batch_size=1,
        runtime_overhead_gb=1.2,
    )
    plan["kv_cache_per_token_kb"] = round(plan["kv_cache_per_token_kb"] * 4.0, 4)
    plan["total_kv_cache_gb"] = round(plan["total_kv_cache_gb"] * 4.0, 4)
    plan["total_vram_gb"] = round(
        plan["weight_memory_gb"] + plan["total_kv_cache_gb"] + plan["runtime_overhead_gb"], 4
    )
    plan["fits_on_gpu"] = False
    plan["bottleneck"] = "VRAM_OOM"

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "KV_CACHE_MATH" in err
    assert "num_attention_heads" in err
    assert "num_kv_heads" in err
    assert "GQA" in err


def test_mha_vs_gqa_wrong_kv_head_field():
    """Reporting num_kv_heads=32 for Llama-3.1-8B-Instruct catches both ARCH_SPEC and KV_CACHE_MATH."""
    plan, spec = _make_valid_plan_dict(model_name="Llama-3.1-8B-Instruct")
    plan["num_kv_heads"] = 32
    plan["kv_cache_per_token_kb"] *= 4.0
    plan["total_kv_cache_gb"] *= 4.0
    plan["total_vram_gb"] = plan["weight_memory_gb"] + plan["total_kv_cache_gb"] + plan["runtime_overhead_gb"]

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "ARCH_SPEC" in err
    assert "GQA" in err


# ---------------------------------------------------------------------------
# 3. INT4 overhead omission trap
# ---------------------------------------------------------------------------
def test_int4_overhead_omission_trap():
    """Omitting the 10% INT4 quantization metadata overhead on Llama-3.1-70B must fail with Teacher Format fix."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-70B",
        gpu_name="RTX 4090 24GB",
        gpu_count=2,
        weight_dtype="int4",
        kv_dtype="fp16",
        seq_len=8192,
        batch_size=2,
        runtime_overhead_gb=2.0,
    )
    plan["weight_memory_gb"] = round(70.55 * 0.5, 4)
    plan["total_vram_gb"] = round(
        plan["weight_memory_gb"] + plan["total_kv_cache_gb"] + plan["runtime_overhead_gb"], 4
    )

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "WEIGHT_MEMORY" in err
    assert "10%" in err
    assert "INT4" in err


# ---------------------------------------------------------------------------
# 4. Wrong sum trap
# ---------------------------------------------------------------------------
def test_wrong_sum_trap():
    """total_vram_gb forgetting KV cache or runtime overhead (>5% drift) must fail VRAM_SUM."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-8B-Instruct",
        gpu_name="RTX 4090 24GB",
        seq_len=32768,
        batch_size=1,
        runtime_overhead_gb=1.2,
    )
    plan["total_vram_gb"] = round(plan["weight_memory_gb"] + plan["runtime_overhead_gb"], 4)

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "VRAM_SUM" in err
    assert "Formula fix" in err


# ---------------------------------------------------------------------------
# 5. Borderline OOM flag contradictions
# ---------------------------------------------------------------------------
def test_borderline_oom_flag_contradiction_fits_true():
    """Mistral-Nemo-12B BF16 on 24GB exceeds 24 GB; setting fits_on_gpu=True must fail OOM_CONSISTENCY."""
    plan, spec = _make_valid_plan_dict(
        model_name="Mistral-Nemo-12B",
        gpu_name="RTX 4090 24GB",
        gpu_count=1,
        weight_dtype="bf16",
        kv_dtype="bf16",
        seq_len=4096,
        batch_size=1,
        runtime_overhead_gb=1.0,
    )
    plan["fits_on_gpu"] = True
    plan["bottleneck"] = "MEMORY_BANDWIDTH_BOUND"

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "OOM_CONSISTENCY" in err
    assert "VRAM_OOM" in err


def test_oom_bottleneck_with_fits_true_contradiction():
    """Setting bottleneck='VRAM_OOM' while fits_on_gpu=True must fail OOM_CONSISTENCY."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-8B-Instruct",
        gpu_name="RTX 4090 24GB",
        seq_len=4096,
        batch_size=1,
        runtime_overhead_gb=1.0,
    )
    plan["fits_on_gpu"] = True
    plan["bottleneck"] = "VRAM_OOM"

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "OOM_CONSISTENCY" in err


def test_fits_false_with_non_oom_bottleneck():
    """Setting fits_on_gpu=False while bottleneck!='VRAM_OOM' must fail OOM_CONSISTENCY."""
    plan, spec = _make_valid_plan_dict(
        model_name="Mistral-Nemo-12B",
        gpu_name="RTX 4090 24GB",
        seq_len=4096,
        batch_size=1,
    )
    plan["fits_on_gpu"] = False
    plan["bottleneck"] = "MEMORY_BANDWIDTH_BOUND"

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "OOM_CONSISTENCY" in err


# ---------------------------------------------------------------------------
# 6. Roofline bottleneck mismatch
# ---------------------------------------------------------------------------
def test_roofline_bottleneck_mismatch_low_batch():
    """Batch-1 decode labeled COMPUTE_BOUND instead of MEMORY_BANDWIDTH_BOUND must fail ROOFLINE_BOTTLENECK."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-8B-Instruct",
        gpu_name="RTX 4090 24GB",
        seq_len=8192,
        batch_size=1,
        runtime_overhead_gb=1.2,
    )
    plan["bottleneck"] = "COMPUTE_BOUND"

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "ROOFLINE_BOTTLENECK" in err
    assert "MEMORY_BANDWIDTH_BOUND" in err
    assert "ridge_point" in err


def test_roofline_bottleneck_mismatch_high_batch_h100():
    """Batch-128 INT4+FP8 H100 decode labeled MEMORY_BANDWIDTH_BOUND instead of COMPUTE_BOUND must fail."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-70B",
        gpu_name="H100-80GB",
        weight_dtype="int4",
        kv_dtype="fp8",
        seq_len=512,
        batch_size=128,
        runtime_overhead_gb=3.0,
    )
    plan["bottleneck"] = "MEMORY_BANDWIDTH_BOUND"

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "ROOFLINE_BOTTLENECK" in err
    assert "COMPUTE_BOUND" in err


# ---------------------------------------------------------------------------
# 7. Pluggable 5-Family Architecture Router & Real-World Traps
# ---------------------------------------------------------------------------
def test_hf_config_router_routes_all_five_families():
    """Most-specific matcher first: MLA -> HYBRID_SSM -> SLIDING_WINDOW -> STANDARD_GQA_MHA + MoE."""
    mla = parse_hf_config(
        {
            "num_hidden_layers": 61,
            "num_attention_heads": 128,
            "num_key_value_heads": 128,
            "head_dim": 128,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
        },
        name="DeepSeek-V3-test",
        params_b=671.0,
        active_params_b=37.0,
    )
    assert mla.family == "MLA"
    assert mla.is_moe is True
    assert mla.effective_kv_heads_for_tp == 1

    ssm = parse_hf_config(
        {
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "attn_layer_period": 8,
            "attn_layer_offset": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "mamba_d_state": 16,
            "mamba_d_conv": 4,
        },
        name="Jamba-test",
        params_b=51.6,
        active_params_b=12.0,
    )
    assert ssm.family == "HYBRID_SSM"
    assert ssm.num_attn_layers == 4
    assert ssm.num_ssm_layers == 28

    sliding = parse_hf_config(
        {
            "num_hidden_layers": 36,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "sliding_window": 128,
            "layer_types": ["sliding_attention", "full_attention"] * 18,
            "num_local_experts": 128,
            "num_experts_per_tok": 4,
        },
        name="gpt-oss-120b-test",
        params_b=116.8,
        active_params_b=5.1,
    )
    assert sliding.family == "SLIDING_WINDOW"
    assert sliding.is_moe is True
    assert sliding.num_sliding_layers == 18
    assert sliding.num_global_layers == 18

    std = parse_hf_config(
        {
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        },
        name="Llama-test",
        params_b=8.03,
    )
    assert std.family == "STANDARD_GQA_MHA"
    assert std.is_moe is False

    # Real-world Qwen2.5 quirk: sliding_window=131072 is present, but use_sliding_window=False!
    qwen = parse_hf_config(
        {
            "num_hidden_layers": 80,
            "hidden_size": 8192,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "max_position_embeddings": 32768,
            "use_sliding_window": False,
            "sliding_window": 131072,
        },
        name="Qwen2.5-72B-test",
        params_b=72.7,
    )
    assert qwen.family == "STANDARD_GQA_MHA"

    # Real-world Nemotron-H sequential hybrid_override_pattern ('M' Mamba, '*' Attn, '-' MLP)
    nemotron = parse_hf_config(
        {
            "num_hidden_layers": 52,
            "hidden_size": 4096,
            "intermediate_size": 21504,
            "vocab_size": 131072,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "attention_head_dim": 128,
            "mamba_num_heads": 128,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "conv_kernel": 4,
            "mlp_hidden_act": "relu2",
            "hybrid_override_pattern": "M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-",
        },
        name="Nemotron-H-8B-test",
    )
    assert nemotron.family == "HYBRID_SSM"
    assert nemotron.num_attn_layers == 4
    assert nemotron.num_ssm_layers == 24
    assert nemotron.provenance == "ESTIMATED"
    assert 6.5 <= nemotron.params_b <= 9.5


def test_deepseek_v3_mla_vestigial_kv_heads_trap():
    """Applying standard GQA using DeepSeek-V3's vestigial num_key_value_heads=128 must fail with MLA explanation."""
    plan, spec = _make_valid_plan_dict(
        model_name="DeepSeek-V3",
        gpu_name="H100-80GB",
        gpu_count=16,
        weight_dtype="fp8",
        kv_dtype="fp8",
        seq_len=32768,
        batch_size=8,
        runtime_overhead_gb=32.0,
    )
    # Mistakenly apply standard GQA formula with vestigial 128 KV heads: 2*61*128*128*1 = 1998.8 KB/tok!
    naive_kv_per_tok_kb = (2 * 61 * 128 * 128 * 1) / 1e3
    plan["kv_cache_per_token_kb"] = naive_kv_per_tok_kb
    plan["total_kv_cache_gb"] = round((naive_kv_per_tok_kb * 1e3 * 32768 * 8) / 1e9, 3)
    plan["total_vram_gb"] = round(plan["weight_memory_gb"] + plan["total_kv_cache_gb"] + 32.0, 3)

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "MLA" in err
    assert "vestigial" in err
    assert "kv_lora_rank" in err


def test_deepseek_v3_mla_factor_of_two_trap():
    """Multiplying MLA latent KV cache by 2 must fail with 'NO factor of 2' Teacher Format error."""
    plan, spec = _make_valid_plan_dict(
        model_name="DeepSeek-V3",
        gpu_name="H100-80GB",
        gpu_count=16,
        weight_dtype="fp8",
        kv_dtype="fp8",
        seq_len=32768,
        batch_size=8,
        runtime_overhead_gb=32.0,
    )
    plan["kv_cache_per_token_kb"] *= 2.0
    plan["total_kv_cache_gb"] *= 2.0
    plan["total_vram_gb"] = round(plan["weight_memory_gb"] + plan["total_kv_cache_gb"] + 32.0, 3)

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "MLA" in err
    assert "factor of 2" in err


def test_sliding_window_uncapped_trap():
    """Ignoring gpt-oss-120b's sliding window (W=128) on 18 sliding layers must fail with Sliding Window explanation."""
    plan, spec = _make_valid_plan_dict(
        model_name="gpt-oss-120b",
        gpu_name="H100-80GB",
        gpu_count=1,
        weight_dtype="int4",
        kv_dtype="bf16",
        seq_len=32768,
        batch_size=4,
        runtime_overhead_gb=3.0,
    )
    # Naive full-context KV across all 36 layers (ignoring W=128 cap on 18 layers)
    naive_kv_gb = (2 * 36 * 8 * 64 * 2 * 32768 * 4) / 1e9
    plan["kv_cache_per_token_kb"] = (2 * 36 * 8 * 64 * 2) / 1e3
    plan["total_kv_cache_gb"] = round(naive_kv_gb, 4)
    plan["total_vram_gb"] = round(plan["weight_memory_gb"] + naive_kv_gb + 3.0, 4)

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "Sliding Window" in err


def test_hybrid_ssm_full_attention_trap():
    """Charging attention KV across all 32 layers of Jamba-1.5-Mini instead of 4 attn + 28 SSM must fail."""
    plan, spec = _make_valid_plan_dict(
        model_name="Jamba-1.5-Mini",
        gpu_name="H100-80GB",
        gpu_count=1,
        weight_dtype="fp8",
        kv_dtype="bf16",
        seq_len=131072,
        batch_size=1,
        runtime_overhead_gb=2.0,
    )
    # Naive 32-layer attention KV (8x too large!)
    naive_kv_gb = (2 * 32 * 8 * 128 * 2 * 131072) / 1e9
    plan["kv_cache_per_token_kb"] = (2 * 32 * 8 * 128 * 2) / 1e3
    plan["total_kv_cache_gb"] = round(naive_kv_gb, 4)
    plan["total_vram_gb"] = round(plan["weight_memory_gb"] + naive_kv_gb + 2.0, 4)

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "Mamba/SSM" in err


def test_moe_active_params_used_for_vram_weights_trap():
    """Using Mixtral-8x7B's 12.9B active params instead of 46.7B total params for VRAM weights must fail."""
    plan, spec = _make_valid_plan_dict(
        model_name="Mixtral-8x7B",
        gpu_name="A100-80GB",
        gpu_count=1,
        weight_dtype="bf16",
        kv_dtype="bf16",
        seq_len=8192,
        batch_size=1,
        runtime_overhead_gb=2.0,
    )
    # Wrong: compute weights from active_params_b (12.9B * 2 = 25.8 GB) and claim it fits!
    plan["weight_memory_gb"] = round(12.9 * 2.0, 4)
    plan["total_vram_gb"] = round(plan["weight_memory_gb"] + plan["total_kv_cache_gb"] + 2.0, 4)
    plan["fits_on_gpu"] = True
    plan["bottleneck"] = "MEMORY_BANDWIDTH_BOUND"

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "WEIGHT_MEMORY" in err
    assert "ACTIVE" in err
    assert "TOTAL" in err


def test_tp_kv_duplication_omission_trap():
    """Sharding Llama-3.1-70B (8 KV heads) across TP=16 GPUs without 2x KV duplication must fail."""
    plan, spec = _make_valid_plan_dict(
        model_name="Llama-3.1-70B",
        gpu_name="A100-80GB",
        gpu_count=16,
        weight_dtype="bf16",
        kv_dtype="bf16",
        seq_len=16384,
        batch_size=2,
        runtime_overhead_gb=16.0,
    )
    # Omit 2x TP KV duplication (report single copy only)
    plan["tp_kv_copies"] = 1
    plan["kv_cache_per_token_kb"] /= 2.0
    plan["total_kv_cache_gb"] /= 2.0
    plan["total_vram_gb"] = round(plan["weight_memory_gb"] + plan["total_kv_cache_gb"] + 16.0, 4)

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "Tensor Parallelism" in err or "TP_KV_DUPLICATION" in err


def test_proprietary_closed_weight_requires_estimated_provenance():
    """Closed-weight models without config.json are rejected; estimated specs require provenance='ESTIMATED'."""
    plan, _ = _make_valid_plan_dict()
    plan["model_name"] = "gpt-4o"
    ok, err = validate_plan(json.dumps(plan), {"model_name": "gpt-4o"})
    assert ok is False
    assert err is not None
    assert "PROVENANCE_ESTIMATED" in err

    # With explicit estimated_config, must explicitly flag provenance="ESTIMATED"
    est_cfg = {
        "num_hidden_layers": 64,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }
    est_arch = parse_hf_config(est_cfg, name="gpt-4o-est", params_b=200.0, provenance="ESTIMATED")
    est_plan, est_spec = _make_valid_plan_dict(
        model_name="gpt-4o-est",
        gpu_name="H100-80GB",
        gpu_count=8,
        weight_dtype="fp8",
        kv_dtype="fp8",
        seq_len=8192,
        batch_size=1,
        runtime_overhead_gb=8.0,
        arch_override=est_arch,
    )
    est_spec["estimated_config"] = est_cfg
    est_spec["params_b"] = 200.0

    # Passes when flagged ESTIMATED
    ok_est, err_est = validate_plan(json.dumps(est_plan), est_spec)
    assert ok_est is True
    assert err_est is None

    # Fails if someone tries to pass it off as VERIFIED
    est_plan["provenance"] = "VERIFIED"
    ok_bad, err_bad = validate_plan(json.dumps(est_plan), est_spec)
    assert ok_bad is False
    assert err_bad is not None
    assert "PROVENANCE_ESTIMATED" in err_bad


# ---------------------------------------------------------------------------
# 8. Additional edge cases: Gemma-2 head_dim=256, JSON parse, schema & tasks.json
# ---------------------------------------------------------------------------
def test_gemma2_head_dim_256_trap():
    """Using head_dim=128 instead of 256 for Gemma-2-9B must fail ARCH_SPEC and KV_CACHE_MATH."""
    plan, spec = _make_valid_plan_dict(
        model_name="Gemma-2-9B",
        gpu_name="RTX 4090 24GB",
        seq_len=8192,
        batch_size=2,
        runtime_overhead_gb=1.0,
    )
    plan["head_dim"] = 128
    plan["kv_cache_per_token_kb"] /= 2.0
    plan["total_kv_cache_gb"] /= 2.0
    plan["total_vram_gb"] = plan["weight_memory_gb"] + plan["total_kv_cache_gb"] + plan["runtime_overhead_gb"]
    plan["fits_on_gpu"] = True
    plan["bottleneck"] = "MEMORY_BANDWIDTH_BOUND"

    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "head_dim" in err
    assert "256" in err


def test_markdown_fenced_json_rejected():
    """Raw JSON wrapped in markdown fences must fail JSON_PARSE with a clear Teacher Format fix."""
    plan, spec = _make_valid_plan_dict()
    fenced = f"```json\n{json.dumps(plan)}\n```"
    ok, err = validate_plan(fenced, spec)
    assert ok is False
    assert err is not None
    assert "JSON_PARSE" in err
    assert "Markdown" in err


def test_invalid_schema_enum_rejected():
    """Invalid dtype enum (e.g., uppercase 'BF16' or 'fp32') must fail Pydantic SCHEMA check."""
    plan, spec = _make_valid_plan_dict()
    plan["weight_dtype"] = "fp32"
    ok, err = validate_plan(json.dumps(plan), spec)
    assert ok is False
    assert err is not None
    assert "SCHEMA" in err


def test_all_tasks_in_tasks_json_have_valid_ground_truth():
    """Every scenario in tasks.json (all 5 families + traps) must produce a physics-verified DeploymentPlan."""
    tasks_path = Path(__file__).parent / "tasks.json"
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    assert len(tasks) == 15

    for task in tasks:
        spec = task["expected_spec"]
        plan, _ = _make_valid_plan_dict(
            model_name=spec["model_name"],
            gpu_name=spec["gpu_name"],
            gpu_count=spec["gpu_count"],
            weight_dtype=spec["weight_dtype"],
            kv_dtype=spec["kv_dtype"],
            seq_len=spec["seq_len"],
            batch_size=spec["batch_size"],
            runtime_overhead_gb=1.0,
        )
        ok, err = validate_plan(json.dumps(plan), spec)
        assert ok is True, f"Task {task['id']} failed ground-truth check: {err}"
