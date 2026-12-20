"""Deterministic physics validator with pluggable 5-family routing & Teacher Format diagnostics.

Validates every compiled `DeploymentPlan` JSON against first-principles LLM
inference memory and roofline physics across all 5 modern architecture families:
    1. Valid JSON parsing & Pydantic `DeploymentPlan` schema compliance.
    2. Architecture routing (MLA -> Hybrid SSM -> Sliding Window -> Standard GQA/MHA + MoE)
       and exact weight memory math (TOTAL params for MoE, +10% for INT4, ±5% base-10 GB).
    3. Pluggable family KV/state math + Multi-GPU TP KV-cache duplication (±5%).
    4. VRAM sum check (`total_vram_gb` vs `weights + kv_cache + runtime_overhead`, ±5%).
    5. Hard OOM consistency (`fits_on_gpu` vs `gpu_vram_gb * gpu_count` & `VRAM_OOM`).
    6. Roofline consistency (`decode_arithmetic_intensity` using ACTIVE params for MoE
       vs GPU ridge point) + `ESTIMATED` provenance enforcement for closed-weight models.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from architectures import ModelArchitecture, calculate_kv_memory, parse_hf_config
from schema import DeploymentPlan
from specs import (
    DTYPE_BYTES,
    QUANT_OVERHEAD,
    is_proprietary_model_name,
    resolve_gpu_spec,
    resolve_model_architecture,
)

TOLERANCE = 0.05  # ±5% relative tolerance
GIB_RATIO = (1024**3) / 1e9  # 1.073741824


def _within_tolerance(actual: float, expected: float, tol: float = TOLERANCE) -> bool:
    if expected == 0.0:
        return abs(actual) <= 1e-6
    return abs(actual - expected) / abs(expected) <= tol


def _teacher_error(check: str, what_failed: str, why: str, fix: str) -> str:
    return (
        f"[{check}] FAILED: {what_failed}\n"
        f"  Why this happens: {why}\n"
        f"  Formula fix: {fix}"
    )


def _resolve_target_architecture(
    target_model_name: str,
    expected_spec: dict[str, Any],
) -> tuple[ModelArchitecture | None, str | None]:
    """Resolve verified, live HF `config.json`, or estimated architecture specs."""
    if isinstance(expected_spec.get("hf_config"), dict):
        arch = parse_hf_config(
            expected_spec["hf_config"],
            name=target_model_name,
            params_b=expected_spec.get("params_b"),
            active_params_b=expected_spec.get("active_params_b"),
            provenance=expected_spec.get("provenance", "HF_CONFIG_LIVE"),
        )
        return arch, None

    if isinstance(expected_spec.get("estimated_config"), dict):
        arch = parse_hf_config(
            expected_spec["estimated_config"],
            name=target_model_name,
            params_b=expected_spec.get("params_b"),
            active_params_b=expected_spec.get("active_params_b"),
            provenance="ESTIMATED",
        )
        return arch, None

    arch = resolve_model_architecture(target_model_name)
    if arch is not None:
        return arch, None

    if is_proprietary_model_name(target_model_name):
        return None, _teacher_error(
            "PROVENANCE_ESTIMATED",
            f"'{target_model_name}' is a closed-weight / proprietary model with no public Hugging Face config.json.",
            "Deterministic VRAM & roofline physics cannot be verified without published parameter counts and layer dimensions.",
            "Either load a public open-weight model's config.json, or pass an explicit `estimated_config` and set `provenance` = \"ESTIMATED\".",
        )

    return None, _teacher_error(
        "SPEC_LOOKUP",
        f"Unrecognized model_name '{target_model_name}'.",
        "Using an unverified or invented model identifier prevents deterministic physics checks.",
        "Use a verified model from specs.py or load any Hugging Face repo via POST /api/hf-config.",
    )


def validate_plan(
    raw_json_str: str,
    expected_spec: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Validate a raw JSON LLM deployment plan against deterministic 5-family physics.

    Args:
        raw_json_str: Raw JSON text emitted by the model.
        expected_spec: Optional ground-truth constraints (`model_name`, `gpu_name`,
            `gpu_count`, `weight_dtype`, `kv_dtype`, `seq_len`, `batch_size`, and
            optionally `hf_config` / `estimated_config` / `provenance`).

    Returns:
        `(True, None)` if all physics checks pass, otherwise
        `(False, teacher_format_error_message)`.
    """
    expected_spec = expected_spec or {}
    stripped = raw_json_str.strip()

    # ------------------------------------------------------------------
    # Check 1: Valid JSON parsing & Pydantic DeploymentPlan compliance
    # ------------------------------------------------------------------
    if not stripped:
        return False, _teacher_error(
            "JSON_PARSE",
            "Expected a valid JSON object, got an empty string.",
            "The model terminated early or returned whitespace before emitting JSON.",
            "Emit a single raw JSON object matching the DeploymentPlan schema with no prose or Markdown fences.",
        )

    if stripped.startswith("```"):
        return False, _teacher_error(
            "JSON_PARSE",
            "Output was wrapped in Markdown code fences (```json ... ```) instead of raw JSON.",
            "Models often default to Markdown formatting even when a strict JSON compiler expects raw JSON.",
            "Remove all ``` fences and surrounding prose; output only the raw `{ ... }` JSON object.",
        )

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return False, _teacher_error(
            "JSON_PARSE",
            f"Malformed JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}.",
            "Trailing commas, unquoted keys, or commentary text break strict JSON parsers.",
            "Emit strictly valid RFC 8259 JSON matching the DeploymentPlan schema with no extra text.",
        )

    if not isinstance(parsed, dict):
        return False, _teacher_error(
            "SCHEMA",
            f"Expected a JSON object (dict), got {type(parsed).__name__}.",
            "DeploymentPlan must be a top-level JSON object containing all required fields.",
            "Wrap all DeploymentPlan fields in a single top-level `{ ... }` JSON object.",
        )

    try:
        plan = DeploymentPlan.model_validate(parsed)
    except ValidationError as exc:
        issues = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        )
        return False, _teacher_error(
            "SCHEMA",
            f"Pydantic DeploymentPlan schema validation failed: {issues}.",
            "Missing required keys, wrong enum values (e.g., uppercase 'FP16' instead of 'fp16'), "
            "or stringified booleans/numbers violate strict schema contracts.",
            "Ensure every DeploymentPlan field is present with exact lowercase enums "
            "('fp16'|'bf16'|'fp8'|'int8'|'int4'), strict boolean `fits_on_gpu`, valid `bottleneck`, "
            "and strictly positive `estimated_decode_tok_s > 0` (even on VRAM_OOM, report theoretical tok/s, never 0).",
        )

    # Resolve model architecture & GPU specs
    target_model_name = expected_spec.get("model_name") or plan.model_name
    target_gpu_name = expected_spec.get("gpu_name") or plan.gpu_name

    arch, arch_err = _resolve_target_architecture(target_model_name, expected_spec)
    if arch is None:
        return False, arch_err

    gpu_resolved = resolve_gpu_spec(target_gpu_name)
    if gpu_resolved is None:
        return False, _teacher_error(
            "SPEC_LOOKUP",
            f"Unrecognized gpu_name '{target_gpu_name}'.",
            "Using an unverified GPU identifier prevents roofline and VRAM capacity checks.",
            "Use one of the verified GPU names from specs.py ('GTX 1050 Ti 4GB', 'RTX 4090 24GB', 'A100-80GB', 'H100-80GB').",
        )
    canonical_gpu, gpu_spec = gpu_resolved
    canonical_model = arch.name

    errors: list[str] = []

    # Check ESTIMATED provenance requirement for proprietary / estimated specs
    if arch.provenance == "ESTIMATED" and plan.provenance != "ESTIMATED":
        errors.append(
            _teacher_error(
                "PROVENANCE_ESTIMATED",
                f"Expected `provenance` = 'ESTIMATED' for {canonical_model}, got '{plan.provenance}'.",
                "When parameter counts or config.json specs are estimated (e.g., closed-weight models or inferred param counts), "
                "the compiler must explicitly flag the output as ESTIMATED so users do not mistake it for ground truth.",
                "Set `provenance` = \"ESTIMATED\".",
            )
        )

    # Verify scenario parameters against expected_spec (if supplied)
    if expected_spec.get("model_name"):
        plan_arch = resolve_model_architecture(plan.model_name)
        matches_model = (
            (plan_arch is not None and plan_arch.name == canonical_model)
            or plan.model_name.strip().lower() == canonical_model.strip().lower()
        )
        if not matches_model:
            errors.append(
                _teacher_error(
                    "SCENARIO_MISMATCH",
                    f"Expected model '{canonical_model}', got '{plan.model_name}'.",
                    "The plan substituted a different model than requested in the prompt.",
                    f"Set `model_name` to \"{canonical_model}\" and recompute using its config.json specs.",
                )
            )
    if expected_spec.get("gpu_name"):
        plan_g = resolve_gpu_spec(plan.gpu_name)
        if plan_g is None or plan_g[0] != canonical_gpu:
            errors.append(
                _teacher_error(
                    "SCENARIO_MISMATCH",
                    f"Expected GPU '{canonical_gpu}', got '{plan.gpu_name}'.",
                    "The plan substituted a different GPU than requested in the prompt.",
                    f"Set `gpu_name` to \"{canonical_gpu}\" ({gpu_spec['vram_gb']} GB VRAM, "
                    f"{gpu_spec['mem_bandwidth_gb_s']} GB/s, {gpu_spec['fp16_tflops']} TFLOPS).",
                )
            )

    for key in ("gpu_count", "seq_len", "batch_size"):
        if key in expected_spec and getattr(plan, key) != expected_spec[key]:
            errors.append(
                _teacher_error(
                    "SCENARIO_MISMATCH",
                    f"Expected `{key}` = {expected_spec[key]}, got {getattr(plan, key)}.",
                    f"Misreading `{key}` from the user prompt cascades into wrong KV cache or VRAM capacity.",
                    f"Set `{key}` = {expected_spec[key]} and recompute KV cache and VRAM totals.",
                )
            )

    for key in ("weight_dtype", "kv_dtype"):
        if key in expected_spec:
            exp_dt = str(expected_spec[key]).lower()
            got_dt = getattr(plan, key).value
            if got_dt != exp_dt:
                errors.append(
                    _teacher_error(
                        "SCENARIO_MISMATCH",
                        f"Expected `{key}` = '{exp_dt}', got '{got_dt}'.",
                        f"Using the wrong numeric precision for `{key}` changes bytes per element by 2x-4x.",
                        f"Set `{key}` = \"{exp_dt}\" ({DTYPE_BYTES[exp_dt]} bytes/element) and recompute.",
                    )
                )

    # Verify config.json architecture fields
    exp_layers = arch.num_hidden_layers
    exp_q_heads = arch.num_attention_heads
    exp_kv_heads = arch.num_key_value_heads
    exp_head_dim = arch.head_dim

    if plan.num_layers != exp_layers:
        errors.append(
            _teacher_error(
                "ARCH_SPEC",
                f"Expected `num_layers` = {exp_layers} for {canonical_model}, got {plan.num_layers}.",
                "Layer count comes directly from Hugging Face `config.json` (`num_hidden_layers`) and scales KV cache linearly.",
                f"Set `num_layers` = {exp_layers} and recompute KV cache.",
            )
        )
    if plan.num_attention_heads != exp_q_heads:
        errors.append(
            _teacher_error(
                "ARCH_SPEC",
                f"Expected `num_attention_heads` = {exp_q_heads} for {canonical_model}, got {plan.num_attention_heads}.",
                "Query head count comes from Hugging Face `config.json` (`num_attention_heads`).",
                f"Set `num_attention_heads` = {exp_q_heads}.",
            )
        )
    if plan.num_kv_heads != exp_kv_heads:
        why_gqa = (
            f"You set `num_kv_heads` = {plan.num_kv_heads}, confusing MHA with GQA: "
            f"{canonical_model} uses Grouped-Query Attention with {exp_kv_heads} KV heads "
            f"(not {exp_q_heads} query heads)."
            if exp_kv_heads != exp_q_heads and plan.num_kv_heads == exp_q_heads
            else (
                f"{canonical_model} is a legacy Multi-Head Attention (MHA) model where "
                f"`num_key_value_heads` equals `num_attention_heads` ({exp_kv_heads}), not GQA."
                if exp_kv_heads == exp_q_heads and arch.family == "STANDARD_GQA_MHA"
                else f"{canonical_model}'s Hugging Face `config.json` specifies `num_key_value_heads` = {exp_kv_heads}."
            )
        )
        errors.append(
            _teacher_error(
                "ARCH_SPEC",
                f"Expected `num_kv_heads` = {exp_kv_heads} for {canonical_model}, got {plan.num_kv_heads}.",
                why_gqa,
                f"Set `num_kv_heads` = {exp_kv_heads} and recompute KV cache using the routed {arch.family} formula.",
            )
        )
    if plan.head_dim != exp_head_dim:
        why_hd = (
            f"You assumed the common default head_dim=128, but {canonical_model} explicitly "
            f"decouples `head_dim` = {exp_head_dim} in its Hugging Face `config.json`."
            if exp_head_dim != 128 and plan.head_dim == 128
            else f"{canonical_model}'s Hugging Face `config.json` specifies `head_dim` = {exp_head_dim}."
        )
        errors.append(
            _teacher_error(
                "ARCH_SPEC",
                f"Expected `head_dim` = {exp_head_dim} for {canonical_model}, got {plan.head_dim}.",
                why_hd,
                f"Set `head_dim` = {exp_head_dim} and recompute KV cache.",
            )
        )

    # Check routed architecture family if explicitly emitted on non-standard models
    if "architecture_family" in parsed and plan.architecture_family != arch.family:
        errors.append(
            _teacher_error(
                "ARCH_ROUTER",
                f"Expected `architecture_family` = '{arch.family}' for {canonical_model}, got '{plan.architecture_family}'.",
                f"Routing {canonical_model}'s config.json (most-specific matcher first) selects `{arch.family}` "
                f"({' '.join(arch.notes)}).",
                f"Set `architecture_family` = \"{arch.family}\" and use its family-specific KV formula.",
            )
        )

    # Ground scenario variables
    w_dtype = str(expected_spec.get("weight_dtype", plan.weight_dtype.value)).lower()
    k_dtype = str(expected_spec.get("kv_dtype", plan.kv_dtype.value)).lower()
    seq_len = int(expected_spec.get("seq_len", plan.seq_len))
    batch_size = int(expected_spec.get("batch_size", plan.batch_size))
    gpu_count = int(expected_spec.get("gpu_count", plan.gpu_count))

    params_b = arch.params_b
    active_params_b = arch.active_params_b
    w_bytes = DTYPE_BYTES[w_dtype]
    w_overhead = QUANT_OVERHEAD[w_dtype]
    k_bytes = DTYPE_BYTES[k_dtype]

    # ------------------------------------------------------------------
    # Check 2: Exact Weight Memory Math (±5%, base-10 GB, TOTAL params for MoE)
    # ------------------------------------------------------------------
    expected_weight_gb = params_b * w_bytes * (1.0 + w_overhead)
    active_weight_gb = active_params_b * w_bytes * (1.0 + w_overhead)

    if not _within_tolerance(plan.weight_memory_gb, expected_weight_gb):
        raw_no_overhead = params_b * w_bytes
        if arch.is_moe and _within_tolerance(plan.weight_memory_gb, active_weight_gb):
            why = (
                f"You computed VRAM weights using MoE ACTIVE parameters ({active_params_b}B) instead of "
                f"TOTAL parameters ({params_b}B). Even though only {arch.num_experts_per_tok}/{arch.num_experts} "
                f"experts execute per token, ALL {params_b}B parameters must reside in GPU VRAM simultaneously."
            )
        elif w_dtype == "int4" and _within_tolerance(plan.weight_memory_gb, raw_no_overhead):
            why = (
                "You omitted the ~10% INT4 quantization metadata overhead (group-wise FP16 scales, "
                "zero-points, and unquantized norm/lm_head layers). Multiplying by 0.5 bytes alone "
                "systematically underestimates INT4 VRAM by ~9-10%."
            )
        elif _within_tolerance(plan.weight_memory_gb * GIB_RATIO, expected_weight_gb):
            why = (
                "It looks like you converted weights to binary GiB (dividing by 1024^3) instead of "
                "consistent base-10 GB (1e9 bytes), introducing a 7.4% unit discrepancy."
            )
        else:
            why = (
                f"Weight memory was computed with the wrong total parameter count ({params_b}B), "
                f"wrong bytes/param ({w_bytes} for {w_dtype}), or missing quantization overhead ({w_overhead:.0%})."
            )
        errors.append(
            _teacher_error(
                "WEIGHT_MEMORY",
                f"Expected `weight_memory_gb` ≈ {expected_weight_gb:.2f} GB (±5%), got {plan.weight_memory_gb:.2f} GB.",
                why,
                f"weight_memory_gb = {params_b} * {w_bytes} * (1 + {w_overhead:.2f}) = {expected_weight_gb:.2f} GB (base-10).",
            )
        )

    # ------------------------------------------------------------------
    # Check 3: Pluggable 5-Family KV/State Math + TP Duplication (±5%)
    # ------------------------------------------------------------------
    kv_res = calculate_kv_memory(
        arch=arch,
        kv_bytes=k_bytes,
        seq_len=seq_len,
        batch_size=batch_size,
        tp_size=gpu_count,
    )
    expected_kv_per_tok_kb = kv_res.effective_kv_per_token_kb
    expected_total_kv_gb = kv_res.total_kv_cache_gb
    expected_tp_copies = kv_res.tp_kv_copies

    naive_gqa_total_gb = (
        2.0 * exp_layers * exp_kv_heads * exp_head_dim * k_bytes * seq_len * batch_size
    ) / 1e9
    mha_total_kv_gb = (
        2.0 * exp_layers * exp_q_heads * exp_head_dim * k_bytes * seq_len * batch_size
    ) / 1e9

    kv_tok_ok = _within_tolerance(plan.kv_cache_per_token_kb, expected_kv_per_tok_kb)
    kv_tot_ok = _within_tolerance(plan.total_kv_cache_gb, expected_total_kv_gb)

    if not kv_tok_ok or not kv_tot_ok:
        single_copy_gb = kv_res.single_copy_kv_bytes / 1e9

        # Family-specific & TP duplication failure diagnosis (most-specific first!)
        if expected_tp_copies > 1 and _within_tolerance(plan.total_kv_cache_gb, single_copy_gb):
            why = (
                f"You omitted Multi-GPU Tensor Parallelism KV-cache duplication! With TP={gpu_count} "
                f"exceeding {canonical_model}'s {arch.effective_kv_heads_for_tp} shardable KV head(s), "
                f"vLLM replicates the KV cache {expected_tp_copies}x across ranks, multiplying cluster KV VRAM by {expected_tp_copies}x."
            )
        elif arch.family == "MLA" and (
            _within_tolerance(plan.total_kv_cache_gb, naive_gqa_total_gb)
            or _within_tolerance(plan.total_kv_cache_gb, naive_gqa_total_gb * expected_tp_copies)
            or plan.total_kv_cache_gb > expected_total_kv_gb * 10.0
        ):
            why = (
                f"DeepSeek/MLA trap: you applied the standard GQA formula using {canonical_model}'s "
                f"vestigial `num_key_value_heads` ({exp_kv_heads}), overstating KV cache by more than an order of magnitude! "
                f"Under MLA, only the compressed latent vector + RoPE key (`kv_lora_rank={arch.kv_lora_rank} + "
                f"qk_rope_head_dim={arch.qk_rope_head_dim}`) is cached per layer with NO factor of 2."
            )
        elif arch.family == "MLA" and _within_tolerance(plan.total_kv_cache_gb, expected_total_kv_gb * 2.0):
            why = (
                "You included a factor of 2 for K and V under Multi-Head Latent Attention (MLA). "
                "MLA caches a single shared compressed latent vector c_KV + decoupled RoPE key k_R — there is NO factor of 2."
            )
        elif arch.family == "SLIDING_WINDOW" and (
            _within_tolerance(plan.total_kv_cache_gb, naive_gqa_total_gb)
            or _within_tolerance(plan.total_kv_cache_gb, naive_gqa_total_gb * expected_tp_copies)
        ):
            why = (
                f"You applied standard full-context KV scaling across all {exp_layers} layers, ignoring "
                f"{canonical_model}'s Sliding Window (W={arch.sliding_window:,}) on {arch.num_sliding_layers} layer(s). "
                f"Sliding layers cap KV storage at min(seq_len, W) tokens."
            )
        elif arch.family == "HYBRID_SSM" and (
            _within_tolerance(plan.total_kv_cache_gb, naive_gqa_total_gb)
            or _within_tolerance(plan.total_kv_cache_gb, naive_gqa_total_gb * expected_tp_copies)
        ):
            why = (
                f"You charged token-growing attention KV cache across all {exp_layers} layers of {canonical_model}, "
                f"ignoring that only {arch.num_attn_layers} layers are attention while {arch.num_ssm_layers} are "
                f"Mamba/SSM layers with a small fixed recurrent state ({kv_res.fixed_state_bytes / 1e6:.2f} MB/seq) that never grows with seq_len."
            )
        elif (
            arch.family == "STANDARD_GQA_MHA"
            and exp_q_heads != exp_kv_heads
            and (
                _within_tolerance(plan.total_kv_cache_gb, mha_total_kv_gb * expected_tp_copies)
                or _within_tolerance(
                    plan.kv_cache_per_token_kb,
                    (2.0 * exp_layers * exp_q_heads * exp_head_dim * k_bytes * expected_tp_copies) / 1e3,
                )
            )
        ):
            why = (
                f"You plugged in `num_attention_heads` ({exp_q_heads}) instead of `num_kv_heads` "
                f"({exp_kv_heads}) for GQA, inflating KV cache by {exp_q_heads // exp_kv_heads}x."
            )
        elif (
            arch.family == "STANDARD_GQA_MHA"
            and exp_q_heads == exp_kv_heads
            and plan.total_kv_cache_gb < expected_total_kv_gb * 0.5
        ):
            why = (
                f"You mistakenly applied GQA head reduction to {canonical_model}, which is a legacy "
                f"MHA model with `num_kv_heads` = {exp_kv_heads} (same as `num_attention_heads`)."
            )
        elif _within_tolerance(plan.total_kv_cache_gb, expected_total_kv_gb / 2.0) or _within_tolerance(
            plan.kv_cache_per_token_kb, expected_kv_per_tok_kb / 2.0
        ):
            if exp_head_dim == 256:
                why = (
                    f"Your KV cache is off by 2x — either you forgot the factor of 2 for both K and V "
                    f"tensors, OR you used head_dim=128 instead of {canonical_model}'s head_dim={exp_head_dim}."
                )
            else:
                why = (
                    "Your KV cache is off by 2x — most commonly from forgetting the factor of 2 "
                    "for storing BOTH Key (K) and Value (V) tensors per layer."
                )
        elif k_bytes == 1.0 and (
            _within_tolerance(plan.total_kv_cache_gb, expected_total_kv_gb * 2.0)
            or _within_tolerance(plan.kv_cache_per_token_kb, expected_kv_per_tok_kb * 2.0)
        ):
            why = (
                f"You calculated KV cache using 2 bytes (FP16/BF16) instead of 1 byte ({k_dtype.upper()}), "
                f"missing the 2x KV-cache memory halving from {k_dtype.upper()} quantization."
            )
        elif _within_tolerance(plan.total_kv_cache_gb * GIB_RATIO, expected_total_kv_gb):
            why = (
                "It looks like you divided KV cache bytes by 1024^3 (GiB) instead of 1e9 (base-10 GB), "
                "causing a 7.4% unit mismatch."
            )
        else:
            why = (
                f"KV/state memory did not match the routed `{arch.family}` architecture formula "
                f"(tp_kv_copies={expected_tp_copies}, kv_bytes={k_bytes}, base-10 units)."
            )

        errors.append(
            _teacher_error(
                "KV_CACHE_MATH",
                (
                    f"Expected `kv_cache_per_token_kb` ≈ {expected_kv_per_tok_kb:.3f} KB and "
                    f"`total_kv_cache_gb` ≈ {expected_total_kv_gb:.3f} GB (±5%), "
                    f"got {plan.kv_cache_per_token_kb:.3f} KB and {plan.total_kv_cache_gb:.3f} GB."
                ),
                why,
                (
                    f"[{arch.family}] {kv_res.formula_expression}; "
                    f"effective kv_cache_per_token_kb = {expected_kv_per_tok_kb:.3f} KB "
                    f"(tp_kv_copies={expected_tp_copies})."
                ),
            )
        )

    # Check explicit tp_kv_copies if present and mismatched when duplication occurs
    if expected_tp_copies > 1 and "tp_kv_copies" in parsed and plan.tp_kv_copies != expected_tp_copies:
        errors.append(
            _teacher_error(
                "TP_KV_DUPLICATION",
                f"Expected `tp_kv_copies` = {expected_tp_copies} (TP={gpu_count}, shardable KV heads={arch.effective_kv_heads_for_tp}), got {plan.tp_kv_copies}.",
                "When Tensor Parallelism exceeds the number of shardable KV heads (or 1 shared latent head under MLA), "
                "KV cache is duplicated ceil(TP / effective_kv_heads) times across GPUs.",
                f"Set `tp_kv_copies` = {expected_tp_copies} and multiply KV cache accordingly.",
            )
        )

    # ------------------------------------------------------------------
    # Check 4: VRAM Sum Consistency (±5%)
    # ------------------------------------------------------------------
    component_sum_gb = plan.weight_memory_gb + plan.total_kv_cache_gb + plan.runtime_overhead_gb
    if not _within_tolerance(plan.total_vram_gb, component_sum_gb):
        errors.append(
            _teacher_error(
                "VRAM_SUM",
                (
                    f"Expected `total_vram_gb` ≈ {component_sum_gb:.2f} GB (±5%) from "
                    f"{plan.weight_memory_gb:.2f} + {plan.total_kv_cache_gb:.2f} + {plan.runtime_overhead_gb:.2f}, "
                    f"got {plan.total_vram_gb:.2f} GB."
                ),
                "Models often forget to add `runtime_overhead_gb` or `total_kv_cache_gb` into "
                "`total_vram_gb`, or make an arithmetic error when summing the three components.",
                (
                    f"total_vram_gb = weight_memory_gb ({expected_weight_gb:.2f}) + "
                    f"total_kv_cache_gb ({expected_total_kv_gb:.2f}) + "
                    f"runtime_overhead_gb ({plan.runtime_overhead_gb:.2f}) = "
                    f"{expected_weight_gb + expected_total_kv_gb + plan.runtime_overhead_gb:.2f} GB."
                ),
            )
        )

    # ------------------------------------------------------------------
    # Check 5: OOM Flag & Capacity Wall Consistency
    # ------------------------------------------------------------------
    gpu_total_vram_gb = gpu_spec["vram_gb"] * gpu_count
    effective_total_vram = expected_weight_gb + expected_total_kv_gb + plan.runtime_overhead_gb
    plan_exceeds = plan.total_vram_gb > gpu_total_vram_gb
    physics_exceeds = effective_total_vram > gpu_total_vram_gb

    if plan_exceeds and plan.fits_on_gpu:
        errors.append(
            _teacher_error(
                "OOM_CONSISTENCY",
                (
                    f"`fits_on_gpu` is True, but `total_vram_gb` ({plan.total_vram_gb:.2f} GB) "
                    f"exceeds total GPU VRAM ({gpu_total_vram_gb:.1f} GB for {gpu_count}x {canonical_gpu})."
                ),
                "Borderline models often look like they fit from parameter count alone, but adding "
                "KV cache (plus any TP copies) and CUDA runtime overhead pushes total VRAM past the hard hardware limit.",
                (
                    f"Because {plan.total_vram_gb:.2f} GB > {gpu_total_vram_gb:.1f} GB, set "
                    f"`fits_on_gpu` = false and `bottleneck` = \"VRAM_OOM\"."
                ),
            )
        )
    elif not plan_exceeds and not physics_exceeds and not plan.fits_on_gpu:
        errors.append(
            _teacher_error(
                "OOM_CONSISTENCY",
                (
                    f"`fits_on_gpu` is False, yet `total_vram_gb` ({plan.total_vram_gb:.2f} GB) "
                    f"is within total GPU VRAM ({gpu_total_vram_gb:.1f} GB for {gpu_count}x {canonical_gpu})."
                ),
                "This commonly happens after miscomputing KV cache (e.g., MHA instead of GQA, or GQA instead of MLA/Sliding/SSM) "
                "or forgetting multi-GPU capacity scaling (`gpu_vram_gb * gpu_count`).",
                (
                    f"Because {effective_total_vram:.2f} GB <= {gpu_total_vram_gb:.1f} GB, set "
                    f"`fits_on_gpu` = true and classify `bottleneck` via the roofline ridge point."
                ),
            )
        )

    if plan.bottleneck == "VRAM_OOM" and plan.fits_on_gpu:
        errors.append(
            _teacher_error(
                "OOM_CONSISTENCY",
                "Contradiction: `bottleneck` is 'VRAM_OOM' while `fits_on_gpu` is True.",
                "A deployment cannot simultaneously fit in GPU VRAM and be bottlenecked by VRAM_OOM.",
                "If total_vram_gb > gpu_vram_gb * gpu_count, set `fits_on_gpu` = false and `bottleneck` = 'VRAM_OOM'; "
                "otherwise set `fits_on_gpu` = true and choose 'MEMORY_BANDWIDTH_BOUND' or 'COMPUTE_BOUND'.",
            )
        )
    elif not plan.fits_on_gpu and plan.bottleneck != "VRAM_OOM":
        errors.append(
            _teacher_error(
                "OOM_CONSISTENCY",
                f"Contradiction: `fits_on_gpu` is False, but `bottleneck` is '{plan.bottleneck}' instead of 'VRAM_OOM'.",
                "When a workload exceeds available VRAM, it cannot execute on the GPU, so VRAM capacity is the primary bottleneck.",
                "Whenever `fits_on_gpu` is false, you MUST set `bottleneck` = \"VRAM_OOM\".",
            )
        )

    # ------------------------------------------------------------------
    # Check 6: Roofline Consistency (ACTIVE params for MoE, when fits_on_gpu)
    # ------------------------------------------------------------------
    if plan.fits_on_gpu and not plan_exceeds and not physics_exceeds:
        ridge_point = (gpu_spec["fp16_tflops"] * 1000.0) / gpu_spec["mem_bandwidth_gb_s"]
        if arch.is_moe and arch.num_experts > 1:
            hit_prob = arch.num_experts_per_tok / arch.num_experts
            extra_frac = 1.0 - (1.0 - hit_prob) ** max(0, batch_size - 1)
            eff_weight_read_gb = active_weight_gb + (expected_weight_gb - active_weight_gb) * extra_frac
        else:
            eff_weight_read_gb = expected_weight_gb

        active_bytes_gb = eff_weight_read_gb + expected_total_kv_gb
        decode_ai = (2.0 * active_params_b * batch_size) / active_bytes_gb
        expected_bottleneck = (
            "COMPUTE_BOUND" if decode_ai >= ridge_point else "MEMORY_BANDWIDTH_BOUND"
        )

        if plan.bottleneck != expected_bottleneck:
            moe_note = (
                f" For MoE {canonical_model}, decode FLOPs use ACTIVE params ({active_params_b}B), not total ({params_b}B)."
                if arch.is_moe
                else ""
            )
            if expected_bottleneck == "MEMORY_BANDWIDTH_BOUND":
                why = (
                    f"Decode at batch_size={batch_size} streams {active_bytes_gb:.2f} GB of weights+KV "
                    f"from VRAM to perform only {2.0 * active_params_b * batch_size:.1f} GFLOPs "
                    f"(AI = {decode_ai:.2f} FLOPs/byte), starving {canonical_gpu}'s Tensor Cores "
                    f"(ridge point = {ridge_point:.1f} FLOPs/byte).{moe_note}"
                )
            else:
                why = (
                    f"High batching (batch_size={batch_size}) amortizes reading the static weights "
                    f"across {batch_size} sequences, pushing decode arithmetic intensity ({decode_ai:.2f} FLOPs/byte) "
                    f"ABOVE {canonical_gpu}'s ridge point ({ridge_point:.1f} FLOPs/byte).{moe_note}"
                )

            errors.append(
                _teacher_error(
                    "ROOFLINE_BOTTLENECK",
                    (
                        f"Expected `bottleneck` = '{expected_bottleneck}' "
                        f"(decode_ai = {decode_ai:.2f} vs ridge_point = {ridge_point:.1f} FLOPs/byte), "
                        f"got '{plan.bottleneck}'."
                    ),
                    why,
                    (
                        f"ridge_point = ({gpu_spec['fp16_tflops']} * 1000) / {gpu_spec['mem_bandwidth_gb_s']} "
                        f"= {ridge_point:.1f} FLOPs/byte; "
                        f"decode_ai = (2 * {active_params_b} * {batch_size}) / ({eff_weight_read_gb:.2f} + {expected_total_kv_gb:.2f}) "
                        f"= {decode_ai:.2f} FLOPs/byte -> set `bottleneck` = \"{expected_bottleneck}\"."
                    ),
                )
            )

    if errors:
        header = f"Physics validation failed with {len(errors)} issue(s). Fix every item below and re-emit raw JSON:\n\n"
        return False, header + "\n\n".join(errors)

    return True, None
