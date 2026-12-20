"""FastAPI server for the LLM Inference Roofline, KV-Cache & VRAM Deployment Compiler.

Endpoints:
    GET  /              Serves the single-file vanilla HTML/CSS/JS frontend (`index.html`).
    GET  /api/bootstrap Returns verified 5-family specs (`specs.py`) and preset scenarios (`tasks.json`).
    POST /api/hf-config Fetches or parses ANY Hugging Face `config.json` through the pluggable
                        5-family architecture router without downloading weights.
    POST /stream        Streams live raw JSON compilation via SSE with deterministic physics
                        validation and a single self-healing retry loop.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from architectures import fetch_hf_config, parse_hf_config
from schema import DeploymentPlan
from specs import (
    DTYPE_BYTES,
    GPUS,
    QUANT_OVERHEAD,
    all_model_architectures,
    compute_physics,
    register_dynamic_model,
    resolve_gpu_spec,
    resolve_model_architecture,
)
from validator import validate_plan

BASE_DIR = Path(__file__).resolve().parent

# Current non-deprecated provider models (overridable via environment variables)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CLAUDE_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

ProviderKey = Literal["gemini-flash", "claude-haiku"]

app = FastAPI(
    title="vram-roofline-compiler",
    description="Educational LLM Inference Roofline, KV-Cache & VRAM Deployment Compiler",
    version="2.0.0",
)


class StreamRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Natural-language deployment specification")
    model: ProviderKey = Field("gemini-flash", description="LLM provider to benchmark")
    expected_spec: dict[str, Any] | None = Field(
        default=None,
        description="Optional ground-truth scenario spec for strict deterministic validation",
    )


class HFConfigRequest(BaseModel):
    repo_id: str | None = Field(default=None, description="Public Hugging Face repo ID (e.g. 'deepseek-ai/DeepSeek-V3')")
    raw_config: dict[str, Any] | None = Field(default=None, description="Raw HF config.json dict (offline/pasted)")
    name: str | None = Field(default=None, description="Optional display name")
    params_b: float | None = Field(default=None, gt=0.0, description="Optional known total parameter count in billions")
    active_params_b: float | None = Field(default=None, gt=0.0, description="Optional active parameter count for MoE")
    is_estimated: bool = Field(default=False, description="Force ESTIMATED provenance flag (e.g. proprietary models)")


@dataclass
class StreamUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    interaction_id: str | None = None


def build_system_prompt() -> str:
    """Construct the compiler system prompt with verified 5-family specs and strict JSON contract."""
    all_models = all_model_architectures()
    model_rows = []
    for name, s in all_models.items():
        extras = [f"family={s['family']}"]
        if s["is_moe"]:
            extras.append(f"MoE({s['num_experts']}e, top-{s['num_experts_per_tok']}, active={s['active_params_b']}B)")
        if s["family"] == "MLA":
            extras.append(f"kv_lora_rank={s['kv_lora_rank']}, qk_rope_head_dim={s['qk_rope_head_dim']} (NO 2x, ignore vestigial kv_heads)")
        elif s["family"] == "SLIDING_WINDOW":
            extras.append(f"W={s['sliding_window']}, global={s['num_global_layers']}L, sliding={s['num_sliding_layers']}L")
        elif s["family"] == "HYBRID_SSM":
            extras.append(
                f"attn={s['num_attn_layers']}L, ssm={s['num_ssm_layers']}L, "
                f"ssm_state={s['ssm_state_bytes_per_layer_per_seq'] / 1e3:.2f}KB/L/seq"
            )
        if s["provenance"] == "ESTIMATED":
            extras.append("provenance=ESTIMATED")
        model_rows.append(
            f"  - {name}: total_params_b={s['params_b']}, layers={s['num_hidden_layers']}, "
            f"num_attention_heads={s['num_attention_heads']}, num_kv_heads={s['num_key_value_heads']}, "
            f"head_dim={s['head_dim']} | " + "; ".join(extras)
        )

    gpu_rows = "\n".join(
        f"  - {name}: vram_gb={g['vram_gb']}, mem_bandwidth_gb_s={g['mem_bandwidth_gb_s']}, "
        f"fp16_tflops={g['fp16_tflops']}"
        for name, g in GPUS.items()
    )
    schema_json = json.dumps(DeploymentPlan.model_json_schema(), indent=2)

    return (
        "You are an LLM Inference Roofline, KV-Cache & VRAM Deployment Compiler.\n"
        "Given a deployment prompt, route the model to its architecture family, compute exact VRAM "
        "and decode roofline physics, and output ONLY a single raw JSON object matching the "
        "DeploymentPlan JSON Schema below (no Markdown code fences, no prose).\n\n"
        "UNIT CONVENTION (Base-10 SI):\n"
        "  - 1 KB = 1,000 bytes (1e3), 1 GB = 1,000,000,000 bytes (1e9).\n"
        "  - Dtype bytes: fp16=2.0, bf16=2.0, fp8=1.0, int8=1.0, int4=0.5.\n"
        "  - Quantization metadata overhead: int4=+0.10 (10% for scales/zero-points); others=0.0.\n\n"
        "5-FAMILY ARCHITECTURE PHYSICS RULES:\n"
        "  1. Weights VRAM ALWAYS uses TOTAL parameters (all experts in MoE):\n"
        "     weight_memory_gb = total_params_b * weight_bytes * (1 + quant_overhead)\n"
        "  2. KV / State Memory (route most-specific first):\n"
        "     - MLA (kv_lora_rank present): L * (kv_lora_rank + qk_rope_head_dim) * kv_bytes * S * B  [NO factor of 2! Ignore vestigial num_kv_heads]\n"
        "     - HYBRID_SSM: [2 * num_attn_layers * num_kv_heads * head_dim * kv_bytes * S * B] + [num_ssm_layers * ssm_state_bytes * B]\n"
        "     - SLIDING_WINDOW: 2 * num_kv_heads * head_dim * kv_bytes * (num_global_layers*S + num_sliding_layers*min(S, W)) * B\n"
        "     - STANDARD_GQA_MHA: 2 * L * num_kv_heads * head_dim * kv_bytes * S * B\n"
        "  3. Multi-GPU TP KV Duplication: effective_kv_heads = 1 for MLA else num_kv_heads.\n"
        "     If gpu_count > effective_kv_heads, tp_kv_copies = ceil(gpu_count / effective_kv_heads); multiply attention KV by tp_kv_copies.\n"
        "     Report effective kv_cache_per_token_kb = (total_kv_cache_gb * 1e9) / (seq_len * batch_size * 1e3).\n"
        "  4. total_vram_gb = weight_memory_gb + total_kv_cache_gb + runtime_overhead_gb.\n"
        "  5. fits_on_gpu = (total_vram_gb <= gpu_vram_gb * gpu_count). If false -> bottleneck='VRAM_OOM'.\n"
        "  6. Roofline (decode): ridge_point = (fp16_tflops * 1000) / mem_bandwidth_gb_s;\n"
        "     FLOPs use ACTIVE params for MoE: decode_ai = (2 * active_params_b * batch_size) / (weight_read_gb + total_kv_cache_gb).\n"
        "     If fits_on_gpu: COMPUTE_BOUND if decode_ai >= ridge_point else MEMORY_BANDWIDTH_BOUND.\n"
        "  7. estimated_decode_tok_s MUST ALWAYS be strictly > 0 (even when VRAM_OOM — report theoretical "
        "roofline tok/s = min(bw_gb_s*gpu_count*batch_size/(weight_read+kv), fp16_tflops*1000*gpu_count/(2*active_params_b)), NEVER 0).\n"
        "  8. Closed-weight / estimated models MUST set provenance='ESTIMATED'.\n\n"
        f"VERIFIED & LOADED MODELS:\n" + "\n".join(model_rows) + "\n\n"
        f"VERIFIED GPUS:\n{gpu_rows}\n\n"
        f"REQUIRED JSON SCHEMA:\n{schema_json}\n"
    )


def _stream_gemini_sync(
    prompt: str,
    system_prompt: str,
    usage_out: StreamUsage,
    previous_interaction_id: str | None = None,
) -> Iterator[str]:
    """Stream raw JSON chunks from Google Gemini via the Interactions API."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    from google import genai

    client = genai.Client(api_key=api_key)
    kwargs: dict[str, Any] = {
        "model": GEMINI_MODEL,
        "input": prompt,
        "system_instruction": system_prompt,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": DeploymentPlan.model_json_schema(),
        },
        "stream": True,
    }
    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id

    stream = client.interactions.create(**kwargs)
    for event in stream:
        event_type = getattr(event, "event_type", None)
        if event_type == "interaction.created":
            interaction = getattr(event, "interaction", None)
            if interaction and getattr(interaction, "id", None):
                usage_out.interaction_id = interaction.id
        elif event_type == "step.delta":
            delta = getattr(event, "delta", None)
            if delta and getattr(delta, "type", None) == "text":
                text = getattr(delta, "text", None)
                if text:
                    yield text
        elif event_type == "interaction.completed":
            interaction = getattr(event, "interaction", None)
            if interaction:
                if getattr(interaction, "id", None):
                    usage_out.interaction_id = interaction.id
                usage = getattr(interaction, "usage", None)
                if usage:
                    usage_out.input_tokens += int(getattr(usage, "total_input_tokens", 0) or 0)
                    usage_out.output_tokens += int(getattr(usage, "total_output_tokens", 0) or 0)


def _stream_claude_sync(
    messages: list[dict[str, str]],
    system_prompt: str,
    usage_out: StreamUsage,
) -> Iterator[str]:
    """Stream raw JSON chunks from Anthropic Claude Haiku."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    with client.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=1536,
        system=system_prompt,
        messages=messages,
        output_format=DeploymentPlan,
    ) as stream:
        for text in stream.text_stream:
            if text:
                yield text
        final_msg = stream.get_final_message()
        if final_msg and getattr(final_msg, "usage", None):
            usage_out.input_tokens += int(final_msg.usage.input_tokens or 0)
            usage_out.output_tokens += int(final_msg.usage.output_tokens or 0)


def stream_provider_attempt(
    provider: ProviderKey,
    messages: list[dict[str, str]],
    system_prompt: str,
    usage_out: StreamUsage,
    previous_interaction_id: str | None = None,
) -> Iterator[str]:
    """Dispatch a single streaming attempt to Gemini Flash or Claude Haiku."""
    if provider == "gemini-flash":
        latest_user_prompt = messages[-1]["content"]
        yield from _stream_gemini_sync(
            prompt=latest_user_prompt,
            system_prompt=system_prompt,
            usage_out=usage_out,
            previous_interaction_id=previous_interaction_id,
        )
    elif provider == "claude-haiku":
        yield from _stream_claude_sync(
            messages=messages,
            system_prompt=system_prompt,
            usage_out=usage_out,
        )
    else:
        raise ValueError(f"Unsupported model provider: {provider}")


def _extract_physics_summary(
    plan_dict: dict[str, Any] | None,
    expected_spec: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute exact reference physics breakdown for UI Formula Breakdown display."""
    if not plan_dict:
        return None
    try:
        expected_spec = expected_spec or {}
        model_name = str(plan_dict.get("model_name", ""))
        arch = None
        if isinstance(expected_spec.get("hf_config"), dict):
            arch = parse_hf_config(
                expected_spec["hf_config"],
                name=model_name,
                params_b=expected_spec.get("params_b"),
                active_params_b=expected_spec.get("active_params_b"),
                provenance=expected_spec.get("provenance", "HF_CONFIG_LIVE"),
            )
        elif isinstance(expected_spec.get("estimated_config"), dict):
            arch = parse_hf_config(
                expected_spec["estimated_config"],
                name=model_name,
                params_b=expected_spec.get("params_b"),
                active_params_b=expected_spec.get("active_params_b"),
                provenance="ESTIMATED",
            )
        else:
            arch = resolve_model_architecture(model_name)

        g = resolve_gpu_spec(str(plan_dict.get("gpu_name", "")))
        if not arch or not g:
            return None
        return compute_physics(
            model_name=arch.name,
            gpu_name=g[0],
            gpu_count=int(plan_dict["gpu_count"]),
            weight_dtype=str(plan_dict["weight_dtype"]),
            kv_dtype=str(plan_dict["kv_dtype"]),
            seq_len=int(plan_dict["seq_len"]),
            batch_size=int(plan_dict["batch_size"]),
            runtime_overhead_gb=float(plan_dict.get("runtime_overhead_gb", 1.0)),
            arch_override=arch,
        )
    except Exception:
        return None


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


async def _run_sync_stream_async(iterator_factory) -> Any:
    """Bridge a blocking SDK chunk iterator into an async generator without blocking the loop."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def _worker() -> None:
        try:
            for chunk in iterator_factory():
                loop.call_soon_threadsafe(queue.put_nowait, ("chunk", chunk))
        except Exception as exc:  # noqa: BLE001
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("end", None))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    while True:
        kind, value = await queue.get()
        if kind == "chunk":
            yield value
        elif kind == "error":
            raise value
        else:
            break


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the single-file vanilla HTML/CSS/JS frontend."""
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


@app.get("/api/bootstrap")
async def get_bootstrap() -> dict[str, Any]:
    """Return normalized 5-family model specs, GPUs, and preset scenarios for the UI."""
    tasks_path = BASE_DIR / "tasks.json"
    tasks = json.loads(tasks_path.read_text(encoding="utf-8")) if tasks_path.exists() else []
    return {
        "models": all_model_architectures(),
        "gpus": GPUS,
        "dtype_bytes": DTYPE_BYTES,
        "quant_overhead": QUANT_OVERHEAD,
        "providers": {
            "gemini-flash": GEMINI_MODEL,
            "claude-haiku": CLAUDE_MODEL,
        },
        "tasks": tasks,
    }


@app.post("/api/hf-config")
async def load_hf_config(req: HFConfigRequest) -> dict[str, Any]:
    """Fetch a public HF `config.json` (or parse a pasted one) and route it to its architecture family."""
    if not req.repo_id and not req.raw_config:
        raise HTTPException(status_code=400, detail="Provide either `repo_id` or `raw_config`.")

    try:
        raw_cfg = req.raw_config if req.raw_config is not None else await asyncio.to_thread(fetch_hf_config, req.repo_id)  # type: ignore[arg-type]
        arch = parse_hf_config(
            raw_cfg,
            name=req.name or req.repo_id,
            hf_repo=req.repo_id,
            params_b=req.params_b,
            active_params_b=req.active_params_b,
            provenance="ESTIMATED" if req.is_estimated else "HF_CONFIG_LIVE",
        )
        register_dynamic_model(arch)
        return {
            "model": arch.to_spec_dict(),
            "suggested_prompt": (
                f"Compile a VRAM and roofline deployment plan for {arch.name} ({arch.family}"
                f"{', MoE' if arch.is_moe else ''}) using bf16 weights and bf16 KV cache on "
                f"1x H100-80GB with sequence length 32768 and batch size 1. Assume 2.0 GB runtime overhead."
                + (" Mark provenance as ESTIMATED." if arch.provenance == "ESTIMATED" else "")
            ),
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/stream")
async def stream_compile(req: StreamRequest) -> StreamingResponse:
    """Stream raw JSON compilation via SSE with deterministic validation and 1 self-healing retry."""

    async def event_generator():
        system_prompt = build_system_prompt()
        messages: list[dict[str, str]] = [{"role": "user", "content": req.prompt}]
        usage = StreamUsage()

        t_start = time.perf_counter()
        ttft_ms: float | None = None
        attempt = 1
        raw_output = ""
        is_valid = False
        error_msg: str | None = None
        plan_dict: dict[str, Any] | None = None

        try:
            # ---------------- Attempt 1 ----------------
            yield _sse({"type": "status", "status": "streaming", "attempt": 1})

            chunks_1: list[str] = []
            async for chunk in _run_sync_stream_async(
                lambda: stream_provider_attempt(req.model, messages, system_prompt, usage)
            ):
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                chunks_1.append(chunk)
                yield _sse({"type": "token", "attempt": 1, "chunk": chunk})

            raw_output = "".join(chunks_1)
            is_valid, error_msg = validate_plan(raw_output, req.expected_spec)

            # ---------------- Single Self-Healing Retry ----------------
            if not is_valid:
                yield _sse({"type": "retry", "error": error_msg})

                retry_instruction = (
                    "Your previous DeploymentPlan JSON failed deterministic physics validation.\n\n"
                    f"{error_msg}\n\n"
                    "Apply the exact formula fix above and return ONLY the corrected raw JSON object."
                )
                messages.append({"role": "assistant", "content": raw_output})
                messages.append({"role": "user", "content": retry_instruction})

                attempt = 2
                yield _sse({"type": "status", "status": "streaming", "attempt": 2})

                chunks_2: list[str] = []
                prev_id = usage.interaction_id
                async for chunk in _run_sync_stream_async(
                    lambda: stream_provider_attempt(
                        req.model,
                        messages,
                        system_prompt,
                        usage,
                        previous_interaction_id=prev_id,
                    )
                ):
                    chunks_2.append(chunk)
                    yield _sse({"type": "token", "attempt": 2, "chunk": chunk})

                raw_output = "".join(chunks_2)
                is_valid, error_msg = validate_plan(raw_output, req.expected_spec)

            try:
                plan_dict = json.loads(raw_output.strip())
            except Exception:
                plan_dict = None

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            yield _sse(
                {
                    "type": "done",
                    "attempt": attempt,
                    "valid": is_valid,
                    "error": error_msg,
                    "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                    "total_ms": total_ms,
                    "usage": {
                        "input_tokens": usage.input_tokens,
                        "output_tokens": usage.output_tokens,
                    },
                    "plan": plan_dict,
                    "physics": _extract_physics_summary(plan_dict, req.expected_spec),
                }
            )
        except Exception as exc:  # noqa: BLE001
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            yield _sse(
                {
                    "type": "error",
                    "error": str(exc),
                    "ttft_ms": ttft_ms,
                    "total_ms": total_ms,
                }
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
