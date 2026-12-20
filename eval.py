"""2-model benchmark runner (Gemini Flash vs. Claude Haiku) over tasks.json.

Tracks per provider:
    - first_pass_valid_rate
    - post_retry_valid_rate
    - avg_ttft_ms
    - avg_total_ms
    - estimated_cost_usd

Usage:
    python eval.py                                # Live run against both providers
    python eval.py --models gemini-flash          # Live run against one provider
    python eval.py --dry-run                      # Zero-cost sanity check of all 15 tasks & Markdown tables
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app import (
    CLAUDE_MODEL,
    GEMINI_MODEL,
    ProviderKey,
    StreamUsage,
    build_system_prompt,
    stream_provider_attempt,
)
from specs import compute_physics
from validator import validate_plan

# ---------------------------------------------------------------------------
# Configurable Pricing (USD per 1M tokens) — update as provider pricing changes
# ---------------------------------------------------------------------------
PRICING_PER_1M_TOKENS: dict[ProviderKey, dict[str, float]] = {
    "gemini-flash": {
        "input": 0.10,   # USD / 1M input tokens (Flash-Lite tier)
        "output": 0.40,  # USD / 1M output tokens
    },
    "claude-haiku": {
        "input": 1.00,   # USD / 1M input tokens (Claude Haiku 4.5)
        "output": 5.00,  # USD / 1M output tokens
    },
}

PROVIDER_LABELS: dict[ProviderKey, str] = {
    "gemini-flash": f"Gemini Flash (`{GEMINI_MODEL}`)",
    "claude-haiku": f"Claude Haiku (`{CLAUDE_MODEL}`)",
}


@dataclass
class TaskResult:
    task_id: str
    task_name: str
    category: str
    first_pass_valid: bool = False
    post_retry_valid: bool = False
    attempts: int = 1
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None

    @property
    def badge(self) -> str:
        if self.first_pass_valid:
            return "PASS (1st)"
        if self.post_retry_valid:
            return "HEALED (2nd)"
        return "FAIL"


@dataclass
class ModelSummary:
    provider: ProviderKey
    results: list[TaskResult] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def first_pass_valid_rate(self) -> float:
        if not self.results:
            return 0.0
        return 100.0 * sum(r.first_pass_valid for r in self.results) / self.n

    @property
    def post_retry_valid_rate(self) -> float:
        if not self.results:
            return 0.0
        return 100.0 * sum(r.post_retry_valid for r in self.results) / self.n

    @property
    def avg_ttft_ms(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.ttft_ms for r in self.results) / self.n

    @property
    def avg_total_ms(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.total_ms for r in self.results) / self.n

    @property
    def estimated_cost_usd(self) -> float:
        rates = PRICING_PER_1M_TOKENS[self.provider]
        total_in = sum(r.input_tokens for r in self.results)
        total_out = sum(r.output_tokens for r in self.results)
        return (total_in / 1e6) * rates["input"] + (total_out / 1e6) * rates["output"]


def _build_ground_truth_json(spec: dict[str, Any]) -> str:
    """Build a physics-exact DeploymentPlan JSON string for --dry-run pipeline verification."""
    p = compute_physics(
        model_name=spec["model_name"],
        gpu_name=spec["gpu_name"],
        gpu_count=spec["gpu_count"],
        weight_dtype=spec["weight_dtype"],
        kv_dtype=spec["kv_dtype"],
        seq_len=spec["seq_len"],
        batch_size=spec["batch_size"],
        runtime_overhead_gb=1.0,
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
        "reasoning": f"Dry-run deterministic reference for {p['model_name']} ({p['architecture_family']}).",
    }
    return json.dumps(plan)


def run_single_task(
    provider: ProviderKey,
    task: dict[str, Any],
    system_prompt: str,
    *,
    dry_run: bool = False,
) -> TaskResult:
    """Execute one task with streaming TTFT capture and up to 1 self-healing retry."""
    messages: list[dict[str, str]] = [{"role": "user", "content": task["prompt"]}]
    usage = StreamUsage()
    res = TaskResult(
        task_id=task["id"],
        task_name=task.get("name", task["id"]),
        category=task.get("category", "General"),
    )

    t_start = time.perf_counter()
    ttft_ms: float | None = None

    if dry_run:
        # Exercise both pass-1 and self-healing retry validation paths offline (zero API cost)
        good_json = _build_ground_truth_json(task["expected_spec"])
        simulate_retry = (
            task["id"] in ("deepseek_v3_mla_tp_trap", "tp16_kv_duplication_70b")
            if provider == "gemini-flash"
            else task["id"] in ("gqa_32k_trap", "deepseek_v3_mla_tp_trap", "jamba_hybrid_ssm_128k")
        )
        if simulate_retry:
            bad_obj = json.loads(good_json)
            bad_obj["total_kv_cache_gb"] = round(bad_obj["total_kv_cache_gb"] * 4.0, 4)
            bad_obj["kv_cache_per_token_kb"] = round(bad_obj["kv_cache_per_token_kb"] * 4.0, 4)
            valid_1, err_1 = validate_plan(json.dumps(bad_obj), task["expected_spec"])
            assert not valid_1 and err_1 is not None
            valid_2, err_2 = validate_plan(good_json, task["expected_spec"])
            res.first_pass_valid = False
            res.post_retry_valid = valid_2
            res.attempts = 2
            res.error = err_2
            res.input_tokens = 2400
            res.output_tokens = 520
        else:
            valid_1, err_1 = validate_plan(good_json, task["expected_spec"])
            res.first_pass_valid = valid_1
            res.post_retry_valid = valid_1
            res.attempts = 1
            res.error = err_1
            res.input_tokens = 1100
            res.output_tokens = 260
        elapsed = (time.perf_counter() - t_start) * 1000.0
        res.ttft_ms = round(elapsed, 1)
        res.total_ms = round(elapsed, 1)
        return res

    try:
        # Attempt 1
        chunks_1: list[str] = []
        for chunk in stream_provider_attempt(provider, messages, system_prompt, usage):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t_start) * 1000.0
            chunks_1.append(chunk)

        raw_1 = "".join(chunks_1)
        valid_1, err_1 = validate_plan(raw_1, task["expected_spec"])

        if valid_1:
            res.first_pass_valid = True
            res.post_retry_valid = True
            res.attempts = 1
        else:
            # Single self-healing retry
            retry_msg = (
                "Your previous DeploymentPlan JSON failed deterministic physics validation.\n\n"
                f"{err_1}\n\n"
                "Apply the exact formula fix above and return ONLY the corrected raw JSON object."
            )
            messages.append({"role": "assistant", "content": raw_1})
            messages.append({"role": "user", "content": retry_msg})

            res.attempts = 2
            chunks_2: list[str] = []
            prev_id = usage.interaction_id
            for chunk in stream_provider_attempt(
                provider,
                messages,
                system_prompt,
                usage,
                previous_interaction_id=prev_id,
            ):
                chunks_2.append(chunk)

            raw_2 = "".join(chunks_2)
            valid_2, err_2 = validate_plan(raw_2, task["expected_spec"])
            res.post_retry_valid = valid_2
            res.error = err_2

    except Exception as exc:  # noqa: BLE001
        res.error = f"PROVIDER_ERROR: {exc}"

    total_ms = (time.perf_counter() - t_start) * 1000.0
    res.ttft_ms = round(ttft_ms if ttft_ms is not None else total_ms, 1)
    res.total_ms = round(total_ms, 1)
    res.input_tokens = usage.input_tokens
    res.output_tokens = usage.output_tokens
    return res


def format_markdown_table(summaries: list[ModelSummary]) -> str:
    """Format aggregate benchmark results as a clean Markdown table ready for README.md."""
    lines = [
        "| Model | First-Pass Valid | Post-Retry Valid | Avg TTFT (ms) | Avg Total (ms) | Est. Cost (USD) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {PROVIDER_LABELS[s.provider]} "
            f"| {s.first_pass_valid_rate:.1f}% ({sum(r.first_pass_valid for r in s.results)}/{s.n}) "
            f"| {s.post_retry_valid_rate:.1f}% ({sum(r.post_retry_valid for r in s.results)}/{s.n}) "
            f"| {s.avg_ttft_ms:.0f} ms "
            f"| {s.avg_total_ms:.0f} ms "
            f"| ${s.estimated_cost_usd:.5f} |"
        )
    return "\n".join(lines)


def format_task_breakdown_table(summaries: list[ModelSummary]) -> str:
    """Format a per-task side-by-side breakdown comparing each provider."""
    if not summaries or not summaries[0].results:
        return ""
    header_cols = ["Task", "Category"] + [PROVIDER_LABELS[s.provider] for s in summaries]
    align_cols = [":---", ":---"] + [":---:"] * len(summaries)
    lines = [
        "| " + " | ".join(header_cols) + " |",
        "| " + " | ".join(align_cols) + " |",
    ]
    by_provider = {s.provider: {r.task_id: r for r in s.results} for s in summaries}
    for base_res in summaries[0].results:
        row = [base_res.task_name, base_res.category]
        for s in summaries:
            r = by_provider[s.provider][base_res.task_id]
            row.append(r.badge)
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Gemini Flash vs. Claude Haiku on tasks.json")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["gemini-flash", "claude-haiku"],
        default=["gemini-flash", "claude-haiku"],
        help="Providers to benchmark (default: both).",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(__file__).resolve().parent / "tasks.json",
        help="Path to tasks.json",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify the full task loop, retry validator, and Markdown tables offline without API calls.",
    )
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    system_prompt = build_system_prompt()
    summaries: list[ModelSummary] = []

    mode_tag = " [DRY RUN]" if args.dry_run else ""
    for provider in args.models:
        print(
            f"\n=== Benchmarking {PROVIDER_LABELS[provider]} ({len(tasks)} tasks){mode_tag} ===",
            file=sys.stderr,
        )
        summary = ModelSummary(provider=provider)
        for idx, task in enumerate(tasks, start=1):
            result = run_single_task(provider, task, system_prompt, dry_run=args.dry_run)
            summary.results.append(result)
            print(
                f"  [{idx:02d}/{len(tasks)}] {task['id']:<32} {result.badge:<13} "
                f"TTFT={result.ttft_ms:>6.1f}ms  Total={result.total_ms:>6.1f}ms",
                file=sys.stderr,
            )
            if result.error and not result.post_retry_valid:
                first_line = result.error.splitlines()[0]
                print(f"       -> {first_line}", file=sys.stderr)
        summaries.append(summary)

    print(f"\n## Benchmark Results ({len(tasks)} Adversarial Tasks){mode_tag}\n")
    print(format_markdown_table(summaries))
    print("\n### Per-Task Breakdown\n")
    print(format_task_breakdown_table(summaries))
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
