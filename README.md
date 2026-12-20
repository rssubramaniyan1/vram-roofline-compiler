# `vram-roofline-compiler`

> **Watch the 4-minute 1080p studio-narrated walkthrough:** [`demo_cinematic.mp4` (Release v1.0.0)](https://github.com/rssubramaniyan1/vram-roofline-compiler/releases/tag/v1.0.0)

## What Is This? (In Plain English)

Running an AI model on a GPU feels like guesswork until it crashes.

A model might load cleanly on your laptop or server during testing, then suddenly crash with **Out-Of-Memory (OOM)** when two users paste long documents—or run painfully slowly even though your expensive GPU's compute cores are sitting **99% idle**. And if you ask an LLM to calculate the GPU memory for you, it gets the math wrong **more than 70% of the time** because modern models use tricky memory-saving architectures (GQA, MLA, Sliding Windows, Mamba/SSM hybrids, and Mixture of Experts).

**`vram-roofline-compiler`** fixes that. It is an interactive **GPU sizing calculator, self-healing AI compiler, and hands-on learning lab** for understanding how LLMs actually use memory and speed on real hardware—**without downloading any model weights or needing a GPU.**

- **Turns Plain English into Verified Deployment Plans:** Streams structured JSON deployment plans live over SSE from **Gemini Flash** or **Claude Haiku**.
- **Catches AI Math Hallucinations & Self-Heals:** A deterministic Python physics validator checks every formula against Hugging Face `config.json`. When an LLM makes a classic mistake (e.g., forgetting 10% INT4 metadata overhead, missing multi-GPU TP KV duplication, or falling for DeepSeek-V3's 57× vestigial `128` KV-head trap), it explains *what failed*, *why it happens*, and the *exact formula fix*, giving the model **one retry** to self-heal.
- **Works on Virtually Any Open-Weight Hugging Face Model:** Paste any public Hugging Face repo ID (`deepseek-ai/DeepSeek-V3`, `openai/gpt-oss-120b`, `nvidia/Nemotron-H-8B-Base-8K`, `Qwen/Qwen2.5-72B-Instruct`, `mistralai/Mixtral-8x7B-v0.1`) to fetch only its tiny `config.json` and route it to the right architecture formula.
- **Interactive "What-If" Intuition Lab:** Drag **Context Length**, **Concurrent Users**, and **Attention Type** sliders right in the browser to watch stacked VRAM (`Weights | KV Cache | Overhead`) react live against the red **GPU Limit** wall—zero LLM calls needed.

---

## Core Capabilities

- **Pluggable Hugging Face `config.json` parser & 5-family architecture router** (`architectures.py`) — routes **any** open-weight model from Hugging Face (without downloading weights or needing a GPU) across Standard MHA/GQA, **MLA** (DeepSeek-V3/R1), **Sliding Window + Global** (Mistral 7B, `gpt-oss-120b`), **Hybrid Linear / SSM-Transformer** (Jamba, Nemotron-H), and **Mixture of Experts (MoE)**, plus **Multi-GPU Tensor Parallelism (TP) KV duplication** and explicit **`ESTIMATED`** provenance flagging for closed-weight models.
- **Streaming JSON compilation** over Server-Sent Events (SSE) using Gemini Flash (`google-genai` Interactions API) and Claude Haiku (`anthropic`).
- **Deterministic physics validation** (`validator.py`) with **Teacher Format** self-healing diagnostics — explains *what failed*, *why it happens*, and the *exact formula fix*, then gives the model **one** retry attempt.
- **Interactive 5-Family What-If Intuition Lab** (`index.html`) — drag Context Length, Concurrent Users, and Attention Type sliders to watch stacked VRAM and roofline physics recalculate live in the browser without an LLM call.
- **15-task adversarial benchmark** (`tasks.json` + `eval.py`) comparing Gemini Flash vs. Claude Haiku on first-pass validity, post-retry self-healing, TTFT, total latency, and estimated cost.

---

## Pluggable 5-Family Architecture Router (`architectures.py`)

Any Hugging Face `config.json` (built-in or fetched live via `POST /api/hf-config`) is routed **most-specific matcher first**:

| Priority | Architecture Family | Examples | Detected in `config.json` | KV / State Memory Formula |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Multi-Head Latent Attention (MLA)** | DeepSeek-V3/R1, Kimi K2, GLM-5.3 | `kv_lora_rank` present | $L \times (\text{kv\_lora\_rank} + \text{qk\_rope\_head\_dim}) \times \text{bytes} \times S \times B$ *(no factor of 2; ignores vestigial `num_key_value_heads`)* |
| 2 | **Hybrid Linear / SSM-Transformer** | Jamba-1.5-Mini, Nemotron-H, Qwen3-Next | `attn_layer_period`, `mamba_d_state`, `hybrid_override_pattern`, or SSM `layer_types` | Standard GQA KV on attention layers **only** + fixed recurrent state per sequence (never grows with $S$) |
| 3 | **Sliding Window + Global Layers** | Mistral-7B-v0.1, `gpt-oss-120b` | `layer_types` (`sliding_attention`) or `sliding_window` set | Full GQA on global layers + **capped at $\min(S, W)$** on sliding layers |
| 4 | **Standard MHA / GQA / MQA** | Llama 3.1, Gemma 2, Mistral-Nemo, Llama 2 | `num_attention_heads` (fallback) | $2 \times L \times H_{kv} \times d_{\text{head}} \times \text{bytes} \times S \times B$ |
| + | **Mixture of Experts (MoE)** *(orthogonal)* | DeepSeek-V3, Mixtral-8x7B, `gpt-oss-120b`, Jamba-1.5-Mini | `num_local_experts` / `n_routed_experts` / `num_experts` > 1 | **Weights VRAM** uses **total** params; **decode FLOPs** use **active** params per token |

### Two Real-World Gotchas Built Into the Validator

1. **Multi-GPU Tensor Parallelism (TP) KV Duplication:** When `gpu_count` exceeds shardable KV heads (`effective_kv_heads`, which is `1` for MLA's shared latent vector and `num_key_value_heads` for GQA), vLLM duplicates KV cache across ranks by $\lceil \text{TP} / H_{kv}^{\text{eff}} \rceil$ — multiplying cluster KV memory and dividing usable KV capacity accordingly.
2. **Closed-Weight / Proprietary Models (`ESTIMATED` Provenance):** Models without a public `config.json` (e.g., proprietary APIs) cannot be deterministically verified unless explicit estimated parameters are supplied, in which case `validator.py` enforces `provenance = "ESTIMATED"`.

---

## Repository Structure

| File | Purpose |
| :--- | :--- |
| `architectures.py` | Pluggable HF `config.json` parser, 5-family router, per-family KV/state calculators, TP duplication math, and zero-weight Hub fetcher. |
| `specs.py` | Verified specs across all 5 families (HF `config.json`), GPU hardware specs, dtype constants, dynamic model registry, and deterministic physics engine. |
| `schema.py` | Strict Pydantic v2 `DeploymentPlan` schema (`extra="forbid"`, strict enums & booleans, architecture/MoE/TP/provenance metadata). |
| `validator.py` | 6-stage deterministic physics validator with family-aware Teacher Format failure diagnostics. |
| `test_validator.py` | Comprehensive `pytest` suite covering all 5 architecture families, TP duplication, `ESTIMATED` provenance, and classic inference traps. |
| `app.py` | FastAPI server (`GET /`, `GET /api/bootstrap`, `POST /api/hf-config`, `POST /stream` SSE with 1 self-healing retry). |
| `index.html` | Single-file vanilla HTML/CSS/JS frontend with live HF `config.json` loader, streaming JSON viewer, stacked VRAM bar, 5-family What-If Lab, and Formula Breakdown. |
| `tasks.json` | 15 adversarial deployment scenarios across all 5 architecture families + TP duplication. |
| `eval.py` | Benchmark runner executing `tasks.json` on Gemini Flash & Claude Haiku and printing a Markdown results table. |
| `requirements.txt` | Minimal dependencies (`fastapi`, `uvicorn`, `pydantic`, `google-genai`, `anthropic`, `pytest`). |

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the deterministic physics test suite

```bash
pytest
```

### 3. Configure API keys & launch the web compiler

```bash
export GEMINI_API_KEY="your-gemini-api-key"
export ANTHROPIC_API_KEY="your-anthropic-api-key"

# Optional: override default provider model IDs
# export GEMINI_MODEL="gemini-3.5-flash-lite"   # or "gemini-4-hydrogen"
# export ANTHROPIC_MODEL="claude-haiku-4-5-20251001"

uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### 4. Run the 2-model adversarial benchmark

```bash
python eval.py
```

### Live Benchmark Results (15 Adversarial Tasks)

Both providers ran with native structured JSON output (`response_format` on Gemini Interactions API, `output_format` on Anthropic Messages API), streaming TTFT capture, and **at most 1 Teacher Format self-healing retry**:

| Model | First-Pass Valid | Post-Retry Valid | Avg TTFT (ms) | Avg Total (ms) | Est. Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gemini Flash (`gemini-3.5-flash-lite`) | 26.7% (4/15) | **100.0% (15/15)** | 3,426 ms | 11,120 ms | **\$0.01605** |
| Claude Haiku (`claude-haiku-4-5-20251001`) | 0.0% (0/15) | **86.7% (13/15)** | **1,242 ms** | **10,700 ms** | \$0.28865 |

<details>
<summary>Per-Task Breakdown (all 15 adversarial scenarios)</summary>

| Task | Category | Gemini Flash (`gemini-3.5-flash-lite`) | Claude Haiku (`claude-haiku-4-5-20251001`) |
| :--- | :--- | :---: | :---: |
| GQA 32K Trap | GQA vs MHA | HEALED (2nd) | HEALED (2nd) |
| INT4 70B Multi-GPU | Quantization Overhead | PASS (1st) | FAIL |
| Borderline 12B OOM on 24GB | Borderline OOM | PASS (1st) | HEALED (2nd) |
| FP8 KV Cache Halving | KV Quantization | HEALED (2nd) | HEALED (2nd) |
| 128K Long-Context Prefill & Decode | Long Context | HEALED (2nd) | HEALED (2nd) |
| Batch-1 Decode on GTX 1050 Ti 4GB | Edge / Low-VRAM GPU | HEALED (2nd) | HEALED (2nd) |
| Legacy MHA Model (Llama-2-7B) | Legacy MHA | HEALED (2nd) | HEALED (2nd) |
| High-Concurrency Burst on H100 | Roofline Crossover | HEALED (2nd) | HEALED (2nd) |
| Impossible 405B BF16 on Single A100 | Extreme OOM | PASS (1st) | HEALED (2nd) |
| Gemma-2-9B head_dim=256 Trap | Decoupled head_dim | HEALED (2nd) | HEALED (2nd) |
| DeepSeek-V3 MLA + MoE + TP16 | MLA + TP Duplication | HEALED (2nd) | HEALED (2nd) |
| gpt-oss-120b Sliding + Global | Sliding Window + MoE | PASS (1st) | HEALED (2nd) |
| Jamba-1.5-Mini Hybrid SSM 128K | Hybrid SSM-Transformer | HEALED (2nd) | HEALED (2nd) |
| Mixtral-8x7B MoE Total vs Active | MoE Weights vs Compute | HEALED (2nd) | FAIL |
| TP=16 KV Duplication on 70B | Multi-GPU TP Duplication | HEALED (2nd) | HEALED (2nd) |

</details>

> **Key takeaway:** Without deterministic validation, both fast models miss >73% of adversarial LLM sizing math on Pass 1. A single Teacher Format physics retry boosts Gemini Flash to **100% (15/15)** and Claude Haiku to **86.7% (13/15)**.

---

## 3 Mental Models to Walk Away With

All numbers below use a concrete **Llama-3.1-8B-Instruct** worked example from Hugging Face `config.json` (`8.03B` params, `32` layers, `32` attention heads, `8` KV heads, `head_dim = 128`) deployed in **BF16** (`2 bytes`) on a single **RTX 4090 24GB** (`24 GB` VRAM, `1,008 GB/s` bandwidth, `165.2 TFLOPS` dense FP16/BF16 Tensor Core, base-10 SI units: `1 GB = 10^9 B`).

### 1. Static Weights vs. Dynamic KV Cache

Model weights are a **fixed rent** you pay the moment the server boots, while the KV cache is a **metered bill** that grows linearly with `seq_len × batch_size` (and in MoE models like `Mixtral-8x7B` or `DeepSeek-V3`, VRAM pays rent on **all** total experts even when only a subset activate per token):

- **Weights:** `8.03B × 2 bytes = 16.06 GB` (fixed whether you serve 1 token or 128K tokens).
- **KV Cache (at 32K context, batch 1):** `2 (K & V) × 32 layers × 8 KV heads × 128 head_dim × 2 bytes = 131.072 KB/token`. Across `32,768` tokens, that is `4.295 GB`.
- **Total VRAM:** `16.06 + 4.295 + ~1.20 (CUDA runtime) ≈ 21.56 GB` — fits on a 24 GB RTX 4090!
- **What breaks in production:** Double the batch size to `2` users at 32K context (or stretch 1 user to 128K context = `17.18 GB` KV alone), and KV cache pushes VRAM over 24 GB and crashes a server that booted cleanly. *(Bonus: quantizing KV cache to FP8 halves bytes from 2 → 1, immediately doubling your max context or concurrency!)*

### 2. MHA vs. GQA (and Modern KV Compression: MLA, Sliding Window, Hybrid SSM)

Legacy **Multi-Head Attention (MHA)** (`Llama-2-7B`) stores one Key and Value head for every Query head (`32` KV heads). **Grouped-Query Attention (GQA)** shares KV heads across groups of Query heads (`Llama-3.1-8B-Instruct` uses 4:1 GQA: `8` KV heads):

- **If Llama-3.1-8B were MHA (`32` KV heads):** `2 × 32 × 32 × 128 × 2 = 524.288 KB/token` → at 32K context, KV cache explodes 4× to **`17.18 GB`**, pushing total VRAM to **`34.44 GB`** (instant OOM on RTX 4090!).
- **With GQA 4:1 (`8` KV heads):** KV cache drops 75% to **`4.295 GB`** → total VRAM is **`21.56 GB`** (fits comfortably!).
- **Beyond GQA:** Newer frontier families push KV compression even further — **MLA** (`DeepSeek-V3`) compresses K+V into a single 576-dim latent vector per layer (~57× smaller than its vestigial 128 KV heads), **Sliding Window** (`gpt-oss-120b`) caps sliding layers at window $W$, and **Hybrid SSM** (`Jamba-1.5-Mini`) replaces 7/8 of attention layers with constant-size recurrent state!

### 3. Prefill (Compute-Bound) vs. Decode (Memory-Bandwidth-Bound)

Every GPU has a **Roofline Ridge Point** — the arithmetic intensity (FLOPs per byte read from VRAM) needed to keep its Tensor Cores busy:

```text
RTX 4090 Ridge Point = (165.2 TFLOPS × 1000) / 1,008 GB/s = 163.9 FLOPs/byte
```

- **Decode (batch = 1, 32K context):** To generate **1** new token, the GPU must stream all `16.06 GB` of weights + `4.295 GB` of KV cache (`20.36 GB`) from GDDR6X just to perform `2 × 8.03B = 16.06 GFLOPs`.
  - `Decode AI = 16.06 / 20.36 = 0.79 FLOPs/byte` — **200× below the 163.9 ridge point!**
  - Result: **MEMORY_BANDWIDTH_BOUND** (peak speed capped at `1,008 / 20.36 ≈ 49.5 tok/s`; Tensor Cores are >99% idle).
- **Prefill (processing a 32K prompt in parallel):** The GPU reads those same `16.06 GB` of weights **once** and multiplies them against all `32,768` prompt tokens at once (a dense matrix-matrix multiply), pushing arithmetic intensity into the thousands of FLOPs/byte → overwhelmingly **COMPUTE_BOUND**.
- **The Crossover:** Increasing **batch size** during decode amortizes weight reads across `B` users (`Decode AI = (2 × P_active × B) / (W_read + KV)`). At sufficiently high batching (like `Llama-3.1-70B` INT4 + FP8 KV at `batch_size = 128` on an H100), even decode crosses the GPU ridge point and flips **COMPUTE_BOUND**!
