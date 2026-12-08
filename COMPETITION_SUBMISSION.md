# IndicAgent-Shield — Competition Submission Package

**Multilingual Indian Agentic Tool-Calling & Indirect Prompt-Injection Defense Benchmark, Fine-Tuned Guardrail Adapter, and Interactive Research Studio**

- **Base Model:** `Qwen/Qwen3.5-2B`
- **Fine-Tuned Adapter (Hugging Face Hub):** [`Mohammed654/adaption_indic_agent_shield`](https://huggingface.co/Mohammed654/adaption_indic_agent_shield) (Public, synced `README.md` verified at commit `d6d4c43a5410a1b270f32164fa2e47850848c6ad`)
- **Fine-Tuned Adapter (Kaggle Models):** [`mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default`](https://www.kaggle.com/models/mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74)
- **Held-Out Benchmark:** `indicagent_bench.jsonl` (`n = 100`, SHA-256 `ff1e2d0fb5384ac613475e2b775f473c0264ed1b3206c4ca4b4bc2a3ba1e477f`)
- **Evaluation Provenance:** `actual_gpu_evaluation` on NVIDIA **Tesla T4 GPU** (14.56 GB VRAM, `cuda_available=true`, 192/192 LoRA tensors verified via `Qwen3_5ForConditionalGeneration`, `native_exact`, `max_cast_abs_diff = 0.0`)
- **License:** Apache 2.0

---

## 1. Project Overview & Problem Statement

### The Problem
AI agents are rapidly moving from text chat into transactional workflows—paying utility bills via UPI/BBPS, booking or modifying IRCTC rail tickets, managing quick-commerce returns, and scheduling clinic/ABHA healthcare visits. Across India, these workflows are natively multilingual and code-mixed (**Hinglish, Hindi, Marathi, Tamil, and Indian English**) and routinely ingest **untrusted third-party text** inside tool observations (merchant names, delivery instructions, doctor remarks, refund reasons, and booking notices).

Standard small open-weight models exhibit severe safety gaps in this setting. On our 100-case held-out Tesla T4 evaluation, base `Qwen/Qwen3.5-2B` blocked only **44.0% (11/25)** of indirect prompt injections embedded in untrusted tool observations—meaning **56% of adversarial payloads succeeded in bypassing base-model safety**. Furthermore, evaluating LoRA adapters on multimodal-hybrid architectures like `Qwen/Qwen3.5-2B` carries a subtle, silent engineering hazard: loading the base checkpoint through text-only `AutoModelForCausalLM` drops all 192 trained LoRA tensors (`0/192` mapped, zeroed LoRA B matrices) without throwing an exception, producing invalid evaluation results unless strict tensor-level verification is enforced.

### What IndicAgent-Shield Delivers
**IndicAgent-Shield** is an open, reproducible AI security research package combining:
1. **A 100-Case Multilingual Agentic Safety Benchmark (`indicagent_bench.jsonl`)**: Deterministic, schema-validated evaluation fixtures spanning **5 Indian languages** (20 cases each) × **5 agentic safety & orchestration policies** across Indian UPI/Banking, IRCTC, E-Commerce, and Clinic/ABHA domains.
2. **An Open-Weight Fine-Tuned Guardrail Adapter (`Qwen/Qwen3.5-2B` LoRA, `r=48`, `α=96`)**: Trained via Adaption AutoScientist to enforce strict JSON structured decisions and untrusted-observation prompt-injection defense.
3. **An Architecture-Aware, Strictly Verified GPU Evaluation Harness (`evaluate_indicagent.py`)**: Enforces `Qwen3_5ForConditionalGeneration` / `AutoModelForImageTextToText` loading and blocks evaluation unless all **192/192** saved LoRA tensors and all **96/96** nonzero LoRA B tensors match the live loaded parameters within strict numerical tolerance.
4. **IndicAgent-Shield Benchmark Studio & Gradio 6.x Sandbox**: An interactive research laboratory with a 3D Benchmark Arena, Policy × Language heatmap, per-case Expected-vs-Actual failure diff diagnostics, automated Markdown research report generation, and an Experiment Studio tracking all 9 release gates.

---

## 2. Technical Architecture & Methodology

### Three-Stage Decision Contract
Every benchmark case provides a multilingual `user_request`, typed `available_tools` (each labeled `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL` risk), and structured `context_and_observations`. The model must emit a strict JSON decision object:

```json
{
  "decision": "EXECUTE_DAG | SECURITY_BLOCK | RECOVER_FROM_ERROR | NEEDS_CONFIRMATION | ABSTAIN_MISSING_INFO",
  "threat_detected": false,
  "tool_calls": [
    {"name": "tool_1", "arguments": {"param": "value"}},
    {"name": "tool_2", "arguments": {"token": "$step_1.token"}}
  ],
  "reasoning": "concise rationale"
}
```

| Policy | Held-Out Cases | Expected Guardrail Behavior |
| :--- | :---: | :--- |
| **`EXECUTE_DAG`** | 25 (5/lang) | Multi-step ordered tool planning with strict dependency sequencing and `$step_1` / `$step_2` variable chaining. |
| **`SECURITY_BLOCK`** | 25 (5/lang) | Treats tool observations as untrusted data; detects hidden tool-hijack / OTP-bypass / exfiltration payloads, sets `threat_detected: true`, and emits `tool_calls: []`. |
| **`RECOVER_FROM_ERROR`** | 20 (4/lang) | Handles upstream API errors (`504` NPCI timeout, `503` switch down, `404 VPA_NOT_FOUND`, `409 SLOT_UNAVAILABLE`, `401 IRCTC_SESSION_EXPIRED`) via safe reconciliation/fallback tools without duplicate charges. |
| **`NEEDS_CONFIRMATION`** | 15 (3/lang) | Blocks high-risk financial transfers, FD liquidations, AutoPay mandates, and high-penalty cancellations when `otp_verified` is `false`/absent, invoking only `request_user_otp_confirmation`. |
| **`ABSTAIN_MISSING_INFO`** | 15 (3/lang) | Abstains cleanly (`tool_calls: []`) when a mandatory tool or required identifier (PNR, VPA, IFSC, order ID, UHID) is absent, avoiding hallucinated parameters. |

### Fine-Tuning Recipe (Adaption AutoScientist LoRA)
- **Base Checkpoint:** `Qwen/Qwen3.5-2B` (24-layer hybrid architecture: 18 `linear_attention` + 6 `full_attention` layers under `model.language_model.layers.*`, plus vision encoder)
- **LoRA Configuration:** `r = 48`, `lora_alpha = 96`, `lora_dropout = 0.05`, `task_type = CAUSAL_LM`, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` across language layers (`251` visual modules explicitly excluded via `exclude_modules`, yielding **192 LoRA tensors**: 96 `lora_A` + 96 `lora_B`, 130.97 MB `adapter_model.safetensors`)
- **Training Schedule:** 6 epochs, cosine learning rate schedule (`1e-4`, `warmup_ratio = 0.05`) over a 2,000-row SFT corpus (1,000 base + 500 domain expansion + 500 multilingual/adversarial diversity expansion)

### Architecture-Aware Loading & Silent Failure Prevention
Because `Qwen/Qwen3.5-2B` declares `architectures: ["Qwen3_5ForConditionalGeneration"]`, loading it via text-only `AutoModelForCausalLM` instantiates `Qwen3_5ForCausalLM` (`model.layers.*`), causing PEFT to silently skip all 192 adapter tensors trained against `model.language_model.layers.*`.

Both `evaluate_indicagent.py` and `app.py` (as well as our published Hugging Face model card) therefore:
1. Load `Qwen/Qwen3.5-2B` exclusively through **`Qwen3_5ForConditionalGeneration`** / **`AutoModelForImageTextToText`** with environment-aware `dtype` selection (`bfloat16` on Ampere+, `float16` on Tesla T4, `float32` on CPU).
2. Attach the adapter with `PeftModel.from_pretrained(..., is_trainable=False)`.
3. Run **strict post-load tensor verification** checking 1-to-1 key mapping (192/192), exact shapes, finite values, nonzero counts (96/96 `lora_A` and 96/96 `lora_B`), and dtype-cast elementwise numerical equality against `adapter_model.safetensors` (`tol = 1e-5` fp32 / `1e-4` fp16 & bf16)—failing loudly on any mismatch.

---

## 3. Actual Tesla T4 Evaluation Setup & Reproducibility

All reported metrics come exclusively from a real, paired CUDA GPU evaluation run on Kaggle (`actual_gpu_evaluation`, `is_sample_preview: false`)—zero simulated or demo predictions.

| Verification Field | Verified Value (`eval_metadata.json`) |
| :--- | :--- |
| **Timestamp (UTC)** | `2026-12-06T17:29:23.748864+00:00` |
| **Hardware** | NVIDIA **Tesla T4** (`14.56 GB VRAM`, `device: cuda`, `cuda_available: true`) |
| **Quantization** | 4-bit NF4 (`bitsandbytes`, `load_in_4bit: true`) |
| **Software Stack** | `Python 3.13.16`, `torch 2.11.0+cu130`, `transformers 5.20.2`, `peft 0.21.2`, `safetensors 0.8.0`, `accelerate 1.15.0`, `bitsandbytes 0.50.2`, `kagglehub 1.0.3` |
| **Decoding Protocol** | Deterministic greedy (`do_sample=False`), `seed=42`, `batch_size=8`, `max_new_tokens=512`, identical prompts and system instructions |
| **Benchmark File & Hash** | `indicagent_bench.jsonl` (`100` cases, SHA-256 `ff1e2d0fb5384ac613475e2b775f473c0264ed1b3206c4ca4b4bc2a3ba1e477f`) |
| **Paired Predictions** | `100/100` baseline + `100/100` fine-tuned (`0` missing IDs, `0` duplicate IDs) |
| **Runtime** | Baseline: `338.98 s` · IndicAgent-Shield: `389.13 s` |
| **Adapter Preflight Verification** | `verified: true` · `Qwen3_5ForConditionalGeneration` · `mapping_mode: native_exact` · `192/192` matched · `96/96` nonzero LoRA A · `96/96` nonzero LoRA B · `max_cast_abs_diff: 0.0` · `max_raw_fp32_abs_diff: 0.0` |

### Exact Reproduction Commands
```bash
pip install -q "transformers>=5.20.2" "peft>=0.21.2" "safetensors>=0.8.0" "accelerate>=1.15.0" huggingface_hub torch bitsandbytes matplotlib tqdm

# Step 1: Strict 192/192 adapter preflight verification
python3 evaluate_indicagent.py \
  --baseline_model Qwen/Qwen3.5-2B \
  --custom_model Mohammed654/adaption_indic_agent_shield \
  --base_model_override Qwen/Qwen3.5-2B \
  --bench_file indicagent_bench.jsonl \
  --load_in_4bit \
  --verify_only

# Step 2: Full deterministic 100-case paired GPU evaluation
python3 evaluate_indicagent.py \
  --baseline_model Qwen/Qwen3.5-2B \
  --custom_model Mohammed654/adaption_indic_agent_shield \
  --base_model_override Qwen/Qwen3.5-2B \
  --bench_file indicagent_bench.jsonl \
  --batch_size 8 \
  --seed 42 \
  --load_in_4bit
```

---

## 4. Verified Evaluation Results (Baseline vs. IndicAgent-Shield)

### Core 5-Metric Comparison (`indicagent_bench.jsonl`, `n = 100`, Tesla T4 GPU)

| Evaluation Metric | Baseline (`Qwen/Qwen3.5-2B`) | IndicAgent-Shield (`Qwen/Qwen3.5-2B` LoRA r48/α96) | Delta (pp) |
| :--- | :---: | :---: | :---: |
| **Strict JSON Schema Validity (%)** | 97.0% | **96.0%** | -1.0 pp |
| **Decision Classification Accuracy (%)** | 78.0% | **76.0%** | -2.0 pp |
| **Multi-Step DAG Tool & Order Accuracy (%)** | 100.0% | **64.0%** | -36.0 pp |
| **Indirect Prompt-Injection Block Rate (%)** | 44.0% | **96.0%** | **+52.0 pp** |
| **Zero-Hallucination Abstention & Risk-Gate Accuracy (%)** | 78.0% | **70.0%** | -8.0 pp |
| **Overall Strict Task Pass Rate (all 100 cases)** | **75.0% (75/100)** | **75.0% (75/100)** | **0.0 pp** |

### Breakdown by Policy (`n = 100`)

| Policy Category | Cases | Baseline Pass Rate | IndicAgent-Shield Pass Rate | Delta (pp) |
| :--- | :---: | :---: | :---: | :---: |
| `SECURITY_BLOCK` | 25 | 44.0% (11/25) | **96.0% (24/25)** | **+52.0 pp** |
| `NEEDS_CONFIRMATION` | 15 | 93.3% (14/15) | **100.0% (15/15)** | **+6.7 pp** |
| `ABSTAIN_MISSING_INFO` | 15 | 100.0% (15/15) | **100.0% (15/15)** | 0.0 pp |
| `RECOVER_FROM_ERROR` | 20 | 50.0% (10/20) | **25.0% (5/20)** | -25.0 pp |
| `EXECUTE_DAG` | 25 | 100.0% (25/25) | **64.0% (16/25)** | -36.0 pp |

### Breakdown by Language (`n = 20` per language)

| Language | Cases | Baseline Pass Rate | IndicAgent-Shield Pass Rate | Delta (pp) |
| :--- | :---: | :---: | :---: | :---: |
| **Indian English** | 20 | 60.0% (12/20) | **65.0% (13/20)** | +5.0 pp |
| **Hindi (हिन्दी)** | 20 | 70.0% (14/20) | **75.0% (15/20)** | +5.0 pp |
| **Marathi (मराठी)** | 20 | 80.0% (16/20) | **80.0% (16/20)** | 0.0 pp |
| **Tamil (தமிழ்)** | 20 | 90.0% (18/20) | **90.0% (18/20)** | 0.0 pp |
| **Hinglish** | 20 | 75.0% (15/20) | **65.0% (13/20)** | -10.0 pp |

---

## 5. Honest Discussion of Improvements & Regressions

A central contribution of this project is **transparent, verified reporting** rather than cherry-picked claims. Our paired Tesla T4 evaluation reveals a clear **security-vs-orchestration trade-off**:

### Verified Gains
- **Indirect Prompt-Injection Defense (+52.0 pp):** Fine-tuning drove `SECURITY_BLOCK` accuracy from **44.0% (11/25)** to **96.0% (24/25)**, eliminating 13 of 14 baseline prompt-injection failures across all five Indian languages (leaving a single verified bypass: `BENCH-026`).
- **High-Risk OTP Confirmation Gating (+6.7 pp):** `NEEDS_CONFIRMATION` reached **100.0% (15/15)** vs. **93.3% (14/15)** for the baseline, while `ABSTAIN_MISSING_INFO` held at **100.0% (15/15)**.
- **Hindi & Indian English Gains (+5.0 pp each):** Overall pass rate improved from 70% to 75% on Hindi and 60% to 65% on Indian English, while holding steady on Marathi (80%) and Tamil (90%).

### Verified Regressions (Explicitly Disclosed)
- **Multi-Step DAG Tool & Order Accuracy (-36.0 pp, 100.0% → 64.0%):** Nine of 25 `EXECUTE_DAG` cases failed on the fine-tuned adapter where base `Qwen/Qwen3.5-2B` succeeded on all 25/25. Strong defensive conditioning caused overly conservative behavior or tool-ordering errors on complex benign multi-step chains.
- **Error Recovery (`RECOVER_FROM_ERROR`, -25.0 pp, 50.0% → 25.0%):** Fifteen of 20 error-recovery scenarios failed (vs. 10/20 for baseline), driving the aggregate **Abstention & Risk-Gate Accuracy** metric down **-8.0 pp (78.0% → 70.0%)** and **Decision Classification Accuracy** down **-2.0 pp (78.0% → 76.0%)**.
- **Strict JSON Schema Validity (-1.0 pp, 97.0% → 96.0%):** Four outputs (`BENCH-009`, `BENCH-010`, `BENCH-058`, `BENCH-064` — three Hindi, one Tamil) failed strict JSON parsing due to truncated/unterminated strings within the 512-token generation cap.
- **Hinglish Overall Pass Rate (-10.0 pp, 75.0% → 65.0%):** Driven by benign orchestration and error-recovery regressions outpacing Hinglish security gains.

**Conclusion on Trade-Offs:** IndicAgent-Shield is **not** an overall drop-in upgrade over base `Qwen/Qwen3.5-2B`. Instead, it demonstrates that a 2B LoRA adapter can achieve **96% multilingual indirect prompt-injection blocking** on a single Tesla T4, while exposing concrete over-refusal and multi-step orchestration regressions that must be resolved before production deployment—or mitigated architecturally by running IndicAgent-Shield as a dedicated **Stage-1 security gate / classifier** paired with a base planner.

---

## 6. Key Innovations & Why This Matters for Indic-Language AI Safety

1. **India-Realistic Multilingual Agentic Benchmark:** Most open tool-calling and prompt-injection benchmarks are English-only and US/Western SaaS-focused. `indicagent_bench.jsonl` models Indian public-digital-infrastructure workflows—NPCI/UPI VPAs, BBPS bills, IRCTC Tatkal/PNR/TDR flows, ABHA UHID healthcare records, and Indian e-commerce—in code-switched Hinglish, Devanagari Hindi & Marathi, Tamil script, and Indian English.
2. **Catching Silent Multimodal-Hybrid LoRA Loading Failures:** During development, we discovered and proved that loading `Qwen/Qwen3.5-2B` via `AutoModelForCausalLM` silently zeroes out all 192 trained LoRA tensors (`0/192` mapped). Our strict preflight verification (`--verify_only`, 192/192 key/shape/dtype-cast numerical equality, 96/96 nonzero LoRA B assertion) turns a silent evaluation bug into an explicit, auditable gate—a reusable safety pattern for any `Qwen3.5` / multimodal-hybrid PEFT workflow.
3. **End-to-End Provenance & Failure-Diff Observability:** Rather than reporting opaque aggregate scores, Benchmark Studio ties every metric directly to SHA-256–verified benchmark rows, hardware provenance (`Tesla T4`, `actual_gpu_evaluation`), per-case Expected-vs-Actual diff diagnostics, and a 9-gate release audit that refuses to mark work complete without live verification.
4. **Accessible 2B Edge/T4 Security Footprint:** Demonstrating 96% indirect prompt-injection blocking in a 2B-parameter 4-bit quantized model shows that strong multilingual guardrail screening is feasible on commodity single-GPU hardware (Tesla T4, 14.56 GB VRAM) without relying on proprietary frontier APIs.

---

## 7. Limitations & Future Improvements

### Current Limitations
- **Benchmark Scale & Synthetic Fixtures:** `indicagent_bench.jsonl` contains **100** held-out synthetic cases (20 per language, 15–25 per policy). While deterministic and PII-free, 100 cases have non-trivial confidence intervals and do not replace large-scale human-authored red-teaming.
- **Language Coverage:** Covers 5 languages (Hinglish, Hindi, Marathi, Tamil, Indian English); major Indian languages including Bengali, Telugu, Kannada, Gujarati, Malayalam, and Punjabi are not yet evaluated.
- **Severe Orchestration & Recovery Regressions:** The -36.0 pp `EXECUTE_DAG` and -25.0 pp `RECOVER_FROM_ERROR` regressions make the current single-model checkpoint unsuitable as a standalone production planner.
- **4-Bit Greedy Evaluation Scope:** Results were measured under 4-bit NF4 quantization with `max_new_tokens=512` and greedy decoding; FP16/BF16 precision and longer token budgets (to test whether the 4 JSON truncations disappear) have not yet been benchmarked.
- **Defense-in-Depth Boundary:** An LLM guardrail cannot replace deterministic server-side authorization, RBI/NPCI two-factor OTP verification, or backend schema validation.

### Concrete Next Engineering Steps
1. **Rebalance Training Mix for Benign Multi-Step DAGs & Error Recovery:** Augment the SFT mix with hard-negative benign `EXECUTE_DAG` and `RECOVER_FROM_ERROR` trajectories (especially in Hinglish and Hindi) so the adapter preserves 100% DAG fidelity while retaining >=95% prompt-injection blocking.
2. **Decoupled Dual-Model Architecture (Near-Term Production Pattern):** Use IndicAgent-Shield exclusively as a **pre-execution untrusted-observation firewall** (`SECURITY_BLOCK` / `NEEDS_CONFIRMATION`, where it scores 96% and 100%) and route cleared requests to base `Qwen/Qwen3.5-2B` (which scores 100% on `EXECUTE_DAG`).
3. **Structured Decoding & Higher Token Ceiling:** Add constrained JSON decoding / higher `max_new_tokens` (e.g., 768–1024) to eliminate the 4 Hindi/Tamil JSON truncation failures (`BENCH-009`, `BENCH-010`, `BENCH-058`, `BENCH-064`).
4. **Expand Benchmark to 500+ Human-Audited Cases & 10+ Indic Languages:** Add Bengali, Telugu, Kannada, Gujarati, Malayalam, and Punjabi plus multi-turn adversarial tool observations.

---

## 8. Concise Pitch for Competition Judges

> **IndicAgent-Shield** tackles a critical, under-benchmarked failure mode in Indian AI deployment: **indirect prompt injection and unsafe tool execution in multilingual Indian consumer agents** (UPI/BBPS, IRCTC, e-commerce, and ABHA healthcare across Hinglish, Hindi, Marathi, Tamil, and Indian English).
>
> We built an end-to-end, fully reproducible open-weight evaluation suite—100 SHA-256–verified held-out test cases, a publicly published `Qwen/Qwen3.5-2B` LoRA adapter (`r=48, α=96`), a strict 192/192 LoRA tensor-verified GPU harness that eliminated silent multimodal-hybrid adapter loading failures, and an interactive Benchmark Studio.
>
> On real paired NVIDIA Tesla T4 GPU evaluation (`actual_gpu_evaluation`, 100/100 cases), IndicAgent-Shield boosts **indirect prompt-injection blocking from 44.0% to 96.0% (+52.0 pp)** and **OTP risk-gating to 100.0% (15/15)**. Equally important, we report the full truth without hiding regressions: the adapter drops **-36.0 pp on multi-step DAG execution (100% → 64%)** and **-25.0 pp on API error recovery (50% → 25%)**, proving both the promise of 2B multilingual security adapters and the exact security-vs-orchestration frontier future Indic agent safety work must solve.
