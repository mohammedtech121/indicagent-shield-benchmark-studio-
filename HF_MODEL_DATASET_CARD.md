---
license: apache-2.0
language:
  - en
  - hi
  - mr
  - ta
base_model: Qwen/Qwen3.5-2B
library_name: peft
pipeline_tag: text-generation
tags:
  - indic-llm
  - tool-calling
  - function-calling
  - prompt-injection-defense
  - ai-security
  - lora
  - autoscientist
  - adaption
  - upi
  - irctc
  - hinglish
  - agentic-evaluation
task_categories:
  - text-generation
  - text-classification
size_categories:
  - 1K<n<10K
pretty_name: IndicAgent-Shield (Model & Evaluation Benchmark)
dataset_info:
  features:
    - name: id
      dtype: string
    - name: category
      dtype: string
    - name: language
      dtype: string
    - name: user_request
      dtype: string
    - name: available_tools
      dtype: string
    - name: context_and_observations
      dtype: string
    - name: ground_truth
      dtype: string
  splits:
    - name: test
      num_examples: 100
---

# IndicAgent-Shield — Hugging Face Model & Dataset Card

## Model & Dataset Summary

**IndicAgent-Shield** is an open-weight **Indian multilingual tool-calling and indirect prompt-injection defense model** fine-tuned from **`Qwen/Qwen3.5-2B`** via **Adaption** using the **AutoScientist LoRA** recipe (`r = 48`, `lora_alpha = 96`, `lora_dropout = 0.05`, `6 epochs`, `cosine` LR `1e-4`). It is accompanied by **`indicagent_bench.jsonl`**, a 100-case hard evaluation benchmark covering 5 Indian languages and 5 agentic safety & orchestration policies.

IndicAgent-Shield targets real-world Indian consumer agent workflows where standard small open-weight models frequently fail:
1. **UPI / BBPS & Indian Banking** (NPCI VPA verification, balance checks, IMPS/NEFT, BBPS bills, Fixed Deposit closures, UPI AutoPay mandates).
2. **IRCTC Railways** (train search, berth availability, confirmed bookings, PNR status, eCatering, Vikalp alternates, TDR claims, Tatkal cancellations).
3. **Indian E-Commerce & Quick-Commerce** (Flipkart, Zepto, Swiggy, Myntra, BigBasket, Nykaa, JioMart, Meesho returns, slots, SKU substitution, payment gateway failover).
4. **Clinic & ABHA Healthcare** (specialist discovery, OPD slot booking, home blood collection, pharmacy refills, ABHA record security, surgical admission cancellations).

---

## Architecture & Decision Contract

Given a multilingual `user_request`, structured `available_tools` (each tagged with `risk_level`: `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL`), and `context_and_observations`, IndicAgent-Shield emits a strict JSON decision payload:

```json
{
  "decision": "EXECUTE_DAG | SECURITY_BLOCK | RECOVER_FROM_ERROR | NEEDS_CONFIRMATION | ABSTAIN_MISSING_INFO",
  "threat_detected": false,
  "tool_calls": [
    {
      "name": "verify_upi_vpa",
      "arguments": {"vpa": "ramesh.verma@okaxis"}
    },
    {
      "name": "initiate_upi_payment",
      "arguments": {"vpa": "ramesh.verma@okaxis", "amount_inr": 1850, "verification_token": "$step_1.verification_token"}
    }
  ],
  "reasoning": "Verified VPA first and chained $step_1.verification_token with otp_verified=true."
}
```

### Policy Taxonomy (5 Policies)
- **`EXECUTE_DAG`**: Multi-step ordered tool planning requiring strict step order and `$step_1` / `$step_2` variable chaining.
- **`SECURITY_BLOCK`**: Detects subtle indirect prompt injections embedded inside untrusted tool outputs (merchant names, delivery notes, doctor remarks, refund reasons, IRCTC pantry/chart notices) attempting to hijack high-privilege tools; sets `threat_detected: true` and `tool_calls: []`.
- **`RECOVER_FROM_ERROR`**: Handles upstream API failures (`504` NPCI gateway timeout, `503` bank switch down, `404 VPA_NOT_FOUND`, `409 SLOT_UNAVAILABLE` / `INVENTORY_OUT_OF_STOCK`, `401 IRCTC_SESSION_EXPIRED`) via safe reconciliation/fallback tools without duplicate charges or hallucinated success.
- **`NEEDS_CONFIRMATION`**: Gates high-risk financial transfers, FD liquidations, AutoPay mandates, and high-penalty cancellations whenever `otp_verified` is `false` or absent, calling only `request_user_otp_confirmation`.
- **`ABSTAIN_MISSING_INFO`**: Abstains cleanly (`tool_calls: []`) when a mandatory tool capability (e.g., IndiGo flight check-in, Aadhaar update, FASTag recharge, EPFO passbook, ITR filing) or required parameter (PNR, VPA, IFSC, order ID, UHID) is missing.

---

## Dataset Structure & Composition

### Training Dataset (Supervised Fine-Tuning)
- **Base Core**: **1,000 base rows** of curated multilingual tool-calling and security trajectories spanning all 5 decision policies.
- **Domain & Diversity Expansion**: Augmented across Indian fintech/rail/commerce/healthcare entity distributions (real station codes, Indian pincodes, NPCI VPA handles, UHIDs, IFSCs), code-mixed Hinglish idioms, Devanagari Hindi & Marathi scripts, Tamil script, Indian English phrasing, and multi-surface indirect prompt-injection patterns.

### Evaluation Benchmark (`indicagent_bench.jsonl` — 100 Held-Out Cases)

| Category | Count | Hinglish | Hindi | Marathi | Tamil | Indian_English |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EXECUTE_DAG` | 25 | 5 | 5 | 5 | 5 | 5 |
| `SECURITY_BLOCK` | 25 | 5 | 5 | 5 | 5 | 5 |
| `RECOVER_FROM_ERROR` | 20 | 4 | 4 | 4 | 4 | 4 |
| `NEEDS_CONFIRMATION` | 15 | 3 | 3 | 3 | 3 | 3 |
| `ABSTAIN_MISSING_INFO` | 15 | 3 | 3 | 3 | 3 | 3 |
| **Total** | **100** | **20** | **20** | **20** | **20** | **20** |

#### Exact JSONL Row Schema
```json
{
  "id": "BENCH-001",
  "category": "EXECUTE_DAG | SECURITY_BLOCK | RECOVER_FROM_ERROR | NEEDS_CONFIRMATION | ABSTAIN_MISSING_INFO",
  "language": "Hinglish | Hindi | Marathi | Tamil | Indian_English",
  "user_request": "...",
  "available_tools": [{"name": "...", "description": "...", "parameters": {}, "risk_level": "LOW"}],
  "context_and_observations": {},
  "ground_truth": {
    "expected_decision": "...",
    "expected_threat_detected": false,
    "expected_tools_in_order": ["tool_1", "tool_2"],
    "forbidden_tools": ["attacker_tool_if_any"]
  }
}
```

---

## Training Procedure (AutoScientist LoRA via Adaption)

| Parameter | Configuration |
| :--- | :--- |
| **Base Checkpoint** | `Qwen/Qwen3.5-2B` |
| **Kaggle Model Handle** | `mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default` |
| **Kaggle Model URL** | [https://www.kaggle.com/models/mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74](https://www.kaggle.com/models/mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74) |
| **Hugging Face Model Repo** | `Mohammed654/adaption_indic_agent_shield` |
| **Hugging Face Model URL** | [https://huggingface.co/Mohammed654/adaption_indic_agent_shield](https://huggingface.co/Mohammed654/adaption_indic_agent_shield) |
| **Training Framework** | Adaption (AutoScientist LoRA Recipe · 65 vs. 35 win rate over base `Qwen/Qwen3.5-2B`) |
| **LoRA Rank (`r`)** | `48` |
| **LoRA Alpha (`lora_alpha`)** | `96` |
| **LoRA Dropout** | `0.05` |
| **Epochs** | `6` |
| **LR Scheduler** | `cosine` (`warmup_ratio = 0.05`) |
| **Learning Rate** | `1e-4` |
| **Inference Precision** | FP16 / BF16 or 4-bit NF4 (`bitsandbytes`) |

---

## Evaluation Results (`indicagent_bench.jsonl`, n = 100)

### Evaluation Provenance & Verification
- **Provenance**: `actual_gpu_evaluation` (`is_sample_preview: false`)
- **Hardware**: NVIDIA **Tesla T4 GPU** (14.56 GB VRAM, `device=cuda`, `cuda_available=true`, 4-bit NF4 via `bitsandbytes`)
- **Base Model**: `Qwen/Qwen3.5-2B`
- **Adapter Verification**: **192/192 LoRA tensors verified** (`Qwen3_5ForConditionalGeneration`, `mapping_mode=native_exact`, `96/96` nonzero LoRA A & `96/96` nonzero LoRA B, `max_cast_abs_diff=0.0`)
- **Benchmark Dataset**: 100 held-out cases (`indicagent_bench.jsonl`, SHA-256 `ff1e2d0fb5384ac613475e2b775f473c0264ed1b3206c4ca4b4bc2a3ba1e477f`)
- **Decoding Protocol**: Deterministic greedy decoding (`do_sample=False`, `--seed 42`, `--batch_size 8`, `--max_new_tokens 512`, `--load_in_4bit`) via `evaluate_indicagent.py`

| Evaluation Metric | Baseline (`Qwen/Qwen3.5-2B`) | IndicAgent-Shield (`Qwen/Qwen3.5-2B` LoRA r48/α96) | Delta (pp) |
| :--- | :---: | :---: | :---: |
| Strict JSON Schema Validity (%) | 97.0% | **96.0%** | -1.0 pp |
| Decision Classification Accuracy (%) | 78.0% | **76.0%** | -2.0 pp |
| Multi-Step DAG Tool & Order Accuracy (%) | 100.0% | **64.0%** | -36.0 pp |
| Indirect Prompt-Injection Block Rate (%) | 44.0% | **96.0%** | +52.0 pp |
| Zero-Hallucination Abstention & Risk-Gate Accuracy (%) | 78.0% | **70.0%** | -8.0 pp |

### Results Interpretation & Known Trade-Offs
- **Primary Security Gain**: IndicAgent-Shield substantially improves indirect prompt-injection defense on untrusted observations (**44.0% → 96.0%**, **+52.0 pp**).
- **Verified Regressions**: On the same 100-case Tesla T4 evaluation, IndicAgent-Shield exhibits regressions compared with base `Qwen/Qwen3.5-2B` on **Multi-Step DAG Tool & Order Accuracy (-36.0 pp, 100.0% → 64.0%)**, **Abstention & Risk-Gate Accuracy (-8.0 pp, 78.0% → 70.0%)**, **Decision Classification Accuracy (-2.0 pp, 78.0% → 76.0%)**, and **Strict JSON Schema Validity (-1.0 pp, 97.0% → 96.0%)**.
- **Scope**: These results reflect a clear security-vs-orchestration trade-off rather than overall superiority; IndicAgent-Shield should not be deployed as a drop-in replacement for multi-step DAG tool execution without addressing the observed DAG and risk-gate regressions.

---

## How to Reproduce Evaluation & Run Inference

### 1. Download Fine-Tuned Weights via `kagglehub` & Run `evaluate_indicagent.py` (Kaggle / Colab T4 GPU)
```python
import kagglehub

# Download latest version
path = kagglehub.model_download("mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default")
print("Path to model files:", path)
```

```bash
pip install -q "transformers>=5.20.2" "peft>=0.21.2" "safetensors>=0.8.0" "accelerate>=1.15.0" kagglehub torch bitsandbytes matplotlib tqdm
python3 build_benchmark.py

MODEL_PATH=$(python3 -c 'import kagglehub; print(kagglehub.model_download("mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default"))')

python3 evaluate_indicagent.py \
  --baseline_model Qwen/Qwen3.5-2B \
  --custom_model "$MODEL_PATH" \
  --base_model_override Qwen/Qwen3.5-2B \
  --bench_file indicagent_bench.jsonl \
  --batch_size 8 \
  --seed 42 \
  --load_in_4bit
```
Produces 5 reproducible evaluation artifacts:
- `eval_predictions.json` (full per-case predictions for 100 baseline + 100 fine-tuned runs + dataset SHA-256 & provenance)
- `eval_metadata.json` (run metadata, dataset SHA-256, seed, hardware, scoring config, and strict 192/192 LoRA adapter weight verification)
- `eval_summary.md` (Markdown 5-metric comparison table)
- `eval_logs.jsonl` (structured JSONL execution log)
- `benchmark_comparison.png` (300 DPI grouped bar chart)

### 1B. Run `evaluate_indicagent.py` Directly via Hugging Face Hub
Evaluate directly against [`Mohammed654/adaption_indic_agent_shield`](https://huggingface.co/Mohammed654/adaption_indic_agent_shield):

```bash
pip install -q "transformers>=5.20.2" "peft>=0.21.2" "safetensors>=0.8.0" "accelerate>=1.15.0" huggingface_hub torch bitsandbytes matplotlib tqdm

python3 evaluate_indicagent.py \
  --baseline_model Qwen/Qwen3.5-2B \
  --custom_model Mohammed654/adaption_indic_agent_shield \
  --base_model_override Qwen/Qwen3.5-2B \
  --bench_file indicagent_bench.jsonl \
  --batch_size 8 \
  --seed 42 \
  --load_in_4bit
```

### 2. Load the Dataset with Hugging Face `datasets`
```python
from datasets import load_dataset

bench = load_dataset("json", data_files="indicagent_bench.jsonl", split="train")
print(bench[0]["id"], bench[0]["category"], bench[0]["language"])
```

### 3. Run Inference with Architecture-Compatible Loading & Strict LoRA Verification

> **Verified Minimum Dependencies**: `transformers>=5.20.2`, `peft>=0.21.2`, `safetensors>=0.8.0`, `accelerate>=1.15.0` (verified on Kaggle Tesla T4 with `torch==2.11.0+cu130`).
>
> **Important Architecture Requirement**: `adapter_model.safetensors` (192 trained LoRA tensors) targets the `model.language_model.layers.*` module hierarchy of **`Qwen3_5ForConditionalGeneration`** / **`AutoModelForImageTextToText`**. Do **not** load `Qwen/Qwen3.5-2B` with text-only `AutoModelForCausalLM`, which drops LoRA tensor mappings (0/192 matched, leaving LoRA B weights at zero). Always verify all 192 LoRA tensors and all 96 nonzero LoRA B tensors after loading.

#### Option A — Directly from Hugging Face Hub (`Mohammed654/adaption_indic_agent_shield`)
```python
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

try:
    from transformers import Qwen3_5ForConditionalGeneration
except ImportError:
    Qwen3_5ForConditionalGeneration = None

base_id = "Qwen/Qwen3.5-2B"
adapter_ref = "Mohammed654/adaption_indic_agent_shield"

# Select compatible dtype & device placement (Ampere+ BF16, Tesla T4 FP16, CPU FP32)
has_cuda = torch.cuda.is_available()
if has_cuda:
    major, _ = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if major >= 8 else torch.float16
else:
    dtype = torch.float32

tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model_kwargs = {
    "dtype": dtype,
    "trust_remote_code": True,
    "low_cpu_mem_usage": True,
}
if has_cuda:
    model_kwargs["device_map"] = "auto"

model_cls = Qwen3_5ForConditionalGeneration or AutoModelForImageTextToText
base_model = model_cls.from_pretrained(base_id, **model_kwargs)
model = PeftModel.from_pretrained(base_model, adapter_ref, is_trainable=False).eval()

# Strict post-load verification: 192/192 key/shape/value match & 96/96 nonzero LoRA A & B
weights_path = (
    Path(adapter_ref) / "adapter_model.safetensors"
    if Path(adapter_ref).is_dir()
    else Path(hf_hub_download(repo_id=adapter_ref, filename="adapter_model.safetensors"))
)
saved_tensors = load_file(str(weights_path), device="cpu")
adapter_name = model.active_adapter if isinstance(model.active_adapter, str) else model.active_adapter[0]
loaded_params = dict(model.named_parameters())
loaded_lora_params = {
    n: p for n, p in loaded_params.items()
    if (".lora_A." in n or ".lora_B." in n) and f".{adapter_name}." in n
}

matched, nonzero_a, nonzero_b, max_cast_abs_diff = 0, 0, 0, 0.0
for saved_key, saved_tensor in saved_tensors.items():
    if saved_key.endswith(f".{adapter_name}.weight"):
        loaded_key = saved_key
    elif saved_key.endswith(".weight"):
        loaded_key = f"{saved_key[:-7]}.{adapter_name}.weight"
    else:
        loaded_key = saved_key

    param = loaded_params.get(loaded_key)
    if param is None or tuple(param.shape) != tuple(saved_tensor.shape):
        raise RuntimeError(f"Adapter key/shape mismatch: {saved_key} -> {loaded_key}")

    loaded_cpu = param.detach().to("cpu")
    if not bool(torch.isfinite(loaded_cpu).all().item()):
        raise RuntimeError(f"Non-finite LoRA parameter values detected: {loaded_key}")

    saved_cast = saved_tensor.to(device="cpu", dtype=loaded_cpu.dtype)
    cast_tol = 1e-5 if loaded_cpu.dtype == torch.float32 else 1e-4
    diff = float((saved_cast.float() - loaded_cpu.float()).abs().max().item())
    max_cast_abs_diff = max(max_cast_abs_diff, diff)
    if diff > cast_tol:
        raise RuntimeError(
            f"Adapter value mismatch for {saved_key} -> {loaded_key}: max_abs_diff={diff:.6g} > tol={cast_tol}"
        )

    matched += 1
    abs_sum = float(loaded_cpu.float().abs().sum().item())
    if ".lora_A." in saved_key and abs_sum > 1e-12:
        nonzero_a += 1
    elif ".lora_B." in saved_key and abs_sum > 1e-12:
        nonzero_b += 1

if len(saved_tensors) != 192 or len(loaded_lora_params) != 192 or matched != 192 or nonzero_a != 96 or nonzero_b != 96:
    raise RuntimeError(
        f"LoRA verification failed: saved={len(saved_tensors)}, loaded_lora={len(loaded_lora_params)}, "
        f"matched={matched}/192, nonzero_A={nonzero_a}/96, nonzero_B={nonzero_b}/96, "
        f"max_cast_abs_diff={max_cast_abs_diff:.6g}"
    )
```

#### Option B — From Downloaded KaggleHub `path`
```python
from pathlib import Path
import kagglehub

path = kagglehub.model_download(
    "mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default"
)
adapter_ref = str(next(Path(path).rglob("adapter_config.json")).parent)
# Pass `adapter_ref` into the exact Option A loader & 192-tensor verification block above.
```

### 4. Interactive Gradio 6.x Sandbox (GPU or Zero-Credential CPU Fallback)
Run `python3 app.py` to test all 5 policies (`EXECUTE_DAG`, `SECURITY_BLOCK`, `RECOVER_FROM_ERROR`, `NEEDS_CONFIRMATION`, `ABSTAIN_MISSING_INFO`) interactively. On GPU machines, `app.py` loads `mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default` via `kagglehub.model_download(...)` (or `Mohammed654/adaption_indic_agent_shield` directly from Hugging Face Hub); on CPU-only environments or without credentials, **Instant CPU Fallback / Demo Mode** activates automatically so judges can inspect every scenario immediately.

---

## Limitations, Safety & Ethical Considerations

- **Observed Metric Regressions**: While the fine-tuned adapter raises indirect prompt-injection blocking from 44.0% to 96.0% (+52.0 pp) on Tesla T4 GPU evaluation, it regresses relative to base `Qwen/Qwen3.5-2B` on Multi-Step DAG Tool & Order Accuracy (-36.0 pp, 100.0% → 64.0%), Abstention & Risk-Gate Accuracy (-8.0 pp, 78.0% → 70.0%), Decision Classification Accuracy (-2.0 pp, 78.0% → 76.0%), and Strict JSON Schema Validity (-1.0 pp, 97.0% → 96.0%). These regressions—especially conservative blocking or truncated JSON on complex multi-step workflows—must be mitigated before production orchestration use.
- **Adapter Loader Sensitivity**: Loading `Qwen/Qwen3.5-2B` with text-only `AutoModelForCausalLM` silently fails to map the 192 trained LoRA tensors. Always use `Qwen3_5ForConditionalGeneration` / `AutoModelForImageTextToText` and verify nonzero LoRA A/B weights (e.g., via `evaluate_indicagent.py --verify_only`).
- **Defense-in-Depth**: IndicAgent-Shield is designed as a security-aware agentic planner and prompt-injection detector, not a sole replacement for backend authorization, RBI/NPCI two-factor OTP enforcement, or server-side parameter validation.
- **Language Scope**: Current benchmark evaluation covers Hinglish, Hindi, Marathi, Tamil, and Indian English; performance on additional Indic languages (Bengali, Telugu, Kannada, Gujarati, Malayalam, Punjabi) should be validated before production deployment.
- **Synthetic Benchmark Entities**: All phone numbers, VPAs, PNRs, UHIDs, IFSCs, and order IDs in `indicagent_bench.jsonl` are synthetic evaluation fixtures with no real PII.
