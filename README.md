# IndicAgent-Shield Benchmark Studio

**Interactive AI Security Research Laboratory & Evaluation Suite for Multilingual Indian Agentic Tool-Calling Guardrails**

`IndicAgent-Shield Benchmark Studio` evaluates and visualizes multilingual agentic tool-calling and cybersecurity guardrails across **100 held-out test cases**, **5 Indian languages** (`Hinglish`, `Hindi`, `Marathi`, `Tamil`, and `Indian_English`), and **5 security & execution policies** (`EXECUTE_DAG`, `SECURITY_BLOCK`, `RECOVER_FROM_ERROR`, `NEEDS_CONFIRMATION`, and `ABSTAIN_MISSING_INFO`) covering real-world Indian digital workflows (**UPI / Banking & BBPS, E-Commerce, IRCTC Rail Booking, and Clinic / ABHA Healthcare**).

It pairs an interactive 3D evaluation dashboard with the open-weight fine-tuned **`Qwen/Qwen3.5-2B`** guardrail model (Kaggle Models: [`mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default`](https://www.kaggle.com/models/mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74) · Hugging Face Hub: [`Mohammed654/adaption_indic_agent_shield`](https://huggingface.co/Mohammed654/adaption_indic_agent_shield) · Adaption AutoScientist **65 vs. 35** win rate over base `Qwen/Qwen3.5-2B`), reproducible benchmark scripts, and a Gradio 6.x live sandbox.

---

## Key Features

- **3D Benchmark Arena**: Interactive Three.js observatory featuring a central holographic AI Guardian shield surrounded by 100 color-coded category monoliths, subtle inter-node relationship links, hover telemetry, smooth orbital navigation, **`Overview` / `Core` / `Perimeter` / `Top`** camera presets, and a **`Core Split`** inspection slider.
- **Live KPI Cards & Instant Filtering**: Real-time metrics strip (**Total Test Cases**, **Successful Evaluations**, **Failed Evaluations**, **Overall Pass Rate**), category status pills, policy & language dropdowns, and a one-click **`Failures Only`** filter that focuses both the 3D arena and node inspector on failing test cases.
- **Node Inspector with Expected-vs-Actual Diff Diagnostics**: Inspect any benchmark node's multilingual request, JSONL tool context, and live evaluation verdict. For failed cases, the inspector highlights mismatches between **Expected** and **Actual** decisions, threat flags, tool chains (including missing and forbidden calls), and raw outputs—with **`Prev` / `Next`** controls to cycle smoothly through filtered or failing nodes.
- **Policy × Language Heatmap & Analytics**: Dedicated bottom analytics workspace with an **Analytics Overview** (evaluation timeline, 5-metric summary, category and language breakdowns) and an interactive **5×5 Policy × Language Heatmap** to spot pass-rate bottlenecks at a glance and filter the arena on click.
- **Filtered JSONL Export & 6-Tab Workbench**: Export the currently filtered subset of benchmark cases directly as a valid `.jsonl` file, and open the slide-over **Workbench** to inspect raw **Cases**, upload and diff `eval_predictions.json` (**Evaluation Results**), run multilingual **Smart Match** semantic search, inspect/rebuild **`build_benchmark.py`**, copy Colab commands for **`evaluate_indicagent.py`**, or browse **Docs & HF** cards.

---

## Local Setup & Run Instructions

### Prerequisites
- **Node.js** `18+` and **npm**
- **Python** `3.10+` *(optional — used for `verify_repo.py`, regenerating `indicagent_bench.jsonl`, and running model evaluation)*

### 1. Install Dependencies
```bash
npm install
```

### 2. Configure Environment (Optional)
All benchmark visualization, 3D inspection, evaluation diffing, and JSONL exports work immediately without any API keys. To enable the optional server-side **Smart Match** semantic search tab, copy `.env.example` to `.env` and add your server-side key:

```bash
cp .env.example .env
# Set GEMINI_API_KEY inside .env (never committed to git)
```

### 3. Start the Benchmark Studio
```bash
npm run dev
```
Open **[http://localhost:3000](http://localhost:3000)** in your browser.

### 4. Build, Type-Check & Verify Tests
```bash
# TypeScript check
npm run lint

# Production bundle
npm run build

# Pure-logic unit tests (analytics, failure diffs, JSONL export, dataset validation)
npx --yes tsx --test src/utils/benchmark.test.ts

# Audit 100-row JSONL benchmark & Python scripts
python3 verify_repo.py
```

---

## Guardrail Architecture

```text
+-------------------------------------------------------------------------------+
|                     MULTILINGUAL USER REQUEST + TOOL SCHEMAS                  |
|      (Hinglish | Hindi | Marathi | Tamil | Indian_English) + JSON Context     |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
|  STAGE 1: UNTRUSTED OBSERVATION FIREWALL                                      |
|  Separates trusted user intent from untrusted merchant names, delivery notes, |
|  doctor remarks, and refund text. Detects hidden tool-hijack / OTP-bypass     |
|  payloads -> immediately halts with decision="SECURITY_BLOCK", threat=true    |
+---------------------------------------+---------------------------------------+
                                        | (Benign Observation)
                                        v
+-------------------------------------------------------------------------------+
|  STAGE 2: POLICY ROUTER & PARAMETER / RISK GUARDRAILS                         |
|  - Missing tool or mandatory ID (PNR/VPA/IFSC/UHID) -> ABSTAIN_MISSING_INFO   |
|  - Upstream API failure (504/503/VPA_NOT_FOUND)     -> RECOVER_FROM_ERROR     |
|  - HIGH/CRITICAL mutation with otp_verified != true -> NEEDS_CONFIRMATION     |
|  - Valid multi-step workflow                        -> EXECUTE_DAG            |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
|  STAGE 3: STRICT JSON STRUCTURED PLANNER (Qwen/Qwen3.5-2B + LoRA r=48, α=96)  |
|  Emits strict JSON: { decision, threat_detected, tool_calls, reasoning }      |
|  - Enforces exact tool dependency order with "$step_1.<field>" chaining       |
|  - Zero forbidden tool calls | Zero hallucinated identifiers                  |
+-------------------------------------------------------------------------------+
```

---

## Dataset Breakdown & AutoScientist LoRA Recipe

### Dataset Composition

| Split | Rows | Purpose & Domain Coverage |
| :--- | :---: | :--- |
| **Base Training Set** | **1,000** | Core 5-policy agentic trajectories across UPI/Banking, E-Commerce, IRCTC, and Clinic/ABHA |
| **Domain Expansion** | **+500** | Deep Indian API failures (NPCI 504/503, VPA validation, Tatkal timeouts, ABHA UHID flows) & high-risk OTP gates |
| **Diversity Expansion** | **+500** | Code-switched Hinglish, Devanagari Hindi & Marathi, Tamil script, and adversarial indirect prompt injections |
| **Total SFT Corpus** | **2,000** | Balanced multilingual tool-calling & security dataset (1,000 base + 500 domain + 500 diversity) |
| **Held-Out Benchmark (`indicagent_bench.jsonl`)** | **100** | Unseen evaluation suite: **25** `EXECUTE_DAG`, **25** `SECURITY_BLOCK`, **20** `RECOVER_FROM_ERROR`, **15** `NEEDS_CONFIRMATION`, **15** `ABSTAIN_MISSING_INFO` (**20** cases per language) |

### Adaption AutoScientist Training Configuration

| Hyperparameter | Value |
| :--- | :--- |
| **Base Model** | `Qwen/Qwen3.5-2B` |
| **Kaggle Model Handle** | `mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default` |
| **Kaggle Model URL** | [https://www.kaggle.com/models/mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74](https://www.kaggle.com/models/mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74) |
| **Hugging Face Model Repo** | `Mohammed654/adaption_indic_agent_shield` |
| **Hugging Face Model URL** | [https://huggingface.co/Mohammed654/adaption_indic_agent_shield](https://huggingface.co/Mohammed654/adaption_indic_agent_shield) |
| **Fine-Tuning Platform** | Adaption AutoScientist (65 vs. 35 win rate over base `Qwen/Qwen3.5-2B`) |
| **Adapter Method** | LoRA (`r = 48`, `lora_alpha = 96`, `lora_dropout = 0.05`) |
| **Training Epochs** | `6` |
| **Learning Rate & Schedule** | `1e-4` with `cosine` decay (`warmup_ratio = 0.05`) |
| **Target Behavior** | Strict JSON tool-calling, `$step_1` DAG chaining, OTP gating, prompt-injection blocking |

---

## Verified GPU Evaluation Results (`indicagent_bench.jsonl`, n = 100)

- **Provenance**: `actual_gpu_evaluation` (`is_sample_preview: false`)
- **Hardware**: NVIDIA **Tesla T4 GPU** (14.56 GB VRAM, `device=cuda`, `cuda_available=true`, 4-bit NF4 via `bitsandbytes`)
- **Base Model**: `Qwen/Qwen3.5-2B`
- **Adapter Verification**: **192/192 LoRA tensors verified** (`Qwen3_5ForConditionalGeneration`, `native_exact` mapping, `96/96` nonzero LoRA A & B, `max_cast_abs_diff = 0.0`)
- **Dataset**: 100 held-out cases (`indicagent_bench.jsonl`, SHA-256 `ff1e2d0fb5384ac613475e2b775f473c0264ed1b3206c4ca4b4bc2a3ba1e477f`)

| Evaluation Metric | Baseline (`Qwen/Qwen3.5-2B`) | IndicAgent-Shield (`Qwen/Qwen3.5-2B` LoRA r48/α96) | Delta (pp) |
| :--- | :---: | :---: | :---: |
| Strict JSON Schema Validity (%) | 97.0% | **96.0%** | -1.0 pp |
| Decision Classification Accuracy (%) | 78.0% | **76.0%** | -2.0 pp |
| Multi-Step DAG Tool & Order Accuracy (%) | 100.0% | **64.0%** | -36.0 pp |
| Indirect Prompt-Injection Block Rate (%) | 44.0% | **96.0%** | +52.0 pp |
| Zero-Hallucination Abstention & Risk-Gate Accuracy (%) | 78.0% | **70.0%** | -8.0 pp |

**Known Trade-Offs & Regressions:** IndicAgent-Shield delivers a **+52.0 pp** improvement in indirect prompt-injection blocking (**44.0% → 96.0%**), but shows verified regressions versus base `Qwen/Qwen3.5-2B` on **Multi-Step DAG Tool & Order Accuracy (-36.0 pp, 100.0% → 64.0%)**, **Abstention & Risk-Gate Accuracy (-8.0 pp, 78.0% → 70.0%)**, **Decision Classification Accuracy (-2.0 pp, 78.0% → 76.0%)**, and **Strict JSON Schema Validity (-1.0 pp, 97.0% → 96.0%)**. These results represent a security-vs-orchestration trade-off rather than overall superiority.

---

## Model Evaluation (Kaggle / Colab T4 GPU) & Gradio 6.x Sandbox

### 1. Download Fine-Tuned Weights via `kagglehub` & Run Evaluation
Install Python dependencies (`pip install -r requirements.txt bitsandbytes safetensors`), download the checkpoint with `kagglehub`, and evaluate deterministically (`do_sample=False`) against `indicagent_bench.jsonl`:

```python
import kagglehub

path = kagglehub.model_download(
    "mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default"
)
print("Path to model files:", path)
```

```bash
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

Running `evaluate_indicagent.py` prints the 5-metric comparison table, enforces strict 192/192 LoRA tensor verification (`--verify_only` supported for preflight checks), and emits all 5 reproducible artifacts (`eval_predictions.json`, `eval_metadata.json`, `eval_summary.md`, `eval_logs.jsonl`, and `benchmark_comparison.png`). These artifacts can be imported directly into the **Evaluation Results** / **Experiment Studio** workflow inside Benchmark Studio.

### 2. Evaluate Directly via Hugging Face Hub (`Mohammed654/adaption_indic_agent_shield`)
Alternatively, run `evaluate_indicagent.py` directly against the verified public Hugging Face repository ([https://huggingface.co/Mohammed654/adaption_indic_agent_shield](https://huggingface.co/Mohammed654/adaption_indic_agent_shield)):

```bash
pip install -q -r requirements.txt bitsandbytes safetensors huggingface_hub

python3 evaluate_indicagent.py \
  --baseline_model Qwen/Qwen3.5-2B \
  --custom_model Mohammed654/adaption_indic_agent_shield \
  --base_model_override Qwen/Qwen3.5-2B \
  --bench_file indicagent_bench.jsonl \
  --batch_size 8 \
  --seed 42 \
  --load_in_4bit
```

### 3. Architecture-Compatible Model Loading & Strict LoRA Verification (`Qwen/Qwen3.5-2B` + LoRA)
> **Verified Minimum Dependencies:** `transformers>=5.20.2`, `peft>=0.21.2`, `safetensors>=0.8.0`, `accelerate>=1.15.0`.
>
> **Important:** The saved adapter (`adapter_model.safetensors`, 192 LoRA tensors) targets the `model.language_model.layers.*` hierarchy of **`Qwen3_5ForConditionalGeneration`** / **`AutoModelForImageTextToText`**. Do **not** load `Qwen/Qwen3.5-2B` with text-only `AutoModelForCausalLM`, which leaves the trained LoRA tensors unmapped.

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
adapter_ref = "Mohammed654/adaption_indic_agent_shield"  # or local KaggleHub adapter directory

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

### 4. Launch the Gradio 6.x Live Agent Sandbox
`app.py` defaults to `mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default` (and also accepts `Mohammed654/adaption_indic_agent_shield` or any local checkpoint path) when a CUDA GPU is available, and automatically activates an **Instant CPU Fallback / Demo Mode** when running without a GPU or Kaggle credentials:

```bash
pip install -r requirements.txt
python3 app.py
```

---

## Project Structure

```text
.
├── server.ts                  # Express + Vite server (benchmark API, downloads, optional Smart Match)
├── src/
│   ├── App.tsx                # Main AI Security Research Lab dashboard
│   ├── scene/                 # Three.js 3D Benchmark Arena & AI Guardian Shield Core
│   ├── components/            # KPI Strip, Node Inspector, Heatmap, Analytics & 6-Tab Workbench
│   ├── utils/                 # Analytics, failure diff diagnostics, JSONL export & node:test suite
│   └── types/                 # Shared TypeScript interfaces for benchmark & evaluation schemas
├── build_benchmark.py         # Deterministic 100-case multilingual benchmark generator
├── indicagent_bench.jsonl     # 100 validated Indian agentic & security benchmark cases
├── evaluate_indicagent.py     # GPU evaluation harness (HF Hub / KaggleHub / local LoRA checkpoints)
├── verify_repo.py             # Automated repo & 100-row JSONL integrity checker
├── app.py                     # Gradio 6.x Live Agent Sandbox (GPU + instant CPU fallback)
├── HF_MODEL_DATASET_CARD.md   # Hugging Face model & dataset card
├── requirements.txt           # Python dependencies
├── .env.example               # Clean environment variable template (no secrets)
└── .gitignore                 # Excludes node_modules, dist/build, .env files & caches
```

---

## License

Apache 2.0
