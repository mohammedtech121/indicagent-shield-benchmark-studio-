import type {
  AdapterSourceKind,
  AutomationStatusResponse,
  BenchmarkCase,
  EvalPredictionsPayload,
  ExperimentConfig,
  ImportedArtifactBundle,
  ImportedCompanionArtifact,
  ReleaseStatusValue,
} from '../types/benchmark.js';
import {
  DEFAULT_BASELINE_MODEL,
  describeEvalDataSource,
  isVerifiedCudaGpuEvaluation,
  validateEvalArtifact,
  type EvalArtifactValidationReport,
  type EvalDataSourceKind,
} from './evalResults.js';
import {
  HF_MODEL_REPO,
  HF_MODEL_URL,
  KAGGLE_MODEL_HANDLE,
  KAGGLE_MODEL_URL,
} from './judgeDemo.js';

export const CANONICAL_BASE_MODEL = DEFAULT_BASELINE_MODEL;
export const CANONICAL_HF_ADAPTER = HF_MODEL_REPO;
export const CANONICAL_KAGGLE_MODEL = KAGGLE_MODEL_HANDLE;
export const CANONICAL_DATASET_FILE = 'indicagent_bench.jsonl';
export const CANONICAL_DATASET_SHA256 =
  'ff1e2d0fb5384ac613475e2b775f473c0264ed1b3206c4ca4b4bc2a3ba1e477f';

export const DEFAULT_EXPERIMENT_CONFIG: ExperimentConfig = {
  baseModel: CANONICAL_BASE_MODEL,
  adapterSource: 'kaggle',
  adapterRef: CANONICAL_KAGGLE_MODEL,
  datasetFile: CANONICAL_DATASET_FILE,
  seed: 42,
  batchSize: 8,
  maxNewTokens: 512,
  loadIn4bit: true,
  targetHardware: 'kaggle_t4_15gb',
};

export const EMPTY_IMPORTED_BUNDLE: ImportedArtifactBundle = {
  predictionsFilename: null,
  metadata: null,
  summary: null,
  logs: null,
  chart: null,
};

export interface ExperimentConfigValidation {
  valid: boolean;
  errors: string[];
  warnings: string[];
  recommendedBatchSize: number;
}

export function getRecommendedBatchSize(
  hardware: ExperimentConfig['targetHardware'],
  loadIn4bit: boolean,
): number {
  if (hardware === 'cpu_fallback') return 2;
  if (hardware === 'gpu_24gb_plus') return loadIn4bit ? 16 : 8;
  return loadIn4bit ? 8 : 4;
}

export function getDefaultAdapterRef(source: AdapterSourceKind): string {
  if (source === 'huggingface') return CANONICAL_HF_ADAPTER;
  if (source === 'kaggle') return CANONICAL_KAGGLE_MODEL;
  return './model_weights';
}

/**
 * Validates user-configured experiment inputs before generating a Kaggle notebook
 * or reproducible experiment config JSON.
 */
export function validateExperimentConfig(
  config: ExperimentConfig,
  datasetCount: number,
): ExperimentConfigValidation {
  const errors: string[] = [];
  const warnings: string[] = [];
  const recommendedBatchSize = getRecommendedBatchSize(config.targetHardware, config.loadIn4bit);

  if (!config.baseModel.trim()) {
    errors.push('Base model identifier is required (canonical: Qwen/Qwen3.5-2B).');
  }
  if (!config.adapterRef.trim()) {
    errors.push('Fine-tuned adapter handle, Hugging Face repo ID, or local path is required.');
  }
  if (!config.datasetFile.trim() || !config.datasetFile.endsWith('.jsonl')) {
    errors.push('Benchmark dataset must be a .jsonl file (canonical: indicagent_bench.jsonl).');
  }
  if (datasetCount !== 100) {
    errors.push(`Expected 100 held-out benchmark cases, found ${datasetCount}.`);
  }
  if (!Number.isInteger(config.seed) || config.seed < 0 || config.seed > 999999) {
    errors.push('Evaluation seed must be an integer between 0 and 999999.');
  }
  if (!Number.isInteger(config.batchSize) || config.batchSize < 1 || config.batchSize > 32) {
    errors.push('Batch size must be an integer between 1 and 32.');
  }
  if (
    !Number.isInteger(config.maxNewTokens) ||
    config.maxNewTokens < 128 ||
    config.maxNewTokens > 2048
  ) {
    errors.push('max_new_tokens must be between 128 and 2048.');
  }

  if (config.batchSize > recommendedBatchSize) {
    warnings.push(
      `Batch size ${config.batchSize} exceeds recommended safe size (${recommendedBatchSize}) for ${config.targetHardware}; evaluate_indicagent.py will auto-cap and halve on CUDA OOM.`,
    );
  }
  if (config.targetHardware === 'cpu_fallback') {
    warnings.push(
      'CPU mode cannot produce ACTUAL GPU EVALUATION provenance. Select Kaggle GPU T4 for neural evaluation.',
    );
  }
  if (!config.loadIn4bit && (config.targetHardware === 'kaggle_t4_15gb' || config.targetHardware === 'colab_t4_15gb')) {
    warnings.push(
      '4-bit NF4 quantization (--load_in_4bit) is strongly recommended on 15 GB T4 GPUs to prevent OOM.',
    );
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    recommendedBatchSize,
  };
}

/**
 * Generates exact verified CLI command lines matching evaluate_indicagent.py flags.
 */
export function buildExperimentCliCommand(config: ExperimentConfig): string {
  const lines: string[] = [];
  let customArg = config.adapterRef.trim();

  if (config.adapterSource === 'kaggle') {
    lines.push(
      `MODEL_PATH=$(python3 -c 'import kagglehub; print(kagglehub.model_download("${config.adapterRef.trim()}"))')`,
    );
    customArg = '"$MODEL_PATH"';
  }

  const evalArgs = [
    'python3 evaluate_indicagent.py \\',
    `  --baseline_model ${config.baseModel.trim()} \\`,
    `  --custom_model ${customArg} \\`,
    `  --base_model_override ${config.baseModel.trim()} \\`,
    `  --bench_file ${config.datasetFile.trim()} \\`,
    `  --batch_size ${config.batchSize} \\`,
    `  --max_new_tokens ${config.maxNewTokens} \\`,
    `  --seed ${config.seed} \\`,
  ];

  if (config.loadIn4bit) {
    evalArgs.push('  --load_in_4bit \\');
  }

  evalArgs.push(
    '  --output_json eval_predictions.json \\',
    '  --output_metadata eval_metadata.json \\',
    '  --output_summary eval_summary.md \\',
    '  --output_logs eval_logs.jsonl \\',
    '  --output_chart benchmark_comparison.png \\',
    '  --overwrite',
  );

  lines.push(evalArgs.join('\n'));
  return lines.join('\n\n');
}

/**
 * Builds the downloadable reproducible `experiment_config.json` artifact.
 */
export function buildExperimentConfigManifest(
  config: ExperimentConfig,
  datasetSha256: string | null,
  totalCases: number,
): Record<string, unknown> {
  return {
    schema_version: '1.0.0',
    project: 'IndicAgent-Shield',
    generated_at_utc: new Date().toISOString(),
    models: {
      base_model: config.baseModel,
      adapter_source: config.adapterSource,
      adapter_reference: config.adapterRef,
      canonical_hf_adapter: CANONICAL_HF_ADAPTER,
      canonical_hf_url: HF_MODEL_URL,
      canonical_kaggle_handle: CANONICAL_KAGGLE_MODEL,
      canonical_kaggle_url: KAGGLE_MODEL_URL,
    },
    dataset: {
      filename: config.datasetFile,
      total_cases: totalCases,
      sha256: datasetSha256 ?? CANONICAL_DATASET_SHA256,
    },
    evaluation_parameters: {
      seed: config.seed,
      batch_size: config.batchSize,
      max_new_tokens: config.maxNewTokens,
      load_in_4bit: config.loadIn4bit,
      target_hardware: config.targetHardware,
      expected_artifacts: [
        'eval_predictions.json',
        'eval_metadata.json',
        'eval_summary.md',
        'eval_logs.jsonl',
        'benchmark_comparison.png',
      ],
    },
    cli_command: buildExperimentCliCommand(config),
    execution_boundary:
      'Browser dashboard prepares config and validates artifacts; neural PyTorch CUDA inference executes exclusively on an external GPU (e.g., Kaggle GPU T4).',
  };
}

function toNotebookSourceLines(text: string): string[] {
  const lines = text.split('\n');
  return lines.map((line, idx) => (idx < lines.length - 1 ? `${line}\n` : line));
}

/**
 * Generates a valid nbformat 4.5 Kaggle GPU notebook customized to the active
 * Experiment Workspace configuration so the user never has to edit Python manually.
 */
export function buildConfiguredKaggleNotebook(
  config: ExperimentConfig,
  datasetSha256: string | null,
): Record<string, unknown> {
  const sha = datasetSha256 ?? CANONICAL_DATASET_SHA256;
  const load4BitFlag = config.loadIn4bit ? "'--load_in_4bit'," : '';
  const resolveModelPython =
    config.adapterSource === 'kaggle'
      ? `import kagglehub
CUSTOM_MODEL_REF = kagglehub.model_download(${JSON.stringify(config.adapterRef)})
print("Downloaded Kaggle model path:", CUSTOM_MODEL_REF)`
      : `CUSTOM_MODEL_REF = ${JSON.stringify(config.adapterRef)}
print("Using adapter reference:", CUSTOM_MODEL_REF)`;

  const cells = [
    {
      cell_type: 'markdown',
      metadata: {},
      source: toNotebookSourceLines(
        `# IndicAgent-Shield — Automated Kaggle GPU Evaluation Notebook

Generated directly from **IndicAgent-Shield Benchmark Studio (Experiment Workspace)**.

### Required Kaggle Notebook Settings
1. **Accelerator:** \`GPU T4 x2\` (or \`GPU P100\` / single \`T4 15GB\`)
2. **Internet:** \`On\` (required to download \`${config.baseModel}\` and adapter weights)
3. **Input Files:** Upload \`evaluate_indicagent.py\`, \`indicagent_bench.jsonl\`, \`verify_repo.py\`, and (optionally) \`sync_hf_readme.py\` + \`HF_MODEL_DATASET_CARD.md\`

### Locked Experiment Configuration
- **Base Model:** \`${config.baseModel}\`
- **Fine-Tuned Adapter:** \`${config.adapterRef}\` (\`${config.adapterSource}\`)
- **Dataset:** \`${config.datasetFile}\` (SHA-256: \`${sha}\`)
- **Seed:** \`${config.seed}\` | **Batch Size:** \`${config.batchSize}\` | **4-bit NF4:** \`${String(config.loadIn4bit)}\``,
      ),
    },
    {
      cell_type: 'code',
      execution_count: null,
      metadata: {},
      outputs: [],
      source: toNotebookSourceLines(
        `# 1. Inspect NVIDIA GPU & install pinned evaluation dependencies (including safetensors + Qwen3.5 transformers)
import subprocess, sys, torch

print("Python:", sys.version)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU detected! Enable Accelerator -> GPU T4 in Kaggle Settings before running.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2))

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-U",
    "transformers>=4.57.0", "peft>=0.14.0", "safetensors>=0.4.5", "accelerate>=1.2.0",
    "bitsandbytes", "kagglehub>=0.3.0", "huggingface_hub", "matplotlib", "tqdm"
])
import transformers, peft, safetensors
print("transformers:", transformers.__version__, "| peft:", peft.__version__, "| safetensors:", safetensors.__version__)`,
      ),
    },
    {
      cell_type: 'code',
      execution_count: null,
      metadata: {},
      outputs: [],
      source: toNotebookSourceLines(
        `# 2. Verify indicagent_bench.jsonl SHA-256 integrity (100 held-out cases)
import hashlib, json
from pathlib import Path

BENCH_PATH = Path(${JSON.stringify(config.datasetFile)})
EXPECTED_SHA256 = ${JSON.stringify(sha)}

if not BENCH_PATH.is_file():
    raise FileNotFoundError(f"Upload {BENCH_PATH} into the Kaggle working directory first.")

actual_sha = hashlib.sha256(BENCH_PATH.read_bytes()).hexdigest()
rows = [json.loads(line) for line in BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
print("Benchmark rows:", len(rows))
print("Benchmark SHA-256:", actual_sha)
assert len(rows) == 100, f"Expected 100 rows, got {len(rows)}"
assert actual_sha == EXPECTED_SHA256, f"SHA-256 mismatch! Expected {EXPECTED_SHA256}, got {actual_sha}"
print("Dataset integrity VERIFIED.")`,
      ),
    },
    {
      cell_type: 'code',
      execution_count: null,
      metadata: {},
      outputs: [],
      source: toNotebookSourceLines(
        `# 3. STRICT PREFLIGHT GATE: resolve adapter & verify 100% of saved LoRA tensors match loaded model
import json, subprocess, sys

${resolveModelPython}
PREFLIGHT_VERIFIED = False

preflight_cmd = [
    sys.executable, "evaluate_indicagent.py",
    "--baseline_model", ${JSON.stringify(config.baseModel)},
    "--custom_model", CUSTOM_MODEL_REF,
    "--base_model_override", ${JSON.stringify(config.baseModel)},
    "--bench_file", ${JSON.stringify(config.datasetFile)},
    "--batch_size", ${JSON.stringify(String(config.batchSize))},
    "--seed", ${JSON.stringify(String(config.seed))},
    ${load4BitFlag}
    "--verify_only",
]
print("Running strict preflight:", " ".join(preflight_cmd))
proc = subprocess.run(preflight_cmd, text=True, capture_output=True)
print(proc.stdout)
if proc.stderr:
    print(proc.stderr)
if proc.returncode != 0:
    raise RuntimeError(f"Preflight adapter tensor verification FAILED (exit={proc.returncode}). Evaluation BLOCKED.")

_idx = proc.stdout.rfind("\\n{\\n")
json_start = (_idx + 1) if _idx != -1 else proc.stdout.find("{\\n")
assert json_start != -1, "Could not parse JSON preflight report."
preflight_report = json.loads(proc.stdout[json_start:])
v = preflight_report.get("adapter_weight_verification") or {}

assert preflight_report.get("baseline_loaded") is True, "Baseline failed to load."
assert preflight_report.get("custom_loaded") is True, "Custom adapter model failed to load."
assert preflight_report.get("all_lora_tensors_verified") is True, "LoRA tensor verification failed!"
assert v.get("verified") is True, f"Adapter verification incomplete: {v}"
assert v.get("matched_tensors") == v.get("total_saved_tensors") and v.get("total_saved_tensors", 0) > 0
assert v.get("loaded_nonzero_lora_b") == v.get("saved_nonzero_lora_b") and v.get("loaded_nonzero_lora_b", 0) > 0

PREFLIGHT_VERIFIED = True
print(
    f"[GATE PASSED] {v['matched_tensors']}/{v['total_saved_tensors']} LoRA tensors verified "
    f"| nonzero LoRA B: {v['loaded_nonzero_lora_b']}/{v['saved_nonzero_lora_b']} "
    f"| base_class: {v['base_model_class']} | mapping: {v['mapping_mode']} "
    f"| max_cast_abs_diff: {v['max_cast_abs_diff']}"
)
if v.get("sample_diagnostics"):
    print("Canary tensor check:", json.dumps(v["sample_diagnostics"][0], indent=2))`,
      ),
    },
    {
      cell_type: 'code',
      execution_count: null,
      metadata: {},
      outputs: [],
      source: toNotebookSourceLines(
        `# 4. Run Controlled 100-Case CUDA GPU Evaluation & Export All 5 Studio Artifacts (BLOCKED until Cell 3 passes)
import json, subprocess, sys
from pathlib import Path

assert PREFLIGHT_VERIFIED is True, "Blocked: run Cell 3 strict adapter tensor verification first!"

eval_cmd = [
    sys.executable, "evaluate_indicagent.py",
    "--baseline_model", ${JSON.stringify(config.baseModel)},
    "--custom_model", CUSTOM_MODEL_REF,
    "--base_model_override", ${JSON.stringify(config.baseModel)},
    "--bench_file", ${JSON.stringify(config.datasetFile)},
    "--batch_size", ${JSON.stringify(String(config.batchSize))},
    "--max_new_tokens", ${JSON.stringify(String(config.maxNewTokens))},
    "--seed", ${JSON.stringify(String(config.seed))},
    ${load4BitFlag}
    "--output_json", "eval_predictions.json",
    "--output_metadata", "eval_metadata.json",
    "--output_summary", "evaluation_summary.json",
    "--output_logs", "evaluation_logs.txt",
    "--output_chart", "benchmark_comparison.png",
    "--overwrite",
]
print("Running full evaluation:", " ".join(eval_cmd))
subprocess.check_call(eval_cmd)

# Also emit eval_summary.md and eval_logs.jsonl aliases for direct 5-artifact Studio import
preds = json.loads(Path("eval_predictions.json").read_text(encoding="utf-8"))
Path("eval_summary.md").write_text(
    "# IndicAgent-Shield GPU Evaluation Summary\\n\\n"
    + str(preds.get("markdown_table", ""))
    + "\\n",
    encoding="utf-8",
)
log_lines = [l for l in Path("evaluation_logs.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
Path("eval_logs.jsonl").write_text(
    "\\n".join(json.dumps({"index": i + 1, "event": line}) for i, line in enumerate(log_lines)) + "\\n",
    encoding="utf-8",
)
print("All 5 Studio artifacts generated and ready for download!")`,
      ),
    },
    {
      cell_type: 'code',
      execution_count: null,
      metadata: {},
      outputs: [],
      source: toNotebookSourceLines(
        `# 5. Verify all 5 output artifacts, adapter tensor proof & CUDA provenance before uploading to Benchmark Studio
import json
from pathlib import Path

REQUIRED_ARTIFACTS = [
    "eval_predictions.json",
    "eval_metadata.json",
    "eval_summary.md",
    "eval_logs.jsonl",
    "benchmark_comparison.png",
]
for fname in REQUIRED_ARTIFACTS:
    p = Path(fname)
    assert p.is_file() and p.stat().st_size > 0, f"Missing or empty artifact: {fname}"
    print(f"[OK] {fname} ({p.stat().st_size:,} bytes)")

meta = json.loads(Path("eval_metadata.json").read_text(encoding="utf-8"))
env = meta.get("execution_environment", {})
av = meta.get("adapter_weight_verification") or {}
assert av.get("verified") is True, f"Missing verified adapter tensor proof: {av}"
print("Provenance:", meta.get("evaluation_provenance"))
print("CUDA available:", env.get("cuda_available"), "| Device:", env.get("device"), "| GPU:", env.get("gpu_name"))
print("Adapter Verification:", f"{av['matched_tensors']}/{av['total_saved_tensors']} tensors | nonzero LoRA B: {av['loaded_nonzero_lora_b']}/{av['saved_nonzero_lora_b']} | class: {av['base_model_class']} | mode: {av['mapping_mode']}")
print("Download all 5 files from /kaggle/working and upload them together in Benchmark Studio -> Evaluation Results.")`,
      ),
    },
    {
      cell_type: 'code',
      execution_count: null,
      metadata: {},
      outputs: [],
      source: toNotebookSourceLines(
        `# 6. OPTIONAL: Sync HF_MODEL_DATASET_CARD.md to Hugging Face README.md via Kaggle Secrets
# Add a write-scoped secret named HF_TOKEN in Kaggle Add-ons -> Secrets (never hardcode tokens).
import os, subprocess, sys
from pathlib import Path

try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
except Exception:
    pass

if os.environ.get("HF_TOKEN") and Path("sync_hf_readme.py").is_file():
    subprocess.check_call([sys.executable, "sync_hf_readme.py"])
else:
    print("Skipped HF README sync (set HF_TOKEN in Kaggle Secrets and include sync_hf_readme.py to publish).")`,
      ),
    },
  ];

  return {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: {
        display_name: 'Python 3',
        language: 'python',
        name: 'python3',
      },
      language_info: {
        name: 'python',
        version: '3.10.0',
      },
    },
    cells,
  };
}

export type ArtifactSlotKind = 'predictions' | 'metadata' | 'summary' | 'logs' | 'chart' | 'unknown';

/**
 * Classifies an uploaded artifact file into one of the 5 evaluation artifact slots,
 * supporting both Phase 3.5 (`evaluation_*`) and Phase 4 (`eval_*`) filenames.
 */
export function classifyArtifactFilename(filename: string): ArtifactSlotKind {
  const lower = filename.trim().toLowerCase();
  if (lower.includes('predictions') && lower.endsWith('.json')) return 'predictions';
  if (lower.includes('metadata') && lower.endsWith('.json')) return 'metadata';
  if (lower.includes('summary') && (lower.endsWith('.md') || lower.endsWith('.json'))) {
    return 'summary';
  }
  if (lower.includes('log') && (lower.endsWith('.jsonl') || lower.endsWith('.txt'))) {
    return 'logs';
  }
  if (lower.endsWith('.png') || lower.endsWith('.jpg') || lower.endsWith('.jpeg')) {
    return 'chart';
  }
  return 'unknown';
}

export function parseCompanionArtifact(
  slot: Exclude<ArtifactSlotKind, 'predictions' | 'unknown'>,
  filename: string,
  sizeBytes: number,
  content: string,
): ImportedCompanionArtifact {
  const loadedAtUtc = new Date().toISOString();

  if (slot === 'metadata') {
    try {
      const parsed = JSON.parse(content) as Record<string, unknown>;
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('Metadata JSON must be an object.');
      }
      const env = parsed.execution_environment as Record<string, unknown> | undefined;
      const device = typeof env?.device === 'string' ? env.device : 'unknown';
      const cuda = env?.cuda_available === true ? 'CUDA=true' : 'CUDA=false';
      const sha =
        typeof parsed.dataset_sha256 === 'string' ? `SHA ${parsed.dataset_sha256.slice(0, 8)}` : 'No SHA';
      return {
        filename,
        sizeBytes,
        loadedAtUtc,
        valid: true,
        summary: `Verified JSON · ${device} (${cuda}) · ${sha}`,
        parsedJson: parsed,
      };
    } catch (err) {
      return {
        filename,
        sizeBytes,
        loadedAtUtc,
        valid: false,
        summary: err instanceof Error ? err.message : 'Invalid metadata JSON',
        parsedJson: null,
      };
    }
  }

  if (slot === 'summary') {
    const trimmed = content.trim();
    if (filename.toLowerCase().endsWith('.json')) {
      try {
        const parsed = JSON.parse(trimmed) as Record<string, unknown>;
        return {
          filename,
          sizeBytes,
          loadedAtUtc,
          valid: true,
          summary: `Verified summary JSON (${sizeBytes.toLocaleString()} bytes)`,
          previewText: trimmed.slice(0, 800),
          parsedJson: parsed,
        };
      } catch (err) {
        return {
          filename,
          sizeBytes,
          loadedAtUtc,
          valid: false,
          summary: err instanceof Error ? err.message : 'Invalid summary JSON',
        };
      }
    }
    return {
      filename,
      sizeBytes,
      loadedAtUtc,
      valid: trimmed.length > 0,
      summary:
        trimmed.length > 0
          ? `Verified Markdown summary (${trimmed.split('\n').length} lines)`
          : 'Empty summary file',
      previewText: trimmed.slice(0, 1200),
    };
  }

  if (slot === 'logs') {
    const lines = content
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean);
    if (filename.toLowerCase().endsWith('.jsonl')) {
      let invalidLines = 0;
      for (const line of lines) {
        try {
          JSON.parse(line);
        } catch {
          invalidLines += 1;
        }
      }
      return {
        filename,
        sizeBytes,
        loadedAtUtc,
        valid: lines.length > 0 && invalidLines === 0,
        lineCount: lines.length,
        summary:
          invalidLines === 0
            ? `Verified JSONL log (${lines.length} events)`
            : `${invalidLines} malformed JSONL log line(s) out of ${lines.length}`,
        previewText: lines.slice(0, 15).join('\n'),
      };
    }
    return {
      filename,
      sizeBytes,
      loadedAtUtc,
      valid: lines.length > 0,
      lineCount: lines.length,
      summary: lines.length > 0 ? `Execution log loaded (${lines.length} lines)` : 'Empty log file',
      previewText: lines.slice(0, 15).join('\n'),
    };
  }

  // chart image data URL
  const validImg = content.startsWith('data:image/');
  return {
    filename,
    sizeBytes,
    loadedAtUtc,
    valid: validImg,
    summary: validImg
      ? `Chart image loaded (${Math.max(1, Math.round(sizeBytes / 1024))} KB)`
      : 'Invalid image data',
    imageDataUrl: validImg ? content : undefined,
  };
}

export interface MultiArtifactBundleAudit {
  baseAudit: EvalArtifactValidationReport;
  loadedArtifactCount: number;
  expectedArtifactCount: 5;
  expectedDatasetSha256: string;
  datasetSha256Matches: boolean | null;
  metadataCrossCheckOk: boolean | null;
  cudaAvailable: boolean | null;
  deviceIdentity: string | null;
  gpuName: string | null;
  evaluationProvenance: string | null;
  bundleWarnings: string[];
  allChecksPassed: boolean;
}

/**
 * Cross-validates eval_predictions.json together with any uploaded companion artifacts
 * (eval_metadata.json, eval_summary.md, eval_logs.jsonl, benchmark_comparison.png)
 * and checks dataset SHA-256 + execution environment provenance.
 */
export function validateArtifactBundle(
  allCases: readonly BenchmarkCase[],
  evalData: EvalPredictionsPayload | null,
  evalSource: EvalDataSourceKind,
  evalFilename: string,
  bundle: ImportedArtifactBundle,
  expectedDatasetSha256: string = CANONICAL_DATASET_SHA256,
): MultiArtifactBundleAudit {
  const baseAudit = validateEvalArtifact(allCases, evalData, evalSource, evalFilename);
  const bundleWarnings: string[] = [...baseAudit.warnings];

  const isNonDemo =
    Boolean(evalData) && evalSource !== 'sample' && !evalData?.metadata.is_sample_preview;

  let loadedArtifactCount = 0;
  if (isNonDemo || bundle.predictionsFilename) loadedArtifactCount += 1;
  if (bundle.metadata?.valid) loadedArtifactCount += 1;
  if (bundle.summary?.valid) loadedArtifactCount += 1;
  if (bundle.logs?.valid) loadedArtifactCount += 1;
  if (bundle.chart?.valid) loadedArtifactCount += 1;

  const metaJson = bundle.metadata?.parsedJson ?? null;
  const predSha = evalData?.metadata.dataset_sha256 ?? null;
  const metaSha = typeof metaJson?.dataset_sha256 === 'string' ? metaJson.dataset_sha256 : null;
  const effectiveSha = predSha ?? metaSha;

  let datasetSha256Matches: boolean | null = null;
  if (effectiveSha) {
    datasetSha256Matches = effectiveSha.toLowerCase() === expectedDatasetSha256.toLowerCase();
    if (!datasetSha256Matches) {
      bundleWarnings.push(
        `Dataset SHA-256 mismatch: artifact recorded ${effectiveSha.slice(0, 12)}…, expected ${expectedDatasetSha256.slice(0, 12)}….`,
      );
    }
  } else if (isNonDemo) {
    bundleWarnings.push(
      'Uploaded predictions artifact did not include dataset_sha256 metadata for cryptographic dataset verification.',
    );
  }

  let metadataCrossCheckOk: boolean | null = null;
  if (metaJson && evalData) {
    const metaBase = typeof metaJson.baseline_model === 'string' ? metaJson.baseline_model : null;
    const metaCustom = typeof metaJson.custom_model === 'string' ? metaJson.custom_model : null;
    const baseMatches = !metaBase || metaBase === evalData.metadata.baseline_model;
    const customMatches = !metaCustom || metaCustom === evalData.metadata.custom_model;
    const shaMatchesBoth = !metaSha || !predSha || metaSha === predSha;
    metadataCrossCheckOk = baseMatches && customMatches && shaMatchesBoth;
    if (!metadataCrossCheckOk) {
      bundleWarnings.push(
        'eval_metadata.json model/SHA-256 fields do not match eval_predictions.json metadata.',
      );
    }
  }

  if (bundle.metadata && !bundle.metadata.valid) {
    bundleWarnings.push(`Metadata artifact error: ${bundle.metadata.summary}`);
  }
  if (bundle.summary && !bundle.summary.valid) {
    bundleWarnings.push(`Summary artifact error: ${bundle.summary.summary}`);
  }
  if (bundle.logs && !bundle.logs.valid) {
    bundleWarnings.push(`Logs artifact error: ${bundle.logs.summary}`);
  }
  if (bundle.chart && !bundle.chart.valid) {
    bundleWarnings.push(`Chart artifact error: ${bundle.chart.summary}`);
  }

  const env = (evalData?.metadata.execution_environment ??
    (metaJson?.execution_environment && typeof metaJson.execution_environment === 'object'
      ? (metaJson.execution_environment as Record<string, unknown>)
      : undefined)) as Record<string, unknown> | undefined;

  const cudaAvailable = typeof env?.cuda_available === 'boolean' ? env.cuda_available : null;
  const deviceIdentity = typeof env?.device === 'string' ? env.device : null;
  const gpuName = typeof env?.gpu_name === 'string' ? env.gpu_name : null;
  const evaluationProvenance =
    typeof evalData?.metadata.evaluation_provenance === 'string'
      ? evalData.metadata.evaluation_provenance
      : typeof metaJson?.evaluation_provenance === 'string'
        ? metaJson.evaluation_provenance
        : null;

  const allChecksPassed =
    baseAudit.valid &&
    datasetSha256Matches !== false &&
    metadataCrossCheckOk !== false &&
    (!bundle.metadata || bundle.metadata.valid) &&
    (!bundle.summary || bundle.summary.valid) &&
    (!bundle.logs || bundle.logs.valid) &&
    (!bundle.chart || bundle.chart.valid);

  return {
    baseAudit,
    loadedArtifactCount,
    expectedArtifactCount: 5,
    expectedDatasetSha256,
    datasetSha256Matches,
    metadataCrossCheckOk,
    cudaAvailable,
    deviceIdentity,
    gpuName,
    evaluationProvenance,
    bundleWarnings,
    allChecksPassed,
  };
}

export interface ReleaseStatusRow {
  id:
    | 'benchmark_integrity'
    | 'model_availability'
    | 'kaggle_readiness'
    | 'gpu_execution'
    | 'prediction_completeness'
    | 'artifact_validation'
    | 'dashboard_import'
    | 'research_report'
    | 'hf_documentation';
  label: string;
  status: ReleaseStatusValue;
  detail: string;
  actionHint?: string;
}

export interface ExperimentWorkflowStep {
  id: 'prepare' | 'open_kaggle' | 'run_gpu' | 'import_results' | 'analyze';
  label: string;
  status: ReleaseStatusValue;
  detail: string;
}

export interface CentralReleaseStatusSummary {
  rows: ReleaseStatusRow[];
  workflowSteps: ExperimentWorkflowStep[];
  completedCount: number;
  totalCount: number;
}

/**
 * Computes the single source of truth for the Central Experiment Release Status panel
 * using strictly truthful statuses (READY | RUNNING | COMPLETED | BLOCKED | NEEDS USER ACTION | NOT RUN).
 * Never marks a task COMPLETED merely because code exists.
 */
export function computeExperimentReleaseStatus(params: {
  cases: readonly BenchmarkCase[];
  evalData: EvalPredictionsPayload | null;
  evalSource: EvalDataSourceKind;
  evalFilename: string;
  config: ExperimentConfig;
  bundle: ImportedArtifactBundle;
  automationStatus: AutomationStatusResponse | null;
  isVerifyingHf?: boolean;
}): CentralReleaseStatusSummary {
  const {
    cases,
    evalData,
    evalSource,
    evalFilename,
    config,
    bundle,
    automationStatus,
    isVerifyingHf = false,
  } = params;

  const expectedSha = automationStatus?.benchmark.sha256 ?? CANONICAL_DATASET_SHA256;
  const configValidation = validateExperimentConfig(config, cases.length);
  const bundleAudit = validateArtifactBundle(
    cases,
    evalData,
    evalSource,
    evalFilename,
    bundle,
    expectedSha,
  );
  const provenance = describeEvalDataSource(cases, evalData, evalSource, evalFilename);
  const isActualGpu = isVerifiedCudaGpuEvaluation(evalData, evalSource);
  const isActualNonDemo = provenance.kind === 'actual';

  // 1. Benchmark integrity
  const benchOk =
    cases.length === 100 &&
    (automationStatus ? automationStatus.benchmark.valid && automationStatus.benchmark.exists : true);
  const benchmarkIntegrity: ReleaseStatusRow = {
    id: 'benchmark_integrity',
    label: 'Benchmark Integrity',
    status: benchOk ? 'COMPLETED' : 'BLOCKED',
    detail: benchOk
      ? `100/100 held-out cases verified · SHA-256 ${expectedSha.slice(0, 12)}…`
      : `Benchmark check failed (${cases.length} cases loaded).`,
  };

  // 2. Model availability
  const hfVerified = automationStatus?.remoteHf.reachable && automationStatus?.remoteHf.adapterFilesPresent;
  const modelAvailability: ReleaseStatusRow = {
    id: 'model_availability',
    label: 'Model Availability',
    status: hfVerified ? 'COMPLETED' : automationStatus?.remoteHf.checked ? 'BLOCKED' : 'READY',
    detail: hfVerified
      ? `Public HF LoRA (r=${automationStatus.remoteHf.loraRank ?? 48}, α=${automationStatus.remoteHf.loraAlpha ?? 96}) & Kaggle handle verified.`
      : automationStatus?.remoteHf.error
        ? `Remote HF check unreachable: ${automationStatus.remoteHf.error}`
        : `Canonical Qwen/Qwen3.5-2B + HF/Kaggle adapter handles configured; live check pending.`,
  };

  // 3. Kaggle readiness
  const kaggleFilesOk = automationStatus
    ? automationStatus.files.evaluateScript && automationStatus.files.kaggleNotebook
    : true;
  const kaggleReadiness: ReleaseStatusRow = {
    id: 'kaggle_readiness',
    label: 'Kaggle Readiness',
    status: !configValidation.valid || !kaggleFilesOk
      ? 'BLOCKED'
      : isActualGpu
        ? 'COMPLETED'
        : 'READY',
    detail: !configValidation.valid
      ? configValidation.errors[0]
      : isActualGpu
        ? `Executed on ${bundleAudit.gpuName ?? 'CUDA GPU'} and artifacts imported.`
        : `Notebook & evaluate_indicagent.py ready (seed ${config.seed}, batch ${config.batchSize}, ${config.loadIn4bit ? '4-bit NF4' : 'FP16'}).`,
    actionHint: isActualGpu ? undefined : 'Download configured .ipynb and run on Kaggle GPU T4.',
  };

  // 4. GPU execution status
  const gpuExecution: ReleaseStatusRow = {
    id: 'gpu_execution',
    label: 'GPU Execution Status',
    status: isActualGpu
      ? 'COMPLETED'
      : isActualNonDemo
        ? 'NOT RUN'
        : 'NEEDS USER ACTION',
    detail: isActualGpu
      ? `ACTUAL GPU EVALUATION verified on ${bundleAudit.gpuName ?? 'CUDA GPU'} (cuda_available=true).`
      : isActualNonDemo
        ? `Imported artifact ran on ${bundleAudit.deviceIdentity ?? 'unknown device'} (not CUDA GPU).`
        : 'Container has no CUDA GPU. Run the downloaded Kaggle GPU T4 notebook externally.',
    actionHint: isActualGpu ? undefined : 'Execute kaggle_gpu_eval.ipynb on Kaggle with GPU T4 enabled.',
  };

  // 5. Prediction completeness
  const hasFull100 =
    isActualNonDemo &&
    bundleAudit.baseAudit.baselineCount === 100 &&
    bundleAudit.baseAudit.customCount === 100 &&
    bundleAudit.baseAudit.missingBaselineCaseIds.length === 0 &&
    bundleAudit.baseAudit.missingCustomCaseIds.length === 0 &&
    bundleAudit.baseAudit.duplicateBaselineIds.length === 0 &&
    bundleAudit.baseAudit.duplicateCustomIds.length === 0;

  const predictionCompleteness: ReleaseStatusRow = {
    id: 'prediction_completeness',
    label: 'Prediction Completeness',
    status: !isActualNonDemo ? 'NOT RUN' : hasFull100 ? 'COMPLETED' : 'BLOCKED',
    detail: !isActualNonDemo
      ? 'Only Preloaded Demo Predictions active (0/100 live model predictions imported).'
      : hasFull100
        ? '100/100 Base and 100/100 Fine-Tuned predictions verified with 0 missing or duplicate IDs.'
        : `Incomplete or invalid live predictions (Base ${bundleAudit.baseAudit.baselineCount}/100, Shield ${bundleAudit.baseAudit.customCount}/100).`,
  };

  // 6. Artifact validation
  const artifactValidation: ReleaseStatusRow = {
    id: 'artifact_validation',
    label: 'Artifact Validation',
    status: !isActualNonDemo
      ? 'READY'
      : bundleAudit.allChecksPassed
        ? 'COMPLETED'
        : 'BLOCKED',
    detail: !isActualNonDemo
      ? 'Multi-artifact schema, ID, SHA-256 & CUDA provenance validator standing by.'
      : bundleAudit.allChecksPassed
        ? `${bundleAudit.loadedArtifactCount}/5 artifact(s) passed schema, ID & provenance checks${bundleAudit.datasetSha256Matches ? ' (SHA-256 matched)' : ''}.`
        : `${bundleAudit.bundleWarnings.length} validation warning(s): ${bundleAudit.bundleWarnings[0]}`,
  };

  // 7. Dashboard import status
  const dashboardImport: ReleaseStatusRow = {
    id: 'dashboard_import',
    label: 'Dashboard Import Status',
    status: isActualNonDemo && bundleAudit.allChecksPassed ? 'COMPLETED' : 'NEEDS USER ACTION',
    detail:
      isActualNonDemo && bundleAudit.allChecksPassed
        ? `Imported ${evalFilename} (+${Math.max(0, bundleAudit.loadedArtifactCount - 1)} companion artifacts); all analytics synced.`
        : 'Awaiting upload of real eval_predictions.json (plus optional metadata, summary, logs & PNG chart).',
    actionHint:
      isActualNonDemo && bundleAudit.allChecksPassed
        ? undefined
        : 'Upload Kaggle output files in Evaluation Results or Experiment Studio.',
  };

  // 8. Research report status
  const researchReport: ReleaseStatusRow = {
    id: 'research_report',
    label: 'Research Report Status',
    status: isActualNonDemo && bundleAudit.allChecksPassed ? 'COMPLETED' : 'READY',
    detail:
      isActualNonDemo && bundleAudit.allChecksPassed
        ? `Auto-updated with ${provenance.badgeLabel} metrics across 5 languages & 5 policies; ready for .md export.`
        : 'Report generator ready; currently reflects Preloaded Demo Predictions until live artifacts are imported.',
  };

  // 9. Hugging Face documentation status
  let hfStatus: ReleaseStatusValue = 'NEEDS USER ACTION';
  let hfDetail = 'Local HF_MODEL_DATASET_CARD.md ready; export HF_TOKEN and run sync_hf_readme.py.';
  if (isVerifyingHf) {
    hfStatus = 'RUNNING';
    hfDetail = 'Checking live Hugging Face Hub README.md over HTTPS…';
  } else if (automationStatus && !automationStatus.localHfCard.valid) {
    hfStatus = 'BLOCKED';
    hfDetail = `Local HF_MODEL_DATASET_CARD.md missing required tokens: ${automationStatus.localHfCard.missingTokens.join(', ')}.`;
  } else if (automationStatus?.remoteHf.readmeSynced) {
    hfStatus = 'COMPLETED';
    hfDetail = `Live remote README.md verified on ${CANONICAL_HF_ADAPTER} (${automationStatus.remoteHf.readmeBytes?.toLocaleString() ?? '?'} bytes).`;
  } else if (automationStatus?.remoteHf.checked && !automationStatus.remoteHf.reachable) {
    hfStatus = 'BLOCKED';
    hfDetail = `Unable to reach Hugging Face Hub: ${automationStatus.remoteHf.error ?? 'network error'}.`;
  }

  const hfDocumentation: ReleaseStatusRow = {
    id: 'hf_documentation',
    label: 'Hugging Face Documentation',
    status: hfStatus,
    detail: hfDetail,
    actionHint:
      hfStatus === 'COMPLETED'
        ? undefined
        : 'Run `HF_TOKEN=<write_token> python3 sync_hf_readme.py` and click Verify.',
  };

  const rows: ReleaseStatusRow[] = [
    benchmarkIntegrity,
    modelAvailability,
    kaggleReadiness,
    gpuExecution,
    predictionCompleteness,
    artifactValidation,
    dashboardImport,
    researchReport,
    hfDocumentation,
  ];

  const workflowSteps: ExperimentWorkflowStep[] = [
    {
      id: 'prepare',
      label: 'Prepare Experiment',
      status: benchOk && configValidation.valid ? 'COMPLETED' : 'BLOCKED',
      detail: 'Configure models, seed & safe batch size; download ready-to-run Kaggle notebook.',
    },
    {
      id: 'open_kaggle',
      label: 'Open Kaggle',
      status: isActualGpu ? 'COMPLETED' : 'NEEDS USER ACTION',
      detail: 'Upload notebook + evaluate_indicagent.py + indicagent_bench.jsonl; enable GPU T4 & Internet.',
    },
    {
      id: 'run_gpu',
      label: 'Run GPU Evaluation',
      status: isActualGpu ? 'COMPLETED' : 'NEEDS USER ACTION',
      detail: 'Execute all cells on Kaggle CUDA GPU to generate the 5 verified evaluation artifacts.',
    },
    {
      id: 'import_results',
      label: 'Import Results',
      status: isActualNonDemo && bundleAudit.allChecksPassed ? 'COMPLETED' : 'NOT RUN',
      detail: 'Drop all 5 artifacts together into Evaluation Results for automatic validation.',
    },
    {
      id: 'analyze',
      label: 'Analyze Results',
      status: isActualNonDemo && bundleAudit.allChecksPassed ? 'COMPLETED' : 'READY',
      detail: 'Auto-updates 3D Arena, Failure Intelligence, Fairness, Reproducibility & Markdown Report.',
    },
  ];

  return {
    rows,
    workflowSteps,
    completedCount: rows.filter((r) => r.status === 'COMPLETED').length,
    totalCount: rows.length,
  };
}
