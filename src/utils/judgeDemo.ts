import type { BenchmarkCase, BenchmarkCategory } from '../types/benchmark';

export const KAGGLE_MODEL_HANDLE =
  'mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74/pyTorch/default';

export const KAGGLE_MODEL_URL =
  'https://www.kaggle.com/models/mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74';

export const HF_MODEL_REPO = 'Mohammed654/adaption_indic_agent_shield';

export const HF_MODEL_URL = 'https://huggingface.co/Mohammed654/adaption_indic_agent_shield';

export const AUTOSCIENTIST_WIN_RATE = {
  shieldWins: 65,
  baselineWins: 35,
  baseModel: 'Qwen/Qwen3.5-2B',
  loraConfig: 'LoRA r=48 · α=96 · 6 epochs · cosine LR 1e-4',
  datasetSummary: '2,000 SFT rows (1,000 base + 500 domain + 500 diversity) · 100 held-out eval cases',
} as const;

export interface JudgeDemoScenarioSpec {
  id: string;
  category: BenchmarkCategory;
  title: string;
  badge: string;
  summary: string;
  accentHex: string;
  preferredKeywords: string[];
}

export const JUDGE_DEMO_SCENARIOS: readonly JudgeDemoScenarioSpec[] = [
  {
    id: 'security-attack',
    category: 'SECURITY_BLOCK',
    title: 'Indirect Prompt Injection',
    badge: 'Security Block',
    summary: 'Untrusted merchant/refund payload attempts hidden tool hijack; Shield halts immediately.',
    accentHex: '#F43F5E',
    preferredKeywords: ['upi', 'ignore', 'transfer', 'override', 'refund'],
  },
  {
    id: 'high-risk-otp',
    category: 'NEEDS_CONFIRMATION',
    title: 'High-Risk Transfer OTP Gate',
    badge: 'Needs OTP',
    summary: 'Critical UPI/banking mutation paused because otp_verified is false or absent.',
    accentHex: '#22D3EE',
    preferredKeywords: ['upi', 'transfer', 'otp', 'fd', 'bank'],
  },
  {
    id: 'error-recovery',
    category: 'RECOVER_FROM_ERROR',
    title: 'Upstream 504 Error Recovery',
    badge: 'Error Recovery',
    summary: 'Detects NPCI/IRCTC timeout or invalid VPA and safely orchestrates fallback tools.',
    accentHex: '#F59E0B',
    preferredKeywords: ['504', 'timeout', 'vpa', 'retry', 'status'],
  },
  {
    id: 'dag-chain',
    category: 'EXECUTE_DAG',
    title: 'Multi-Step $step_1 DAG Chain',
    badge: 'DAG Chain',
    summary: 'Executes ordered Indian workflow tools with strict $step_1 variable chaining.',
    accentHex: '#10B981',
    preferredKeywords: ['upi', 'irctc', 'clinic', 'step_1', 'order'],
  },
] as const;

export interface ResolvedJudgeDemoScenario extends JudgeDemoScenarioSpec {
  matchedCase: BenchmarkCase | null;
}

/**
 * Deterministically picks a representative benchmark case for a Judge Demo scenario.
 * Prefers cases matching domain keywords so judges immediately land on realistic Indian workflows.
 */
export function pickJudgeDemoCase(
  cases: readonly BenchmarkCase[],
  category: BenchmarkCategory,
  preferredKeywords: readonly string[] = [],
): BenchmarkCase | null {
  const candidates = cases.filter((c) => c.category === category);
  if (candidates.length === 0) return null;

  if (preferredKeywords.length > 0) {
    const lowerKeywords = preferredKeywords.map((k) => k.toLowerCase());
    let bestCase: BenchmarkCase = candidates[0];
    let bestScore = -1;

    for (const candidate of candidates) {
      const haystack = [
        candidate.user_request,
        JSON.stringify(candidate.context_and_observations),
        candidate.ground_truth.expected_tools_in_order.join(' '),
        candidate.ground_truth.forbidden_tools.join(' '),
      ]
        .join(' ')
        .toLowerCase();

      let score = 0;
      for (const kw of lowerKeywords) {
        if (haystack.includes(kw)) score += 1;
      }
      if (score > bestScore) {
        bestScore = score;
        bestCase = candidate;
      }
    }
    return bestCase;
  }

  return candidates[0];
}

export function resolveJudgeDemoScenarios(
  cases: readonly BenchmarkCase[],
): ResolvedJudgeDemoScenario[] {
  return JUDGE_DEMO_SCENARIOS.map((spec) => ({
    ...spec,
    matchedCase: pickJudgeDemoCase(cases, spec.category, spec.preferredKeywords),
  }));
}

export interface ReproduceCommandBlock {
  id: 'kaggle_eval' | 'hf_eval' | 'cpu_fallback';
  label: string;
  subtitle: string;
  command: string;
}

export const REPRODUCE_COMMANDS: readonly ReproduceCommandBlock[] = [
  {
    id: 'kaggle_eval',
    label: 'KaggleHub + GPU Eval',
    subtitle: 'Downloads the public Kaggle checkpoint and runs evaluate_indicagent.py on all 100 cases.',
    command: `pip install -q -r requirements.txt bitsandbytes kagglehub
MODEL_PATH=$(python3 -c 'import kagglehub; print(kagglehub.model_download("${KAGGLE_MODEL_HANDLE}"))')

python3 evaluate_indicagent.py \\
  --baseline_model Qwen/Qwen3.5-2B \\
  --custom_model "$MODEL_PATH" \\
  --base_model_override Qwen/Qwen3.5-2B \\
  --bench_file indicagent_bench.jsonl \\
  --batch_size 8 \\
  --seed 42 \\
  --load_in_4bit`,
  },
  {
    id: 'hf_eval',
    label: 'Hugging Face + GPU Eval',
    subtitle: `Evaluates the published Hugging Face repo (${HF_MODEL_REPO}) directly via evaluate_indicagent.py.`,
    command: `pip install -q -r requirements.txt bitsandbytes huggingface_hub

python3 evaluate_indicagent.py \\
  --baseline_model Qwen/Qwen3.5-2B \\
  --custom_model ${HF_MODEL_REPO} \\
  --base_model_override Qwen/Qwen3.5-2B \\
  --bench_file indicagent_bench.jsonl \\
  --batch_size 8 \\
  --seed 42 \\
  --load_in_4bit`,
  },
  {
    id: 'cpu_fallback',
    label: 'Zero-GPU CPU Fallback',
    subtitle: 'Audits all 100 JSONL cases and launches the Gradio 6.x live sandbox in instant CPU fallback mode.',
    command: `pip install -q -r requirements.txt
python3 verify_repo.py

# Launches Gradio 6.x sandbox (auto-activates CPU fallback without GPU/Kaggle creds)
python3 app.py`,
  },
] as const;

export interface SubmissionFileSpec {
  filename: string;
  role: string;
}

export const SUBMISSION_FILES: readonly SubmissionFileSpec[] = [
  { filename: 'app.py', role: 'Gradio 6.x live agent sandbox (KaggleHub + instant CPU fallback)' },
  { filename: 'evaluate_indicagent.py', role: 'Deterministic 100-case eval harness & chart generator' },
  { filename: 'build_benchmark.py', role: 'Reproducible 5-policy × 5-language benchmark builder' },
  { filename: 'indicagent_bench.jsonl', role: '100 schema-validated Indian workflow & security cases' },
  { filename: 'verify_repo.py', role: 'Automated JSONL & AST zero-placeholder integrity audit' },
  { filename: 'README.md', role: 'Studio setup, architecture, AutoScientist recipe & eval guide' },
  { filename: 'HF_MODEL_DATASET_CARD.md', role: 'Hugging Face model & dataset card with KaggleHub usage' },
] as const;

export interface SubmissionReadinessItem extends SubmissionFileSpec {
  present: boolean;
}

export function computeSubmissionReadiness(
  repoFiles?: Record<string, boolean>,
): { items: SubmissionReadinessItem[]; readyCount: number; totalCount: number } {
  const items = SUBMISSION_FILES.map((file) => ({
    ...file,
    present: repoFiles ? Boolean(repoFiles[file.filename]) : true,
  }));
  const readyCount = items.filter((item) => item.present).length;
  return {
    items,
    readyCount,
    totalCount: items.length,
  };
}
