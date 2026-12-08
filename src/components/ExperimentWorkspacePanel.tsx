import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  ClipboardCheck,
  Copy,
  Download,
  ExternalLink,
  FileCode2,
  FileJson,
  FileText,
  FlaskConical,
  Lock,
  RefreshCw,
  ShieldCheck,
  Upload,
  XCircle,
} from 'lucide-react';
import type {
  AdapterSourceKind,
  AutomationStatusResponse,
  BenchmarkCase,
  EvalPredictionsPayload,
  ExperimentConfig,
  ImportedArtifactBundle,
  ReleaseStatusValue,
} from '../types/benchmark';
import {
  CANONICAL_DATASET_SHA256,
  buildConfiguredKaggleNotebook,
  buildExperimentCliCommand,
  buildExperimentConfigManifest,
  computeExperimentReleaseStatus,
  getDefaultAdapterRef,
  getRecommendedBatchSize,
  validateArtifactBundle,
  validateExperimentConfig,
} from '../utils/studioAutomation';
import { type EvalDataSourceKind } from '../utils/evalResults';
import { generateFullResearchReportMarkdown } from '../utils/researchIntelligence';
import { downloadTextFile } from '../utils/download';
import { HF_MODEL_REPO, HF_MODEL_URL, KAGGLE_MODEL_URL } from '../utils/judgeDemo';

interface ExperimentWorkspacePanelProps {
  cases: BenchmarkCase[];
  evalData: EvalPredictionsPayload | null;
  evalSource: EvalDataSourceKind;
  evalFilename: string;
  evalError: string | null;
  config: ExperimentConfig;
  onConfigChange: (next: ExperimentConfig) => void;
  importedBundle: ImportedArtifactBundle;
  automationStatus: AutomationStatusResponse | null;
  isVerifyingHf: boolean;
  onVerifyRemoteHf: () => void;
  onUploadArtifacts: (files: FileList | File[]) => void;
  onOpenResults: () => void;
}

function getStatusTextClass(status: ReleaseStatusValue): string {
  switch (status) {
    case 'COMPLETED':
      return 'text-[#10B981]';
    case 'READY':
      return 'text-[#22D3EE]';
    case 'RUNNING':
      return 'text-[#A78BFA]';
    case 'NEEDS USER ACTION':
      return 'text-[#F59E0B]';
    case 'BLOCKED':
      return 'text-[#F43F5E]';
    case 'NOT RUN':
    default:
      return 'text-slate-400';
  }
}

export function ExperimentWorkspacePanel({
  cases,
  evalData,
  evalSource,
  evalFilename,
  evalError,
  config,
  onConfigChange,
  importedBundle,
  automationStatus,
  isVerifyingHf,
  onVerifyRemoteHf,
  onUploadArtifacts,
  onOpenResults,
}: ExperimentWorkspacePanelProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const expectedSha = automationStatus?.benchmark.sha256 ?? CANONICAL_DATASET_SHA256;

  const configValidation = useMemo(
    () => validateExperimentConfig(config, cases.length),
    [config, cases.length],
  );

  const cliCommand = useMemo(() => buildExperimentCliCommand(config), [config]);

  const bundleAudit = useMemo(
    () =>
      validateArtifactBundle(
        cases,
        evalData,
        evalSource,
        evalFilename,
        importedBundle,
        expectedSha,
      ),
    [cases, evalData, evalSource, evalFilename, importedBundle, expectedSha],
  );

  const releaseSummary = useMemo(
    () =>
      computeExperimentReleaseStatus({
        cases,
        evalData,
        evalSource,
        evalFilename,
        config,
        bundle: importedBundle,
        automationStatus,
        isVerifyingHf,
      }),
    [cases, evalData, evalSource, evalFilename, config, importedBundle, automationStatus, isVerifyingHf],
  );

  const copyText = (id: string, value: string) => {
    if (!navigator.clipboard) return;
    navigator.clipboard
      .writeText(value)
      .then(() => {
        setCopiedId(id);
        setTimeout(() => setCopiedId(null), 1800);
      })
      .catch(() => undefined);
  };

  const handleDownloadConfiguredNotebook = () => {
    if (!configValidation.valid) return;
    const nb = buildConfiguredKaggleNotebook(config, expectedSha);
    downloadTextFile(
      JSON.stringify(nb, null, 2),
      'kaggle_gpu_eval.ipynb',
      'application/x-ipynb+json;charset=utf-8',
    );
  };

  const handleDownloadConfigJson = () => {
    if (!configValidation.valid) return;
    const manifest = buildExperimentConfigManifest(config, expectedSha, cases.length);
    downloadTextFile(
      JSON.stringify(manifest, null, 2),
      'experiment_config.json',
      'application/json;charset=utf-8',
    );
  };

  const handleDownloadReport = () => {
    const md = generateFullResearchReportMarkdown({
      cases,
      evalData,
      evalSource,
      evalFilename,
    });
    downloadTextFile(md, 'indicagent_shield_report.md', 'text/markdown;charset=utf-8');
  };

  const handleAdapterSourceChange = (source: AdapterSourceKind) => {
    onConfigChange({
      ...config,
      adapterSource: source,
      adapterRef: getDefaultAdapterRef(source),
    });
  };

  const handleHardwareChange = (hardware: ExperimentConfig['targetHardware']) => {
    const loadIn4bit = hardware === 'cpu_fallback' ? false : config.loadIn4bit;
    onConfigChange({
      ...config,
      targetHardware: hardware,
      loadIn4bit,
      batchSize: getRecommendedBatchSize(hardware, loadIn4bit),
    });
  };

  const hfSyncCommand = `export HF_TOKEN="<your_write_scoped_hf_token>"\npython3 sync_hf_readme.py --dry_run\npython3 sync_hf_readme.py`;

  return (
    <article
      data-testid="experiment-workspace-panel"
      className="lab-panel rounded-xl p-4 sm:p-5 space-y-6"
    >
      {/* HEADER */}
      <div className="flex flex-wrap items-start justify-between gap-3 pb-4 border-b border-slate-800/90">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-white">
              Experiment Workspace &amp; Release Automation
            </h2>
          </div>
          <p className="text-xs text-slate-400 max-w-3xl">
            Configure reproducible GPU evaluation packages, inspect real-time release status across
            benchmark integrity, Kaggle CUDA execution, 5-artifact validation, and Hugging Face
            documentation synchronization—with zero fabricated runs.
          </p>
        </div>

        <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-300 shrink-0">
          <span>
            Completed: <strong className="text-white">{releaseSummary.completedCount}</strong>/
            {releaseSummary.totalCount}
          </span>
          <span aria-hidden="true" className="text-slate-600">
            ·
          </span>
          <span className="text-slate-400">
            SHA {expectedSha.slice(0, 10)}
          </span>
        </div>
      </div>

      {/* SECTION 1: CENTRAL EXPERIMENT RELEASE STATUS PANEL (TASK 7) */}
      <section aria-label="Experiment Release Status" className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ClipboardCheck className="w-4 h-4 text-[#10B981]" aria-hidden="true" />
            <h3 className="text-xs font-semibold text-white">
              Central Experiment Release Status
            </h3>
          </div>
          <span className="text-[11px] font-mono text-slate-400">
            Truthful status gate · never marks code-only readiness as COMPLETED
          </span>
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-800/90 bg-[#080D18]">
          <table
            data-testid="central-release-status-table"
            className="w-full min-w-[700px] text-xs text-left border-collapse"
          >
            <thead>
              <tr className="border-b border-slate-800 text-[11px] font-mono text-slate-400">
                <th className="py-2 px-3 font-medium w-52">Release Gate</th>
                <th className="py-2 px-3 font-medium w-44">Status</th>
                <th className="py-2 px-3 font-medium">Verified Evidence &amp; Next Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/75">
              {releaseSummary.rows.map((row) => (
                <tr key={row.id} data-testid={`release-status-${row.id}`}>
                  <td className="py-2.5 px-3 font-medium text-slate-100 whitespace-nowrap">
                    {row.label}
                  </td>
                  <td className="py-2.5 px-3 font-mono text-[11px] font-semibold whitespace-nowrap">
                    <span className={getStatusTextClass(row.status)}>{row.status}</span>
                  </td>
                  <td className="py-2.5 px-3 text-slate-300">
                    <span>{row.detail}</span>
                    {row.actionHint && (
                      <span className="block mt-0.5 text-[11px] text-amber-300/90 font-mono">
                        Next: {row.actionHint}
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* SECTION 2: HONEST 5-STAGE WORKFLOW BAR (TASK 3) */}
      <section aria-label="Kaggle GPU Evaluation Workflow" className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-white">
            Honest External GPU Evaluation Workflow
          </h3>
          <span className="text-[11px] font-mono text-slate-400">
            Browser does not execute PyTorch CUDA weights · external Kaggle GPU T4 required
          </span>
        </div>

        <ol className="grid grid-cols-1 md:grid-cols-5 gap-2">
          {releaseSummary.workflowSteps.map((step, index) => (
            <li
              key={step.id}
              data-testid={`workflow-step-${step.id}`}
              className="rounded-lg bg-[#080D18] border border-slate-800/90 p-3 flex flex-col justify-between gap-1.5"
            >
              <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                <span className="text-slate-400">0{index + 1}</span>
                <span className={`font-semibold ${getStatusTextClass(step.status)}`}>
                  {step.status}
                </span>
              </div>
              <div className="text-xs font-semibold text-white flex items-center gap-1">
                <span>{step.label}</span>
                {index < releaseSummary.workflowSteps.length - 1 && (
                  <ArrowRight className="w-3 h-3 text-slate-600 hidden md:inline shrink-0" aria-hidden="true" />
                )}
              </div>
              <p className="text-[11px] text-slate-400 leading-relaxed">{step.detail}</p>
            </li>
          ))}
        </ol>
      </section>

      {/* SECTION 3: EXPERIMENT CONFIGURATOR & KAGGLE EXECUTION BRIDGE (TASKS 2 & 3) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 pt-2 border-t border-slate-800/80">
        {/* Left: Automated Experiment Configurator */}
        <section
          aria-label="Experiment Configuration"
          className="lg:col-span-6 rounded-lg bg-[#080D18] border border-slate-800/90 p-4 space-y-4"
        >
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-xs font-semibold text-white">
              1. Experiment Configuration &amp; Integrity Validator
            </h3>
            <span className="text-[11px] font-mono text-slate-400">
              {cases.length}/100 cases locked
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div className="sm:col-span-2">
              <label htmlFor="exp-base-model" className="block text-[11px] text-slate-400 mb-1">
                Base Model
              </label>
              <input
                id="exp-base-model"
                type="text"
                value={config.baseModel}
                onChange={(e) => onConfigChange({ ...config, baseModel: e.target.value })}
                className="w-full rounded-md bg-[#111827] border border-slate-700/80 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#22D3EE]"
              />
            </div>

            <div>
              <label htmlFor="exp-adapter-source" className="block text-[11px] text-slate-400 mb-1">
                Adapter Source
              </label>
              <select
                id="exp-adapter-source"
                value={config.adapterSource}
                onChange={(e) => handleAdapterSourceChange(e.target.value as AdapterSourceKind)}
                className="w-full rounded-md bg-[#111827] border border-slate-700/80 px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#22D3EE] cursor-pointer"
              >
                <option value="kaggle">Kaggle Models (Canonical Handle)</option>
                <option value="huggingface">Hugging Face Hub (Live PEFT Repo)</option>
                <option value="local">Local Adapter Directory</option>
              </select>
            </div>

            <div>
              <label htmlFor="exp-hardware" className="block text-[11px] text-slate-400 mb-1">
                Target Hardware Profile
              </label>
              <select
                id="exp-hardware"
                value={config.targetHardware}
                onChange={(e) =>
                  handleHardwareChange(e.target.value as ExperimentConfig['targetHardware'])
                }
                className="w-full rounded-md bg-[#111827] border border-slate-700/80 px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#22D3EE] cursor-pointer"
              >
                <option value="kaggle_t4_15gb">Kaggle GPU T4 (15 GB VRAM)</option>
                <option value="colab_t4_15gb">Google Colab T4 (15 GB VRAM)</option>
                <option value="gpu_24gb_plus">24 GB+ GPU (A10 / L4 / A100)</option>
                <option value="cpu_fallback">CPU Only (No GPU Provenance)</option>
              </select>
            </div>

            <div className="sm:col-span-2">
              <label htmlFor="exp-adapter-ref" className="block text-[11px] text-slate-400 mb-1">
                Fine-Tuned Adapter Reference
              </label>
              <input
                id="exp-adapter-ref"
                type="text"
                value={config.adapterRef}
                onChange={(e) => onConfigChange({ ...config, adapterRef: e.target.value })}
                className="w-full rounded-md bg-[#111827] border border-slate-700/80 px-2.5 py-1.5 font-mono text-xs text-[#22D3EE] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#22D3EE]"
              />
            </div>

            <div>
              <label htmlFor="exp-dataset" className="block text-[11px] text-slate-400 mb-1">
                Benchmark Dataset
              </label>
              <input
                id="exp-dataset"
                type="text"
                value={config.datasetFile}
                readOnly
                className="w-full rounded-md bg-[#0B1220] border border-slate-800 px-2.5 py-1.5 font-mono text-xs text-slate-300"
              />
            </div>

            <div>
              <label htmlFor="exp-seed" className="block text-[11px] text-slate-400 mb-1">
                Deterministic Seed
              </label>
              <input
                id="exp-seed"
                type="number"
                min={0}
                max={999999}
                value={config.seed}
                onChange={(e) =>
                  onConfigChange({ ...config, seed: Number.parseInt(e.target.value, 10) || 0 })
                }
                className="w-full rounded-md bg-[#111827] border border-slate-700/80 px-2.5 py-1.5 font-mono tabular-nums text-xs text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#22D3EE]"
              />
            </div>

            <div>
              <label htmlFor="exp-batch-size" className="block text-[11px] text-slate-400 mb-1">
                Safe Batch Size (Recommended: {configValidation.recommendedBatchSize})
              </label>
              <select
                id="exp-batch-size"
                value={config.batchSize}
                onChange={(e) =>
                  onConfigChange({ ...config, batchSize: Number.parseInt(e.target.value, 10) })
                }
                className="w-full rounded-md bg-[#111827] border border-slate-700/80 px-2.5 py-1.5 font-mono tabular-nums text-xs text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#22D3EE] cursor-pointer"
              >
                <option value={1}>1 (Minimum VRAM)</option>
                <option value={2}>2 (Ultra-Safe)</option>
                <option value={4}>4 (FP16 T4 Safe)</option>
                <option value={8}>8 (4-bit T4 Recommended)</option>
                <option value={16}>16 (24 GB+ VRAM)</option>
              </select>
            </div>

            <div className="flex items-end pb-1">
              <label className="inline-flex items-center gap-2 text-xs text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={config.loadIn4bit}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    onConfigChange({
                      ...config,
                      loadIn4bit: checked,
                      batchSize: getRecommendedBatchSize(config.targetHardware, checked),
                    });
                  }}
                  className="accent-[#22D3EE] cursor-pointer"
                />
                <span>Enable 4-bit NF4 quantization (--load_in_4bit)</span>
              </label>
            </div>
          </div>

          {/* Validation Output */}
          {configValidation.errors.length > 0 && (
            <div
              role="alert"
              className="rounded-md bg-rose-950/50 border border-rose-500/40 p-2.5 space-y-1 text-[11px] text-rose-200"
            >
              {configValidation.errors.map((err) => (
                <div key={err} className="flex items-start gap-1.5">
                  <XCircle className="w-3.5 h-3.5 text-[#F43F5E] shrink-0 mt-0.5" />
                  <span>{err}</span>
                </div>
              ))}
            </div>
          )}

          {configValidation.warnings.length > 0 && (
            <div className="rounded-md bg-amber-950/40 border border-amber-500/35 p-2.5 space-y-1 text-[11px] text-amber-200">
              {configValidation.warnings.map((warn) => (
                <div key={warn} className="flex items-start gap-1.5">
                  <AlertTriangle className="w-3.5 h-3.5 text-[#F59E0B] shrink-0 mt-0.5" />
                  <span>{warn}</span>
                </div>
              ))}
            </div>
          )}

          {configValidation.valid && configValidation.warnings.length === 0 && (
            <div className="flex items-center gap-2 text-[11px] font-mono text-[#10B981]">
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
              <span>
                Configuration valid · Benchmark SHA-256 verified ({expectedSha.slice(0, 16)}…)
              </span>
            </div>
          )}

          {/* Downloadable Execution Package */}
          <div className="pt-2 border-t border-slate-800/80 space-y-2">
            <div className="text-[11px] font-medium text-slate-300">
              Download Ready-to-Run Kaggle Execution Package
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                data-testid="download-configured-notebook-btn"
                disabled={!configValidation.valid}
                onClick={handleDownloadConfiguredNotebook}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold bg-[#22D3EE] text-[#080D18] hover:bg-cyan-300 disabled:opacity-40 cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download Kaggle Notebook (.ipynb)</span>
              </button>
              <button
                type="button"
                data-testid="download-experiment-config-btn"
                disabled={!configValidation.valid}
                onClick={handleDownloadConfigJson}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#111827] border border-slate-700 text-slate-200 hover:border-slate-500 hover:text-white disabled:opacity-40 cursor-pointer whitespace-nowrap"
              >
                <FileJson className="w-3.5 h-3.5 text-[#A78BFA]" />
                <span>experiment_config.json</span>
              </button>
              <a
                href="/api/download/eval-script"
                download="evaluate_indicagent.py"
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#111827] border border-slate-700 text-slate-200 hover:border-slate-500 hover:text-white whitespace-nowrap"
              >
                <FileCode2 className="w-3.5 h-3.5 text-[#10B981]" />
                <span>evaluate_indicagent.py</span>
              </a>
              <a
                href="/api/download/jsonl"
                download="indicagent_bench.jsonl"
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#111827] border border-slate-700 text-slate-200 hover:border-slate-500 hover:text-white whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5 text-slate-400" />
                <span>indicagent_bench.jsonl</span>
              </a>
            </div>
          </div>
        </section>

        {/* Right: Kaggle Execution Bridge + Artifact Import */}
        <section
          aria-label="Kaggle Execution Bridge and Artifact Import"
          className="lg:col-span-6 rounded-lg bg-[#080D18] border border-slate-800/90 p-4 flex flex-col justify-between gap-4"
        >
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold text-white">
                2. Kaggle GPU Bridge &amp; 5-Artifact Importer
              </h3>
              <div className="flex items-center gap-2">
                <a
                  href="https://www.kaggle.com/code"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 text-[11px] font-mono text-[#22D3EE] hover:underline whitespace-nowrap"
                >
                  <span>Open Kaggle</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
                <span aria-hidden="true" className="text-slate-700">
                  ·
                </span>
                <a
                  href={KAGGLE_MODEL_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 text-[11px] font-mono text-slate-400 hover:text-white whitespace-nowrap"
                >
                  <span>Kaggle Model</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
              </div>
            </div>

            <div className="rounded-md bg-[#111827] border border-slate-800 p-3 space-y-1.5 text-[11px] text-slate-300">
              <div className="font-semibold text-slate-100">Required Kaggle Notebook Settings</div>
              <div className="font-mono text-slate-300">
                Accelerator: <span className="text-[#22D3EE]">GPU T4 x2</span> (or P100) · Internet:{' '}
                <span className="text-[#10B981]">On</span> · Persistence: Files Only
              </div>
              <p className="text-slate-400">
                Upload the downloaded <span className="font-mono text-slate-200">kaggle_gpu_eval.ipynb</span>,{' '}
                <span className="font-mono text-slate-200">evaluate_indicagent.py</span>, and{' '}
                <span className="font-mono text-slate-200">indicagent_bench.jsonl</span>, then click{' '}
                <strong className="text-slate-200">Run All</strong>. No script edits required.
              </p>
            </div>

            {/* Generated CLI Preview */}
            <div className="relative">
              <pre className="rounded-md bg-[#0B1220] border border-slate-800 p-2.5 pr-16 text-[10px] font-mono text-cyan-100/90 overflow-x-auto max-h-36">
                {cliCommand}
              </pre>
              <button
                type="button"
                onClick={() => copyText('exp-cli', cliCommand)}
                className="absolute top-2 right-2 inline-flex items-center gap-1 px-2 py-1 rounded text-[10px] font-mono bg-[#111827] border border-slate-700 text-slate-300 hover:text-white cursor-pointer"
              >
                {copiedId === 'exp-cli' ? (
                  <>
                    <Check className="w-3 h-3 text-[#10B981]" />
                    <span className="text-[#10B981]">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Direct 5-Artifact Bundle Upload Box */}
          <div className="rounded-lg bg-[#0B1220] border border-slate-700/80 p-3.5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-xs font-semibold text-white">
                  Import Completed Kaggle Artifacts (Up to 5 Files Together)
                </div>
                <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                  Loaded: {bundleAudit.loadedArtifactCount}/5 · Provenance:{' '}
                  <span
                    className={
                      bundleAudit.baseAudit.isActualGpuEvaluation
                        ? 'text-[#10B981] font-semibold'
                        : 'text-amber-300'
                    }
                  >
                    {bundleAudit.baseAudit.provenanceLabel}
                  </span>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept=".zip,application/zip,application/x-zip-compressed,.json,.md,.jsonl,.txt,.png,.jpg,.jpeg"
                  data-testid="workspace-bundle-upload"
                  onChange={(e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      onUploadArtifacts(e.target.files);
                    }
                    e.target.value = '';
                  }}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold bg-[#10B981] text-[#080D18] hover:bg-emerald-400 cursor-pointer whitespace-nowrap"
                >
                  <Upload className="w-3.5 h-3.5" />
                  <span>Import .zip / Artifacts</span>
                </button>
                <button
                  type="button"
                  onClick={onOpenResults}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#111827] border border-slate-700 text-slate-200 hover:text-white cursor-pointer whitespace-nowrap"
                >
                  <span>Inspect Diffs</span>
                </button>
                <button
                  type="button"
                  onClick={handleDownloadReport}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#111827] border border-cyan-500/35 text-cyan-200 hover:text-white cursor-pointer whitespace-nowrap"
                >
                  <FileText className="w-3.5 h-3.5 text-[#22D3EE]" />
                  <span>Report (.md)</span>
                </button>
              </div>
            </div>

            {/* Compact 5-Artifact Checklist */}
            <div className="grid grid-cols-1 sm:grid-cols-5 gap-1.5 text-[10px] font-mono">
              {[
                {
                  key: 'predictions',
                  label: 'eval_predictions.json',
                  ok: Boolean(
                    importedBundle.predictionsFilename ||
                      (evalSource !== 'sample' && !evalData?.metadata.is_sample_preview),
                  ),
                },
                {
                  key: 'metadata',
                  label: 'eval_metadata.json',
                  ok: Boolean(importedBundle.metadata?.valid),
                },
                {
                  key: 'summary',
                  label: 'eval_summary.md',
                  ok: Boolean(importedBundle.summary?.valid),
                },
                {
                  key: 'logs',
                  label: 'eval_logs.jsonl',
                  ok: Boolean(importedBundle.logs?.valid),
                },
                {
                  key: 'chart',
                  label: 'comparison.png',
                  ok: Boolean(importedBundle.chart?.valid),
                },
              ].map((slot) => (
                <div
                  key={slot.key}
                  className={`rounded px-2 py-1.5 border truncate ${
                    slot.ok
                      ? 'bg-emerald-950/35 border-emerald-500/40 text-emerald-300'
                      : 'bg-[#111827] border-slate-800 text-slate-400'
                  }`}
                  title={slot.label}
                >
                  {slot.ok ? '✓ ' : '· '}
                  {slot.label}
                </div>
              ))}
            </div>

            {evalError && (
              <div
                role="alert"
                className="text-[11px] text-rose-300 font-mono bg-rose-950/40 border border-rose-500/40 rounded px-2.5 py-1.5"
              >
                {evalError}
              </div>
            )}
          </div>
        </section>
      </div>

      {/* SECTION 4: HUGGING FACE PUBLICATION WORKFLOW (TASK 6) */}
      <section
        aria-label="Hugging Face Publication Workflow"
        data-testid="hf-publication-workflow"
        className="rounded-lg bg-[#080D18] border border-slate-800/90 p-4 space-y-4"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-[#A78BFA]" aria-hidden="true" />
              <h3 className="text-xs font-semibold text-white">
                3. Hugging Face Documentation Publication Workflow
              </h3>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              Publishes ONLY <span className="font-mono text-slate-200">README.md</span> from{' '}
              <span className="font-mono text-slate-200">HF_MODEL_DATASET_CARD.md</span> to{' '}
              <a
                href={HF_MODEL_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="font-mono text-[#22D3EE] hover:underline"
              >
                {HF_MODEL_REPO}
              </a>{' '}
              without modifying adapter weights.
            </p>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <button
              type="button"
              data-testid="verify-remote-hf-btn"
              onClick={onVerifyRemoteHf}
              disabled={isVerifyingHf}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold bg-[#111827] border border-cyan-500/45 text-[#22D3EE] hover:border-[#22D3EE] hover:text-white disabled:opacity-50 cursor-pointer whitespace-nowrap"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isVerifyingHf ? 'animate-spin' : ''}`} />
              <span>{isVerifyingHf ? 'Verifying Live HF…' : 'Verify Remote HF README'}</span>
            </button>
            <a
              href="/api/download/sync-hf-script"
              download="sync_hf_readme.py"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#111827] border border-slate-700 text-slate-200 hover:text-white whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              <span>sync_hf_readme.py</span>
            </a>
            <a
              href="/api/download/hf-card"
              download="HF_MODEL_DATASET_CARD.md"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#111827] border border-slate-700 text-slate-200 hover:text-white whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              <span>HF Card (.md)</span>
            </a>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 text-xs">
          {/* Verification Status Matrix */}
          <div className="lg:col-span-6 rounded-md bg-[#111827] border border-slate-800 p-3 space-y-2">
            <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
              <span className="text-slate-400">Local Card Validation</span>
              <span
                className={
                  automationStatus?.localHfCard.valid ? 'text-[#10B981] font-semibold' : 'text-[#F59E0B]'
                }
              >
                {automationStatus
                  ? automationStatus.localHfCard.valid
                    ? `VALID (${automationStatus.localHfCard.sizeBytes.toLocaleString()} bytes)`
                    : 'MISSING REQUIRED TOKENS'
                  : 'Checking…'}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
              <span className="text-slate-400">Remote Adapter Weights</span>
              <span
                className={
                  automationStatus?.remoteHf.adapterFilesPresent
                    ? 'text-[#10B981] font-semibold'
                    : 'text-slate-400'
                }
              >
                {automationStatus?.remoteHf.adapterFilesPresent
                  ? `VERIFIED (r=${automationStatus.remoteHf.loraRank ?? 48}, α=${automationStatus.remoteHf.loraAlpha ?? 96})`
                  : automationStatus?.remoteHf.error ?? 'Pending check'}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
              <span className="text-slate-400">Remote README.md Sync</span>
              <span
                data-testid="hf-remote-readme-status"
                className={
                  automationStatus?.remoteHf.readmeSynced
                    ? 'text-[#10B981] font-semibold'
                    : 'text-[#F59E0B] font-semibold'
                }
              >
                {automationStatus?.remoteHf.readmeSynced
                  ? `COMPLETED (${automationStatus.remoteHf.readmeBytes?.toLocaleString() ?? '?'} bytes)`
                  : 'NEEDS USER ACTION (AutoScientist default README active)'}
              </span>
            </div>

            <div className="pt-2 border-t border-slate-800 flex items-start gap-2 text-[11px] text-slate-400">
              <Lock className="w-3.5 h-3.5 text-slate-400 shrink-0 mt-0.5" aria-hidden="true" />
              <span>
                Security policy: Write-scoped <span className="font-mono text-slate-200">HF_TOKEN</span> is
                never collected in the browser, localStorage, logs, or committed files. Run{' '}
                <span className="font-mono text-slate-200">sync_hf_readme.py</span> in your local shell or
                via Kaggle Secrets, then click <strong className="text-slate-200">Verify Remote HF README</strong>.
              </span>
            </div>
          </div>

          {/* Copyable Sync Command */}
          <div className="lg:col-span-6 rounded-md bg-[#111827] border border-slate-800 p-3 flex flex-col justify-between gap-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-slate-200">
                One-Command Manual Publication &amp; Post-Publish Verification
              </span>
              <button
                type="button"
                onClick={() => copyText('hf-sync-cmd', hfSyncCommand)}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono bg-[#080D18] border border-slate-700 text-slate-300 hover:text-white cursor-pointer"
              >
                {copiedId === 'hf-sync-cmd' ? (
                  <>
                    <Check className="w-3 h-3 text-[#10B981]" />
                    <span className="text-[#10B981]">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>
            <pre className="rounded bg-[#080D18] border border-slate-800 p-2.5 text-[11px] font-mono text-emerald-200/90 overflow-x-auto">
              {hfSyncCommand}
            </pre>
            <p className="text-[11px] text-slate-400">
              Step 1 runs <span className="font-mono text-slate-300">--dry_run</span> to verify local card
              + remote weights; Step 2 uploads only <span className="font-mono text-slate-300">README.md</span>{' '}
              and verifies HTTP 200. Alternatively, add <span className="font-mono text-slate-300">HF_TOKEN</span>{' '}
              in Kaggle Secrets and Cell 6 of <span className="font-mono text-slate-300">kaggle_gpu_eval.ipynb</span>{' '}
              will sync it automatically during your GPU run.
            </p>
          </div>
        </div>
      </section>
    </article>
  );
}
