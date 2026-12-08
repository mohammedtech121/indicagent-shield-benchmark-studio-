import { useMemo, useState } from 'react';
import {
  BookOpenCheck,
  Check,
  Copy,
  Cpu,
  Database,
  ExternalLink,
  Package,
  Terminal,
} from 'lucide-react';
import type {
  BenchmarkCase,
  EvalPredictionsPayload,
  ImportedArtifactBundle,
} from '../types/benchmark';
import { getReproducibilityConfig } from '../utils/researchIntelligence';
import { describeEvalDataSource, type EvalDataSourceKind } from '../utils/evalResults';
import {
  CANONICAL_DATASET_SHA256,
  EMPTY_IMPORTED_BUNDLE,
  validateArtifactBundle,
} from '../utils/studioAutomation';

interface ReproducibilityCentrePanelProps {
  cases: BenchmarkCase[];
  evalData?: EvalPredictionsPayload | null;
  evalSource?: EvalDataSourceKind;
  evalFilename?: string;
  importedBundle?: ImportedArtifactBundle;
  expectedDatasetSha256?: string;
}

export function ReproducibilityCentrePanel({
  cases,
  evalData = null,
  evalSource = 'sample',
  evalFilename = 'eval_predictions.sample.json',
  importedBundle = EMPTY_IMPORTED_BUNDLE,
  expectedDatasetSha256 = CANONICAL_DATASET_SHA256,
}: ReproducibilityCentrePanelProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const config = useMemo(() => getReproducibilityConfig(cases), [cases]);
  const provenance = useMemo(
    () => describeEvalDataSource(cases, evalData, evalSource, evalFilename),
    [cases, evalData, evalSource, evalFilename],
  );
  const bundleAudit = useMemo(
    () =>
      validateArtifactBundle(
        cases,
        evalData,
        evalSource,
        evalFilename,
        importedBundle,
        expectedDatasetSha256,
      ),
    [cases, evalData, evalSource, evalFilename, importedBundle, expectedDatasetSha256],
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

  return (
    <article
      data-testid="reproducibility-centre-panel"
      className="lab-panel rounded-xl p-4 sm:p-5 space-y-5"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <BookOpenCheck className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-white">
              Reproducibility &amp; Release Centre
            </h2>
            <span className="px-2 py-0.5 rounded text-[11px] font-mono bg-cyan-500/12 border border-cyan-500/35 text-[#22D3EE]">
              Verified CLI Flags &amp; Configs
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Auditable model weights, LoRA training metadata, held-out benchmark configuration,
            execution environment requirements, and exact copyable reproduction commands.
          </p>
        </div>
      </div>

      {/* Active Evaluation Provenance Sync Banner */}
      <div
        data-testid="repro-active-eval-sync"
        className="rounded-lg bg-[#080D18] border border-slate-800/90 px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs font-mono"
      >
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-slate-400">Active Run:</span>
          <span
            className={
              provenance.isActualGpuEvaluation
                ? 'text-[#10B981] font-semibold'
                : provenance.kind === 'actual'
                  ? 'text-[#22D3EE] font-semibold'
                  : 'text-[#F59E0B]'
            }
          >
            {provenance.badgeLabel}
          </span>
          <span aria-hidden="true" className="text-slate-600">
            ·
          </span>
          <span className="text-slate-300">
            Seed {evalData?.metadata.seed ?? 42} · Batch {evalData?.metadata.batch_size ?? 8}
          </span>
          {bundleAudit.gpuName && (
            <>
              <span aria-hidden="true" className="text-slate-600">
                ·
              </span>
              <span className="text-emerald-300">{bundleAudit.gpuName}</span>
            </>
          )}
        </div>
        <div className="text-slate-400">
          Artifacts: {bundleAudit.loadedArtifactCount}/5 · SHA{' '}
          {(bundleAudit.baseAudit.datasetSha256 ?? expectedDatasetSha256).slice(0, 10)}
          {bundleAudit.datasetSha256Matches === true ? ' ✓' : ''}
        </div>
      </div>

      {/* Top Grid: A. Model Info | B. Model Hosting */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* A. Model & LoRA Configuration */}
        <div className="rounded-lg bg-[#080D18] border border-slate-800/90 p-4 space-y-3">
          <div className="flex items-center gap-2">
            <Package className="w-4 h-4 text-[#A78BFA]" aria-hidden="true" />
            <h3 className="text-xs font-semibold text-white">
              Model &amp; LoRA Training Configuration
            </h3>
          </div>

          <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">Base Model</dt>
              <dd className="font-mono text-slate-100 mt-0.5">{config.modelInfo.baseModel}</dd>
            </div>
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">Fine-Tuned Model</dt>
              <dd className="font-mono text-[#22D3EE] mt-0.5">{config.modelInfo.fineTunedModel}</dd>
            </div>
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">LoRA Rank (r)</dt>
              <dd className="font-mono text-white font-semibold mt-0.5">
                {config.modelInfo.loraRank}
              </dd>
            </div>
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">LoRA Alpha (α)</dt>
              <dd className="font-mono text-white font-semibold mt-0.5">
                {config.modelInfo.loraAlpha}
              </dd>
            </div>
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">Training Epochs</dt>
              <dd className="font-mono text-white font-semibold mt-0.5">
                {config.modelInfo.trainingEpochs}
              </dd>
            </div>
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">LR / Scheduler</dt>
              <dd className="font-mono text-slate-200 mt-0.5">
                {config.modelInfo.learningRate} ({config.modelInfo.lrScheduler})
              </dd>
            </div>
          </dl>

          <p className="text-[11px] text-slate-400 pt-2 border-t border-slate-800/80">
            {config.modelInfo.configSourceNote}
          </p>
        </div>

        {/* B. Model Hosting (Kaggle Models & Published Hugging Face Hub) */}
        <div className="rounded-lg bg-[#080D18] border border-slate-800/90 p-4 space-y-3">
          <div className="flex items-center gap-2">
            <ExternalLink className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
            <h3 className="text-xs font-semibold text-white">Model Checkpoint Hosting</h3>
          </div>

          {/* Kaggle Handle */}
          <div className="rounded-md bg-[#111827] border border-emerald-500/30 p-3 space-y-1.5">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span className="text-[11px] font-semibold text-white">Kaggle Models</span>
              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-emerald-500/15 border border-emerald-500/40 text-[#10B981]">
                {config.hosting.kaggleStatus}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <code
                data-testid="repro-kaggle-handle"
                className="text-[11px] font-mono text-[#22D3EE] break-all"
              >
                {config.hosting.kaggleHandle}
              </code>
              <button
                type="button"
                onClick={() => copyText('kaggle-handle', config.hosting.kaggleHandle)}
                className="inline-flex items-center gap-1 px-2 py-1 rounded text-[10px] font-mono bg-[#080D18] border border-slate-700 text-slate-300 hover:text-white shrink-0 cursor-pointer"
              >
                {copiedId === 'kaggle-handle' ? (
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
            <a
              href={config.hosting.kaggleUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-[10px] font-mono text-slate-400 hover:text-[#22D3EE] transition-colors break-all"
            >
              <span>{config.hosting.kaggleUrl}</span>
              <ExternalLink className="w-3 h-3 shrink-0" />
            </a>
          </div>

          {/* Published Hugging Face Release */}
          <div className="rounded-md bg-[#111827] border border-cyan-500/35 p-3 space-y-1.5">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span className="text-[11px] font-semibold text-white">Hugging Face Hub</span>
              <span
                data-testid="repro-hf-status"
                className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-emerald-500/15 border border-emerald-500/40 text-[#10B981]"
              >
                {config.hosting.hfStatus}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <code
                data-testid="repro-hf-handle"
                className="text-[11px] font-mono text-[#22D3EE] break-all"
              >
                {config.hosting.hfHandle}
              </code>
              <button
                type="button"
                onClick={() => copyText('hf-handle', config.hosting.hfHandle)}
                className="inline-flex items-center gap-1 px-2 py-1 rounded text-[10px] font-mono bg-[#080D18] border border-slate-700 text-slate-300 hover:text-white shrink-0 cursor-pointer"
              >
                {copiedId === 'hf-handle' ? (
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
            <a
              data-testid="repro-hf-url"
              href={config.hosting.hfUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-[10px] font-mono text-slate-400 hover:text-[#22D3EE] transition-colors break-all"
            >
              <span>{config.hosting.hfUrl}</span>
              <ExternalLink className="w-3 h-3 shrink-0" />
            </a>
            <p className="text-[11px] text-slate-400 pt-0.5">{config.hosting.hfNote}</p>
          </div>
        </div>
      </div>

      {/* Middle Grid: C. Benchmark Config | D. Execution Environment */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* C. Benchmark Configuration */}
        <div className="rounded-lg bg-[#080D18] border border-slate-800/90 p-4 space-y-2.5">
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-[#10B981]" aria-hidden="true" />
            <h3 className="text-xs font-semibold text-white">Benchmark Configuration</h3>
          </div>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">Dataset File</dt>
              <dd className="font-mono text-slate-100 mt-0.5">
                {config.benchmarkConfig.datasetFile}
              </dd>
            </div>
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">Total Cases</dt>
              <dd className="font-mono text-white font-semibold mt-0.5">
                {config.benchmarkConfig.totalCases} ({config.benchmarkConfig.languagesCount} langs ×{' '}
                {config.benchmarkConfig.policiesCount} policies)
              </dd>
            </div>
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">Dataset Split</dt>
              <dd className="text-slate-200 mt-0.5">{config.benchmarkConfig.split}</dd>
            </div>
            <div>
              <dt className="text-[10px] font-mono uppercase text-slate-500">Scripts</dt>
              <dd className="font-mono text-[#22D3EE] mt-0.5">
                {config.benchmarkConfig.evalScript}, {config.benchmarkConfig.auditScript}
              </dd>
            </div>
          </dl>
        </div>

        {/* D. Execution Environment */}
        <div className="rounded-lg bg-[#080D18] border border-slate-800/90 p-4 space-y-2.5">
          <div className="flex items-center gap-2">
            <Cpu className="w-4 h-4 text-[#F59E0B]" aria-hidden="true" />
            <h3 className="text-xs font-semibold text-white">
              Execution Environment (GPU &amp; CPU Fallback)
            </h3>
          </div>
          <div className="space-y-1.5 text-[11px] text-slate-300 leading-relaxed">
            <div>
              <strong className="text-slate-100">Runtime:</strong>{' '}
              {config.executionEnvironment.pythonRequirement}
            </div>
            <div>
              <strong className="text-slate-100">GPU Path:</strong>{' '}
              {config.executionEnvironment.gpuNote}
            </div>
            <div>
              <strong className="text-slate-100">CPU Fallback:</strong>{' '}
              {config.executionEnvironment.cpuFallbackNote}
            </div>
            <div className="text-amber-200/90">
              <strong>Browser Boundary:</strong> {config.executionEnvironment.browserBoundaryNote}
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5 pt-1">
            {config.executionEnvironment.dependencies.map((dep) => (
              <span
                key={dep}
                className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[#111827] border border-slate-800 text-slate-300"
              >
                {dep}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* E. Copyable Reproduction Commands */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-white flex items-center gap-1.5">
            <Terminal className="w-3.5 h-3.5 text-[#22D3EE]" />
            <span>Verified Reproduction Commands</span>
          </h3>
          <span className="text-[10px] font-mono text-slate-400">
            All flags audited directly against evaluate_indicagent.py --help &amp; verify_repo.py
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          {config.commands.map((cmd) => (
            <div
              key={cmd.id}
              data-testid={`repro-cmd-${cmd.id}`}
              className="rounded-lg bg-[#080D18] border border-slate-800/90 p-3.5 flex flex-col justify-between gap-2.5"
            >
              <div className="space-y-1.5">
                <div className="flex items-start justify-between gap-2">
                  <div className="text-xs font-semibold text-white">{cmd.title}</div>
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border shrink-0 ${
                      cmd.environment.startsWith('GPU')
                        ? 'bg-cyan-500/12 border-cyan-500/35 text-[#22D3EE]'
                        : cmd.environment.startsWith('CPU')
                          ? 'bg-emerald-500/12 border-emerald-500/35 text-[#10B981]'
                          : 'bg-violet-500/12 border-violet-500/35 text-[#A78BFA]'
                    }`}
                  >
                    {cmd.environment}
                  </span>
                </div>
                <p className="text-[11px] text-slate-400">{cmd.description}</p>
              </div>

              <div className="relative">
                <pre className="rounded-md bg-[#111827] border border-slate-800 p-2.5 pr-16 text-[11px] font-mono text-cyan-100/90 overflow-x-auto">
                  {cmd.command}
                </pre>
                <button
                  type="button"
                  data-testid={`copy-${cmd.id}`}
                  onClick={() => copyText(cmd.id, cmd.command)}
                  className="absolute top-2 right-2 inline-flex items-center gap-1 px-2 py-1 rounded text-[10px] font-mono bg-[#080D18] border border-slate-700 text-slate-300 hover:text-white hover:border-[#22D3EE]/60 transition-colors cursor-pointer"
                >
                  {copiedId === cmd.id ? (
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
          ))}
        </div>
      </div>
    </article>
  );
}
