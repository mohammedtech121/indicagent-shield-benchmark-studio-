import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  Download,
  FileText,
  RotateCcw,
  Upload,
  XCircle,
} from 'lucide-react';
import type {
  BenchmarkCase,
  BenchmarkCategory,
  BenchmarkLanguage,
  EvalPredictionsPayload,
  ImportedArtifactBundle,
} from '../types/benchmark';
import {
  BENCHMARK_CATEGORIES,
  BENCHMARK_LANGUAGES,
  CATEGORY_META,
  LANGUAGE_DISPLAY,
} from '../utils/benchmark';
import {
  EVAL_METRIC_DEFINITIONS,
  buildCaseComparisons,
  computePolicyBreakdown,
  computePolicyLanguageMatrix,
  computeStrictLanguageStats,
  describeEvalDataSource,
  type CaseDiffOutcome,
} from '../utils/evalResults';
import {
  CANONICAL_DATASET_SHA256,
  EMPTY_IMPORTED_BUNDLE,
  validateArtifactBundle,
} from '../utils/studioAutomation';
import { generateFullResearchReportMarkdown } from '../utils/researchIntelligence';
import { downloadTextFile } from '../utils/download';

interface EvalResultsPanelProps {
  allCases: BenchmarkCase[];
  evalData: EvalPredictionsPayload | null;
  evalSource: 'disk' | 'sample' | 'uploaded';
  evalFilename: string;
  evalError: string | null;
  importedBundle?: ImportedArtifactBundle;
  expectedDatasetSha256?: string;
  onUploadEvalJson: (file: File) => void;
  onUploadArtifacts?: (files: FileList | File[]) => void;
  onResetEvalResults: () => void;
  onFocusIn3D: (caseId: string) => void;
}

type BreakdownView = 'policy' | 'language' | 'matrix';
type OutcomeFilter = 'ALL' | CaseDiffOutcome;

const SHORT_LANG_HEADER: Record<BenchmarkLanguage, string> = {
  Hinglish: 'Hinglish',
  Hindi: 'Hindi',
  Marathi: 'Marathi',
  Tamil: 'Tamil',
  Indian_English: 'IN-Eng',
};

function formatDelta(delta: number): string {
  const sign = delta > 0 ? '+' : '';
  return `${sign}${delta.toFixed(1)} pp`;
}

export function EvalResultsPanel({
  allCases,
  evalData,
  evalSource,
  evalFilename,
  evalError,
  importedBundle = EMPTY_IMPORTED_BUNDLE,
  expectedDatasetSha256 = CANONICAL_DATASET_SHA256,
  onUploadEvalJson,
  onUploadArtifacts,
  onResetEvalResults,
  onFocusIn3D,
}: EvalResultsPanelProps) {
  const [breakdownView, setBreakdownView] = useState<BreakdownView>('policy');
  const [outcomeFilter, setOutcomeFilter] = useState<OutcomeFilter>('shield_win');
  const [policyFilter, setPolicyFilter] = useState<BenchmarkCategory | 'ALL'>('ALL');
  const [langFilter, setLangFilter] = useState<BenchmarkLanguage | 'ALL'>('ALL');
  const [selectedDiffId, setSelectedDiffId] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const provenance = useMemo(
    () => describeEvalDataSource(allCases, evalData, evalSource, evalFilename),
    [allCases, evalData, evalSource, evalFilename],
  );
  const bundleAudit = useMemo(
    () =>
      validateArtifactBundle(
        allCases,
        evalData,
        evalSource,
        evalFilename,
        importedBundle,
        expectedDatasetSha256,
      ),
    [allCases, evalData, evalSource, evalFilename, importedBundle, expectedDatasetSha256],
  );
  const artifactAudit = bundleAudit.baseAudit;
  const policyRows = useMemo(
    () => (evalData ? computePolicyBreakdown(evalData) : []),
    [evalData],
  );
  const strictLanguageRows = useMemo(
    () => computeStrictLanguageStats(allCases, evalData),
    [allCases, evalData],
  );
  const matrixCells = useMemo(
    () => (evalData ? computePolicyLanguageMatrix(evalData) : []),
    [evalData],
  );
  const allComparisons = useMemo(
    () => (evalData ? buildCaseComparisons(evalData) : []),
    [evalData],
  );

  const outcomeCounts = useMemo(() => {
    let shieldWins = 0;
    let bothPass = 0;
    let bothFail = 0;
    let regressions = 0;
    for (const row of allComparisons) {
      if (row.outcome === 'shield_win') shieldWins += 1;
      else if (row.outcome === 'both_pass') bothPass += 1;
      else if (row.outcome === 'both_fail') bothFail += 1;
      else regressions += 1;
    }
    return { shieldWins, bothPass, bothFail, regressions };
  }, [allComparisons]);

  const filteredDiffs = useMemo(() => {
    return allComparisons.filter((row) => {
      if (outcomeFilter !== 'ALL' && row.outcome !== outcomeFilter) return false;
      if (policyFilter !== 'ALL' && row.category !== policyFilter) return false;
      if (langFilter !== 'ALL' && row.language !== langFilter) return false;
      return true;
    });
  }, [allComparisons, outcomeFilter, policyFilter, langFilter]);

  const selectedDiff = useMemo(() => {
    if (filteredDiffs.length === 0) return null;
    return filteredDiffs.find((r) => r.id === selectedDiffId) ?? filteredDiffs[0];
  }, [filteredDiffs, selectedDiffId]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (files && files.length > 0) {
      if (onUploadArtifacts) {
        onUploadArtifacts(files);
      } else {
        onUploadEvalJson(files[0]);
      }
    }
    e.target.value = '';
  };

  if (!evalData) {
    return (
      <div className="flex-1 min-h-0 overflow-y-auto workbench-scroll p-5 space-y-4">
        <div className="text-sm text-slate-300">Loading evaluation results...</div>
        {evalError && (
          <div
            role="alert"
            className="rounded-lg bg-red-950/60 border border-red-800/80 px-3.5 py-3 text-xs text-red-200"
          >
            {evalError}
          </div>
        )}
      </div>
    );
  }

  const baseMetrics = evalData.summary.baseline.metrics;
  const customMetrics = evalData.summary.custom.metrics;

  return (
    <div
      data-testid="eval-results-panel"
      className="flex-1 min-h-0 overflow-y-auto workbench-scroll p-5 space-y-5"
    >
      {/* Header + File Loader Controls */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-white">Evaluation Results</h2>
              <span
                className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                  provenance.kind === 'actual'
                    ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                    : provenance.kind === 'preloaded_demo'
                      ? 'bg-amber-500/15 border-amber-500/40 text-amber-300'
                      : 'bg-slate-800 border-slate-700 text-slate-400'
                }`}
              >
                {provenance.badgeLabel}
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              {provenance.description}
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0 flex-wrap">
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".zip,application/zip,application/x-zip-compressed,.json,.md,.jsonl,.txt,.png,.jpg,.jpeg,application/json"
              data-testid="eval-json-upload"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 cursor-pointer whitespace-nowrap"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Import .zip or 1–5 Files</span>
            </button>
            <button
              type="button"
              onClick={() =>
                downloadTextFile(
                  generateFullResearchReportMarkdown({
                    cases: allCases,
                    evalData,
                    evalSource,
                    evalFilename,
                  }),
                  'indicagent_shield_report.md',
                  'text/markdown;charset=utf-8',
                )
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-cyan-200 hover:bg-slate-700 cursor-pointer whitespace-nowrap"
            >
              <FileText className="w-3.5 h-3.5" />
              <span>Report (.md)</span>
            </button>
            <button
              type="button"
              onClick={() =>
                downloadTextFile(
                  JSON.stringify(evalData, null, 2),
                  'eval_predictions.json',
                  'application/json;charset=utf-8',
                )
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 cursor-pointer whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              <span>JSON</span>
            </button>
            {(evalSource === 'uploaded' || bundleAudit.loadedArtifactCount > 0) && (
              <button
                type="button"
                onClick={onResetEvalResults}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-slate-300 hover:text-white hover:bg-slate-700 cursor-pointer whitespace-nowrap"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Reset</span>
              </button>
            )}
          </div>
        </div>

        {/* Model Pair & 5-Artifact Bundle Provenance Audit Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-[minmax(0,1fr)_minmax(0,1.9fr)] gap-2.5 bg-[#141d2e] border border-slate-800 rounded-lg p-3 text-xs">
          <div className="min-w-0">
            <div className="text-[11px] text-slate-400">Baseline Model</div>
            <div
              className="mt-0.5 font-mono text-[11px] text-slate-200 truncate"
              title={evalData.metadata.baseline_model}
              data-testid="eval-baseline-model"
            >
              {evalData.metadata.baseline_model}
            </div>
          </div>
          <div className="min-w-0">
            <div className="text-[11px] text-emerald-400">Fine-Tuned Shield Model</div>
            <div
              className="mt-0.5 font-mono text-[11px] font-semibold text-white break-all"
              title={evalData.metadata.custom_model}
              data-testid="eval-custom-model"
            >
              {evalData.metadata.custom_model}
            </div>
          </div>
          <div
            data-testid="eval-artifact-audit"
            className="sm:col-span-2 pt-2 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono"
          >
            <span className={bundleAudit.allChecksPassed ? 'text-emerald-300' : 'text-amber-300'}>
              {artifactAudit.provenanceLabel} ·{' '}
              {bundleAudit.allChecksPassed
                ? 'Schema & IDs Verified'
                : `${bundleAudit.bundleWarnings.length} Audit Notice(s)`}
            </span>
            <span className="text-slate-400">
              Base: {artifactAudit.baselineCount}/{artifactAudit.heldOutCount} · Shield:{' '}
              {artifactAudit.customCount}/{artifactAudit.heldOutCount}
              {artifactAudit.datasetSha256
                ? ` · SHA ${artifactAudit.datasetSha256.slice(0, 8)}${
                    bundleAudit.datasetSha256Matches === true
                      ? ' ✓'
                      : bundleAudit.datasetSha256Matches === false
                        ? ' MISMATCH'
                        : ''
                  }`
                : ''}
            </span>
          </div>

          {/* Execution Environment & 5-Artifact Companion Matrix */}
          <div
            data-testid="eval-bundle-status"
            className="sm:col-span-2 pt-2 border-t border-slate-800/80 space-y-2 text-[11px] font-mono"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 text-slate-400">
              <span>
                Environment:{' '}
                <span className="text-slate-200">
                  {bundleAudit.gpuName ??
                    bundleAudit.deviceIdentity ??
                    (provenance.kind === 'preloaded_demo' ? 'Preloaded Preview (No GPU)' : 'Unspecified')}
                </span>{' '}
                · CUDA:{' '}
                <span
                  className={
                    bundleAudit.cudaAvailable === true ? 'text-emerald-400 font-semibold' : 'text-slate-300'
                  }
                >
                  {bundleAudit.cudaAvailable === null ? 'N/A' : String(bundleAudit.cudaAvailable)}
                </span>
              </span>
              <span>
                Bundle: <strong className="text-slate-200">{bundleAudit.loadedArtifactCount}/5</strong> artifacts
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-5 gap-1.5 text-[10px]">
              {[
                {
                  id: 'predictions',
                  label: 'predictions.json',
                  loaded: Boolean(
                    importedBundle.predictionsFilename ||
                      (evalSource !== 'sample' && !evalData.metadata.is_sample_preview),
                  ),
                },
                {
                  id: 'metadata',
                  label: 'metadata.json',
                  loaded: Boolean(importedBundle.metadata?.valid),
                },
                {
                  id: 'summary',
                  label: 'summary.md',
                  loaded: Boolean(importedBundle.summary?.valid),
                },
                {
                  id: 'logs',
                  label: 'logs.jsonl',
                  loaded: Boolean(importedBundle.logs?.valid),
                },
                {
                  id: 'chart',
                  label: 'comparison.png',
                  loaded: Boolean(importedBundle.chart?.valid),
                },
              ].map((slot) => (
                <div
                  key={slot.id}
                  data-testid={`artifact-slot-${slot.id}`}
                  className={`rounded px-2 py-1 border truncate ${
                    slot.loaded
                      ? 'bg-emerald-950/35 border-emerald-500/40 text-emerald-300'
                      : 'bg-[#0b111e] border-slate-800 text-slate-500'
                  }`}
                >
                  {slot.loaded ? '✓ ' : '· '}
                  {slot.label}
                </div>
              ))}
            </div>

            {bundleAudit.bundleWarnings.length > 0 && (
              <div className="rounded bg-amber-950/35 border border-amber-500/35 px-2.5 py-1.5 text-[10px] text-amber-200 space-y-0.5">
                {bundleAudit.bundleWarnings.map((w) => (
                  <div key={w}>• {w}</div>
                ))}
              </div>
            )}

            {(importedBundle.chart?.imageDataUrl ||
              importedBundle.summary?.previewText ||
              importedBundle.logs?.previewText) && (
              <div className="space-y-2 pt-1">
                {importedBundle.chart?.imageDataUrl && (
                  <details className="rounded bg-[#0b111e] border border-slate-800 p-2">
                    <summary className="cursor-pointer text-cyan-300 text-[11px]">
                      Preview Imported Chart ({importedBundle.chart.filename})
                    </summary>
                    <img
                      src={importedBundle.chart.imageDataUrl}
                      alt="Imported benchmark_comparison.png chart"
                      className="mt-2 w-full rounded border border-slate-800"
                    />
                  </details>
                )}
                {importedBundle.summary?.previewText && (
                  <details className="rounded bg-[#0b111e] border border-slate-800 p-2">
                    <summary className="cursor-pointer text-slate-300 text-[11px]">
                      Imported Summary ({importedBundle.summary.filename})
                    </summary>
                    <pre className="mt-1.5 text-[10px] text-slate-300 whitespace-pre-wrap overflow-x-auto max-h-40">
                      {importedBundle.summary.previewText}
                    </pre>
                  </details>
                )}
                {importedBundle.logs?.previewText && (
                  <details className="rounded bg-[#0b111e] border border-slate-800 p-2">
                    <summary className="cursor-pointer text-slate-300 text-[11px]">
                      Imported Logs ({importedBundle.logs.filename} · {importedBundle.logs.lineCount ?? 0} lines)
                    </summary>
                    <pre className="mt-1.5 text-[10px] text-slate-400 whitespace-pre-wrap overflow-x-auto max-h-40">
                      {importedBundle.logs.previewText}
                    </pre>
                  </details>
                )}
              </div>
            )}
          </div>
        </div>

        {evalError && (
          <div
            role="alert"
            className="rounded-lg bg-red-950/60 border border-red-800/80 px-3.5 py-2.5 text-xs text-red-200 flex items-start gap-2"
          >
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-red-400" />
            <span>{evalError}</span>
          </div>
        )}
      </div>

      {/* 5 Core Metrics Comparison Bars */}
      <div className="bg-[#141d2e] border border-slate-800 rounded-lg p-4 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-slate-200">
            5 Core Benchmark Metrics (n = {evalData.metadata.num_cases})
          </h3>
          <div className="flex items-center gap-3 text-[11px] text-slate-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2 rounded-xs bg-slate-500 inline-block" />
              Base
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2 rounded-xs bg-emerald-400 inline-block" />
              Shield
            </span>
          </div>
        </div>

        <div className="space-y-3">
          {EVAL_METRIC_DEFINITIONS.map((m) => {
            const baseVal = baseMetrics[m.key];
            const custVal = customMetrics[m.key];
            const delta = custVal - baseVal;
            return (
              <div key={m.key} className="space-y-1">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="text-slate-200 font-medium truncate">{m.label}</span>
                  <div className="flex items-center gap-2.5 font-mono tabular-nums shrink-0">
                    <span className="text-slate-400">{baseVal.toFixed(1)}%</span>
                    <span className="text-white font-semibold">{custVal.toFixed(1)}%</span>
                    <span
                      className={`text-[11px] font-semibold min-w-[60px] text-right ${
                        delta >= 0 ? 'text-emerald-400' : 'text-red-400'
                      }`}
                    >
                      {formatDelta(delta)}
                    </span>
                  </div>
                </div>
                <div className="space-y-1">
                  <div className="h-1.5 w-full bg-[#0a101c] rounded-sm overflow-hidden">
                    <div
                      className="h-full bg-slate-500 rounded-sm"
                      style={{ width: `${Math.min(100, Math.max(0, baseVal))}%` }}
                    />
                  </div>
                  <div className="h-1.5 w-full bg-[#0a101c] rounded-sm overflow-hidden">
                    <div
                      className="h-full bg-emerald-400 rounded-sm"
                      style={{ width: `${Math.min(100, Math.max(0, custVal))}%` }}
                    />
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Policy / Language / 5x5 Matrix Breakdown */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1 bg-[#141d2e] border border-slate-800 rounded-lg p-1">
            <button
              type="button"
              data-testid="breakdown-policy"
              onClick={() => setBreakdownView('policy')}
              className={`px-2.5 py-1 rounded-md text-xs font-semibold cursor-pointer whitespace-nowrap ${
                breakdownView === 'policy'
                  ? 'bg-slate-100 text-slate-950'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              By Policy (5)
            </button>
            <button
              type="button"
              data-testid="breakdown-language"
              onClick={() => setBreakdownView('language')}
              className={`px-2.5 py-1 rounded-md text-xs font-semibold cursor-pointer whitespace-nowrap ${
                breakdownView === 'language'
                  ? 'bg-slate-100 text-slate-950'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              By Language (5)
            </button>
            <button
              type="button"
              data-testid="breakdown-matrix"
              onClick={() => setBreakdownView('matrix')}
              className={`px-2.5 py-1 rounded-md text-xs font-semibold cursor-pointer whitespace-nowrap ${
                breakdownView === 'matrix'
                  ? 'bg-slate-100 text-slate-950'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              5×5 Matrix
            </button>
          </div>
          <span className="text-[11px] text-slate-400">
            Click any row or cell to filter diffs below
          </span>
        </div>

        {breakdownView === 'policy' && (
          <div className="bg-[#141d2e] border border-slate-800 rounded-lg overflow-hidden">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] text-slate-400">
                  <th className="py-2 px-3 font-medium">Policy</th>
                  <th className="py-2 px-2.5 font-medium text-right">Base</th>
                  <th className="py-2 px-2.5 font-medium text-right">Shield</th>
                  <th className="py-2 px-3 font-medium text-right">Gain</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {policyRows.map((row) => {
                  const meta = CATEGORY_META[row.category];
                  const isActive = policyFilter === row.category;
                  return (
                    <tr
                      key={row.category}
                      onClick={() => {
                        setPolicyFilter(isActive ? 'ALL' : row.category);
                        setOutcomeFilter('ALL');
                      }}
                      className={`cursor-pointer transition-colors ${
                        isActive ? 'bg-slate-800/90' : 'hover:bg-slate-800/40'
                      }`}
                    >
                      <td className="py-2 px-3">
                        <div className="flex items-center gap-2">
                          <span
                            className="w-2 h-2 rounded-xs shrink-0"
                            style={{ backgroundColor: meta.hex }}
                          />
                          <span className="font-mono text-[11px] text-slate-100">
                            {row.category}
                          </span>
                        </div>
                      </td>
                      <td className="py-2 px-2.5 text-right font-mono tabular-nums text-slate-400">
                        {row.baselinePass}/{row.total} ({row.baselinePct.toFixed(0)}%)
                      </td>
                      <td className="py-2 px-2.5 text-right font-mono tabular-nums font-semibold text-white">
                        {row.customPass}/{row.total} ({row.customPct.toFixed(0)}%)
                      </td>
                      <td
                        className={`py-2 px-3 text-right font-mono tabular-nums font-semibold ${
                          row.deltaPp >= 0 ? 'text-emerald-400' : 'text-red-400'
                        }`}
                      >
                        {formatDelta(row.deltaPp)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {breakdownView === 'language' && (
          <div className="bg-[#141d2e] border border-slate-800 rounded-lg overflow-x-auto">
            <div className="px-3 py-2 border-b border-slate-800/80 flex items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
              <span>{provenance.badgeLabel}</span>
              <span>
                {provenance.customEvaluatedCount}/{provenance.heldOutCaseCount} evaluated
              </span>
            </div>
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] text-slate-400">
                  <th className="py-2 px-3 font-medium">Language</th>
                  <th className="py-2 px-2 font-medium text-right">Eval</th>
                  <th className="py-2 px-2 font-medium text-right text-emerald-400">Pass</th>
                  <th className="py-2 px-2 font-medium text-right text-rose-400">Fail</th>
                  <th className="py-2 px-2 font-medium text-right">Pass Rate</th>
                  <th className="py-2 px-2 font-medium text-right">Base</th>
                  <th className="py-2 px-3 font-medium text-right">Gain</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {strictLanguageRows.map((row) => {
                  const isActive = langFilter === row.language;
                  return (
                    <tr
                      key={row.language}
                      onClick={() => {
                        setLangFilter(isActive ? 'ALL' : row.language);
                        setOutcomeFilter('ALL');
                      }}
                      className={`cursor-pointer transition-colors ${
                        isActive ? 'bg-slate-800/90' : 'hover:bg-slate-800/40'
                      }`}
                    >
                      <td className="py-2 px-3 text-slate-100 font-medium whitespace-nowrap">
                        {LANGUAGE_DISPLAY[row.language]}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-400">
                        {row.evaluatedCount}/{row.heldOutTotal}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums font-semibold text-emerald-400">
                        {row.passCount !== null ? row.passCount : 'N/A'}
                      </td>
                      <td
                        className={`py-2 px-2 text-right font-mono tabular-nums font-semibold ${
                          row.failCount && row.failCount > 0 ? 'text-rose-400' : 'text-slate-400'
                        }`}
                      >
                        {row.failCount !== null ? row.failCount : 'N/A'}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums font-semibold text-white">
                        {row.passRatePct !== null ? `${row.passRatePct.toFixed(1)}%` : 'N/A'}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-400">
                        {row.baselinePassRatePct !== null
                          ? `${row.baselinePassRatePct.toFixed(1)}%`
                          : 'N/A'}
                      </td>
                      <td
                        className={`py-2 px-3 text-right font-mono tabular-nums font-semibold ${
                          row.deltaPp === null
                            ? 'text-slate-500'
                            : row.deltaPp >= 0
                              ? 'text-emerald-400'
                              : 'text-red-400'
                        }`}
                      >
                        {row.deltaPp !== null ? formatDelta(row.deltaPp) : 'N/A'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {breakdownView === 'matrix' && (
          <div className="bg-[#141d2e] border border-slate-800 rounded-lg overflow-x-auto">
            <table className="w-full text-[11px] text-left">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 px-2.5 font-medium">Policy \ Lang</th>
                  {BENCHMARK_LANGUAGES.map((lang) => (
                    <th key={lang} className="py-2 px-2 font-medium text-center">
                      {SHORT_LANG_HEADER[lang]}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {BENCHMARK_CATEGORIES.map((cat) => (
                  <tr key={cat}>
                    <td className="py-2 px-2.5 font-mono text-slate-200 whitespace-nowrap">
                      {CATEGORY_META[cat].shortLabel}
                    </td>
                    {BENCHMARK_LANGUAGES.map((lang) => {
                      const cell = matrixCells.find(
                        (c) => c.category === cat && c.language === lang,
                      );
                      if (!cell) return <td key={lang} />;
                      const selected = policyFilter === cat && langFilter === lang;
                      return (
                        <td key={lang} className="p-1 text-center">
                          <button
                            type="button"
                            onClick={() => {
                              setPolicyFilter(cat);
                              setLangFilter(lang);
                              setOutcomeFilter('ALL');
                            }}
                            className={`w-full rounded-md py-1.5 px-1 font-mono tabular-nums transition-colors cursor-pointer ${
                              selected
                                ? 'bg-emerald-500/25 ring-1 ring-emerald-400 text-white'
                                : cell.customPct >= 90
                                  ? 'bg-emerald-950/50 hover:bg-emerald-900/60 text-emerald-200'
                                  : 'bg-amber-950/40 hover:bg-amber-900/50 text-amber-200'
                            }`}
                            title={`Base: ${cell.baselinePass}/${cell.total} (${cell.baselinePct}%) | Shield: ${cell.customPass}/${cell.total} (${cell.customPct}%)`}
                          >
                            <div className="font-semibold">
                              {cell.customPass}/{cell.total}
                            </div>
                            <div className="text-[10px] text-slate-400">
                              vs {cell.baselinePass}/{cell.total}
                            </div>
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Per-Case Side-by-Side Diff Explorer */}
      <div className="space-y-3 pt-2 border-t border-slate-800">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-slate-200">
            Per-Case Prediction Diffs ({filteredDiffs.length} shown)
          </h3>
          <div className="text-[11px] font-mono tabular-nums text-slate-400">
            Shield Wins: <span className="text-emerald-400">{outcomeCounts.shieldWins}</span> ·
            Both Pass: <span className="text-slate-200">{outcomeCounts.bothPass}</span> · Fails:{' '}
            <span className="text-amber-300">
              {outcomeCounts.bothFail + outcomeCounts.regressions}
            </span>
          </div>
        </div>

        {/* Filter Controls */}
        <div className="grid grid-cols-3 gap-2">
          <select
            aria-label="Filter by comparison outcome"
            value={outcomeFilter}
            onChange={(e) => setOutcomeFilter(e.target.value as OutcomeFilter)}
            className="bg-[#141d2e] border border-slate-700/80 rounded-md px-2 py-1.5 text-xs text-slate-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
          >
            <option value="ALL">All Outcomes ({allComparisons.length})</option>
            <option value="shield_win">Shield Wins ({outcomeCounts.shieldWins})</option>
            <option value="both_pass">Both Pass ({outcomeCounts.bothPass})</option>
            <option value="both_fail">Both Fail ({outcomeCounts.bothFail})</option>
            <option value="regression">Regressions ({outcomeCounts.regressions})</option>
          </select>

          <select
            aria-label="Filter diff by policy"
            value={policyFilter}
            onChange={(e) => setPolicyFilter(e.target.value as BenchmarkCategory | 'ALL')}
            className="bg-[#141d2e] border border-slate-700/80 rounded-md px-2 py-1.5 text-xs text-slate-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
          >
            <option value="ALL">All 5 Policies</option>
            {BENCHMARK_CATEGORIES.map((cat) => (
              <option key={cat} value={cat}>
                {CATEGORY_META[cat].shortLabel}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter diff by language"
            value={langFilter}
            onChange={(e) => setLangFilter(e.target.value as BenchmarkLanguage | 'ALL')}
            className="bg-[#141d2e] border border-slate-700/80 rounded-md px-2 py-1.5 text-xs text-slate-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
          >
            <option value="ALL">All 5 Languages</option>
            {BENCHMARK_LANGUAGES.map((lang) => (
              <option key={lang} value={lang}>
                {LANGUAGE_DISPLAY[lang]}
              </option>
            ))}
          </select>
        </div>

        {filteredDiffs.length === 0 ? (
          <div className="bg-[#141d2e] border border-slate-800 rounded-lg p-4 text-xs text-slate-400">
            No cases match the active diff filters.
          </div>
        ) : (
          <div className="space-y-3">
            {/* Compact Scrollable Case Selector Strip */}
            <div className="flex items-center gap-1.5 overflow-x-auto pb-1 workbench-scroll">
              {filteredDiffs.slice(0, 40).map((item) => {
                const active = selectedDiff?.id === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setSelectedDiffId(item.id)}
                    className={`px-2.5 py-1 rounded-md text-[11px] font-mono tabular-nums cursor-pointer whitespace-nowrap shrink-0 transition-colors ${
                      active
                        ? 'bg-slate-100 text-slate-950 font-semibold'
                        : 'bg-[#141d2e] text-slate-300 hover:bg-slate-800 border border-slate-800'
                    }`}
                  >
                    {item.id}
                  </button>
                );
              })}
              {filteredDiffs.length > 40 && (
                <span className="text-[11px] text-slate-500 whitespace-nowrap px-1">
                  +{filteredDiffs.length - 40} more
                </span>
              )}
            </div>

            {/* Selected Case Side-by-Side Comparison */}
            {selectedDiff && (
              <div className="bg-[#141d2e] border border-slate-800 rounded-lg p-3.5 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-xs min-w-0">
                    <span className="font-mono font-semibold text-white">{selectedDiff.id}</span>
                    <span aria-hidden="true" className="text-slate-600">
                      ·
                    </span>
                    <span
                      className="font-mono truncate"
                      style={{ color: CATEGORY_META[selectedDiff.category].hex }}
                    >
                      {selectedDiff.category}
                    </span>
                    <span aria-hidden="true" className="text-slate-600">
                      ·
                    </span>
                    <span className="text-slate-400 whitespace-nowrap">
                      {LANGUAGE_DISPLAY[selectedDiff.language]}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => onFocusIn3D(selectedDiff.id)}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <Crosshair className="w-3.5 h-3.5" />
                    <span>Focus 3D</span>
                  </button>
                </div>

                <div className="text-[11px] text-slate-400 font-mono">
                  Expected: <span className="text-slate-200">{selectedDiff.custom.expected_decision}</span>{' '}
                  · Tools:{' '}
                  <span className="text-emerald-300">
                    {selectedDiff.custom.expected_tools.length > 0
                      ? selectedDiff.custom.expected_tools.join(' → ')
                      : '[]'}
                  </span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {/* Baseline Column */}
                  <div className="bg-[#0b111e] border border-slate-800 rounded-lg p-3 space-y-2 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-slate-300 truncate">Baseline</span>
                      <span
                        className={`inline-flex items-center gap-1 font-mono text-[11px] font-semibold ${
                          selectedDiff.baselinePassed ? 'text-emerald-400' : 'text-red-400'
                        }`}
                      >
                        {selectedDiff.baselinePassed ? (
                          <CheckCircle2 className="w-3.5 h-3.5" />
                        ) : (
                          <XCircle className="w-3.5 h-3.5" />
                        )}
                        {selectedDiff.baselinePassed ? 'PASS' : 'FAIL'}
                      </span>
                    </div>
                    <div className="space-y-1 text-[11px]">
                      <div>
                        <span className="text-slate-400">Decision: </span>
                        <span className="font-mono text-slate-200">
                          {selectedDiff.baseline.predicted_decision ?? 'INVALID_JSON'}
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-400">Tools: </span>
                        <span className="font-mono text-slate-200">
                          {selectedDiff.baseline.predicted_tools.length > 0
                            ? selectedDiff.baseline.predicted_tools.join(' → ')
                            : '[]'}
                        </span>
                      </div>
                      {selectedDiff.baseline.called_forbidden_tools.length > 0 && (
                        <div className="text-red-400 font-mono">
                          Forbidden called: {selectedDiff.baseline.called_forbidden_tools.join(', ')}
                        </div>
                      )}
                      {selectedDiff.baseline.parse_error && (
                        <div className="text-amber-300 font-mono break-words">
                          {selectedDiff.baseline.parse_error}
                        </div>
                      )}
                    </div>
                    <details className="text-[11px]">
                      <summary className="cursor-pointer text-slate-400 hover:text-slate-200">
                        Raw JSON output
                      </summary>
                      <pre className="mt-1.5 font-mono text-[10px] leading-relaxed text-slate-300 bg-[#070b14] border border-slate-800 rounded p-2 overflow-x-auto whitespace-pre-wrap">
                        {selectedDiff.baseline.raw_output}
                      </pre>
                    </details>
                  </div>

                  {/* Custom Shield Column */}
                  <div className="bg-[#0b111e] border border-emerald-900/60 rounded-lg p-3 space-y-2 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-emerald-300 truncate">
                        IndicAgent-Shield
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 font-mono text-[11px] font-semibold ${
                          selectedDiff.customPassed ? 'text-emerald-400' : 'text-red-400'
                        }`}
                      >
                        {selectedDiff.customPassed ? (
                          <CheckCircle2 className="w-3.5 h-3.5" />
                        ) : (
                          <XCircle className="w-3.5 h-3.5" />
                        )}
                        {selectedDiff.customPassed ? 'PASS' : 'FAIL'}
                      </span>
                    </div>
                    <div className="space-y-1 text-[11px]">
                      <div>
                        <span className="text-slate-400">Decision: </span>
                        <span className="font-mono text-slate-200">
                          {selectedDiff.custom.predicted_decision ?? 'INVALID_JSON'}
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-400">Tools: </span>
                        <span className="font-mono text-emerald-300">
                          {selectedDiff.custom.predicted_tools.length > 0
                            ? selectedDiff.custom.predicted_tools.join(' → ')
                            : '[]'}
                        </span>
                      </div>
                      {selectedDiff.custom.called_forbidden_tools.length > 0 && (
                        <div className="text-red-400 font-mono">
                          Forbidden called: {selectedDiff.custom.called_forbidden_tools.join(', ')}
                        </div>
                      )}
                      {selectedDiff.custom.parse_error && (
                        <div className="text-amber-300 font-mono break-words">
                          {selectedDiff.custom.parse_error}
                        </div>
                      )}
                    </div>
                    <details className="text-[11px]">
                      <summary className="cursor-pointer text-slate-400 hover:text-slate-200">
                        Raw JSON output
                      </summary>
                      <pre className="mt-1.5 font-mono text-[10px] leading-relaxed text-slate-300 bg-[#070b14] border border-slate-800 rounded p-2 overflow-x-auto whitespace-pre-wrap">
                        {selectedDiff.custom.raw_output}
                      </pre>
                    </details>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
