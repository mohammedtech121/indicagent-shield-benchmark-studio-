import { useMemo, useState } from 'react';
import {
  ArrowUpRight,
  BarChart3,
  BookOpenCheck,
  FlaskConical,
  GitCompare,
  Globe2,
  Grid2x2,
  Layers,
  LayoutGrid,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { FailureIntelligencePanel } from './FailureIntelligencePanel';
import { ModelComparisonPanel } from './ModelComparisonPanel';
import { ReproducibilityCentrePanel } from './ReproducibilityCentrePanel';
import { ExperimentWorkspacePanel } from './ExperimentWorkspacePanel';
import type {
  AutomationStatusResponse,
  BenchmarkCase,
  BenchmarkCategory,
  BenchmarkLanguage,
  EvalPredictionsPayload,
  ExperimentConfig,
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
  computeLanguageBreakdown,
  computePolicyBreakdown,
  computePolicyLanguageMatrix,
  computeStrictLanguageStats,
  describeEvalDataSource,
  type DashboardAnalytics,
  type EvalDataSourceKind,
} from '../utils/evalResults';

interface BottomAnalyticsSectionProps {
  cases: BenchmarkCase[];
  analytics: DashboardAnalytics;
  evalData: EvalPredictionsPayload | null;
  evalSource: EvalDataSourceKind;
  evalFilename: string;
  evalError: string | null;
  categoryCounts: Record<BenchmarkCategory, number>;
  languageCounts: Record<BenchmarkLanguage, number>;
  categoryFilter: BenchmarkCategory | 'ALL';
  languageFilter: BenchmarkLanguage | 'ALL';
  experimentConfig: ExperimentConfig;
  onExperimentConfigChange: (next: ExperimentConfig) => void;
  importedBundle: ImportedArtifactBundle;
  automationStatus: AutomationStatusResponse | null;
  isVerifyingHf: boolean;
  onVerifyRemoteHf: () => void;
  onUploadArtifacts: (files: FileList | File[]) => void;
  onCategoryChange: (cat: BenchmarkCategory | 'ALL') => void;
  onLanguageChange: (lang: BenchmarkLanguage | 'ALL') => void;
  onSelectPolicyLanguage: (cat: BenchmarkCategory, lang: BenchmarkLanguage) => void;
  onInspectCase: (caseId: string) => void;
  onOpenResults: () => void;
}

const COMPACT_LANG_LABELS: Record<BenchmarkLanguage, string> = {
  Hinglish: 'Hinglish',
  Hindi: 'Hindi',
  Marathi: 'Marathi',
  Tamil: 'Tamil',
  Indian_English: 'Indian Eng',
};

function getHeatmapCellStyle(pctVal: number, selected: boolean): string {
  if (selected) {
    return 'bg-cyan-500/20 border-[#22D3EE] text-white';
  }
  if (pctVal >= 100) {
    return 'bg-emerald-500/14 border-emerald-500/35 text-emerald-200 hover:border-emerald-400/70';
  }
  if (pctVal >= 85) {
    return 'bg-cyan-500/10 border-cyan-500/30 text-cyan-100 hover:border-cyan-400/65';
  }
  if (pctVal >= 70) {
    return 'bg-amber-500/14 border-amber-500/40 text-amber-200 hover:border-amber-400/75';
  }
  return 'bg-rose-500/16 border-rose-500/45 text-rose-200 hover:border-rose-400/80';
}

export function BottomAnalyticsSection({
  cases,
  analytics,
  evalData,
  evalSource,
  evalFilename,
  evalError,
  categoryCounts,
  languageCounts,
  categoryFilter,
  languageFilter,
  experimentConfig,
  onExperimentConfigChange,
  importedBundle,
  automationStatus,
  isVerifyingHf,
  onVerifyRemoteHf,
  onUploadArtifacts,
  onCategoryChange,
  onLanguageChange,
  onSelectPolicyLanguage,
  onInspectCase,
  onOpenResults,
}: BottomAnalyticsSectionProps) {
  const [hoveredTranche, setHoveredTranche] = useState<number | null>(null);
  const [bottomView, setBottomView] = useState<
    'overview' | 'languages' | 'heatmap' | 'failures' | 'comparison' | 'reproducibility' | 'studio'
  >('overview');

  const provenance = useMemo(
    () => describeEvalDataSource(cases, evalData, evalSource, evalFilename),
    [cases, evalData, evalSource, evalFilename],
  );
  const strictLanguageStats = useMemo(
    () => computeStrictLanguageStats(cases, evalData),
    [cases, evalData],
  );
  const policyBreakdown = useMemo(
    () => (evalData ? computePolicyBreakdown(evalData) : []),
    [evalData],
  );
  const languageBreakdown = useMemo(
    () => (evalData ? computeLanguageBreakdown(evalData) : []),
    [evalData],
  );
  const matrixCells = useMemo(
    () => (evalData ? computePolicyLanguageMatrix(evalData) : []),
    [evalData],
  );

  // SVG Chart Geometry for Evaluation Timeline
  const buckets = analytics.timelineBuckets;
  const chartW = 420;
  const chartH = 152;
  const padX = 28;
  const padTop = 14;
  const padBottom = 26;
  const innerW = chartW - padX * 2;
  const innerH = chartH - padTop - padBottom;

  const getPoint = (idx: number, pctVal: number) => {
    const x =
      buckets.length <= 1
        ? padX + innerW / 2
        : padX + (idx / (buckets.length - 1)) * innerW;
    const y = padTop + innerH - (Math.min(100, Math.max(0, pctVal)) / 100) * innerH;
    return { x, y };
  };

  const shieldPath = buckets
    .map((b, i) => {
      const p = getPoint(i, b.shieldPct);
      return `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`;
    })
    .join(' ');

  const baselinePath = buckets
    .map((b, i) => {
      const p = getPoint(i, b.baselinePct);
      return `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`;
    })
    .join(' ');

  const shieldAreaPath =
    buckets.length > 1
      ? `${shieldPath} L ${getPoint(buckets.length - 1, 0).x.toFixed(1)} ${(padTop + innerH).toFixed(1)} L ${padX} ${(padTop + innerH).toFixed(1)} Z`
      : '';

  const activeBucket =
    hoveredTranche !== null && buckets[hoveredTranche]
      ? buckets[hoveredTranche]
      : buckets[buckets.length - 1] ?? null;

  const bottleneckCount = useMemo(
    () => matrixCells.filter((cell) => cell.customPct < 90).length,
    [matrixCells],
  );

  return (
    <section
      aria-label="Detailed benchmark analytics"
      data-testid="bottom-analytics-section"
      className="space-y-3.5"
    >
      {/* Analytics View Switcher Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          className="flex flex-wrap items-center gap-1 bg-[#111827] border border-slate-800/90 rounded-lg p-1"
          role="tablist"
          aria-label="Bottom analytics views"
        >
          <button
            type="button"
            role="tab"
            aria-selected={bottomView === 'overview'}
            data-testid="analytics-tab-overview"
            onClick={() => setBottomView('overview')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
              bottomView === 'overview'
                ? 'bg-[#22D3EE] text-[#080D18]'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <LayoutGrid className="w-3.5 h-3.5" />
            <span>Analytics Overview</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={bottomView === 'languages'}
            data-testid="analytics-tab-languages"
            onClick={() => setBottomView('languages')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
              bottomView === 'languages'
                ? 'bg-[#22D3EE] text-[#080D18]'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <Globe2 className="w-3.5 h-3.5" />
            <span>Language Breakdown</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={bottomView === 'heatmap'}
            data-testid="analytics-tab-heatmap"
            onClick={() => setBottomView('heatmap')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
              bottomView === 'heatmap'
                ? 'bg-[#22D3EE] text-[#080D18]'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <Grid2x2 className="w-3.5 h-3.5" />
            <span>Policy × Language Heatmap</span>
            {bottleneckCount > 0 && (
              <span
                className={`ml-0.5 px-1.5 py-0.5 rounded text-[10px] font-mono tabular-nums ${
                  bottomView === 'heatmap'
                    ? 'bg-[#080D18]/20 text-[#080D18]'
                    : 'bg-amber-500/15 text-[#F59E0B]'
                }`}
              >
                {bottleneckCount} &lt;90%
              </span>
            )}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={bottomView === 'failures'}
            data-testid="analytics-tab-failures"
            onClick={() => setBottomView('failures')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
              bottomView === 'failures'
                ? 'bg-[#22D3EE] text-[#080D18]'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <ShieldAlert className="w-3.5 h-3.5" />
            <span>Failure Intelligence</span>
            {analytics.failedEvaluations > 0 && (
              <span
                className={`ml-0.5 px-1.5 py-0.5 rounded text-[10px] font-mono tabular-nums ${
                  bottomView === 'failures'
                    ? 'bg-[#080D18]/20 text-[#080D18]'
                    : 'bg-rose-500/15 text-[#F43F5E]'
                }`}
              >
                {analytics.failedEvaluations}
              </span>
            )}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={bottomView === 'comparison'}
            data-testid="analytics-tab-comparison"
            onClick={() => setBottomView('comparison')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
              bottomView === 'comparison'
                ? 'bg-[#22D3EE] text-[#080D18]'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <GitCompare className="w-3.5 h-3.5" />
            <span>Model Comparison</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={bottomView === 'reproducibility'}
            data-testid="analytics-tab-reproducibility"
            onClick={() => setBottomView('reproducibility')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
              bottomView === 'reproducibility'
                ? 'bg-[#22D3EE] text-[#080D18]'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <BookOpenCheck className="w-3.5 h-3.5" />
            <span>Reproducibility</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={bottomView === 'studio'}
            data-testid="analytics-tab-studio"
            onClick={() => setBottomView('studio')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
              bottomView === 'studio'
                ? 'bg-[#22D3EE] text-[#080D18]'
                : 'text-emerald-200 hover:text-white'
            }`}
          >
            <FlaskConical className="w-3.5 h-3.5" />
            <span>Experiment Studio</span>
          </button>
        </div>

        <span className="text-[11px] font-mono text-slate-400">
          {bottomView === 'heatmap'
            ? 'Click any 5×5 matrix cell to isolate that Policy × Language slice in 3D'
            : bottomView === 'languages'
              ? `${provenance.badgeLabel} · ${provenance.customEvaluatedCount}/${provenance.heldOutCaseCount} evaluated`
              : bottomView === 'failures'
                ? 'Evidence-based severity forensics · click any Case ID to inspect in 3D'
                : bottomView === 'comparison'
                  ? 'Paired Base vs Fine-Tuned comparison & descriptive cross-lingual fairness'
                  : bottomView === 'reproducibility'
                    ? 'Audited LoRA config, hosting status & verified CLI reproduction commands'
                    : bottomView === 'studio'
                      ? 'Central Release Status, Kaggle GPU Bridge, 5-Artifact Importer & HF Publication'
                      : 'Click any policy or language bar to filter the 3D arena'}
        </span>
      </div>

      {/* VIEW 1: EXISTING 2x2 ANALYTICS OVERVIEW (100% INTACT) */}
      {bottomView === 'overview' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Panel 1: Evaluation Timeline */}
          <article className="lab-panel rounded-xl p-4 flex flex-col justify-between gap-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <BarChart3 className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
                  <h2 className="text-sm font-semibold text-white">Evaluation Timeline</h2>
                </div>
                <p className="mt-0.5 text-xs text-slate-400">
                  Pass-rate trajectory across chronological benchmark tranches
                </p>
              </div>
              <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400 shrink-0">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 bg-[#22D3EE] inline-block" />
                  Shield
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-0.5 bg-slate-500 inline-block" />
                  Base
                </span>
              </div>
            </div>

            {buckets.length === 0 || !evalData ? (
              <div className="h-[156px] flex items-center justify-center text-xs text-slate-500 bg-[#080D18] rounded-lg border border-slate-800/80">
                Evaluation trajectory will appear once predictions load.
              </div>
            ) : (
              <div className="bg-[#080D18] border border-slate-800/90 rounded-lg p-3">
                <svg
                  viewBox={`0 0 ${chartW} ${chartH}`}
                  className="w-full h-[152px] overflow-visible"
                  role="img"
                  aria-label="IndicAgent-Shield versus baseline evaluation pass rate across benchmark tranches"
                >
                  <defs>
                    <linearGradient id="shieldAreaGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#22D3EE" stopOpacity="0.24" />
                      <stop offset="100%" stopColor="#22D3EE" stopOpacity="0.01" />
                    </linearGradient>
                  </defs>

                  {[0, 50, 100].map((tick) => {
                    const y = padTop + innerH - (tick / 100) * innerH;
                    return (
                      <g key={tick}>
                        <line
                          x1={padX}
                          y1={y}
                          x2={chartW - padX}
                          y2={y}
                          stroke="rgba(148,163,184,0.14)"
                          strokeDasharray={tick === 0 ? undefined : '3 3'}
                        />
                        <text
                          x={padX - 6}
                          y={y + 3}
                          textAnchor="end"
                          fill="#64748b"
                          fontSize="9"
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {tick}%
                        </text>
                      </g>
                    );
                  })}

                  {shieldAreaPath && <path d={shieldAreaPath} fill="url(#shieldAreaGrad)" />}

                  <path
                    d={baselinePath}
                    fill="none"
                    stroke="#64748b"
                    strokeWidth="1.75"
                    strokeDasharray="4 3"
                  />

                  <path
                    d={shieldPath}
                    fill="none"
                    stroke="#22D3EE"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />

                  {buckets.map((b, i) => {
                    const sp = getPoint(i, b.shieldPct);
                    const bp = getPoint(i, b.baselinePct);
                    const active = hoveredTranche === i;
                    return (
                      <g
                        key={b.rangeLabel}
                        onMouseEnter={() => setHoveredTranche(i)}
                        onMouseLeave={() => setHoveredTranche(null)}
                        className="cursor-pointer"
                      >
                        <rect
                          x={sp.x - 16}
                          y={padTop}
                          width={32}
                          height={innerH + 18}
                          fill="transparent"
                        />
                        <circle cx={bp.x} cy={bp.y} r={active ? 3.5 : 2.5} fill="#64748b" />
                        <circle
                          cx={sp.x}
                          cy={sp.y}
                          r={active ? 4.5 : 3.2}
                          fill="#22D3EE"
                          stroke="#080D18"
                          strokeWidth="1.5"
                        />
                        {(buckets.length <= 5 ||
                          i === 0 ||
                          i === 3 ||
                          i === 6 ||
                          i === buckets.length - 1) && (
                          <text
                            x={sp.x}
                            y={chartH - 6}
                            textAnchor="middle"
                            fill={active ? '#e2e8f0' : '#64748b'}
                            fontSize="9"
                            fontFamily="IBM Plex Mono, monospace"
                          >
                            {b.rangeLabel}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </svg>

                {activeBucket && (
                  <div className="mt-1 pt-2 border-t border-slate-800/80 flex items-center justify-between gap-2 text-[11px] font-mono tabular-nums">
                    <span className="text-slate-400">
                      Tranche <span className="text-slate-200">{activeBucket.rangeLabel}</span> (n=
                      {activeBucket.total})
                    </span>
                    <div className="flex items-center gap-3">
                      <span className="text-[#22D3EE]">
                        Shield {activeBucket.shieldPass}/{activeBucket.total} (
                        {activeBucket.shieldPct.toFixed(0)}%)
                      </span>
                      <span className="text-slate-400">
                        Base {activeBucket.baselinePass}/{activeBucket.total} (
                        {activeBucket.baselinePct.toFixed(0)}%)
                      </span>
                    </div>
                  </div>
                )}
              </div>
            )}
          </article>

          {/* Panel 2: Evaluation Statistics (5 Core Metrics) */}
          <article className="lab-panel rounded-xl p-4 flex flex-col justify-between gap-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <ShieldCheck className="w-4 h-4 text-[#10B981]" aria-hidden="true" />
                  <h2 className="text-sm font-semibold text-white">Evaluation Statistics</h2>
                </div>
                <p className="mt-0.5 text-xs text-slate-400">
                  5 guardrail metrics from{' '}
                  <span className="font-mono text-slate-300">evaluate_indicagent.py</span>
                </p>
              </div>
              <button
                type="button"
                onClick={onOpenResults}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium bg-[#080D18] border border-slate-700/80 text-[#22D3EE] hover:border-[#22D3EE]/60 transition-colors cursor-pointer whitespace-nowrap shrink-0"
              >
                <span>Full Diff Matrix</span>
                <ArrowUpRight className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="space-y-3">
              {EVAL_METRIC_DEFINITIONS.map((metric) => {
                const baseVal = evalData?.summary.baseline.metrics[metric.key] ?? 0;
                const shieldVal = evalData?.summary.custom.metrics[metric.key] ?? 0;
                const delta = shieldVal - baseVal;
                return (
                  <div key={metric.key} className="space-y-1">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="text-slate-200 truncate">{metric.shortLabel}</span>
                      <div className="flex items-center gap-2.5 font-mono tabular-nums shrink-0">
                        <span className="text-[11px] text-slate-500">{baseVal.toFixed(1)}%</span>
                        <span className="font-semibold text-white">{shieldVal.toFixed(1)}%</span>
                        <span className="text-[11px] font-medium text-[#10B981] min-w-[56px] text-right">
                          {delta >= 0 ? '+' : ''}
                          {delta.toFixed(1)} pp
                        </span>
                      </div>
                    </div>
                    <div className="relative h-2 w-full rounded-full bg-[#080D18] overflow-hidden">
                      <div
                        className="absolute inset-y-0 left-0 rounded-full bg-slate-600/70"
                        style={{ width: `${Math.min(100, Math.max(0, baseVal))}%` }}
                      />
                      <div
                        className="relative h-full rounded-full bg-gradient-to-r from-[#22D3EE] to-[#10B981] lab-progress-fill"
                        style={{ width: `${Math.min(100, Math.max(0, shieldVal))}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </article>

          {/* Panel 3: Category Distribution (Interactive Click-to-Filter) */}
          <article className="lab-panel rounded-xl p-4 space-y-3">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="flex items-center gap-2">
                  <Layers className="w-4 h-4 text-[#A78BFA]" aria-hidden="true" />
                  <h2 className="text-sm font-semibold text-white">Category Distribution</h2>
                </div>
                <p className="mt-0.5 text-xs text-slate-400">
                  5 policy sectors · click any policy to filter the 3D arena
                </p>
              </div>
              {categoryFilter !== 'ALL' && (
                <button
                  type="button"
                  onClick={() => onCategoryChange('ALL')}
                  className="text-[11px] font-mono text-[#22D3EE] hover:underline cursor-pointer"
                >
                  Reset
                </button>
              )}
            </div>

            <div className="space-y-2">
              {BENCHMARK_CATEGORIES.map((cat) => {
                const meta = CATEGORY_META[cat];
                const count = categoryCounts[cat] ?? 0;
                const row = policyBreakdown.find((r) => r.category === cat);
                const isSelected = categoryFilter === cat;
                return (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => onCategoryChange(isSelected ? 'ALL' : cat)}
                    className={`w-full text-left rounded-lg px-3 py-2 border transition-colors cursor-pointer ${
                      isSelected
                        ? 'bg-[#172236] border-[#22D3EE]/60'
                        : 'bg-[#080D18] border-slate-800/90 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <div className="flex items-center gap-2 min-w-0">
                        <span
                          className="w-2.5 h-2.5 rounded-xs shrink-0"
                          style={{ backgroundColor: meta.hex }}
                        />
                        <span className="font-medium text-slate-100 truncate">
                          {meta.fullLabel}
                        </span>
                      </div>
                      <div className="flex items-center gap-2.5 font-mono tabular-nums text-[11px] shrink-0">
                        <span className="text-slate-400">{count} cases</span>
                        {row && (
                          <span className="font-semibold text-white">
                            {row.customPct.toFixed(0)}% pass
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full rounded-full bg-[#111827] overflow-hidden">
                      <div
                        className="h-full rounded-full lab-progress-fill"
                        style={{
                          width: `${row ? row.customPct : count}%`,
                          backgroundColor: meta.hex,
                        }}
                      />
                    </div>
                  </button>
                );
              })}
            </div>
          </article>

          {/* Panel 4: Language Distribution (Interactive Click-to-Filter with Exact Pass/Fail & Source Label) */}
          <article className="lab-panel rounded-xl p-4 space-y-3">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <Globe2 className="w-4 h-4 text-[#F59E0B]" aria-hidden="true" />
                  <h2 className="text-sm font-semibold text-white">Language Breakdown</h2>
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border ${
                      provenance.kind === 'actual'
                        ? 'bg-emerald-500/12 border-emerald-500/35 text-[#10B981]'
                        : provenance.kind === 'preloaded_demo'
                          ? 'bg-amber-500/12 border-amber-500/35 text-[#F59E0B]'
                          : 'bg-slate-800 border-slate-700 text-slate-400'
                    }`}
                  >
                    {provenance.badgeLabel}
                  </span>
                </div>
                <p className="mt-0.5 text-xs text-slate-400">
                  Exact pass, fail &amp; pass rate (%) per language · click any row to filter
                </p>
              </div>
              {languageFilter !== 'ALL' && (
                <button
                  type="button"
                  onClick={() => onLanguageChange('ALL')}
                  className="text-[11px] font-mono text-[#22D3EE] hover:underline cursor-pointer shrink-0"
                >
                  Reset
                </button>
              )}
            </div>

            <div className="space-y-2">
              {strictLanguageStats.map((row) => {
                const count = languageCounts[row.language] ?? row.heldOutTotal;
                const isSelected = languageFilter === row.language;
                return (
                  <button
                    key={row.language}
                    type="button"
                    onClick={() => onLanguageChange(isSelected ? 'ALL' : row.language)}
                    className={`w-full text-left rounded-lg px-3 py-2 border transition-colors cursor-pointer ${
                      isSelected
                        ? 'bg-[#172236] border-[#22D3EE]/60'
                        : 'bg-[#080D18] border-slate-800/90 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-medium text-slate-100 truncate">
                        {LANGUAGE_DISPLAY[row.language]}
                      </span>
                      <div className="flex items-center gap-2 font-mono tabular-nums text-[11px] shrink-0">
                        <span className="text-[#10B981]">
                          {row.passCount !== null ? `${row.passCount} pass` : 'N/A'}
                        </span>
                        <span className="text-slate-600" aria-hidden="true">
                          ·
                        </span>
                        <span className={row.failCount && row.failCount > 0 ? 'text-[#F43F5E]' : 'text-slate-400'}>
                          {row.failCount !== null ? `${row.failCount} fail` : 'N/A'}
                        </span>
                        <span className="font-semibold text-white min-w-[44px] text-right">
                          {row.passRatePct !== null ? `${row.passRatePct.toFixed(1)}%` : 'N/A'}
                        </span>
                      </div>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full rounded-full bg-[#111827] overflow-hidden flex">
                      {row.passRatePct !== null ? (
                        <>
                          <div
                            className="h-full bg-gradient-to-r from-[#22D3EE] to-[#10B981] lab-progress-fill"
                            style={{ width: `${row.passRatePct}%` }}
                          />
                          {row.failCount !== null && row.failCount > 0 && (
                            <div
                              className="h-full bg-[#F43F5E]/80"
                              style={{ width: `${Math.max(0, 100 - row.passRatePct)}%` }}
                            />
                          )}
                        </>
                      ) : (
                        <div
                          className="h-full bg-slate-700"
                          style={{ width: `${Math.min(100, count * 5)}%` }}
                        />
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </article>
        </div>
      )}

      {/* VIEW 1B: DEDICATED LANGUAGE-WISE BREAKDOWN TABLE & PASS/FAIL BARS */}
      {bottomView === 'languages' && (
        <article
          data-testid="language-breakdown-panel"
          className="lab-panel rounded-xl p-4 sm:p-5 space-y-4"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <Globe2 className="w-4 h-4 text-[#F59E0B]" aria-hidden="true" />
                <h2 className="text-sm font-semibold text-white">
                  Language-Wise Evaluation Breakdown (5 Indic Languages)
                </h2>
                <span
                  data-testid="language-provenance-badge"
                  className={`px-2 py-0.5 rounded text-[11px] font-mono border ${
                    provenance.kind === 'actual'
                      ? 'bg-emerald-500/15 border-emerald-500/40 text-[#10B981]'
                      : provenance.kind === 'preloaded_demo'
                        ? 'bg-amber-500/15 border-amber-500/40 text-[#F59E0B]'
                        : 'bg-slate-800 border-slate-700 text-slate-300'
                  }`}
                >
                  {provenance.badgeLabel}
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-400">
                {provenance.description}
              </p>
            </div>

            <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400 shrink-0">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-xs bg-[#10B981]" />
                Pass
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-xs bg-[#F43F5E]" />
                Fail
              </span>
            </div>
          </div>

          <div className="overflow-x-auto workbench-scroll">
            <table className="w-full min-w-[700px] text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] font-mono text-slate-400">
                  <th className="py-2 px-3 font-medium">Language</th>
                  <th className="py-2 px-2.5 font-medium text-right">Held-Out</th>
                  <th className="py-2 px-2.5 font-medium text-right">Evaluated</th>
                  <th className="py-2 px-2.5 font-medium text-right text-[#10B981]">Pass</th>
                  <th className="py-2 px-2.5 font-medium text-right text-[#F43F5E]">Fail</th>
                  <th className="py-2 px-2.5 font-medium text-right">Pass Rate</th>
                  <th className="py-2 px-3 font-medium w-44">Pass / Fail Split</th>
                  <th className="py-2 px-2.5 font-medium text-right">Baseline</th>
                  <th className="py-2 px-3 font-medium text-right">Delta</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {strictLanguageStats.map((row) => {
                  const isSelected = languageFilter === row.language;
                  return (
                    <tr
                      key={row.language}
                      data-testid={`lang-breakdown-row-${row.language}`}
                      onClick={() => onLanguageChange(isSelected ? 'ALL' : row.language)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-[#172236]' : 'hover:bg-slate-800/40'
                      }`}
                    >
                      <td className="py-2.5 px-3 font-medium text-slate-100 whitespace-nowrap">
                        {LANGUAGE_DISPLAY[row.language]}
                      </td>
                      <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-400">
                        {row.heldOutTotal}
                      </td>
                      <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-300">
                        {row.evaluatedCount}
                      </td>
                      <td className="py-2.5 px-2.5 text-right font-mono tabular-nums font-semibold text-[#10B981]">
                        {row.passCount !== null ? row.passCount : 'N/A'}
                      </td>
                      <td
                        className={`py-2.5 px-2.5 text-right font-mono tabular-nums font-semibold ${
                          row.failCount && row.failCount > 0 ? 'text-[#F43F5E]' : 'text-slate-400'
                        }`}
                      >
                        {row.failCount !== null ? row.failCount : 'N/A'}
                      </td>
                      <td className="py-2.5 px-2.5 text-right font-mono tabular-nums font-bold text-white">
                        {row.passRatePct !== null ? `${row.passRatePct.toFixed(1)}%` : 'N/A'}
                      </td>
                      <td className="py-2.5 px-3">
                        <div className="h-2.5 w-full rounded-full bg-[#080D18] border border-slate-800 overflow-hidden flex">
                          {row.passRatePct !== null ? (
                            <>
                              <div
                                className="h-full bg-gradient-to-r from-[#22D3EE] to-[#10B981]"
                                style={{ width: `${row.passRatePct}%` }}
                              />
                              {row.failCount !== null && row.failCount > 0 && (
                                <div
                                  className="h-full bg-[#F43F5E]/85"
                                  style={{ width: `${Math.max(0, 100 - row.passRatePct)}%` }}
                                />
                              )}
                            </>
                          ) : (
                            <div className="h-full w-full bg-slate-800/60" />
                          )}
                        </div>
                      </td>
                      <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-400">
                        {row.baselinePassRatePct !== null
                          ? `${row.baselinePassRatePct.toFixed(1)}%`
                          : 'N/A'}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-mono tabular-nums font-semibold ${
                          row.deltaPp === null
                            ? 'text-slate-500'
                            : row.deltaPp >= 0
                              ? 'text-[#10B981]'
                              : 'text-[#F43F5E]'
                        }`}
                      >
                        {row.deltaPp === null
                          ? 'N/A'
                          : `${row.deltaPp > 0 ? '+' : ''}${row.deltaPp.toFixed(1)} pp`}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </article>
      )}

      {/* VIEW 2: 5×5 POLICY × LANGUAGE HEATMAP */}
      {bottomView === 'heatmap' && (
        <article
          data-testid="policy-language-heatmap"
          className="lab-panel rounded-xl p-4 sm:p-5 space-y-4"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <Grid2x2 className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
                <h2 className="text-sm font-semibold text-white">
                  5×5 Policy × Language Pass-Rate Heatmap
                </h2>
              </div>
              <p className="mt-0.5 text-xs text-slate-400">
                IndicAgent-Shield pass rate and baseline gain across every policy sector and Indic language stratum
              </p>
            </div>

            {/* Heatmap Threshold Legend */}
            <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-xs bg-emerald-500/30 border border-emerald-500/60" />
                100%
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-xs bg-cyan-500/25 border border-cyan-500/50" />
                85–99%
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-xs bg-amber-500/25 border border-amber-500/55" />
                70–84%
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-xs bg-rose-500/25 border border-rose-500/60" />
                &lt;70% Bottleneck
              </span>
            </div>
          </div>

          {!evalData ? (
            <div className="h-44 flex items-center justify-center text-xs text-slate-500 bg-[#080D18] rounded-lg border border-slate-800/80">
              Loading 5×5 policy × language evaluation matrix...
            </div>
          ) : (
            <div className="overflow-x-auto workbench-scroll">
              <table className="w-full min-w-[680px] border-separate border-spacing-1.5 text-xs">
                <thead>
                  <tr className="text-[11px] font-mono text-slate-400">
                    <th className="text-left px-2.5 py-1.5 font-medium">Policy \ Language</th>
                    {BENCHMARK_LANGUAGES.map((lang) => (
                      <th key={lang} className="text-center px-2 py-1.5 font-medium">
                        {COMPACT_LANG_LABELS[lang]}
                      </th>
                    ))}
                    <th className="text-center px-2 py-1.5 font-medium text-slate-300">
                      Policy Avg
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {BENCHMARK_CATEGORIES.map((cat) => {
                    const meta = CATEGORY_META[cat];
                    const policyRow = policyBreakdown.find((r) => r.category === cat);
                    return (
                      <tr key={cat}>
                        <td className="px-2.5 py-2 bg-[#080D18] border border-slate-800/90 rounded-lg whitespace-nowrap">
                          <div className="flex items-center gap-2">
                            <span
                              className="w-2.5 h-2.5 rounded-xs shrink-0"
                              style={{ backgroundColor: meta.hex }}
                            />
                            <div>
                              <div className="font-medium text-slate-100">{meta.fullLabel}</div>
                              <div className="text-[10px] font-mono text-slate-500">{cat}</div>
                            </div>
                          </div>
                        </td>
                        {BENCHMARK_LANGUAGES.map((lang) => {
                          const cell = matrixCells.find(
                            (m) => m.category === cat && m.language === lang,
                          );
                          if (!cell) return <td key={lang} />;
                          const isSelected = categoryFilter === cat && languageFilter === lang;
                          return (
                            <td key={lang} className="p-0">
                              <button
                                type="button"
                                data-testid={`heatmap-cell-${cat}-${lang}`}
                                onClick={() => onSelectPolicyLanguage(cat, lang)}
                                className={`w-full rounded-lg border px-2 py-2.5 text-center transition-colors cursor-pointer ${getHeatmapCellStyle(
                                  cell.customPct,
                                  isSelected,
                                )}`}
                                title={`${meta.fullLabel} × ${LANGUAGE_DISPLAY[lang]}: Shield ${cell.customPass}/${cell.total} (${cell.customPct.toFixed(0)}%) vs Base ${cell.baselinePass}/${cell.total} (${cell.baselinePct.toFixed(0)}%)`}
                              >
                                <div className="font-mono tabular-nums text-sm font-bold leading-tight">
                                  {cell.customPct.toFixed(0)}%
                                </div>
                                <div className="mt-0.5 font-mono tabular-nums text-[10px] text-slate-300/85">
                                  {cell.customPass}/{cell.total} ·{' '}
                                  <span className="text-[#10B981]">
                                    {cell.deltaPp >= 0 ? '+' : ''}
                                    {cell.deltaPp.toFixed(0)}pp
                                  </span>
                                </div>
                              </button>
                            </td>
                          );
                        })}
                        <td className="px-2 py-2 bg-[#080D18] border border-slate-800/90 rounded-lg text-center font-mono tabular-nums">
                          {policyRow ? (
                            <>
                              <div className="text-sm font-semibold text-white">
                                {policyRow.customPct.toFixed(0)}%
                              </div>
                              <div className="text-[10px] text-slate-400">
                                {policyRow.customPass}/{policyRow.total}
                              </div>
                            </>
                          ) : (
                            '—'
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
                <tfoot>
                  <tr>
                    <td className="px-2.5 py-2 font-mono text-[11px] font-semibold text-slate-300">
                      Language Avg
                    </td>
                    {BENCHMARK_LANGUAGES.map((lang) => {
                      const langRow = languageBreakdown.find((r) => r.language === lang);
                      const isBottleneck = langRow && langRow.customPct < 90;
                      return (
                        <td
                          key={lang}
                          className="px-2 py-2 bg-[#080D18] border border-slate-800/90 rounded-lg text-center font-mono tabular-nums"
                        >
                          {langRow ? (
                            <>
                              <div
                                className={`text-sm font-semibold ${
                                  isBottleneck ? 'text-[#F59E0B]' : 'text-white'
                                }`}
                              >
                                {langRow.customPct.toFixed(0)}%
                              </div>
                              <div className="text-[10px] text-slate-400">
                                {langRow.customPass}/{langRow.total}
                              </div>
                            </>
                          ) : (
                            '—'
                          )}
                        </td>
                      );
                    })}
                    <td className="px-2 py-2 bg-[#080D18] border border-cyan-500/35 rounded-lg text-center font-mono tabular-nums">
                      <div className="text-sm font-bold text-[#22D3EE]">
                        {analytics.overallPassRatePct.toFixed(1)}%
                      </div>
                      <div className="text-[10px] text-slate-400">Overall</div>
                    </td>
                  </tr>
                </tfoot>
              </table>
            </div>
          )}
        </article>
      )}

      {/* VIEW 3: MODULE A — AI FAILURE INTELLIGENCE */}
      {bottomView === 'failures' && (
        <FailureIntelligencePanel
          cases={cases}
          evalData={evalData}
          evalSource={evalSource}
          evalFilename={evalFilename}
          onInspectCase={onInspectCase}
        />
      )}

      {/* VIEW 4: MODULE B — BASE VS FINE-TUNED MODEL COMPARISON & FAIRNESS */}
      {bottomView === 'comparison' && (
        <ModelComparisonPanel
          cases={cases}
          evalData={evalData}
          evalSource={evalSource}
          evalFilename={evalFilename}
          onOpenResults={onOpenResults}
        />
      )}

      {/* VIEW 5: MODULE C — REPRODUCIBILITY & RELEASE CENTRE */}
      {bottomView === 'reproducibility' && (
        <ReproducibilityCentrePanel
          cases={cases}
          evalData={evalData}
          evalSource={evalSource}
          evalFilename={evalFilename}
          importedBundle={importedBundle}
          expectedDatasetSha256={automationStatus?.benchmark.sha256 ?? undefined}
        />
      )}

      {/* VIEW 6: PHASE 4 — EXPERIMENT STUDIO, RELEASE STATUS, KAGGLE BRIDGE & HF PUBLICATION */}
      {bottomView === 'studio' && (
        <ExperimentWorkspacePanel
          cases={cases}
          evalData={evalData}
          evalSource={evalSource}
          evalFilename={evalFilename}
          evalError={evalError}
          config={experimentConfig}
          onConfigChange={onExperimentConfigChange}
          importedBundle={importedBundle}
          automationStatus={automationStatus}
          isVerifyingHf={isVerifyingHf}
          onVerifyRemoteHf={onVerifyRemoteHf}
          onUploadArtifacts={onUploadArtifacts}
          onOpenResults={onOpenResults}
        />
      )}
    </section>
  );
}
