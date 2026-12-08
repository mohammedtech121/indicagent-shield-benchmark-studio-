import { useMemo } from 'react';
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  GitCompare,
  Info,
  Minus,
  Scale,
  ShieldCheck,
} from 'lucide-react';
import type { BenchmarkCase, EvalPredictionsPayload } from '../types/benchmark';
import { CATEGORY_META } from '../utils/benchmark';
import type { EvalDataSourceKind } from '../utils/evalResults';
import { computeModelComparisonReport } from '../utils/researchIntelligence';

interface ModelComparisonPanelProps {
  cases: BenchmarkCase[];
  evalData: EvalPredictionsPayload | null;
  evalSource: EvalDataSourceKind;
  evalFilename: string;
  onOpenResults: () => void;
}

function fmtPct(val: number | null): string {
  return val === null ? 'N/A' : `${val.toFixed(1)}%`;
}

function fmtNum(val: number | null): string {
  return val === null ? 'N/A' : String(val);
}

function fmtDelta(val: number | null): string {
  if (val === null) return 'N/A';
  return `${val > 0 ? '+' : ''}${val.toFixed(1)} pp`;
}

export function ModelComparisonPanel({
  cases,
  evalData,
  evalSource,
  evalFilename,
  onOpenResults,
}: ModelComparisonPanelProps) {
  const report = useMemo(
    () => computeModelComparisonReport(cases, evalData, evalSource, evalFilename),
    [cases, evalData, evalSource, evalFilename],
  );

  const bannerTone =
    report.status === 'CONTROLLED_EVALUATION'
      ? 'bg-emerald-950/30 border-emerald-500/40 text-emerald-100'
      : report.status === 'PRELOADED_DEMO_COMPARISON'
        ? 'bg-amber-950/30 border-amber-500/40 text-amber-100'
        : 'bg-rose-950/30 border-rose-500/40 text-rose-100';

  return (
    <article
      data-testid="model-comparison-panel"
      className="lab-panel rounded-xl p-4 sm:p-5 space-y-5"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <GitCompare className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-white">
              Base vs Fine-Tuned Model Comparison &amp; Cross-Lingual Fairness
            </h2>
            <span
              data-testid="comparison-provenance-badge"
              className={`px-2 py-0.5 rounded text-[11px] font-mono border ${
                report.status === 'CONTROLLED_EVALUATION'
                  ? 'bg-emerald-500/15 border-emerald-500/40 text-[#10B981]'
                  : report.status === 'PRELOADED_DEMO_COMPARISON'
                    ? 'bg-amber-500/15 border-amber-500/40 text-[#F59E0B]'
                    : 'bg-rose-500/15 border-rose-500/40 text-[#F43F5E]'
              }`}
            >
              {report.isControlledExperiment
                ? 'Controlled Evaluation (100/100 Paired)'
                : report.provenance.badgeLabel}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Paired evaluation comparing Base <code className="text-slate-200">{report.baseModelName}</code>{' '}
            against Fine-Tuned <code className="text-[#22D3EE]">IndicAgent-Shield</code> (Adaption
            AutoScientist LoRA) on <code className="text-slate-300">indicagent_bench.jsonl</code>.
          </p>
        </div>

        <button
          type="button"
          onClick={onOpenResults}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#080D18] border border-slate-700/80 text-[#22D3EE] hover:border-[#22D3EE]/70 transition-colors cursor-pointer whitespace-nowrap"
        >
          <span>Upload eval_predictions.json</span>
          <ArrowUpRight className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Strict Comparison Integrity & Provenance Banner */}
      <div
        data-testid="comparison-integrity-banner"
        className={`rounded-lg border px-3.5 py-2.5 text-xs flex items-start gap-2.5 ${bannerTone}`}
      >
        {report.status === 'CONTROLLED_EVALUATION' ? (
          <ShieldCheck className="w-4 h-4 text-[#10B981] shrink-0 mt-0.5" />
        ) : (
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
        )}
        <div className="space-y-0.5">
          <div className="font-semibold">{report.statusTitle}</div>
          <p className="text-[11px] opacity-90 leading-relaxed">{report.statusExplanation}</p>
        </div>
      </div>

      {/* When Base or Custom Predictions Are Unavailable */}
      {!report.isComparisonAvailable ? (
        <div className="rounded-lg bg-[#080D18] border border-slate-800 p-5 space-y-2">
          <div className="text-xs font-semibold text-white">
            Model Comparison: NOT AVAILABLE
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Both models must be evaluated on the same 100 held-out cases from{' '}
            <code className="text-cyan-300">indicagent_bench.jsonl</code> under identical scoring
            criteria. Run{' '}
            <code className="text-cyan-300">
              python3 evaluate_indicagent.py --baseline_model Qwen/Qwen3.5-2B --custom_model
              &quot;$MODEL_PATH&quot; --load_in_4bit
            </code>{' '}
            and upload <code className="text-cyan-300">eval_predictions.json</code> in Evaluation
            Results.
          </p>
        </div>
      ) : (
        <>
          {/* A. Overall Comparison Strip */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
            {/* Base Model Card */}
            <div className="rounded-lg bg-[#080D18] border border-slate-800/90 p-3.5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                  Base Model
                </span>
                <span className="text-[10px] font-mono text-slate-500">
                  {report.baseOverall.evaluatedCount}/{report.heldOutTotal} eval
                </span>
              </div>
              <div className="text-xs font-mono text-slate-200 truncate">
                {report.baseModelName}
              </div>
              <div className="flex items-baseline justify-between pt-1">
                <span className="text-2xl font-mono font-bold tabular-nums text-slate-200">
                  {fmtPct(report.baseOverall.passRatePct)}
                </span>
                <span className="text-[11px] font-mono tabular-nums text-slate-400">
                  Fail: {fmtPct(report.baseOverall.failRatePct)}
                </span>
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-400">
                Pass: <span className="text-slate-200">{fmtNum(report.baseOverall.passCount)}</span>{' '}
                · Fail:{' '}
                <span className="text-[#F43F5E]">{fmtNum(report.baseOverall.failCount)}</span>
              </div>
            </div>

            {/* Fine-Tuned Model Card */}
            <div className="rounded-lg bg-[#080D18] border border-cyan-500/35 p-3.5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-mono uppercase tracking-wider text-[#22D3EE]">
                  Fine-Tuned Model
                </span>
                <span className="text-[10px] font-mono text-slate-400">
                  {report.customOverall.evaluatedCount}/{report.heldOutTotal} eval
                </span>
              </div>
              <div className="text-xs font-mono text-white truncate">
                IndicAgent-Shield (LoRA r32/α64)
              </div>
              <div className="flex items-baseline justify-between pt-1">
                <span className="text-2xl font-mono font-bold tabular-nums text-[#22D3EE]">
                  {fmtPct(report.customOverall.passRatePct)}
                </span>
                <span className="text-[11px] font-mono tabular-nums text-slate-400">
                  Fail: {fmtPct(report.customOverall.failRatePct)}
                </span>
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-400">
                Pass:{' '}
                <span className="text-[#10B981]">{fmtNum(report.customOverall.passCount)}</span> ·
                Fail:{' '}
                <span className="text-[#F43F5E]">{fmtNum(report.customOverall.failCount)}</span>
              </div>
            </div>

            {/* Absolute Percentage-Point Delta Card */}
            <div className="rounded-lg bg-[#080D18] border border-emerald-500/35 p-3.5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-mono uppercase tracking-wider text-[#10B981]">
                  Absolute Gain
                </span>
                <span className="text-[10px] font-mono text-slate-400">
                  Paired: {report.pairedCaseCount}/{report.heldOutTotal}
                </span>
              </div>
              <div className="text-xs text-slate-300">Pass Rate Difference (Shield − Base)</div>
              <div className="flex items-baseline justify-between pt-1">
                <span
                  className={`text-2xl font-mono font-bold tabular-nums ${
                    report.overallDeltaPp !== null && report.overallDeltaPp >= 0
                      ? 'text-[#10B981]'
                      : 'text-[#F43F5E]'
                  }`}
                >
                  {fmtDelta(report.overallDeltaPp)}
                </span>
              </div>
              <div className="text-[11px] font-mono text-slate-400">
                Policies: <span className="text-[#10B981]">{report.policySummary.improved} ↑</span>{' '}
                · <span className="text-[#F43F5E]">{report.policySummary.regressed} ↓</span> ·{' '}
                <span>{report.policySummary.unchanged} =</span>
              </div>
            </div>
          </div>

          {/* B. Language-wise Comparison Table */}
          <div className="space-y-2">
            <h3 className="text-xs font-semibold text-white">
              Language-Wise Model Comparison (5 Indic Languages)
            </h3>
            <div className="overflow-x-auto workbench-scroll rounded-lg border border-slate-800/90 bg-[#080D18]">
              <table className="w-full min-w-[700px] text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] font-mono text-slate-400 bg-[#0B1220]">
                    <th className="py-2 px-3 font-medium">Language</th>
                    <th className="py-2 px-2.5 font-medium text-right">Sample (n)</th>
                    <th className="py-2 px-2.5 font-medium text-right">Base Pass</th>
                    <th className="py-2 px-2.5 font-medium text-right text-[#22D3EE]">
                      Shield Pass
                    </th>
                    <th className="py-2 px-2.5 font-medium text-right">Abs. Gap</th>
                    <th className="py-2 px-3 font-medium text-right">Missing Records</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {report.byLanguage.map((row) => (
                    <tr key={row.language} className="hover:bg-slate-800/30 transition-colors">
                      <td className="py-2.5 px-3 font-medium text-slate-100 whitespace-nowrap">
                        {row.languageLabel}
                      </td>
                      <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-300">
                        {row.customEvaluated}/{row.heldOutTotal}
                      </td>
                      <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-400">
                        {fmtPct(row.basePassRatePct)}
                      </td>
                      <td className="py-2.5 px-2.5 text-right font-mono tabular-nums font-semibold text-white">
                        {fmtPct(row.customPassRatePct)}
                      </td>
                      <td
                        className={`py-2.5 px-2.5 text-right font-mono tabular-nums font-semibold ${
                          row.deltaPp === null
                            ? 'text-slate-500'
                            : row.deltaPp >= 0
                              ? 'text-[#10B981]'
                              : 'text-[#F43F5E]'
                        }`}
                      >
                        {fmtDelta(row.deltaPp)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-400">
                        {row.missingBaseCount === 0 && row.missingCustomCount === 0
                          ? '0'
                          : `Base: ${row.missingBaseCount} / Shield: ${row.missingCustomCount}`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* C. Policy-wise Comparison Table */}
          <div className="space-y-2">
            <h3 className="text-xs font-semibold text-white">
              Policy-Wise Improvements, Regressions &amp; Failure Distribution
            </h3>
            <div className="overflow-x-auto workbench-scroll rounded-lg border border-slate-800/90 bg-[#080D18]">
              <table className="w-full min-w-[700px] text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] font-mono text-slate-400 bg-[#0B1220]">
                    <th className="py-2 px-3 font-medium">Policy</th>
                    <th className="py-2 px-2.5 font-medium text-right">Base Pass</th>
                    <th className="py-2 px-2.5 font-medium text-right text-[#22D3EE]">
                      Shield Pass
                    </th>
                    <th className="py-2 px-2.5 font-medium text-right">Delta</th>
                    <th className="py-2 px-2.5 font-medium text-center">Status</th>
                    <th className="py-2 px-3 font-medium text-right">Failures (Base → Shield)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {report.byPolicy.map((row) => {
                    const meta = CATEGORY_META[row.category];
                    return (
                      <tr key={row.category} className="hover:bg-slate-800/30 transition-colors">
                        <td className="py-2.5 px-3 whitespace-nowrap">
                          <div className="flex items-center gap-2">
                            <span
                              className="w-2.5 h-2.5 rounded-xs shrink-0"
                              style={{ backgroundColor: meta.hex }}
                            />
                            <span className="font-medium text-slate-100">{row.policyLabel}</span>
                            <span className="text-[10px] font-mono text-slate-500">
                              (n={row.heldOutTotal})
                            </span>
                          </div>
                        </td>
                        <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-400">
                          {fmtPct(row.basePassRatePct)}
                        </td>
                        <td className="py-2.5 px-2.5 text-right font-mono tabular-nums font-semibold text-white">
                          {fmtPct(row.customPassRatePct)}
                        </td>
                        <td
                          className={`py-2.5 px-2.5 text-right font-mono tabular-nums font-semibold ${
                            row.deltaPp === null
                              ? 'text-slate-500'
                              : row.deltaPp > 0
                                ? 'text-[#10B981]'
                                : row.deltaPp < 0
                                  ? 'text-[#F43F5E]'
                                  : 'text-slate-300'
                          }`}
                        >
                          {fmtDelta(row.deltaPp)}
                        </td>
                        <td className="py-2.5 px-2.5 text-center">
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono border ${
                              row.direction === 'Improved'
                                ? 'bg-emerald-500/12 border-emerald-500/35 text-[#10B981]'
                                : row.direction === 'Regressed'
                                  ? 'bg-rose-500/12 border-rose-500/35 text-[#F43F5E]'
                                  : 'bg-slate-800 border-slate-700 text-slate-300'
                            }`}
                          >
                            {row.direction === 'Improved' && (
                              <ArrowUpRight className="w-3 h-3" />
                            )}
                            {row.direction === 'Regressed' && (
                              <ArrowDownRight className="w-3 h-3" />
                            )}
                            {row.direction === 'Unchanged' && <Minus className="w-3 h-3" />}
                            <span>{row.direction}</span>
                          </span>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-300">
                          {fmtNum(row.baseFailCount)} →{' '}
                          <span
                            className={
                              row.customFailCount && row.customFailCount > 0
                                ? 'text-[#F43F5E] font-semibold'
                                : 'text-[#10B981] font-semibold'
                            }
                          >
                            {fmtNum(row.customFailCount)}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* D. Cross-Lingual Consistency / Fairness Descriptive Analysis */}
          <div
            data-testid="cross-lingual-fairness-card"
            className="rounded-lg bg-[#080D18] border border-slate-800/90 p-4 space-y-3"
          >
            <div className="flex items-center gap-2">
              <Scale className="w-4 h-4 text-[#A78BFA]" aria-hidden="true" />
              <h3 className="text-xs font-semibold text-white">
                Cross-Lingual Consistency &amp; Fairness (Descriptive Statistics)
              </h3>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {[
                {
                  title: `Base (${report.baseModelName})`,
                  stats: report.fairness.base,
                  accent: 'text-slate-200',
                },
                {
                  title: 'Fine-Tuned (IndicAgent-Shield)',
                  stats: report.fairness.custom,
                  accent: 'text-[#22D3EE]',
                },
              ].map((panel) => (
                <div
                  key={panel.title}
                  className="rounded-md bg-[#111827] border border-slate-800 p-3 space-y-2 text-xs"
                >
                  <div className={`font-semibold ${panel.accent}`}>{panel.title}</div>
                  <div className="grid grid-cols-2 gap-2 font-mono tabular-nums text-[11px]">
                    <div>
                      <span className="text-slate-500">Min / Max: </span>
                      <span className="text-slate-200">
                        {fmtPct(panel.stats.minPassRatePct)} / {fmtPct(panel.stats.maxPassRatePct)}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500">Max−Min Spread: </span>
                      <span className="text-white font-semibold">
                        {panel.stats.rangeGapPp !== null
                          ? `${panel.stats.rangeGapPp.toFixed(1)} pp`
                          : 'N/A'}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500">Mean: </span>
                      <span className="text-slate-200">{fmtPct(panel.stats.meanPassRatePct)}</span>
                    </div>
                    <div>
                      <span className="text-slate-500">Std Dev (σ): </span>
                      <span className="text-slate-200">
                        {panel.stats.stdDevPp !== null
                          ? `${panel.stats.stdDevPp.toFixed(1)} pp`
                          : 'N/A'}
                      </span>
                    </div>
                  </div>
                  <div className="text-[11px] text-slate-400 pt-1 border-t border-slate-800/80">
                    Lowest:{' '}
                    <span className="text-slate-200">{panel.stats.lowestLanguage ?? 'N/A'}</span> ·
                    Highest:{' '}
                    <span className="text-slate-200">{panel.stats.highestLanguage ?? 'N/A'}</span>
                  </div>
                </div>
              ))}
            </div>

            <div className="text-[11px] text-slate-400 flex items-start gap-2 pt-1">
              <Info className="w-3.5 h-3.5 text-[#A78BFA] shrink-0 mt-0.5" />
              <span>{report.fairness.methodologyNote}</span>
            </div>
          </div>
        </>
      )}
    </article>
  );
}
