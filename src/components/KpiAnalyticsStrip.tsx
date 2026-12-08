import { CheckCircle2, Database, ShieldAlert, TrendingUp } from 'lucide-react';
import type { DashboardAnalytics } from '../utils/evalResults';

interface KpiAnalyticsStripProps {
  analytics: DashboardAnalytics;
  loading: boolean;
  isFiltered: boolean;
  evalSource: 'disk' | 'sample' | 'uploaded';
}

export function KpiAnalyticsStrip({
  analytics,
  loading,
  isFiltered,
  evalSource,
}: KpiAnalyticsStripProps) {
  if (loading) {
    return (
      <section
        aria-label="Evaluation summary metrics loading"
        className="grid grid-cols-2 lg:grid-cols-4 gap-3.5"
      >
        {Array.from({ length: 4 }).map((_, idx) => (
          <div
            key={idx}
            className="lab-panel rounded-xl p-4 h-[108px] animate-pulse flex flex-col justify-between"
          >
            <div className="h-3 w-24 rounded bg-slate-800" />
            <div className="h-7 w-20 rounded bg-slate-800" />
            <div className="h-1.5 w-full rounded bg-slate-800/80" />
          </div>
        ))}
      </section>
    );
  }

  const passPct = analytics.evaluatedCount > 0 ? analytics.overallPassRatePct : 0;
  const failPct =
    analytics.evaluatedCount > 0
      ? Number(((analytics.failedEvaluations / analytics.evaluatedCount) * 100).toFixed(1))
      : 0;
  const coveragePct =
    analytics.datasetTotal > 0
      ? Math.round((analytics.totalCases / analytics.datasetTotal) * 100)
      : 0;

  return (
    <section
      aria-label="Evaluation KPI analytics"
      data-testid="kpi-analytics-strip"
      className="grid grid-cols-2 lg:grid-cols-4 gap-3.5"
    >
      {/* Card 1: Total Test Cases */}
      <article className="lab-panel lab-card-hover rounded-xl px-4 py-3.5 flex flex-col justify-between gap-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-slate-400 truncate">Total Test Cases</span>
          <Database className="w-4 h-4 text-[#22D3EE] shrink-0" aria-hidden="true" />
        </div>
        <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-0.5 sm:gap-2">
          <span
            data-testid="kpi-total-cases"
            className="text-2xl font-bold tracking-tight text-white font-mono tabular-nums"
          >
            {analytics.totalCases}
          </span>
          <span className="text-[11px] font-mono tabular-nums text-slate-400 truncate">
            {isFiltered ? `of ${analytics.datasetTotal} active` : '5 policies × 5 langs'}
          </span>
        </div>
        <div className="h-1.5 w-full rounded-full bg-[#080D18] overflow-hidden">
          <div
            className="h-full rounded-full bg-[#22D3EE] lab-progress-fill"
            style={{ width: `${coveragePct}%` }}
          />
        </div>
      </article>

      {/* Card 2: Successful Evaluations */}
      <article className="lab-panel lab-card-hover rounded-xl px-4 py-3.5 flex flex-col justify-between gap-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-slate-400 truncate">Successful Evaluations</span>
          <CheckCircle2 className="w-4 h-4 text-[#10B981] shrink-0" aria-hidden="true" />
        </div>
        <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-0.5 sm:gap-2">
          <span
            data-testid="kpi-successful-evals"
            className="text-2xl font-bold tracking-tight text-[#10B981] font-mono tabular-nums"
          >
            {analytics.successfulEvaluations}
          </span>
          <span className="text-[11px] font-mono tabular-nums text-slate-400 truncate">
            {analytics.evaluatedCount > 0
              ? `${analytics.successfulEvaluations}/${analytics.evaluatedCount} Shield pass`
              : 'Awaiting eval'}
          </span>
        </div>
        <div className="h-1.5 w-full rounded-full bg-[#080D18] overflow-hidden">
          <div
            className="h-full rounded-full bg-[#10B981] lab-progress-fill"
            style={{ width: `${Math.min(100, Math.max(0, passPct))}%` }}
          />
        </div>
      </article>

      {/* Card 3: Failed Evaluations */}
      <article className="lab-panel lab-card-hover rounded-xl px-4 py-3.5 flex flex-col justify-between gap-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-slate-400 truncate">Failed Evaluations</span>
          <ShieldAlert className="w-4 h-4 text-[#F43F5E] shrink-0" aria-hidden="true" />
        </div>
        <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-0.5 sm:gap-2">
          <span
            data-testid="kpi-failed-evals"
            className="text-2xl font-bold tracking-tight text-[#F43F5E] font-mono tabular-nums"
          >
            {analytics.failedEvaluations}
          </span>
          <span className="text-[11px] font-mono tabular-nums text-slate-400 truncate">
            {analytics.evaluatedCount > 0 ? `${failPct.toFixed(1)}% failure rate` : 'No eval data'}
          </span>
        </div>
        <div className="h-1.5 w-full rounded-full bg-[#080D18] overflow-hidden">
          <div
            className="h-full rounded-full bg-[#F43F5E] lab-progress-fill"
            style={{ width: `${Math.min(100, Math.max(0, failPct))}%` }}
          />
        </div>
      </article>

      {/* Card 4: Overall Pass Rate */}
      <article className="lab-panel lab-card-hover rounded-xl px-4 py-3.5 flex flex-col justify-between gap-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-slate-400 truncate">Overall Pass Rate</span>
          <TrendingUp className="w-4 h-4 text-[#A78BFA] shrink-0" aria-hidden="true" />
        </div>
        <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-0.5 sm:gap-2">
          <span
            data-testid="kpi-pass-rate"
            className="text-2xl font-bold tracking-tight text-white font-mono tabular-nums"
          >
            {analytics.evaluatedCount > 0 ? `${passPct.toFixed(1)}%` : '—'}
          </span>
          <span
            className={`text-[11px] font-mono tabular-nums font-medium truncate ${
              analytics.passRateDeltaPp >= 0 ? 'text-[#22D3EE]' : 'text-[#F43F5E]'
            }`}
          >
            {analytics.evaluatedCount > 0
              ? `${analytics.passRateDeltaPp >= 0 ? '+' : ''}${analytics.passRateDeltaPp.toFixed(1)} pp vs base`
              : evalSource === 'sample'
                ? 'Preview'
                : 'Live'}
          </span>
        </div>
        <div className="h-1.5 w-full rounded-full bg-[#080D18] overflow-hidden">
          <div
            className="h-full rounded-full bg-gradient-to-r from-[#22D3EE] to-[#A78BFA] lab-progress-fill"
            style={{ width: `${Math.min(100, Math.max(0, passPct))}%` }}
          />
        </div>
      </article>
    </section>
  );
}
