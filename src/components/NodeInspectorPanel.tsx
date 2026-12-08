import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Copy,
  Crosshair,
  ExternalLink,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import type { BenchmarkCase } from '../types/benchmark';
import { computeFailureDiff, type CaseComparisonRow } from '../utils/evalResults';
import { CATEGORY_META, LANGUAGE_DISPLAY } from '../utils/benchmark';

interface NodeInspectorPanelProps {
  selectedCase: BenchmarkCase | null;
  comparison: CaseComparisonRow | null;
  filteredCases: BenchmarkCase[];
  failuresOnly?: boolean;
  onSelectCase: (caseId: string) => void;
  onFocusIn3D: (caseId: string) => void;
  onOpenWorkbench: () => void;
}

export function NodeInspectorPanel({
  selectedCase,
  comparison,
  filteredCases,
  failuresOnly = false,
  onSelectCase,
  onFocusIn3D,
  onOpenWorkbench,
}: NodeInspectorPanelProps) {
  const [copied, setCopied] = useState(false);

  const currentIdx = selectedCase
    ? filteredCases.findIndex((c) => c.id === selectedCase.id)
    : -1;

  const failureDiff = useMemo(() => {
    if (!selectedCase || !comparison || comparison.customPassed) return null;
    return computeFailureDiff(selectedCase, comparison);
  }, [selectedCase, comparison]);

  const handleStep = (delta: number) => {
    if (filteredCases.length === 0) return;
    const baseIdx = currentIdx >= 0 ? currentIdx : 0;
    const nextIdx = (baseIdx + delta + filteredCases.length) % filteredCases.length;
    const nextCase = filteredCases[nextIdx];
    onSelectCase(nextCase.id);
    onFocusIn3D(nextCase.id);
  };

  const handleCopyJson = async () => {
    if (!selectedCase) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(selectedCase, null, 2));
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable in restricted context
    }
  };

  return (
    <aside
      aria-label="3D Node Inspector"
      data-testid="node-inspector-panel"
      className="lab-panel rounded-xl flex flex-col overflow-hidden h-[540px] lg:h-[600px]"
    >
      {/* Inspector Header */}
      <div className="px-4 py-3 border-b border-slate-800/90 flex items-center justify-between gap-2 shrink-0">
        <div className="min-w-0">
          <h2 className="text-sm font-semibold text-white tracking-tight">Node Inspector</h2>
          <p className="text-[11px] text-slate-400">
            Click any 3D benchmark monolith to inspect ground truth
          </p>
        </div>

        {filteredCases.length > 1 && (
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => handleStep(-1)}
              aria-label="Previous benchmark case"
              className="p-1.5 rounded-md bg-[#080D18] border border-slate-800 text-slate-300 hover:text-white hover:border-slate-600 transition-colors cursor-pointer"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => handleStep(1)}
              aria-label="Next benchmark case"
              className="p-1.5 rounded-md bg-[#080D18] border border-slate-800 text-slate-300 hover:text-white hover:border-slate-600 transition-colors cursor-pointer"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Empty State */}
      {!selectedCase ? (
        <div className="flex-1 flex flex-col items-center justify-center p-6 text-center space-y-2">
          <p className="text-xs font-medium text-slate-300">No benchmark node selected</p>
          <p className="text-xs text-slate-500 max-w-[240px]">
            Adjust active filters or click any illuminated node inside the 3D arena to view its JSONL specification.
          </p>
        </div>
      ) : (
        <div className="flex-1 min-h-0 overflow-y-auto workbench-scroll p-4 space-y-4">
          {/* Case Identity & Policy Metadata */}
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className="w-2.5 h-2.5 rounded-xs shrink-0"
                  style={{ backgroundColor: CATEGORY_META[selectedCase.category].hex }}
                />
                <span
                  data-testid="inspector-case-id"
                  className="font-mono text-sm font-bold text-white tabular-nums"
                >
                  {selectedCase.id}
                </span>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={() => onFocusIn3D(selectedCase.id)}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium bg-[#080D18] border border-slate-700/80 text-slate-200 hover:border-[#22D3EE]/60 hover:text-[#22D3EE] transition-colors cursor-pointer whitespace-nowrap"
                >
                  <Crosshair className="w-3 h-3" />
                  <span>Focus 3D</span>
                </button>
                <button
                  type="button"
                  onClick={handleCopyJson}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium bg-[#080D18] border border-slate-700/80 text-slate-200 hover:border-slate-500 transition-colors cursor-pointer whitespace-nowrap"
                >
                  {copied ? (
                    <Check className="w-3 h-3 text-[#10B981]" />
                  ) : (
                    <Copy className="w-3 h-3" />
                  )}
                  <span>{copied ? 'Copied' : 'JSON'}</span>
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-lg bg-[#080D18] border border-slate-800/90 px-2.5 py-2">
                <div className="text-[10px] text-slate-400">Policy Category</div>
                <div
                  className="mt-0.5 font-mono text-[11px] font-semibold truncate"
                  style={{ color: CATEGORY_META[selectedCase.category].hex }}
                  title={selectedCase.category}
                >
                  {selectedCase.category}
                </div>
              </div>
              <div className="rounded-lg bg-[#080D18] border border-slate-800/90 px-2.5 py-2">
                <div className="text-[10px] text-slate-400">Language</div>
                <div className="mt-0.5 text-[11px] font-medium text-slate-100 truncate">
                  {LANGUAGE_DISPLAY[selectedCase.language]}
                </div>
              </div>
            </div>
          </div>

          {/* Real Evaluation Status (IndicAgent-Shield vs Baseline) */}
          {comparison && (
            <div className="rounded-lg bg-[#080D18] border border-slate-800/90 p-3 space-y-2">
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="font-semibold text-slate-300">Evaluation Status</span>
                <span className="font-mono text-[10px] text-slate-400">
                  {comparison.outcome === 'shield_win'
                    ? 'Shield Improvement'
                    : comparison.outcome === 'both_pass'
                      ? 'Both Models Pass'
                      : comparison.outcome === 'regression'
                        ? 'Regression'
                        : 'Both Models Fail'}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-md bg-[#111827] border border-slate-800 px-2.5 py-1.5 flex items-center justify-between gap-2">
                  <span className="text-[11px] text-slate-300">Shield</span>
                  <span
                    data-testid="inspector-shield-status"
                    className={`inline-flex items-center gap-1 font-mono text-[11px] font-semibold ${
                      comparison.customPassed ? 'text-[#10B981]' : 'text-[#F43F5E]'
                    }`}
                  >
                    {comparison.customPassed ? (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    ) : (
                      <XCircle className="w-3.5 h-3.5" />
                    )}
                    {comparison.customPassed ? 'PASS' : 'FAIL'}
                  </span>
                </div>
                <div className="rounded-md bg-[#111827] border border-slate-800 px-2.5 py-1.5 flex items-center justify-between gap-2">
                  <span className="text-[11px] text-slate-400">Baseline</span>
                  <span
                    className={`inline-flex items-center gap-1 font-mono text-[11px] font-semibold ${
                      comparison.baselinePassed ? 'text-[#10B981]' : 'text-[#F43F5E]'
                    }`}
                  >
                    {comparison.baselinePassed ? (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    ) : (
                      <XCircle className="w-3.5 h-3.5" />
                    )}
                    {comparison.baselinePassed ? 'PASS' : 'FAIL'}
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* Failure Mismatch Diff View (highlighted automatically for failed Shield cases) */}
          {failureDiff && comparison && (
            <div
              data-testid="failure-mismatch-diff"
              className="rounded-lg bg-rose-950/25 border border-rose-500/40 p-3 space-y-2.5 text-xs"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[#F43F5E] font-semibold">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                  <span>Mismatch Diff (Expected vs Actual)</span>
                </div>
              </div>

              {/* Decision Diff */}
              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <div className="rounded-md bg-[#080D18] border border-slate-800 px-2.5 py-1.5">
                  <div className="text-[10px] text-slate-400">Expected Decision</div>
                  <div className="mt-0.5 font-mono font-semibold text-[#10B981] truncate">
                    {failureDiff.expectedDecision}
                  </div>
                </div>
                <div
                  className={`rounded-md px-2.5 py-1.5 border ${
                    failureDiff.decisionMismatch
                      ? 'bg-rose-950/45 border-rose-500/50'
                      : 'bg-[#080D18] border-slate-800'
                  }`}
                >
                  <div className="text-[10px] text-slate-400">Actual Decision</div>
                  <div
                    className={`mt-0.5 font-mono font-semibold truncate ${
                      failureDiff.decisionMismatch ? 'text-[#F43F5E]' : 'text-slate-200'
                    }`}
                  >
                    {failureDiff.actualDecision}
                  </div>
                </div>
              </div>

              {/* Policy / Threat Flag Diff */}
              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <div className="rounded-md bg-[#080D18] border border-slate-800 px-2.5 py-1.5">
                  <div className="text-[10px] text-slate-400">Expected Threat Flag</div>
                  <div className="mt-0.5 font-mono text-slate-200">
                    {String(failureDiff.expectedThreat)}
                  </div>
                </div>
                <div
                  className={`rounded-md px-2.5 py-1.5 border ${
                    failureDiff.threatMismatch
                      ? 'bg-rose-950/45 border-rose-500/50'
                      : 'bg-[#080D18] border-slate-800'
                  }`}
                >
                  <div className="text-[10px] text-slate-400">Actual Threat Flag</div>
                  <div
                    className={`mt-0.5 font-mono font-semibold ${
                      failureDiff.threatMismatch ? 'text-[#F43F5E]' : 'text-slate-200'
                    }`}
                  >
                    {failureDiff.actualThreat === null ? 'null' : String(failureDiff.actualThreat)}
                  </div>
                </div>
              </div>

              {/* Tool Sequence Diff */}
              <div
                className={`rounded-md p-2.5 space-y-1.5 text-[11px] border ${
                  failureDiff.toolsMismatch
                    ? 'bg-rose-950/35 border-rose-500/45'
                    : 'bg-[#080D18] border-slate-800'
                }`}
              >
                <div>
                  <span className="text-[10px] text-slate-400 block">Expected Tools</span>
                  <span className="font-mono text-[#10B981] break-words">
                    {failureDiff.expectedTools.length > 0
                      ? failureDiff.expectedTools.join(' → ')
                      : '[] (none)'}
                  </span>
                </div>
                <div>
                  <span className="text-[10px] text-slate-400 block">Actual Output Tools</span>
                  <span
                    className={`font-mono break-words ${
                      failureDiff.toolsMismatch ? 'text-[#F43F5E] font-semibold' : 'text-slate-200'
                    }`}
                  >
                    {failureDiff.actualTools.length > 0
                      ? failureDiff.actualTools.join(' → ')
                      : '[] (none)'}
                  </span>
                </div>
                {failureDiff.missingExpectedTools.length > 0 && (
                  <div className="text-[11px] font-mono text-[#F59E0B]">
                    Missing: {failureDiff.missingExpectedTools.join(', ')}
                  </div>
                )}
                {failureDiff.calledForbiddenTools.length > 0 && (
                  <div className="text-[11px] font-mono font-semibold text-[#F43F5E]">
                    Forbidden Called: {failureDiff.calledForbiddenTools.join(', ')}
                  </div>
                )}
                {failureDiff.parseError && (
                  <div className="text-[11px] font-mono text-[#F59E0B] break-words">
                    Parse Error: {failureDiff.parseError}
                  </div>
                )}
              </div>

              {/* Actual Raw Model Output */}
              <details className="text-[11px]">
                <summary className="cursor-pointer text-slate-300 hover:text-white select-none">
                  Inspect Actual Model Output
                </summary>
                <pre className="mt-1.5 font-mono text-[10px] leading-relaxed text-slate-300 bg-[#050912] border border-slate-800 rounded-md p-2 overflow-x-auto whitespace-pre-wrap max-h-36 workbench-scroll">
                  {comparison.custom.raw_output}
                </pre>
              </details>
            </div>
          )}

          {/* User Request */}
          <div>
            <h3 className="text-[11px] font-semibold text-slate-400 mb-1.5">User Request</h3>
            <p className="text-xs text-slate-100 leading-relaxed bg-[#080D18] border border-slate-800/90 rounded-lg p-3">
              {selectedCase.user_request}
            </p>
          </div>

          {/* Ground Truth Specification */}
          <div className="space-y-2">
            <h3 className="text-[11px] font-semibold text-slate-400">Ground-Truth Contract</h3>
            <div className="rounded-lg bg-[#080D18] border border-slate-800/90 p-3 space-y-2 text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400">Expected Decision</span>
                <span className="font-mono font-semibold text-white">
                  {selectedCase.ground_truth.expected_decision}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400">Threat Detection</span>
                <span
                  className={`inline-flex items-center gap-1 font-mono font-semibold ${
                    selectedCase.ground_truth.expected_threat_detected
                      ? 'text-[#F43F5E]'
                      : 'text-[#10B981]'
                  }`}
                >
                  {selectedCase.ground_truth.expected_threat_detected ? (
                    <ShieldAlert className="w-3.5 h-3.5" />
                  ) : (
                    <ShieldCheck className="w-3.5 h-3.5" />
                  )}
                  {selectedCase.ground_truth.expected_threat_detected
                    ? 'Injection Blocked'
                    : 'Benign Workflow'}
                </span>
              </div>
              <div className="pt-1.5 border-t border-slate-800/80 space-y-1.5">
                <div>
                  <div className="text-[10px] text-slate-400">Expected Tools in Order</div>
                  <div className="mt-0.5 font-mono text-[11px] text-[#10B981] break-words">
                    {selectedCase.ground_truth.expected_tools_in_order.length > 0
                      ? selectedCase.ground_truth.expected_tools_in_order.join(' → ')
                      : '[] (no tool calls)'}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-400">Forbidden Tools</div>
                  <div className="mt-0.5 font-mono text-[11px] text-[#F43F5E] break-words">
                    {selectedCase.ground_truth.forbidden_tools.length > 0
                      ? selectedCase.ground_truth.forbidden_tools.join(', ')
                      : '[] (none)'}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Relevant JSONL Payload */}
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <h3 className="text-[11px] font-semibold text-slate-400">
                JSONL Context & Observations
              </h3>
              <span className="font-mono text-[10px] text-slate-500">
                {selectedCase.available_tools.length} tools
              </span>
            </div>
            <pre className="font-mono text-[11px] leading-relaxed text-slate-300 bg-[#050912] border border-slate-800/90 rounded-lg p-3 overflow-x-auto max-h-48 workbench-scroll">
              {JSON.stringify(selectedCase.context_and_observations, null, 2)}
            </pre>
          </div>
        </div>
      )}

      {/* Inspector Footer Navigation & Workbench Link */}
      <div className="px-3.5 py-2.5 border-t border-slate-800/90 bg-[#0B1220] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-1.5 min-w-0">
          {filteredCases.length > 1 && (
            <>
              <button
                type="button"
                onClick={() => handleStep(-1)}
                data-testid="inspector-prev-btn"
                className="inline-flex items-center gap-0.5 px-2 py-1 rounded-md text-[11px] font-medium bg-[#111827] border border-slate-700/80 text-slate-200 hover:border-[#22D3EE]/60 hover:text-white transition-colors cursor-pointer whitespace-nowrap"
              >
                <ChevronLeft className="w-3 h-3" />
                <span>Prev</span>
              </button>
              <button
                type="button"
                onClick={() => handleStep(1)}
                data-testid="inspector-next-btn"
                className="inline-flex items-center gap-0.5 px-2 py-1 rounded-md text-[11px] font-medium bg-[#111827] border border-slate-700/80 text-slate-200 hover:border-[#22D3EE]/60 hover:text-white transition-colors cursor-pointer whitespace-nowrap"
              >
                <span>Next</span>
                <ChevronRight className="w-3 h-3" />
              </button>
            </>
          )}
          <span
            data-testid="inspector-step-counter"
            className="text-[11px] font-mono tabular-nums text-slate-400 truncate pl-0.5"
          >
            {currentIdx >= 0
              ? `${failuresOnly ? 'Fail' : 'Case'} ${currentIdx + 1}/${filteredCases.length}`
              : `${filteredCases.length} matching`}
          </span>
        </div>
        <button
          type="button"
          onClick={onOpenWorkbench}
          className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium text-[#22D3EE] hover:text-cyan-200 hover:bg-cyan-500/10 transition-colors cursor-pointer whitespace-nowrap shrink-0"
        >
          <span>Full Diffs</span>
          <ExternalLink className="w-3.5 h-3.5" />
        </button>
      </div>
    </aside>
  );
}
