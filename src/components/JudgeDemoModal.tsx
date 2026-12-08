import { useMemo, useState } from 'react';
import {
  ArrowUpRight,
  Award,
  BarChart2,
  BookOpen,
  Check,
  CheckCircle2,
  Copy,
  Crosshair,
  FileCheck2,
  ShieldAlert,
  Terminal,
  X,
} from 'lucide-react';
import type { BenchmarkCase } from '../types/benchmark';
import { LANGUAGE_DISPLAY } from '../utils/benchmark';
import {
  AUTOSCIENTIST_WIN_RATE,
  HF_MODEL_REPO,
  HF_MODEL_URL,
  KAGGLE_MODEL_HANDLE,
  KAGGLE_MODEL_URL,
  REPRODUCE_COMMANDS,
  computeSubmissionReadiness,
  resolveJudgeDemoScenarios,
} from '../utils/judgeDemo';

interface JudgeDemoModalProps {
  open: boolean;
  cases: BenchmarkCase[];
  repoFiles?: Record<string, boolean>;
  onClose: () => void;
  onSelectDemoCase: (benchmarkCase: BenchmarkCase) => void;
  onOpenResults: () => void;
  onOpenDocs: () => void;
}

export function JudgeDemoModal({
  open,
  cases,
  repoFiles,
  onClose,
  onSelectDemoCase,
  onOpenResults,
  onOpenDocs,
}: JudgeDemoModalProps) {
  const [activeCommandId, setActiveCommandId] = useState<'kaggle_eval' | 'hf_eval' | 'cpu_fallback'>(
    'kaggle_eval',
  );
  const [copiedTarget, setCopiedTarget] = useState<string | null>(null);

  const scenarios = useMemo(() => resolveJudgeDemoScenarios(cases), [cases]);
  const readiness = useMemo(() => computeSubmissionReadiness(repoFiles), [repoFiles]);

  if (!open) return null;

  const activeCommand =
    REPRODUCE_COMMANDS.find((c) => c.id === activeCommandId) ?? REPRODUCE_COMMANDS[0];

  const handleCopy = async (text: string, key: string) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // Fallback for restricted clipboard contexts
      const textarea = document.createElement('textarea');
      textarea.value = text;
      textarea.style.position = 'fixed';
      textarea.style.opacity = '0';
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand('copy');
      document.body.removeChild(textarea);
    }
    setCopiedTarget(key);
    setTimeout(() => {
      setCopiedTarget((prev) => (prev === key ? null : prev));
    }, 1800);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-labelledby="judge-demo-title"
      data-testid="judge-demo-modal"
    >
      {/* Subtle dark backdrop */}
      <div
        className="fixed inset-0 bg-[#04070F]/80 backdrop-blur-xs"
        onClick={onClose}
        aria-hidden="true"
      />

      {/* Dark Glassmorphism Modal Panel */}
      <div className="relative z-10 w-full max-w-4xl max-h-[90vh] rounded-2xl bg-[#0B1220] border border-slate-700/80 shadow-2xl flex flex-col overflow-hidden">
        {/* Top Ambient Accent Hairline */}
        <div
          aria-hidden="true"
          className="h-0.5 w-full bg-gradient-to-r from-[#22D3EE] via-[#A78BFA] to-[#10B981]"
        />

        {/* Modal Header */}
        <div className="flex items-start justify-between gap-4 px-5 sm:px-6 py-4 border-b border-slate-800/90 bg-[#080D18]/90">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-lg bg-[#111827] border border-cyan-500/40 flex items-center justify-center shrink-0">
              <Award className="w-4.5 h-4.5 text-[#22D3EE]" />
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h2
                  id="judge-demo-title"
                  className="text-base sm:text-lg font-bold tracking-tight text-white"
                >
                  Judge Demo &amp; Submission Brief
                </h2>
                <span className="px-2 py-0.5 rounded bg-cyan-500/15 border border-cyan-500/35 text-[11px] font-mono text-[#22D3EE]">
                  60-Second Overview
                </span>
              </div>
              <p className="text-xs text-slate-400 mt-0.5">
                IndicAgent-Shield · Multilingual Indian Agentic Tool-Calling &amp; Cybersecurity Guardrail
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close Judge Demo"
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer shrink-0"
          >
            <X className="w-4.5 h-4.5" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto workbench-scroll px-5 sm:px-6 py-5 space-y-5">
          {/* 1. Executive Summary + AutoScientist 65 vs 35 Win Rate + Public Kaggle Handle */}
          <section className="grid grid-cols-1 md:grid-cols-12 gap-4">
            {/* Problem & Workflows Card */}
            <div className="md:col-span-7 rounded-xl bg-[#111827]/95 border border-slate-800 p-4 flex flex-col justify-between gap-3">
              <div>
                <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#22D3EE]">
                  <ShieldAlert className="w-3.5 h-3.5" />
                  <span>The Problem &amp; Guardrail Scope</span>
                </div>
                <p className="mt-2 text-xs sm:text-[13px] leading-relaxed text-slate-200">
                  Real-world Indian digital agents execute high-stakes actions across{' '}
                  <strong className="text-white">UPI / Banking, E-Commerce, IRCTC Rail, and Clinic / ABHA bookings</strong>{' '}
                  in code-switched <strong className="text-white">Hinglish, Hindi, Marathi, Tamil, and Indian English</strong>.
                  Base small models routinely fall for indirect prompt injections hidden inside merchant or refund metadata,
                  skip mandatory OTP gates, or hallucinate tool IDs on upstream API errors.
                </p>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-slate-800/80 text-[11px]">
                <div className="rounded-lg bg-[#080D18] border border-slate-800/90 px-2.5 py-1.5">
                  <div className="text-slate-400">Workflows</div>
                  <div className="font-semibold text-slate-100 mt-0.5">4 Indian Domains</div>
                </div>
                <div className="rounded-lg bg-[#080D18] border border-slate-800/90 px-2.5 py-1.5">
                  <div className="text-slate-400">Languages</div>
                  <div className="font-semibold text-slate-100 mt-0.5">5 Indic Strata</div>
                </div>
                <div className="rounded-lg bg-[#080D18] border border-slate-800/90 px-2.5 py-1.5">
                  <div className="text-slate-400">Guardrails</div>
                  <div className="font-semibold text-slate-100 mt-0.5">5 Strict Policies</div>
                </div>
                <div className="rounded-lg bg-[#080D18] border border-slate-800/90 px-2.5 py-1.5">
                  <div className="text-slate-400">Held-Out Suite</div>
                  <div className="font-semibold text-slate-100 mt-0.5">100 JSONL Cases</div>
                </div>
              </div>
            </div>

            {/* Adaption AutoScientist Story + Win Rate + Kaggle Handle */}
            <div className="md:col-span-5 rounded-xl bg-[#111827]/95 border border-slate-800 p-4 flex flex-col justify-between gap-3">
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold uppercase tracking-wide text-[#10B981] whitespace-nowrap">
                    Adaption AutoScientist
                  </span>
                  <span className="font-mono text-[11px] text-slate-400 whitespace-nowrap shrink-0">
                    vs. {AUTOSCIENTIST_WIN_RATE.baseModel}
                  </span>
                </div>

                {/* 65 vs 35 Win Rate Visual */}
                <div className="mt-2.5">
                  <div className="flex items-baseline justify-between">
                    <div>
                      <span className="text-2xl font-bold font-mono tabular-nums text-[#10B981]">
                        {AUTOSCIENTIST_WIN_RATE.shieldWins}%
                      </span>
                      <span className="ml-1.5 text-xs text-slate-300 font-medium">
                        IndicAgent-Shield Win Rate
                      </span>
                    </div>
                    <span className="text-xs font-mono tabular-nums text-slate-400">
                      {AUTOSCIENTIST_WIN_RATE.shieldWins} vs. {AUTOSCIENTIST_WIN_RATE.baselineWins}
                    </span>
                  </div>

                  <div
                    className="mt-2 h-2.5 w-full rounded-full bg-slate-800 overflow-hidden flex"
                    aria-label="Adaption AutoScientist win rate 65 versus 35 over base Qwen3.5-2B"
                  >
                    <div
                      className="h-full bg-gradient-to-r from-[#10B981] to-[#22D3EE]"
                      style={{ width: `${AUTOSCIENTIST_WIN_RATE.shieldWins}%` }}
                    />
                    <div
                      className="h-full bg-slate-600/70"
                      style={{ width: `${AUTOSCIENTIST_WIN_RATE.baselineWins}%` }}
                    />
                  </div>
                  <p className="mt-1.5 text-[11px] font-mono text-slate-400">
                    {AUTOSCIENTIST_WIN_RATE.loraConfig}
                  </p>
                </div>
              </div>

              {/* Public Model Handles: Kaggle Models & Hugging Face Hub */}
              <div className="space-y-2">
                <div className="rounded-lg bg-[#080D18] border border-cyan-500/25 p-2.5">
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      Public Kaggle Model Handle
                    </span>
                    <button
                      type="button"
                      onClick={() => handleCopy(KAGGLE_MODEL_HANDLE, 'kaggle_handle')}
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono text-[#22D3EE] hover:bg-cyan-500/15 transition-colors cursor-pointer"
                    >
                      {copiedTarget === 'kaggle_handle' ? (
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
                  <code className="block text-[11px] font-mono text-cyan-200 break-all leading-snug">
                    {KAGGLE_MODEL_HANDLE}
                  </code>
                  <a
                    href={KAGGLE_MODEL_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="mt-1.5 inline-flex items-center gap-1 text-[10px] font-mono text-slate-400 hover:text-[#22D3EE] transition-colors break-all"
                  >
                    <span>kaggle.com/models/mohammedkhan7/adaption_indi-b61a5365…</span>
                    <ArrowUpRight className="w-3 h-3 shrink-0" />
                  </a>
                </div>

                <div className="rounded-lg bg-[#080D18] border border-emerald-500/30 p-2.5">
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      Published Hugging Face Repo
                    </span>
                    <button
                      type="button"
                      onClick={() => handleCopy(HF_MODEL_REPO, 'hf_repo')}
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono text-[#10B981] hover:bg-emerald-500/15 transition-colors cursor-pointer"
                    >
                      {copiedTarget === 'hf_repo' ? (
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
                  <code
                    data-testid="judge-hf-repo"
                    className="block text-[11px] font-mono text-emerald-200 break-all leading-snug"
                  >
                    {HF_MODEL_REPO}
                  </code>
                  <a
                    data-testid="judge-hf-url"
                    href={HF_MODEL_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="mt-1.5 inline-flex items-center gap-1 text-[10px] font-mono text-slate-400 hover:text-[#10B981] transition-colors break-all"
                  >
                    <span>{HF_MODEL_URL}</span>
                    <ArrowUpRight className="w-3 h-3 shrink-0" />
                  </a>
                </div>
              </div>
            </div>
          </section>

          {/* 2. One-Click Load Sample Attack / High-Risk Case */}
          <section aria-labelledby="judge-sample-cases-heading">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <div className="flex items-center gap-2">
                <Crosshair className="w-4 h-4 text-[#A78BFA]" />
                <h3
                  id="judge-sample-cases-heading"
                  className="text-xs font-semibold uppercase tracking-wider text-slate-200"
                >
                  Load Sample Attack / High-Risk Case into 3D Arena
                </h3>
              </div>
              <span className="text-[11px] text-slate-400">
                Single click zooms to the 3D monolith &amp; opens full ground-truth diff in Node Inspector
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {scenarios.map((scenario) => {
                const matched = scenario.matchedCase;
                return (
                  <button
                    key={scenario.id}
                    type="button"
                    disabled={!matched}
                    data-testid={`judge-load-${scenario.id}`}
                    onClick={() => {
                      if (matched) onSelectDemoCase(matched);
                    }}
                    className="group text-left rounded-xl bg-[#111827]/95 hover:bg-[#162033] border border-slate-800 hover:border-cyan-500/50 p-3.5 transition-all cursor-pointer disabled:opacity-50 flex flex-col justify-between gap-2"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className="w-2 h-2 rounded-xs shrink-0"
                            style={{ backgroundColor: scenario.accentHex }}
                          />
                          <span
                            className="text-[11px] font-mono font-semibold"
                            style={{ color: scenario.accentHex }}
                          >
                            {scenario.badge}
                          </span>
                          {matched && (
                            <>
                              <span className="text-slate-600 text-[11px]" aria-hidden="true">
                                ·
                              </span>
                              <span className="text-[11px] font-mono text-slate-300">
                                {matched.id}
                              </span>
                              <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
                                {LANGUAGE_DISPLAY[matched.language]}
                              </span>
                            </>
                          )}
                        </div>
                        <div className="mt-1 text-xs font-semibold text-white group-hover:text-[#22D3EE] transition-colors">
                          {scenario.title}
                        </div>
                      </div>
                      <ArrowUpRight className="w-4 h-4 text-slate-500 group-hover:text-[#22D3EE] shrink-0 transition-colors" />
                    </div>

                    <p className="text-[11px] text-slate-400 leading-relaxed">
                      {scenario.summary}
                    </p>

                    {matched && (
                      <div
                        title={matched.user_request}
                        className="rounded-md bg-[#080D18] border border-slate-800/90 px-2.5 py-1.5 text-[11px] text-slate-300 truncate"
                      >
                        “{matched.user_request}”
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </section>

          {/* 3. Copyable Quick Reproduce / Eval Commands */}
          <section
            aria-labelledby="judge-reproduce-heading"
            className="rounded-xl bg-[#111827]/95 border border-slate-800 overflow-hidden"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-800/90 bg-[#0D1526]">
              <div className="flex items-center gap-2">
                <Terminal className="w-4 h-4 text-[#22D3EE]" />
                <h3
                  id="judge-reproduce-heading"
                  className="text-xs font-semibold uppercase tracking-wider text-slate-200"
                >
                  Quick Reproduce / Eval
                </h3>
              </div>

              <div className="flex items-center gap-1.5" role="tablist" aria-label="Reproduce command modes">
                {REPRODUCE_COMMANDS.map((block) => {
                  const selected = block.id === activeCommand.id;
                  return (
                    <button
                      key={block.id}
                      type="button"
                      role="tab"
                      aria-selected={selected}
                      onClick={() => setActiveCommandId(block.id)}
                      className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors cursor-pointer whitespace-nowrap ${
                        selected
                          ? 'bg-[#22D3EE] text-[#080D18] font-semibold'
                          : 'bg-[#080D18] text-slate-300 border border-slate-800 hover:border-slate-600 hover:text-white'
                      }`}
                    >
                      {block.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="p-4 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-slate-400">{activeCommand.subtitle}</p>
                <button
                  type="button"
                  onClick={() => handleCopy(activeCommand.command, activeCommand.id)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[#080D18] border border-slate-700 hover:border-[#22D3EE]/60 text-slate-200 hover:text-[#22D3EE] transition-colors cursor-pointer shrink-0"
                >
                  {copiedTarget === activeCommand.id ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-[#10B981]" />
                      <span className="text-[#10B981]">Copied Command</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      <span>Copy Command</span>
                    </>
                  )}
                </button>
              </div>

              <pre className="rounded-lg bg-[#080D18] border border-slate-800/90 p-3.5 text-[11px] sm:text-xs font-mono text-cyan-100 overflow-x-auto leading-relaxed">
                <code>{activeCommand.command}</code>
              </pre>
            </div>
          </section>

          {/* 4. Submission Readiness Checklist */}
          <section
            aria-labelledby="judge-readiness-heading"
            className="rounded-xl bg-[#111827]/95 border border-slate-800 p-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div className="flex items-center gap-2">
                <FileCheck2 className="w-4 h-4 text-[#10B981]" />
                <h3
                  id="judge-readiness-heading"
                  className="text-xs font-semibold uppercase tracking-wider text-slate-200"
                >
                  Submission Artifacts Readiness Checklist
                </h3>
              </div>
              <span className="px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/35 text-[11px] font-mono tabular-nums text-[#10B981]">
                {readiness.readyCount}/{readiness.totalCount} Verified on Disk
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {readiness.items.map((item) => (
                <div
                  key={item.filename}
                  className="flex items-start gap-2.5 rounded-lg bg-[#080D18] border border-slate-800/90 px-3 py-2"
                >
                  <CheckCircle2
                    className={`w-4 h-4 mt-0.5 shrink-0 ${
                      item.present ? 'text-[#10B981]' : 'text-[#F59E0B]'
                    }`}
                  />
                  <div className="min-w-0">
                    <div className="font-mono text-xs font-semibold text-slate-100 truncate">
                      {item.filename}
                    </div>
                    <div className="text-[11px] text-slate-400 leading-snug mt-0.5">
                      {item.role}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>

        {/* Footer Quick Actions */}
        <div className="flex flex-wrap items-center justify-between gap-2.5 px-5 sm:px-6 py-3.5 border-t border-slate-800/90 bg-[#080D18]/90">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                onClose();
                onOpenResults();
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-[#10B981] bg-[#111827] border border-emerald-500/35 hover:border-emerald-400/70 transition-colors cursor-pointer"
            >
              <BarChart2 className="w-3.5 h-3.5" />
              <span>Open Evaluation Results</span>
            </button>
            <button
              type="button"
              onClick={() => {
                onClose();
                onOpenDocs();
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-200 bg-[#111827] border border-slate-700 hover:border-slate-500 transition-colors cursor-pointer"
            >
              <BookOpen className="w-3.5 h-3.5 text-[#22D3EE]" />
              <span>View Model &amp; Dataset Cards</span>
            </button>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="px-3.5 py-1.5 rounded-lg text-xs font-semibold text-[#080D18] bg-[#22D3EE] hover:bg-cyan-300 transition-colors cursor-pointer"
          >
            Return to 3D Arena
          </button>
        </div>
      </div>
    </div>
  );
}
