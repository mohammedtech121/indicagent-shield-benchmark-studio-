import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Award,
  BarChart2,
  Camera,
  Download,
  FileCode2,
  FileText,
  Layers,
  RotateCcw,
  Sparkles,
  Terminal,
  XCircle,
} from 'lucide-react';
import type {
  AutomationStatusResponse,
  BenchmarkCase,
  BenchmarkCategory,
  BenchmarkLanguage,
  BenchmarkPayload,
  CameraPreset,
  EvalPredictionsPayload,
  EvalResultsApiResponse,
  ExperimentConfig,
  ImportedArtifactBundle,
  SemanticSearchResponse,
  WorkbenchTab,
} from './types/benchmark';
import {
  BENCHMARK_CATEGORIES,
  BENCHMARK_LANGUAGES,
  CATEGORY_META,
  LANGUAGE_DISPLAY,
  filterBenchmarkCases,
} from './utils/benchmark';
import {
  buildCaseComparisons,
  computeDashboardAnalytics,
  parseEvalPredictionsJson,
  serializeCasesToJsonl,
} from './utils/evalResults';
import {
  DEFAULT_EXPERIMENT_CONFIG,
  EMPTY_IMPORTED_BUNDLE,
  classifyArtifactFilename,
  parseCompanionArtifact,
} from './utils/studioAutomation';
import { expandUploadedFiles } from './utils/zipBundle';
import { generateFullResearchReportMarkdown } from './utils/researchIntelligence';
import { downloadTextFile } from './utils/download';
import { SceneViewport } from './components/SceneViewport';
import { KpiAnalyticsStrip } from './components/KpiAnalyticsStrip';
import { NodeInspectorPanel } from './components/NodeInspectorPanel';
import { BottomAnalyticsSection } from './components/BottomAnalyticsSection';
import { WorkbenchDrawer } from './components/WorkbenchDrawer';
import { JudgeDemoModal } from './components/JudgeDemoModal';
import { LiveSandboxDrawer } from './components/LiveSandboxDrawer';

const EMPTY_CATEGORY_COUNTS: Record<BenchmarkCategory, number> = {
  EXECUTE_DAG: 0,
  SECURITY_BLOCK: 0,
  RECOVER_FROM_ERROR: 0,
  NEEDS_CONFIRMATION: 0,
  ABSTAIN_MISSING_INFO: 0,
};

const EMPTY_LANGUAGE_COUNTS: Record<BenchmarkLanguage, number> = {
  Hinglish: 0,
  Hindi: 0,
  Marathi: 0,
  Tamil: 0,
  Indian_English: 0,
};

const CAMERA_VIEWS: Array<{ id: CameraPreset; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'core', label: 'Core' },
  { id: 'perimeter', label: 'Perimeter' },
  { id: 'top', label: 'Top' },
];

export default function App() {
  const [cases, setCases] = useState<BenchmarkCase[]>([]);
  const [categoryCounts, setCategoryCounts] =
    useState<Record<BenchmarkCategory, number>>(EMPTY_CATEGORY_COUNTS);
  const [languageCounts, setLanguageCounts] =
    useState<Record<BenchmarkLanguage, number>>(EMPTY_LANGUAGE_COUNTS);
  const [scriptSource, setScriptSource] = useState('');
  const [evalScriptSource, setEvalScriptSource] = useState('');
  const [readmeSource, setReadmeSource] = useState('');
  const [hfCardSource, setHfCardSource] = useState('');
  const [validationOutput, setValidationOutput] = useState('');
  const [isLoadingBenchmark, setIsLoadingBenchmark] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [isRebuilding, setIsRebuilding] = useState(false);

  // Filters & Selection
  const [categoryFilter, setCategoryFilter] = useState<BenchmarkCategory | 'ALL'>('ALL');
  const [languageFilter, setLanguageFilter] = useState<BenchmarkLanguage | 'ALL'>('ALL');
  const [failuresOnly, setFailuresOnly] = useState(false);
  const [keyword, setKeyword] = useState('');
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(null);
  const [hoveredCaseId, setHoveredCaseId] = useState<string | null>(null);

  // 3D Arena Controls
  const [activeCamera, setActiveCamera] = useState<CameraPreset>('overview');
  const [cameraCommand, setCameraCommand] = useState<{ preset: CameraPreset; seq: number } | null>(
    null,
  );
  const [focusCaseCommand, setFocusCaseCommand] = useState<{ caseId: string; seq: number } | null>(
    null,
  );
  const [explodedFactor, setExplodedFactor] = useState(0);

  // Full Workbench Slide-Over Drawer (preserves all 6 tabs: Cases, Results, Smart Match, Builder, Eval, Docs & HF)
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [activeTab, setActiveTab] = useState<WorkbenchTab>('cases');
  const [judgeDemoOpen, setJudgeDemoOpen] = useState(false);
  const [liveSandboxOpen, setLiveSandboxOpen] = useState(false);
  const [repoFiles, setRepoFiles] = useState<Record<string, boolean> | undefined>(undefined);

  // Gemini Embedding 2 Semantic Search State
  const [semanticResult, setSemanticResult] = useState<SemanticSearchResponse | null>(null);
  const [semanticLoading, setSemanticLoading] = useState(false);
  const [semanticError, setSemanticError] = useState<string | null>(null);

  // Evaluation Results State (supports 5-artifact bundle upload + deterministic sample preview)
  const [serverEvalResult, setServerEvalResult] = useState<EvalResultsApiResponse | null>(null);
  const [evalData, setEvalData] = useState<EvalPredictionsPayload | null>(null);
  const [evalSource, setEvalSource] = useState<'disk' | 'sample' | 'uploaded'>('sample');
  const [evalFilename, setEvalFilename] = useState('eval_predictions.sample.json');
  const [evalError, setEvalError] = useState<string | null>(null);

  // Phase 4 Studio Automation State (Experiment Config, 5-Artifact Bundle, Live HF/Repo Status)
  const [experimentConfig, setExperimentConfig] = useState<ExperimentConfig>(
    DEFAULT_EXPERIMENT_CONFIG,
  );
  const [importedBundle, setImportedBundle] = useState<ImportedArtifactBundle>(
    EMPTY_IMPORTED_BUNDLE,
  );
  const [automationStatus, setAutomationStatus] = useState<AutomationStatusResponse | null>(null);
  const [isVerifyingHf, setIsVerifyingHf] = useState(false);

  const applyPayload = useCallback((data: BenchmarkPayload) => {
    setCases(data.cases);
    setCategoryCounts(data.categoryCounts);
    setLanguageCounts(data.languageCounts);
    setScriptSource(data.scriptSource);
    setEvalScriptSource(data.evalScriptSource ?? '');
    setReadmeSource(data.readmeSource ?? '');
    setHfCardSource(data.hfCardSource ?? '');
    setValidationOutput(data.validationOutput);
    setRepoFiles(data.repoFiles);
    setSelectedCaseId((prev) => prev ?? data.cases[0]?.id ?? null);
  }, []);

  useEffect(() => {
    let active = true;
    setIsLoadingBenchmark(true);

    fetch('/api/benchmark')
      .then(async (res) => {
        if (!res.ok) {
          const body = (await res.json().catch(() => ({}))) as { error?: string };
          throw new Error(body.error || `Server responded with ${res.status}`);
        }
        return res.json() as Promise<BenchmarkPayload>;
      })
      .then((payload) => {
        if (!active) return;
        applyPayload(payload);
        setLoadError(null);
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : 'Unable to load benchmark data.');
      })
      .finally(() => {
        if (active) setIsLoadingBenchmark(false);
      });

    fetch('/api/eval-results')
      .then(async (res) => {
        if (!res.ok) {
          const body = (await res.json().catch(() => ({}))) as { error?: string };
          throw new Error(body.error || `Eval results failed (${res.status})`);
        }
        return res.json() as Promise<EvalResultsApiResponse>;
      })
      .then((payload) => {
        if (!active) return;
        setServerEvalResult(payload);
        setEvalData(payload.data);
        setEvalSource(payload.source);
        setEvalFilename(payload.filename);
        setImportedBundle(payload.bundle ?? EMPTY_IMPORTED_BUNDLE);
        setEvalError(null);
      })
      .catch((err) => {
        if (!active) return;
        setEvalError(err instanceof Error ? err.message : 'Unable to load evaluation results.');
      });

    fetch('/api/automation/status')
      .then(async (res) => {
        if (!res.ok) return null;
        return (await res.json()) as AutomationStatusResponse;
      })
      .then((status) => {
        if (active && status) {
          setAutomationStatus(status);
        }
      })
      .catch(() => undefined);

    return () => {
      active = false;
    };
  }, [applyPayload]);

  // Escape closes active modal or slide-over Workbench drawer
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (judgeDemoOpen) {
        setJudgeDemoOpen(false);
      } else if (drawerOpen) {
        setDrawerOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [drawerOpen, judgeDemoOpen]);

  const failedCaseIds = useMemo(() => {
    const set = new Set<string>();
    if (!evalData) return set;
    for (const row of buildCaseComparisons(evalData)) {
      if (!row.customPassed) set.add(row.id);
    }
    return set;
  }, [evalData]);

  const baseFilteredCases = useMemo(
    () => filterBenchmarkCases(cases, categoryFilter, languageFilter, keyword),
    [cases, categoryFilter, languageFilter, keyword],
  );

  const filteredCases = useMemo(() => {
    if (!failuresOnly) return baseFilteredCases;
    return baseFilteredCases.filter((c) => failedCaseIds.has(c.id));
  }, [baseFilteredCases, failuresOnly, failedCaseIds]);

  const activeSceneCaseIds = useMemo(() => {
    if (!failuresOnly && keyword.trim().length === 0) return null;
    return new Set(filteredCases.map((c) => c.id));
  }, [failuresOnly, keyword, filteredCases]);

  const dashboardAnalytics = useMemo(
    () => computeDashboardAnalytics(cases, filteredCases, evalData),
    [cases, filteredCases, evalData],
  );

  const selectedCase = useMemo(
    () =>
      filteredCases.find((c) => c.id === selectedCaseId) ??
      filteredCases[0] ??
      cases.find((c) => c.id === selectedCaseId) ??
      null,
    [cases, filteredCases, selectedCaseId],
  );

  const selectedComparison = useMemo(
    () => (selectedCase ? dashboardAnalytics.caseComparisonMap[selectedCase.id] ?? null : null),
    [selectedCase, dashboardAnalytics.caseComparisonMap],
  );

  const hoveredCase = useMemo(
    () => (hoveredCaseId ? cases.find((c) => c.id === hoveredCaseId) ?? null : null),
    [cases, hoveredCaseId],
  );

  const semanticScores = useMemo(() => {
    const map: Record<string, number> = {};
    if (semanticResult) {
      for (const m of semanticResult.matches) {
        map[m.id] = m.score;
      }
    }
    return map;
  }, [semanticResult]);

  // Clicking a 3D node updates the dedicated Right Inspector Panel immediately
  const handleSelectFrom3D = useCallback((caseId: string) => {
    setSelectedCaseId(caseId);
  }, []);

  const handleCameraPreset = useCallback((preset: CameraPreset) => {
    setActiveCamera(preset);
    setCameraCommand((prev) => ({ preset, seq: (prev?.seq ?? 0) + 1 }));
  }, []);

  const handleFocusCaseIn3D = useCallback((caseId: string) => {
    setSelectedCaseId(caseId);
    setFocusCaseCommand((prev) => ({ caseId, seq: (prev?.seq ?? 0) + 1 }));
  }, []);

  const handleRebuildBenchmark = useCallback(async () => {
    setIsRebuilding(true);
    try {
      const res = await fetch('/api/benchmark/rebuild', { method: 'POST' });
      const data = (await res.json()) as BenchmarkPayload & { error?: string };
      if (!res.ok) {
        throw new Error(data.error || 'Failed to execute build_benchmark.py');
      }
      applyPayload(data);
    } catch (err) {
      setValidationOutput(
        err instanceof Error ? `Error: ${err.message}` : 'Failed to execute build_benchmark.py',
      );
    } finally {
      setIsRebuilding(false);
    }
  }, [applyPayload]);

  const handleRunSemanticSearch = useCallback(
    async (
      query: string,
      media: { data: string; mimeType: string; name: string } | null,
    ) => {
      setSemanticLoading(true);
      setSemanticError(null);
      try {
        const res = await fetch('/api/semantic-search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query, media, topK: 12 }),
        });
        const data = (await res.json()) as SemanticSearchResponse & { error?: string };
        if (!res.ok) {
          throw new Error(data.error || `Semantic search failed (${res.status})`);
        }
        setSemanticResult(data);
        if (data.matches.length > 0) {
          setSelectedCaseId(data.matches[0].id);
          setFocusCaseCommand((prev) => ({
            caseId: data.matches[0].id,
            seq: (prev?.seq ?? 0) + 1,
          }));
        }
      } catch (err) {
        setSemanticError(
          err instanceof Error ? err.message : 'Semantic search failed via gemini-embedding-2.',
        );
      } finally {
        setSemanticLoading(false);
      }
    },
    [],
  );

  const handleVerifyRemoteHf = useCallback(async () => {
    setIsVerifyingHf(true);
    try {
      const res = await fetch('/api/automation/verify-hf', { method: 'POST' });
      if (res.ok) {
        const status = (await res.json()) as AutomationStatusResponse;
        setAutomationStatus(status);
      }
    } catch {
      // Keep previous status if offline
    } finally {
      setIsVerifyingHf(false);
    }
  }, []);

  const handleUploadArtifacts = useCallback((filesInput: FileList | File[]) => {
    const rawFiles = Array.from(filesInput);
    if (rawFiles.length === 0) return;

    const readFileText = (file: File): Promise<string> =>
      new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(typeof reader.result === 'string' ? reader.result : '');
        reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
        reader.readAsText(file);
      });

    const readFileDataUrl = (file: File): Promise<string> =>
      new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(typeof reader.result === 'string' ? reader.result : '');
        reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
        reader.readAsDataURL(file);
      });

    expandUploadedFiles(rawFiles)
      .then((fileList) =>
        Promise.all(
          fileList.map(async (file) => {
            const slot = classifyArtifactFilename(file.name);
            if (slot === 'chart') {
              const dataUrl = await readFileDataUrl(file);
              return { file, slot, content: dataUrl };
            }
            const text = await readFileText(file);
            return { file, slot, content: text };
          }),
        ),
      )
      .then((items) => {
        const errors: string[] = [];
        const bundleUpdates: Partial<ImportedArtifactBundle> = {};

        for (const item of items) {
          if (item.slot === 'predictions') {
            try {
              const raw = JSON.parse(item.content) as unknown;
              const parsed = parseEvalPredictionsJson(raw);
              setEvalData(parsed);
              setEvalSource('uploaded');
              setEvalFilename(item.file.name);
              bundleUpdates.predictionsFilename = item.file.name;
            } catch (err) {
              errors.push(
                err instanceof Error
                  ? `Could not parse ${item.file.name}: ${err.message}`
                  : `Invalid JSON file: ${item.file.name}`,
              );
            }
          } else if (
            item.slot === 'metadata' ||
            item.slot === 'summary' ||
            item.slot === 'logs' ||
            item.slot === 'chart'
          ) {
            const companion = parseCompanionArtifact(
              item.slot,
              item.file.name,
              item.file.size,
              item.content,
            );
            bundleUpdates[item.slot] = companion;
            if (!companion.valid) {
              errors.push(`${item.file.name}: ${companion.summary}`);
            }
          } else {
            // Fallback: try parsing unknown .json as eval_predictions.json for backward compatibility
            if (item.file.name.toLowerCase().endsWith('.json')) {
              try {
                const raw = JSON.parse(item.content) as unknown;
                const parsed = parseEvalPredictionsJson(raw);
                setEvalData(parsed);
                setEvalSource('uploaded');
                setEvalFilename(item.file.name);
                bundleUpdates.predictionsFilename = item.file.name;
              } catch (err) {
                errors.push(
                  err instanceof Error
                    ? `Could not parse ${item.file.name}: ${err.message}`
                    : `Unrecognized artifact file: ${item.file.name}`,
                );
              }
            } else {
              errors.push(
                `Unrecognized artifact filename "${item.file.name}". Expected eval_predictions.json, eval_metadata.json, eval_summary.md, eval_logs.jsonl, or benchmark_comparison.png.`,
              );
            }
          }
        }

        if (Object.keys(bundleUpdates).length > 0) {
          setImportedBundle((prev) => ({ ...prev, ...bundleUpdates }));
        }
        setEvalError(errors.length > 0 ? errors.join(' | ') : null);
      })
      .catch((err) => {
        setEvalError(
          err instanceof Error ? err.message : 'Unable to read uploaded artifact files.',
        );
      });
  }, []);

  const handleUploadEvalJson = useCallback(
    (file: File) => {
      handleUploadArtifacts([file]);
    },
    [handleUploadArtifacts],
  );

  const handleResetEvalResults = useCallback(() => {
    if (serverEvalResult) {
      setEvalData(serverEvalResult.data);
      setEvalSource(serverEvalResult.source);
      setEvalFilename(serverEvalResult.filename);
      setImportedBundle(serverEvalResult.bundle ?? EMPTY_IMPORTED_BUNDLE);
      setEvalError(null);
    }
  }, [serverEvalResult]);

  const openWorkbenchTab = (tab: WorkbenchTab) => {
    setActiveTab(tab);
    setDrawerOpen(true);
  };

  const handleLoadJudgeDemoCase = useCallback((benchmarkCase: BenchmarkCase) => {
    setCategoryFilter('ALL');
    setLanguageFilter('ALL');
    setFailuresOnly(false);
    setKeyword('');
    setSelectedCaseId(benchmarkCase.id);
    setFocusCaseCommand((prev) => ({
      caseId: benchmarkCase.id,
      seq: (prev?.seq ?? 0) + 1,
    }));
    setJudgeDemoOpen(false);
  }, []);

  const handleToggleFailuresOnly = useCallback(() => {
    setFailuresOnly((prev) => {
      const next = !prev;
      if (next) {
        const firstFailed = baseFilteredCases.find((c) => failedCaseIds.has(c.id));
        if (firstFailed) {
          setSelectedCaseId(firstFailed.id);
          setFocusCaseCommand((cmd) => ({ caseId: firstFailed.id, seq: (cmd?.seq ?? 0) + 1 }));
        }
      }
      return next;
    });
  }, [baseFilteredCases, failedCaseIds]);

  const handleExportFilteredJsonl = useCallback(() => {
    if (filteredCases.length === 0) return;
    const suffix = failuresOnly
      ? `failures_${filteredCases.length}`
      : categoryFilter !== 'ALL' || languageFilter !== 'ALL'
        ? `filtered_${filteredCases.length}`
        : `${filteredCases.length}`;
    downloadTextFile(
      serializeCasesToJsonl(filteredCases),
      `indicagent_bench_${suffix}.jsonl`,
      'application/x-ndjson;charset=utf-8',
    );
  }, [filteredCases, failuresOnly, categoryFilter, languageFilter]);

  const handleDownloadEvalReport = useCallback(() => {
    const markdown = generateFullResearchReportMarkdown({
      cases,
      evalData,
      evalSource,
      evalFilename,
    });
    downloadTextFile(
      markdown,
      'indicagent_shield_report.md',
      'text/markdown;charset=utf-8',
    );
  }, [cases, evalData, evalSource, evalFilename]);

  const handleInspectCaseFromAnalytics = useCallback((caseId: string) => {
    setCategoryFilter('ALL');
    setLanguageFilter('ALL');
    setFailuresOnly(false);
    setKeyword('');
    setSelectedCaseId(caseId);
    setFocusCaseCommand((prev) => ({
      caseId,
      seq: (prev?.seq ?? 0) + 1,
    }));
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const handleSelectPolicyLanguage = useCallback(
    (cat: BenchmarkCategory, lang: BenchmarkLanguage) => {
      setCategoryFilter((prevCat) => (prevCat === cat && languageFilter === lang ? 'ALL' : cat));
      setLanguageFilter((prevLang) => (categoryFilter === cat && prevLang === lang ? 'ALL' : lang));
    },
    [categoryFilter, languageFilter],
  );

  const isFiltered =
    categoryFilter !== 'ALL' ||
    languageFilter !== 'ALL' ||
    failuresOnly ||
    keyword.trim().length > 0;

  return (
    <div
      className="min-h-screen bg-[#080D18] text-slate-100 flex flex-col"
      data-cases-loaded={cases.length}
    >
      {/* Subtle Ambient Lab Top Gradient */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-x-0 top-0 h-72 bg-[radial-gradient(ellipse_at_top,rgba(34,211,238,0.09),rgba(167,139,250,0.04)_45%,transparent_75%)]"
      />

      {/* TOP HEADER — Enterprise AI Security Research Command Bar */}
      <header className="sticky top-0 z-30 lab-glass-header border-b border-slate-800/80">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          {/* Brand Logo + Dataset Counts */}
          <div className="flex items-center gap-3.5 min-w-0">
            <div className="w-9 h-9 rounded-lg bg-[#111827] border border-cyan-500/35 flex items-center justify-center shrink-0">
              <svg
                viewBox="0 0 28 28"
                className="w-5 h-5"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M14 2.5L23.5 6.8V13.8C23.5 19.3 19.4 23.6 14 25.5C8.6 23.6 4.5 19.3 4.5 13.8V6.8L14 2.5Z"
                  stroke="#22D3EE"
                  strokeWidth="1.8"
                  fill="rgba(34, 211, 238, 0.12)"
                />
                <path
                  d="M14 7.5L18.5 14L14 20.5L9.5 14L14 7.5Z"
                  stroke="#A78BFA"
                  strokeWidth="1.5"
                  fill="rgba(167, 139, 250, 0.2)"
                />
                <circle cx="14" cy="14" r="1.8" fill="#22D3EE" />
              </svg>
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2.5">
                <h1 className="text-base sm:text-lg font-bold tracking-tight text-white whitespace-nowrap">
                  IndicAgent-Shield
                </h1>
                <span className="hidden md:inline-block text-[11px] font-mono text-slate-400 border-l border-slate-700 pl-2.5 whitespace-nowrap">
                  AI Security Research Lab
                </span>
              </div>
              <div className="flex items-center gap-2 text-[11px] text-slate-400 font-mono tabular-nums whitespace-nowrap">
                <span>{cases.length || 100} Cases</span>
                <span aria-hidden="true" className="text-slate-600">
                  ·
                </span>
                <span>{BENCHMARK_LANGUAGES.length} Languages</span>
                <span aria-hidden="true" className="text-slate-600">
                  ·
                </span>
                <span>{BENCHMARK_CATEGORIES.length} Policies</span>
              </div>
            </div>
          </div>

          {/* Primary Action Controls */}
          <nav
            className="flex items-center gap-2 flex-wrap"
            aria-label="Primary actions"
          >
            <button
              type="button"
              data-testid="live-sandbox-open-btn"
              onClick={() => setLiveSandboxOpen(true)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-emerald-200 hover:text-white bg-emerald-950/45 border border-emerald-500/45 hover:border-emerald-400 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <Terminal className="w-3.5 h-3.5 text-[#10B981]" />
              <span>Test Live Prompt</span>
            </button>
            <button
              type="button"
              data-testid="judge-demo-open-btn"
              onClick={() => setJudgeDemoOpen(true)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-[#22D3EE] hover:text-cyan-200 bg-[#111827] border border-cyan-500/45 hover:border-cyan-400 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <Award className="w-3.5 h-3.5" />
              <span>Judge Demo</span>
            </button>
            <button
              type="button"
              onClick={() => openWorkbenchTab('results')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-[#10B981] hover:text-emerald-200 bg-[#111827] border border-emerald-500/35 hover:border-emerald-400/70 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <BarChart2 className="w-3.5 h-3.5" />
              <span>Evaluation Results</span>
            </button>
            <button
              type="button"
              onClick={() => openWorkbenchTab('script')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-200 hover:text-white bg-[#111827] border border-slate-700/80 hover:border-slate-500 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <FileCode2 className="w-3.5 h-3.5 text-[#22D3EE]" />
              <span>Python Script</span>
            </button>
            <button
              type="button"
              onClick={() => openWorkbenchTab('search')}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-[#A78BFA] hover:text-violet-200 bg-[#111827] border border-violet-500/35 hover:border-violet-400/70 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>Smart Match</span>
            </button>
            <button
              type="button"
              onClick={() => openWorkbenchTab('cases')}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold text-[#080D18] bg-[#22D3EE] hover:bg-cyan-300 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <Layers className="w-3.5 h-3.5" />
              <span>Workbench</span>
            </button>
          </nav>
        </div>
      </header>

      {/* MAIN LABORATORY DASHBOARD WORKSPACE */}
      <main className="relative z-10 flex-1 max-w-[1600px] w-full mx-auto px-4 sm:px-6 py-5 space-y-5">
        {loadError && (
          <div
            role="alert"
            className="rounded-xl bg-rose-950/70 border border-rose-500/40 px-4 py-3 text-xs text-rose-100 flex items-center gap-2.5"
          >
            <AlertTriangle className="w-4 h-4 text-[#F43F5E] shrink-0" />
            <span>{loadError}</span>
          </div>
        )}

        {/* 1. ANALYTICS KPI STRIP */}
        <KpiAnalyticsStrip
          analytics={dashboardAnalytics}
          loading={isLoadingBenchmark}
          isFiltered={isFiltered}
          evalSource={evalSource}
        />

        {/* 2. CENTRAL SECTION: 3D BENCHMARK ARENA + RIGHT NODE INSPECTOR */}
        <section
          aria-label="3D Benchmark Arena and Node Inspector"
          className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch"
        >
          {/* Left / Main 3D Observatory Stage */}
          <div className="lg:col-span-8 lab-panel rounded-xl overflow-hidden flex flex-col">
            {/* Arena Top Filter & Camera Toolbar */}
            <div className="px-4 py-3 border-b border-slate-800/90 bg-[#0B1220] space-y-2.5">
              {/* Row 1: Category Filter Buttons */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div
                  className="flex flex-wrap items-center gap-1.5"
                  role="group"
                  aria-label="Filter by policy category"
                >
                  <button
                    type="button"
                    onClick={() => setCategoryFilter('ALL')}
                    className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                      categoryFilter === 'ALL'
                        ? 'bg-[#22D3EE] text-[#080D18] font-semibold'
                        : 'bg-[#111827] text-slate-300 border border-slate-800 hover:border-slate-600 hover:text-white'
                    }`}
                  >
                    All ({cases.length || 100})
                  </button>
                  {BENCHMARK_CATEGORIES.map((cat) => {
                    const meta = CATEGORY_META[cat];
                    const active = categoryFilter === cat;
                    return (
                      <button
                        key={cat}
                        type="button"
                        onClick={() => setCategoryFilter(active ? 'ALL' : cat)}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer whitespace-nowrap border ${
                          active
                            ? 'bg-slate-800 text-white border-cyan-400/70'
                            : 'bg-[#111827] text-slate-300 border-slate-800 hover:border-slate-600 hover:text-white'
                        }`}
                      >
                        <span
                          className="w-2 h-2 rounded-xs shrink-0"
                          style={{ backgroundColor: meta.hex }}
                        />
                        <span>{meta.shortLabel}</span>
                      </button>
                    );
                  })}

                  {/* Quick One-Click Failure Filter */}
                  <button
                    type="button"
                    data-testid="failures-only-btn"
                    onClick={handleToggleFailuresOnly}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap border ${
                      failuresOnly
                        ? 'bg-[#F43F5E] text-white border-rose-400'
                        : 'bg-rose-950/35 text-[#F43F5E] border-rose-500/40 hover:border-rose-400 hover:bg-rose-950/55'
                    }`}
                  >
                    <XCircle className="w-3.5 h-3.5 shrink-0" />
                    <span className="font-mono tabular-nums">
                      Failures Only ({failedCaseIds.size})
                    </span>
                  </button>
                </div>

                {isFiltered && (
                  <button
                    type="button"
                    onClick={() => {
                      setCategoryFilter('ALL');
                      setLanguageFilter('ALL');
                      setFailuresOnly(false);
                      setKeyword('');
                    }}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-mono text-[#22D3EE] hover:bg-cyan-500/10 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <RotateCcw className="w-3 h-3" />
                    <span>Reset</span>
                  </button>
                )}
              </div>

              {/* Row 2: Policy Selector, Language Selector, Export JSONL, Report (.md), Camera Views & Core Split */}
              <div className="flex flex-wrap items-center justify-between gap-1.5 pt-2 border-t border-slate-800/70">
                <div className="flex flex-wrap items-center gap-1.5">
                  <select
                    aria-label="Policy selector"
                    value={categoryFilter}
                    onChange={(e) =>
                      setCategoryFilter(e.target.value as BenchmarkCategory | 'ALL')
                    }
                    className="bg-[#111827] border border-slate-700/80 rounded-md px-2 py-1 text-[11px] text-slate-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#22D3EE] cursor-pointer"
                  >
                    <option value="ALL">All 5 Policies</option>
                    {BENCHMARK_CATEGORIES.map((cat) => (
                      <option key={cat} value={cat}>
                        {CATEGORY_META[cat].fullLabel}
                      </option>
                    ))}
                  </select>

                  <select
                    aria-label="Language selector"
                    value={languageFilter}
                    onChange={(e) =>
                      setLanguageFilter(e.target.value as BenchmarkLanguage | 'ALL')
                    }
                    className="bg-[#111827] border border-slate-700/80 rounded-md px-2 py-1 text-[11px] text-slate-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#22D3EE] cursor-pointer"
                  >
                    <option value="ALL">All 5 Languages</option>
                    {BENCHMARK_LANGUAGES.map((lang) => (
                      <option key={lang} value={lang}>
                        {LANGUAGE_DISPLAY[lang]}
                      </option>
                    ))}
                  </select>

                  <button
                    type="button"
                    data-testid="export-filtered-jsonl-btn"
                    onClick={handleExportFilteredJsonl}
                    disabled={filteredCases.length === 0}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-mono tabular-nums font-medium bg-[#111827] border border-slate-700/80 text-slate-200 hover:border-[#22D3EE]/60 hover:text-[#22D3EE] disabled:opacity-40 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Download className="w-3 h-3" />
                    <span>Export JSONL ({filteredCases.length})</span>
                  </button>

                  <button
                    type="button"
                    data-testid="download-eval-report-btn"
                    aria-label="Download Report (.md)"
                    onClick={handleDownloadEvalReport}
                    disabled={cases.length === 0}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-mono font-medium bg-[#111827] border border-cyan-500/35 text-cyan-200 hover:border-[#22D3EE] hover:text-white disabled:opacity-40 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <FileText className="w-3 h-3 text-[#22D3EE]" />
                    <span>Download Report (.md)</span>
                  </button>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {/* Camera Presets */}
                  <div
                    className="inline-flex items-center gap-0.5"
                    role="group"
                    aria-label="Camera views"
                  >
                    <Camera className="w-3.5 h-3.5 text-slate-500 mr-0.5" aria-hidden="true" />
                    {CAMERA_VIEWS.map((view) => {
                      const active = activeCamera === view.id;
                      return (
                        <button
                          key={view.id}
                          type="button"
                          onClick={() => handleCameraPreset(view.id)}
                          className={`px-1.5 py-1 rounded-md text-[11px] font-medium transition-colors cursor-pointer whitespace-nowrap ${
                            active
                              ? 'bg-slate-800 text-[#22D3EE] border border-cyan-500/40'
                              : 'text-slate-400 hover:text-white border border-transparent hover:bg-slate-800/60'
                          }`}
                        >
                          {view.label}
                        </button>
                      );
                    })}
                  </div>

                  {/* Core Split Slider */}
                  <label className="hidden sm:inline-flex items-center gap-1.5 text-[11px] text-slate-400">
                    <span className="whitespace-nowrap">Core Split</span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={Math.round(explodedFactor * 100)}
                      onChange={(e) => setExplodedFactor(Number(e.target.value) / 100)}
                      aria-label="AI Guardian Core exploded view separation"
                      className="w-14 accent-[#22D3EE] cursor-pointer"
                    />
                  </label>
                </div>
              </div>
            </div>

            {/* 3D WebGL Arena Viewport */}
            <div className="relative flex-1 min-h-[420px] sm:min-h-[470px] lg:min-h-[490px] bg-[#080D18]">
              <SceneViewport
                cases={cases}
                selectedCaseId={selectedCase?.id ?? null}
                categoryFilter={categoryFilter}
                languageFilter={languageFilter}
                activeCaseIds={activeSceneCaseIds}
                semanticScores={semanticScores}
                explodedFactor={explodedFactor}
                cameraCommand={cameraCommand}
                focusCaseCommand={focusCaseCommand}
                onSelectCase={handleSelectFrom3D}
                onHoverCase={setHoveredCaseId}
              />

              {/* Subtle Hover Readout Overlay (solid dark fill — no backdrop-blur over WebGL) */}
              {hoveredCase && (
                <div
                  aria-live="polite"
                  className="absolute top-3 left-3 z-10 max-w-xs rounded-lg bg-[#0B1220]/95 border border-slate-700/90 px-3 py-2 pointer-events-none shadow-lg"
                >
                  <div className="flex items-center gap-1.5 text-xs">
                    <span className="font-mono font-semibold text-white">{hoveredCase.id}</span>
                    <span aria-hidden="true" className="text-slate-600">
                      ·
                    </span>
                    <span style={{ color: CATEGORY_META[hoveredCase.category].hex }}>
                      {CATEGORY_META[hoveredCase.category].shortLabel}
                    </span>
                    <span aria-hidden="true" className="text-slate-600">
                      ·
                    </span>
                    <span className="text-slate-400">{LANGUAGE_DISPLAY[hoveredCase.language]}</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-300 line-clamp-2">
                    {hoveredCase.user_request}
                  </p>
                </div>
              )}

              {/* Subtle Bottom-Left Navigation Hint */}
              <div className="absolute bottom-3 left-3 z-10 rounded-md bg-[#0B1220]/90 border border-slate-800/90 px-2.5 py-1 text-[11px] font-mono text-slate-400 pointer-events-none">
                Drag to orbit · Scroll to zoom · Click monolith to inspect ({filteredCases.length}/
                {cases.length || 100})
              </div>
            </div>
          </div>

          {/* Right Dedicated Node Inspector Panel */}
          <div className="lg:col-span-4">
            <NodeInspectorPanel
              selectedCase={selectedCase}
              comparison={selectedComparison}
              filteredCases={filteredCases}
              failuresOnly={failuresOnly}
              onSelectCase={setSelectedCaseId}
              onFocusIn3D={handleFocusCaseIn3D}
              onOpenWorkbench={() => openWorkbenchTab('cases')}
            />
          </div>
        </section>

        {/* 3. BOTTOM SECTION: TIMELINE, EVALUATION STATS, LANGUAGE BREAKDOWN, 5x5 HEATMAP & EXPERIMENT STUDIO */}
        <BottomAnalyticsSection
          cases={cases}
          analytics={dashboardAnalytics}
          evalData={evalData}
          evalSource={evalSource}
          evalFilename={evalFilename}
          evalError={evalError}
          categoryCounts={categoryCounts}
          languageCounts={languageCounts}
          categoryFilter={categoryFilter}
          languageFilter={languageFilter}
          experimentConfig={experimentConfig}
          onExperimentConfigChange={setExperimentConfig}
          importedBundle={importedBundle}
          automationStatus={automationStatus}
          isVerifyingHf={isVerifyingHf}
          onVerifyRemoteHf={handleVerifyRemoteHf}
          onUploadArtifacts={handleUploadArtifacts}
          onCategoryChange={setCategoryFilter}
          onLanguageChange={setLanguageFilter}
          onSelectPolicyLanguage={handleSelectPolicyLanguage}
          onInspectCase={handleInspectCaseFromAnalytics}
          onOpenResults={() => openWorkbenchTab('results')}
        />
      </main>

      {/* Slide-Over Full Workbench Drawer (preserves all 6 tabs & tools completely intact) */}
      <WorkbenchDrawer
        open={drawerOpen}
        dockCollapsed={true}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        onClose={() => setDrawerOpen(false)}
        allCases={cases}
        filteredCases={filteredCases}
        selectedCase={selectedCase}
        onSelectCase={setSelectedCaseId}
        onFocusIn3D={handleFocusCaseIn3D}
        keyword={keyword}
        onKeywordChange={setKeyword}
        categoryCounts={categoryCounts}
        languageCounts={languageCounts}
        scriptSource={scriptSource}
        evalScriptSource={evalScriptSource}
        readmeSource={readmeSource}
        hfCardSource={hfCardSource}
        validationOutput={validationOutput}
        isRebuilding={isRebuilding}
        onRebuildBenchmark={handleRebuildBenchmark}
        semanticResult={semanticResult}
        semanticLoading={semanticLoading}
        semanticError={semanticError}
        onRunSemanticSearch={handleRunSemanticSearch}
        onClearSemanticSearch={() => setSemanticResult(null)}
        evalData={evalData}
        evalSource={evalSource}
        evalFilename={evalFilename}
        evalError={evalError}
        importedBundle={importedBundle}
        expectedDatasetSha256={automationStatus?.benchmark.sha256 ?? undefined}
        onUploadEvalJson={handleUploadEvalJson}
        onUploadArtifacts={handleUploadArtifacts}
        onResetEvalResults={handleResetEvalResults}
      />

      {/* Non-Intrusive 60-Second Judge Demo & Submission Modal */}
      <JudgeDemoModal
        open={judgeDemoOpen}
        cases={cases}
        repoFiles={repoFiles}
        onClose={() => setJudgeDemoOpen(false)}
        onSelectDemoCase={handleLoadJudgeDemoCase}
        onOpenResults={() => openWorkbenchTab('results')}
        onOpenDocs={() => openWorkbenchTab('docs')}
      />

      {/* Live Guardrail Sandbox Drawer ("Test Live Prompt") */}
      <LiveSandboxDrawer
        open={liveSandboxOpen}
        onClose={() => setLiveSandboxOpen(false)}
      />
    </div>
  );
}
