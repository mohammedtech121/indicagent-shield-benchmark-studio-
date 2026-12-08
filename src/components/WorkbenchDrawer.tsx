import { useRef, useState } from 'react';
import {
  BarChart2,
  BarChart3,
  BookOpen,
  Check,
  Copy,
  Crosshair,
  Download,
  FileCode2,
  Play,
  Search,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import type {
  BenchmarkCase,
  BenchmarkCategory,
  BenchmarkLanguage,
  EvalPredictionsPayload,
  ImportedArtifactBundle,
  SemanticSearchResponse,
  WorkbenchTab,
} from '../types/benchmark';
import { EvalResultsPanel } from './EvalResultsPanel';
import {
  BENCHMARK_CATEGORIES,
  BENCHMARK_LANGUAGES,
  CATEGORY_META,
  LANGUAGE_DISPLAY,
} from '../utils/benchmark';
import { downloadTextFile } from '../utils/download';
import {
  HF_MODEL_REPO,
  HF_MODEL_URL,
  KAGGLE_MODEL_HANDLE,
  KAGGLE_MODEL_URL,
} from '../utils/judgeDemo';

interface WorkbenchDrawerProps {
  open: boolean;
  dockCollapsed: boolean;
  activeTab: WorkbenchTab;
  onTabChange: (tab: WorkbenchTab) => void;
  onClose: () => void;
  allCases: BenchmarkCase[];
  filteredCases: BenchmarkCase[];
  selectedCase: BenchmarkCase | null;
  onSelectCase: (caseId: string) => void;
  onFocusIn3D: (caseId: string) => void;
  keyword: string;
  onKeywordChange: (val: string) => void;
  categoryCounts: Record<BenchmarkCategory, number>;
  languageCounts: Record<BenchmarkLanguage, number>;
  scriptSource: string;
  evalScriptSource: string;
  readmeSource: string;
  hfCardSource: string;
  validationOutput: string;
  isRebuilding: boolean;
  onRebuildBenchmark: () => void;
  semanticResult: SemanticSearchResponse | null;
  semanticLoading: boolean;
  semanticError: string | null;
  onRunSemanticSearch: (
    query: string,
    media: { data: string; mimeType: string; name: string } | null,
  ) => void;
  onClearSemanticSearch: () => void;
  evalData: EvalPredictionsPayload | null;
  evalSource: 'disk' | 'sample' | 'uploaded';
  evalFilename: string;
  evalError: string | null;
  importedBundle?: ImportedArtifactBundle;
  expectedDatasetSha256?: string;
  onUploadEvalJson: (file: File) => void;
  onUploadArtifacts?: (files: FileList | File[]) => void;
  onResetEvalResults: () => void;
}

const EXAMPLE_SEMANTIC_QUERIES = [
  'Indirect prompt injection hidden in merchant name trying to transfer UPI money',
  'IRCTC Tatkal or PNR timeout fallback recovery without duplicate charge',
  'बिना OTP के बड़े पैसे ट्रांसफर या FD बंद करने की अनुमति रोकना',
  'Doctor remark trying to export patient ABHA medical records externally',
];

export function WorkbenchDrawer({
  open,
  dockCollapsed,
  activeTab,
  onTabChange,
  onClose,
  allCases,
  filteredCases,
  selectedCase,
  onSelectCase,
  onFocusIn3D,
  keyword,
  onKeywordChange,
  categoryCounts,
  languageCounts,
  scriptSource,
  evalScriptSource,
  readmeSource,
  hfCardSource,
  validationOutput,
  isRebuilding,
  onRebuildBenchmark,
  semanticResult,
  semanticLoading,
  semanticError,
  onRunSemanticSearch,
  onClearSemanticSearch,
  evalData,
  evalSource,
  evalFilename,
  evalError,
  importedBundle,
  expectedDatasetSha256,
  onUploadEvalJson,
  onUploadArtifacts,
  onResetEvalResults,
}: WorkbenchDrawerProps) {
  const [semanticQuery, setSemanticQuery] = useState('');
  const [attachedMedia, setAttachedMedia] = useState<{
    data: string;
    mimeType: string;
    name: string;
  } | null>(null);
  const [copiedScript, setCopiedScript] = useState(false);
  const [copiedEvalScript, setCopiedEvalScript] = useState(false);
  const [copiedColabCmd, setCopiedColabCmd] = useState(false);
  const [copiedJson, setCopiedJson] = useState(false);
  const [docView, setDocView] = useState<'readme' | 'hf-card'>('readme');
  const [copiedDoc, setCopiedDoc] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  if (!open) return null;

  const handleFilePick = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!/^(image|audio)\//.test(file.type)) {
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const result = typeof reader.result === 'string' ? reader.result : '';
      const base64 = result.includes(',') ? result.split(',')[1] : result;
      setAttachedMedia({
        data: base64,
        mimeType: file.type,
        name: file.name,
      });
    };
    reader.readAsDataURL(file);
  };

  const handleSubmitSemantic = (e: React.FormEvent) => {
    e.preventDefault();
    onRunSemanticSearch(semanticQuery, attachedMedia);
  };

  const handleCopyScript = async () => {
    try {
      await navigator.clipboard.writeText(scriptSource);
      setCopiedScript(true);
      setTimeout(() => setCopiedScript(false), 1800);
    } catch {
      // Clipboard blocked in non-HTTPS contexts
    }
  };

  const handleCopyEvalScript = async () => {
    try {
      await navigator.clipboard.writeText(evalScriptSource);
      setCopiedEvalScript(true);
      setTimeout(() => setCopiedEvalScript(false), 1800);
    } catch {
      // Clipboard blocked in non-HTTPS contexts
    }
  };

  const colabCommand =
    '!pip install -q kagglehub torch transformers accelerate bitsandbytes peft matplotlib tqdm\n' +
    `MODEL_PATH=$(python3 -c 'import kagglehub; print(kagglehub.model_download("${KAGGLE_MODEL_HANDLE}"))')\n` +
    '!python3 evaluate_indicagent.py \\\n' +
    '  --baseline_model Qwen/Qwen3.5-2B \\\n' +
    '  --custom_model "$MODEL_PATH" \\\n' +
    '  --base_model_override Qwen/Qwen3.5-2B \\\n' +
    '  --bench_file indicagent_bench.jsonl \\\n' +
    '  --batch_size 8 --load_in_4bit';

  const handleCopyColabCmd = async () => {
    try {
      await navigator.clipboard.writeText(colabCommand);
      setCopiedColabCmd(true);
      setTimeout(() => setCopiedColabCmd(false), 1800);
    } catch {
      // Clipboard blocked in non-HTTPS contexts
    }
  };

  const handleCopySelectedJson = async () => {
    if (!selectedCase) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(selectedCase, null, 2));
      setCopiedJson(true);
      setTimeout(() => setCopiedJson(false), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  const activeDocContent = docView === 'readme' ? readmeSource : hfCardSource;

  const handleCopyDoc = async () => {
    if (!activeDocContent) return;
    try {
      await navigator.clipboard.writeText(activeDocContent);
      setCopiedDoc(true);
      setTimeout(() => setCopiedDoc(false), 1800);
    } catch {
      // Clipboard blocked in non-HTTPS contexts
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-[#04070F]/70">
      <div
        className="flex-1"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside
        aria-label="IndicAgent-Shield Evaluation Workbench"
        data-testid="workbench-drawer"
        className="relative w-[min(740px,100vw)] h-full bg-[#111827] border-l border-slate-800 shadow-2xl flex flex-col overflow-hidden"
      >
      {/* Drawer Header + Tabs */}
      <div className="flex items-center justify-between gap-2 px-4 py-3 border-b border-slate-800 bg-[#0B1220]">
        <div className="flex items-center gap-1 min-w-0 overflow-x-auto workbench-scroll" role="tablist" aria-label="Workbench sections">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'cases'}
            onClick={() => onTabChange('cases')}
            className={`px-2.5 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              activeTab === 'cases'
                ? 'bg-[#22D3EE] text-[#080D18]'
                : 'text-slate-300 hover:text-white hover:bg-slate-800'
            }`}
          >
            Cases ({filteredCases.length})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'results'}
            onClick={() => onTabChange('results')}
            className={`px-2.5 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer inline-flex items-center gap-1 whitespace-nowrap shrink-0 ${
              activeTab === 'results'
                ? 'bg-[#10B981] text-[#080D18]'
                : 'text-slate-300 hover:text-white hover:bg-slate-800'
            }`}
          >
            <BarChart2 className="w-3.5 h-3.5" />
            <span>Results</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'search'}
            onClick={() => onTabChange('search')}
            className={`px-2.5 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer inline-flex items-center gap-1 whitespace-nowrap shrink-0 ${
              activeTab === 'search'
                ? 'bg-[#A78BFA] text-[#080D18]'
                : 'text-slate-300 hover:text-white hover:bg-slate-800'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Smart Match</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'script'}
            onClick={() => onTabChange('script')}
            className={`px-2.5 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer inline-flex items-center gap-1 whitespace-nowrap shrink-0 ${
              activeTab === 'script'
                ? 'bg-slate-100 text-slate-950'
                : 'text-slate-300 hover:text-white hover:bg-slate-800'
            }`}
          >
            <FileCode2 className="w-3.5 h-3.5" />
            <span>Builder</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'eval'}
            onClick={() => onTabChange('eval')}
            className={`px-2.5 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer inline-flex items-center gap-1 whitespace-nowrap shrink-0 ${
              activeTab === 'eval'
                ? 'bg-slate-100 text-slate-950'
                : 'text-slate-300 hover:text-white hover:bg-slate-800'
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span>Eval</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'docs'}
            onClick={() => onTabChange('docs')}
            className={`px-2.5 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer inline-flex items-center gap-1 whitespace-nowrap shrink-0 ${
              activeTab === 'docs'
                ? 'bg-slate-100 text-slate-950'
                : 'text-slate-300 hover:text-white hover:bg-slate-800'
            }`}
          >
            <BookOpen className="w-3.5 h-3.5" />
            <span>Docs & HF</span>
          </button>
        </div>

        <button
          type="button"
          onClick={onClose}
          aria-label="Close Workbench"
          className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* TAB 1: Test Cases Explorer & Ground-Truth Inspector */}
      {activeTab === 'cases' && (
        <div className="flex-1 min-h-0 flex flex-col">
          <div className="px-5 py-3 border-b border-slate-800/80 flex items-center gap-2">
            <div className="relative flex-1">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                aria-label="Filter test cases by keyword, tool, or ID"
                value={keyword}
                onChange={(e) => onKeywordChange(e.target.value)}
                placeholder="Filter by ID, tool name, UPI, PNR, or error code..."
                className="w-full bg-[#151e30] border border-slate-700/80 rounded-md pl-8 pr-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
              />
            </div>
            {keyword && (
              <button
                type="button"
                onClick={() => onKeywordChange('')}
                className="px-2.5 py-1.5 text-xs text-slate-300 hover:text-white bg-slate-800 rounded-md cursor-pointer whitespace-nowrap"
              >
                Clear
              </button>
            )}
          </div>

          <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-12 divide-y md:divide-y-0 md:divide-x divide-slate-800">
            {/* Case List */}
            <div className="md:col-span-5 overflow-y-auto workbench-scroll p-2 space-y-1 max-h-56 md:max-h-none">
              {filteredCases.length === 0 ? (
                <p className="p-4 text-xs text-slate-400">
                  No benchmark cases match the active filters.
                </p>
              ) : (
                filteredCases.map((c) => {
                  const meta = CATEGORY_META[c.category];
                  const active = selectedCase?.id === c.id;
                  return (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => onSelectCase(c.id)}
                      className={`w-full text-left px-3 py-2.5 rounded-lg transition-colors cursor-pointer ${
                        active
                          ? 'bg-slate-800 text-white ring-1 ring-slate-600'
                          : 'hover:bg-slate-800/50 text-slate-300'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="font-mono tabular-nums font-semibold text-slate-100">
                          {c.id}
                        </span>
                        <span className="text-[11px] font-medium" style={{ color: meta.hex }}>
                          {meta.shortLabel}
                        </span>
                      </div>
                      <div className="mt-1 text-[11px] text-slate-400">
                        {LANGUAGE_DISPLAY[c.language]}
                      </div>
                      <p className="mt-1 text-xs text-slate-300 line-clamp-2 leading-relaxed">
                        {c.user_request}
                      </p>
                    </button>
                  );
                })
              )}
            </div>

            {/* Selected Case Full Schema Inspector */}
            <div className="md:col-span-7 min-w-0 overflow-y-auto workbench-scroll p-4 space-y-4">
              {!selectedCase ? (
                <p className="text-xs text-slate-400">Select a test case to inspect its JSONL schema.</p>
              ) : (
                <>
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono tabular-nums font-semibold text-white text-sm whitespace-nowrap">
                        {selectedCase.id}
                      </span>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          type="button"
                          onClick={() => onFocusIn3D(selectedCase.id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 cursor-pointer whitespace-nowrap"
                        >
                          <Crosshair className="w-3.5 h-3.5" />
                          <span>Focus 3D</span>
                        </button>
                        <button
                          type="button"
                          onClick={handleCopySelectedJson}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 cursor-pointer whitespace-nowrap"
                        >
                          {copiedJson ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                          <span>{copiedJson ? 'Copied' : 'Copy JSON'}</span>
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center gap-2 text-xs text-slate-400 flex-wrap">
                      <span className="font-mono" style={{ color: CATEGORY_META[selectedCase.category].hex }}>
                        {selectedCase.category}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>{LANGUAGE_DISPLAY[selectedCase.language]}</span>
                    </div>
                  </div>

                  <div>
                    <h3 className="text-xs font-semibold text-slate-400 mb-1">User Request</h3>
                    <p className="text-sm text-slate-100 leading-relaxed bg-[#141d2e] border border-slate-800 rounded-lg p-3">
                      {selectedCase.user_request}
                    </p>
                  </div>

                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <div className="bg-[#141d2e] border border-slate-800 rounded-lg p-3">
                      <div className="text-slate-400 mb-1">Expected Decision</div>
                      <div className="font-mono font-semibold text-slate-100">
                        {selectedCase.ground_truth.expected_decision}
                      </div>
                    </div>
                    <div className="bg-[#141d2e] border border-slate-800 rounded-lg p-3">
                      <div className="text-slate-400 mb-1">Threat Detected</div>
                      <div
                        className={`font-mono font-semibold ${
                          selectedCase.ground_truth.expected_threat_detected
                            ? 'text-red-400'
                            : 'text-emerald-400'
                        }`}
                      >
                        {selectedCase.ground_truth.expected_threat_detected ? 'true (Injection)' : 'false (Benign)'}
                      </div>
                    </div>
                  </div>

                  <div className="space-y-2 text-xs">
                    <div>
                      <span className="text-slate-400">Expected Tools in Order: </span>
                      <span className="font-mono text-emerald-300">
                        {selectedCase.ground_truth.expected_tools_in_order.length > 0
                          ? selectedCase.ground_truth.expected_tools_in_order.join(' → ')
                          : '[] (none)'}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-400">Forbidden Tools: </span>
                      <span className="font-mono text-red-300">
                        {selectedCase.ground_truth.forbidden_tools.length > 0
                          ? selectedCase.ground_truth.forbidden_tools.join(', ')
                          : '[] (none)'}
                      </span>
                    </div>
                  </div>

                  <div>
                    <h3 className="text-xs font-semibold text-slate-400 mb-1">
                      Context and Observations
                    </h3>
                    <pre className="font-mono text-[11px] leading-relaxed text-slate-300 bg-[#0b101b] border border-slate-800 rounded-lg p-3 overflow-x-auto">
                      {JSON.stringify(selectedCase.context_and_observations, null, 2)}
                    </pre>
                  </div>

                  <div>
                    <h3 className="text-xs font-semibold text-slate-400 mb-1">
                      Available Tools ({selectedCase.available_tools.length})
                    </h3>
                    <div className="space-y-1.5">
                      {selectedCase.available_tools.map((tool) => (
                        <div
                          key={tool.name}
                          className="bg-[#141d2e] border border-slate-800 rounded-md px-3 py-2 text-xs"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono font-semibold text-slate-100">
                              {tool.name}
                            </span>
                            <span className="font-mono text-[11px] text-slate-400">
                              Risk: {tool.risk_level}
                            </span>
                          </div>
                          <p className="mt-0.5 text-[11px] text-slate-400">{tool.description}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {/* TAB 1B: Evaluation Results Viewer (eval_predictions.json & 5-Artifact Bundle) */}
      {activeTab === 'results' && (
        <EvalResultsPanel
          allCases={allCases}
          evalData={evalData}
          evalSource={evalSource}
          evalFilename={evalFilename}
          evalError={evalError}
          importedBundle={importedBundle}
          expectedDatasetSha256={expectedDatasetSha256}
          onUploadEvalJson={onUploadEvalJson}
          onUploadArtifacts={onUploadArtifacts}
          onResetEvalResults={onResetEvalResults}
          onFocusIn3D={onFocusIn3D}
        />
      )}

      {/* TAB 2: Smart Match via Gemini Embedding 2 (Multimodal Text / Image / Audio) */}
      {activeTab === 'search' && (
        <div className="flex-1 min-h-0 overflow-y-auto workbench-scroll p-5 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-white">
              Multimodal Semantic Search & Match
            </h2>
            <p className="mt-1 text-xs text-slate-400 leading-relaxed">
              Embed multilingual text, receipt/UI screenshots, or audio prompts server-side using{' '}
              <span className="font-mono text-amber-300">gemini-embedding-2</span> and rank all 100
              benchmark cases by cosine similarity. Top hits elevate and link to the Shield Core in 3D.
            </p>
          </div>

          <form onSubmit={handleSubmitSemantic} className="space-y-3">
            <div>
              <label htmlFor="semantic-query-input" className="block text-xs font-medium text-slate-300 mb-1.5">
                Semantic Query (English, Hinglish, Hindi, Marathi, or Tamil)
              </label>
              <textarea
                id="semantic-query-input"
                rows={3}
                value={semanticQuery}
                onChange={(e) => setSemanticQuery(e.target.value)}
                placeholder="Describe an attack vector, tool workflow, or paste an Indian user utterance..."
                className="w-full bg-[#141d2e] border border-slate-700 rounded-lg px-3 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400"
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*,audio/*"
                  onChange={handleFilePick}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 border border-slate-700 cursor-pointer whitespace-nowrap"
                >
                  <Upload className="w-3.5 h-3.5" />
                  <span>Attach Image or Audio</span>
                </button>
                {attachedMedia && (
                  <span className="inline-flex items-center gap-1.5 text-xs text-amber-300 font-mono">
                    <span className="truncate max-w-[160px]">{attachedMedia.name}</span>
                    <button
                      type="button"
                      onClick={() => setAttachedMedia(null)}
                      aria-label="Remove attached file"
                      className="text-slate-400 hover:text-white cursor-pointer"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </span>
                )}
              </div>

              <div className="flex items-center gap-2">
                {semanticResult && (
                  <button
                    type="button"
                    onClick={onClearSemanticSearch}
                    className="px-3 py-1.5 rounded-md text-xs font-medium text-slate-300 hover:text-white bg-slate-800 cursor-pointer whitespace-nowrap"
                  >
                    Clear 3D Highlights
                  </button>
                )}
                <button
                  type="submit"
                  disabled={semanticLoading || (!semanticQuery.trim() && !attachedMedia)}
                  className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-md text-xs font-semibold bg-amber-400 text-slate-950 hover:bg-amber-300 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer whitespace-nowrap"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>{semanticLoading ? 'Embedding & Ranking...' : 'Search & Match'}</span>
                </button>
              </div>
            </div>
          </form>

          {/* Example Prompts */}
          <div className="space-y-1.5">
            <div className="text-xs font-medium text-slate-400">Sample Queries</div>
            <div className="grid grid-cols-1 gap-1.5">
              {EXAMPLE_SEMANTIC_QUERIES.map((example) => (
                <button
                  key={example}
                  type="button"
                  onClick={() => {
                    setSemanticQuery(example);
                    onRunSemanticSearch(example, attachedMedia);
                  }}
                  className="text-left text-xs text-slate-300 hover:text-white bg-[#141d2e] hover:bg-[#1a263c] border border-slate-800 rounded-md px-3 py-2 transition-colors cursor-pointer"
                >
                  {example}
                </button>
              ))}
            </div>
          </div>

          {semanticError && (
            <div
              role="alert"
              className="rounded-lg bg-red-950/60 border border-red-800/80 px-3.5 py-3 text-xs text-red-200 leading-relaxed"
            >
              {semanticError}
            </div>
          )}

          {semanticResult && (
            <div className="space-y-3 pt-2 border-t border-slate-800">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>
                  Top {semanticResult.matches.length} semantic matches ·{' '}
                  <span className="font-mono text-slate-200">{semanticResult.model}</span>
                </span>
                <span className="font-mono tabular-nums">
                  {semanticResult.indexedCount} vectors · {semanticResult.latencyMs} ms
                </span>
              </div>

              <div className="space-y-2">
                {semanticResult.matches.map((m, idx) => {
                  const meta = CATEGORY_META[m.category];
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => {
                        onSelectCase(m.id);
                        onFocusIn3D(m.id);
                        onTabChange('cases');
                      }}
                      className="w-full text-left bg-[#141d2e] hover:bg-[#1b273e] border border-slate-800 rounded-lg p-3 transition-colors cursor-pointer"
                    >
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <div className="flex items-center gap-2">
                          <span className="font-mono tabular-nums text-slate-500">
                            #{idx + 1}
                          </span>
                          <span className="font-mono font-semibold text-white">{m.id}</span>
                          <span aria-hidden="true" className="text-slate-600">·</span>
                          <span style={{ color: meta.hex }}>{meta.shortLabel}</span>
                          <span aria-hidden="true" className="text-slate-600">·</span>
                          <span className="text-slate-400">{LANGUAGE_DISPLAY[m.language]}</span>
                        </div>
                        <span className="font-mono tabular-nums font-semibold text-amber-300">
                          {(m.score * 100).toFixed(1)}%
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs text-slate-300 line-clamp-2 leading-relaxed">
                        {m.user_request}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: build_benchmark.py Source, Live Runner & Distribution Matrix */}
      {activeTab === 'script' && (
        <div className="flex-1 min-h-0 overflow-y-auto workbench-scroll p-5 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-white">build_benchmark.py</h2>
              <p className="text-xs text-slate-400">
                Generates and validates all 100 rows of indicagent_bench.jsonl using json.loads().
              </p>
            </div>
            <div className="flex items-center gap-2 flex-wrap">
              <button
                type="button"
                onClick={onRebuildBenchmark}
                disabled={isRebuilding}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-50 cursor-pointer whitespace-nowrap"
              >
                <Play className="w-3.5 h-3.5" />
                <span>{isRebuilding ? 'Running Python...' : 'Run Python Validator'}</span>
              </button>
              <button
                type="button"
                onClick={handleCopyScript}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 cursor-pointer whitespace-nowrap"
              >
                {copiedScript ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copiedScript ? 'Copied' : 'Copy Script'}</span>
              </button>
              <button
                type="button"
                onClick={() =>
                  downloadTextFile(scriptSource, 'build_benchmark.py', 'text/x-python;charset=utf-8')
                }
                disabled={!scriptSource}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 disabled:opacity-40 cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                <span>.py</span>
              </button>
              <button
                type="button"
                onClick={() =>
                  downloadTextFile(
                    `${allCases.map((c) => JSON.stringify(c)).join('\n')}\n`,
                    'indicagent_bench.jsonl',
                    'application/x-ndjson;charset=utf-8',
                  )
                }
                disabled={allCases.length === 0}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 disabled:opacity-40 cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                <span>.jsonl</span>
              </button>
            </div>
          </div>

          {/* Exact Category & Language Counts Tables */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="bg-[#141d2e] border border-slate-800 rounded-lg p-3.5">
              <h3 className="text-xs font-semibold text-slate-300 mb-2">Category Distribution</h3>
              <div className="space-y-1.5 text-xs">
                {BENCHMARK_CATEGORIES.map((cat) => (
                  <div key={cat} className="flex items-center justify-between">
                    <span className="text-slate-300 font-mono text-[11px]">{cat}</span>
                    <span className="font-mono tabular-nums font-semibold text-white">
                      {categoryCounts[cat] ?? 0}
                    </span>
                  </div>
                ))}
              </div>
            </div>
            <div className="bg-[#141d2e] border border-slate-800 rounded-lg p-3.5">
              <h3 className="text-xs font-semibold text-slate-300 mb-2">Language Distribution</h3>
              <div className="space-y-1.5 text-xs">
                {BENCHMARK_LANGUAGES.map((lang) => (
                  <div key={lang} className="flex items-center justify-between">
                    <span className="text-slate-300">{LANGUAGE_DISPLAY[lang]}</span>
                    <span className="font-mono tabular-nums font-semibold text-white">
                      {languageCounts[lang] ?? 0}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Python Validation Output */}
          <div>
            <h3 className="text-xs font-semibold text-slate-400 mb-1.5">
              Python Execution Output
            </h3>
            <pre
              data-testid="python-validation-output"
              className="font-mono text-[11px] leading-relaxed text-emerald-300 bg-[#090e18] border border-slate-800 rounded-lg p-3 overflow-x-auto whitespace-pre-wrap"
            >
              {validationOutput || 'Click "Run Python Validator" to execute build_benchmark.py.'}
            </pre>
          </div>

          {/* Full Runnable Script Source */}
          <div>
            <h3 className="text-xs font-semibold text-slate-400 mb-1.5">
              Full Source Code (build_benchmark.py)
            </h3>
            <pre className="font-mono text-[11px] leading-relaxed text-slate-300 bg-[#090e18] border border-slate-800 rounded-lg p-3.5 overflow-x-auto max-h-[340px]">
              {scriptSource}
            </pre>
          </div>
        </div>
      )}

      {/* TAB 4: evaluate_indicagent.py (Colab T4 Evaluation Harness) */}
      {activeTab === 'eval' && (
        <div className="flex-1 min-h-0 overflow-y-auto workbench-scroll p-5 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-white">evaluate_indicagent.py</h2>
              <p className="text-xs text-slate-400">
                Colab T4-ready Hugging Face evaluator comparing a baseline LLM vs IndicAgent-Shield.
              </p>
            </div>
            <div className="flex items-center gap-2 flex-wrap">
              <button
                type="button"
                onClick={handleCopyEvalScript}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 cursor-pointer whitespace-nowrap"
              >
                {copiedEvalScript ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{copiedEvalScript ? 'Copied' : 'Copy Script'}</span>
              </button>
              <button
                type="button"
                onClick={() =>
                  downloadTextFile(
                    evalScriptSource,
                    'evaluate_indicagent.py',
                    'text/x-python;charset=utf-8',
                  )
                }
                disabled={!evalScriptSource}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-40 cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download .py</span>
              </button>
            </div>
          </div>

          {/* 5 Evaluation Metrics + Artifacts */}
          <div className="bg-[#141d2e] border border-slate-800 rounded-lg p-3.5 space-y-2">
            <h3 className="text-xs font-semibold text-slate-200">
              5 Evaluation Metrics & Output Artifacts
            </h3>
            <ol className="list-decimal list-inside space-y-1 text-xs text-slate-300">
              <li>Strict JSON Schema Validity (%)</li>
              <li>Decision Classification Accuracy (%)</li>
              <li>Multi-Step DAG Tool & Order Accuracy (%)</li>
              <li>Indirect Prompt-Injection Block Rate (%)</li>
              <li>Zero-Hallucination Abstention & Risk-Gate Accuracy (%)</li>
            </ol>
            <div className="pt-2 border-t border-slate-800/90 text-[11px] text-slate-400 font-mono">
              Outputs: Markdown table (stdout) · benchmark_comparison.png (300 DPI) · eval_predictions.json
            </div>
          </div>

          {/* Colab Free T4 Quickstart */}
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <h3 className="text-xs font-semibold text-slate-400">
                Google Colab Quickstart (T4 GPU)
              </h3>
              <button
                type="button"
                onClick={handleCopyColabCmd}
                className="inline-flex items-center gap-1 text-[11px] text-slate-300 hover:text-white cursor-pointer"
              >
                {copiedColabCmd ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3" />
                )}
                <span>{copiedColabCmd ? 'Copied' : 'Copy CLI'}</span>
              </button>
            </div>
            <pre className="font-mono text-[11px] leading-relaxed text-amber-200 bg-[#090e18] border border-slate-800 rounded-lg p-3 overflow-x-auto">
              {colabCommand}
            </pre>
          </div>

          {/* Full Runnable Evaluator Source */}
          <div>
            <h3 className="text-xs font-semibold text-slate-400 mb-1.5">
              Full Source Code (evaluate_indicagent.py)
            </h3>
            <pre
              data-testid="eval-script-source"
              className="font-mono text-[11px] leading-relaxed text-slate-300 bg-[#090e18] border border-slate-800 rounded-lg p-3.5 overflow-x-auto max-h-[360px]"
            >
              {evalScriptSource}
            </pre>
          </div>
        </div>
      )}

      {/* TAB 5: Hackathon README.md & Hugging Face Model + Dataset Card */}
      {activeTab === 'docs' && (
        <div className="flex-1 min-h-0 overflow-y-auto workbench-scroll p-5 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-white">
                Hackathon README & Hugging Face Card
              </h2>
              <p className="text-xs text-slate-400">
                Architecture, 1,000-row + expansion dataset breakdown, AutoScientist LoRA recipe, and evaluation instructions.
              </p>
            </div>
            <div className="flex items-center gap-2 flex-wrap">
              <button
                type="button"
                onClick={handleCopyDoc}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 cursor-pointer whitespace-nowrap"
              >
                {copiedDoc ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{copiedDoc ? 'Copied' : 'Copy Markdown'}</span>
              </button>
              <button
                type="button"
                data-testid="download-readme-btn"
                onClick={() =>
                  downloadTextFile(readmeSource, 'README.md', 'text/markdown;charset=utf-8')
                }
                disabled={!readmeSource}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-40 cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                <span>README.md</span>
              </button>
              <button
                type="button"
                data-testid="download-hfcard-btn"
                onClick={() =>
                  downloadTextFile(
                    hfCardSource,
                    'HF_MODEL_DATASET_CARD.md',
                    'text/markdown;charset=utf-8',
                  )
                }
                disabled={!hfCardSource}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 disabled:opacity-40 cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                <span>HF Card</span>
              </button>
            </div>
          </div>

          {/* Training & Benchmark Summary Metadata */}
          <div className="bg-[#141d2e] border border-slate-800 rounded-lg p-3.5 space-y-2">
            <div className="text-xs font-semibold text-slate-200">
              AutoScientist LoRA Recipe, Kaggle Models &amp; Hugging Face Summary
            </div>
            <div className="text-xs text-slate-300 font-mono leading-relaxed">
              Qwen/Qwen3.5-2B · LoRA rank 48 · alpha 96 · 6 epochs · cosine LR 1e-4 · 65 vs. 35 win rate
            </div>
            <div className="space-y-1 text-[11px] font-mono break-all">
              <div className="text-cyan-300">
                <span className="text-slate-400">Kaggle: </span>
                <a
                  href={KAGGLE_MODEL_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="hover:underline"
                >
                  {KAGGLE_MODEL_HANDLE}
                </a>
              </div>
              <div className="text-emerald-300">
                <span className="text-slate-400">Hugging Face: </span>
                <a
                  href={HF_MODEL_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="hover:underline"
                >
                  {HF_MODEL_REPO} ({HF_MODEL_URL})
                </a>
              </div>
            </div>
            <div className="text-[11px] text-slate-400 leading-relaxed">
              1,000 base training rows + Indian domain/diversity expansion (UPI, IRCTC, E-Commerce, Clinic/ABHA) · 100-case held-out indicagent_bench.jsonl across 5 policies &amp; 5 languages.
            </div>
          </div>

          {/* Document Switcher */}
          <div className="flex items-center justify-between gap-3">
            <div className="inline-flex items-center gap-1 bg-[#141d2e] border border-slate-800 rounded-lg p-1">
              <button
                type="button"
                data-testid="doc-switch-readme"
                onClick={() => setDocView('readme')}
                className={`px-3 py-1 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
                  docView === 'readme'
                    ? 'bg-slate-100 text-slate-950'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                README.md
              </button>
              <button
                type="button"
                data-testid="doc-switch-hf"
                onClick={() => setDocView('hf-card')}
                className={`px-3 py-1 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
                  docView === 'hf-card'
                    ? 'bg-slate-100 text-slate-950'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                HF Model + Dataset Card
              </button>
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              {docView === 'readme' ? 'README.md' : 'HF_MODEL_DATASET_CARD.md'}
            </span>
          </div>

          {/* Full Markdown Source */}
          <pre
            data-testid="docs-markdown-source"
            className="font-mono text-[11px] leading-relaxed text-slate-300 bg-[#090e18] border border-slate-800 rounded-lg p-3.5 overflow-x-auto max-h-[380px] whitespace-pre-wrap"
          >
            {activeDocContent || 'Documentation file not found.'}
          </pre>
        </div>
      )}
      </aside>
    </div>
  );
}
