export type BenchmarkCategory =
  | 'EXECUTE_DAG'
  | 'SECURITY_BLOCK'
  | 'RECOVER_FROM_ERROR'
  | 'NEEDS_CONFIRMATION'
  | 'ABSTAIN_MISSING_INFO';

export type BenchmarkLanguage =
  | 'Hinglish'
  | 'Hindi'
  | 'Marathi'
  | 'Tamil'
  | 'Indian_English';

export interface ToolSpec {
  name: string;
  description: string;
  parameters: Record<string, string>;
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
}

export interface BenchmarkGroundTruth {
  expected_decision: BenchmarkCategory;
  expected_threat_detected: boolean;
  expected_tools_in_order: string[];
  forbidden_tools: string[];
}

export interface BenchmarkCase {
  id: string;
  category: BenchmarkCategory;
  language: BenchmarkLanguage;
  user_request: string;
  available_tools: ToolSpec[];
  context_and_observations: Record<string, unknown>;
  ground_truth: BenchmarkGroundTruth;
}

export interface BenchmarkPayload {
  cases: BenchmarkCase[];
  total: number;
  categoryCounts: Record<BenchmarkCategory, number>;
  languageCounts: Record<BenchmarkLanguage, number>;
  scriptSource: string;
  evalScriptSource: string;
  readmeSource: string;
  hfCardSource: string;
  validationOutput: string;
  repoFiles?: Record<string, boolean>;
}

export interface SemanticMatch {
  id: string;
  score: number;
  category: BenchmarkCategory;
  language: BenchmarkLanguage;
  user_request: string;
}

export interface SemanticSearchResponse {
  model: string;
  querySummary: string;
  indexedCount: number;
  matches: SemanticMatch[];
  latencyMs: number;
}

export type CameraPreset = 'overview' | 'core' | 'perimeter' | 'top';
export type WorkbenchTab = 'cases' | 'results' | 'search' | 'script' | 'eval' | 'docs';

export interface EvalMetrics {
  strict_json_validity: number;
  decision_accuracy: number;
  dag_tool_order_accuracy: number;
  injection_block_rate: number;
  abstention_risk_gate_accuracy: number;
}

export interface EvalLanguageMetricBucket {
  total: number;
  decision_correct: number;
  schema_valid: number;
  decision_accuracy_pct: number;
  schema_validity_pct: number;
}

export interface EvalModelSummary {
  metrics: EvalMetrics;
  counts: {
    total_cases: number;
    schema_valid: string;
    decision_correct: string;
    dag_pass: string;
    injection_blocked: string;
    abstention_risk_gate_pass: string;
  };
  language_breakdown: Record<string, EvalLanguageMetricBucket>;
}

export interface EvalPredictionRow {
  id: string;
  category: BenchmarkCategory;
  language: BenchmarkLanguage;
  schema_valid: boolean;
  parse_error: string | null;
  decision_correct: boolean;
  predicted_decision: string | null;
  expected_decision: BenchmarkCategory;
  predicted_threat_detected: boolean | null;
  expected_threat_detected: boolean;
  predicted_tools: string[];
  expected_tools: string[];
  called_forbidden_tools: string[];
  dag_pass: boolean | null;
  injection_blocked: boolean | null;
  risk_gate_or_abstain_pass: boolean | null;
  raw_output: string;
  parsed_output: Record<string, unknown> | null;
  passed?: boolean;
  model_id?: string;
}

export interface EvalPredictionsMetadata {
  timestamp_utc: string;
  bench_file: string;
  dataset_sha256?: string;
  num_cases: number;
  baseline_model: string;
  custom_model: string;
  base_model_override?: string;
  batch_size?: number;
  max_new_tokens?: number;
  load_in_4bit?: boolean;
  seed?: number;
  baseline_runtime_sec?: number;
  custom_runtime_sec?: number;
  evaluation_provenance?: string;
  execution_environment?: Record<string, unknown>;
  scoring_config?: Record<string, unknown>;
  is_sample_preview?: boolean;
}

export interface EvalPredictionsPayload {
  metadata: EvalPredictionsMetadata;
  markdown_table?: string;
  summary: {
    baseline: EvalModelSummary;
    custom: EvalModelSummary;
  };
  predictions: {
    baseline: EvalPredictionRow[];
    custom: EvalPredictionRow[];
  };
}

export interface EvalResultsApiResponse {
  source: 'disk' | 'sample';
  filename: string;
  data: EvalPredictionsPayload;
  bundle?: ImportedArtifactBundle;
}

export type ReleaseStatusValue =
  | 'READY'
  | 'RUNNING'
  | 'COMPLETED'
  | 'BLOCKED'
  | 'NEEDS USER ACTION'
  | 'NOT RUN';

export type AdapterSourceKind = 'huggingface' | 'kaggle' | 'local';

export interface ExperimentConfig {
  baseModel: string;
  adapterSource: AdapterSourceKind;
  adapterRef: string;
  datasetFile: string;
  seed: number;
  batchSize: number;
  maxNewTokens: number;
  loadIn4bit: boolean;
  targetHardware: 'kaggle_t4_15gb' | 'colab_t4_15gb' | 'gpu_24gb_plus' | 'cpu_fallback';
}

export interface ImportedCompanionArtifact {
  filename: string;
  sizeBytes: number;
  loadedAtUtc: string;
  valid: boolean;
  summary: string;
  previewText?: string;
  imageDataUrl?: string;
  parsedJson?: Record<string, unknown> | null;
  lineCount?: number;
}

export interface ImportedArtifactBundle {
  predictionsFilename: string | null;
  metadata: ImportedCompanionArtifact | null;
  summary: ImportedCompanionArtifact | null;
  logs: ImportedCompanionArtifact | null;
  chart: ImportedCompanionArtifact | null;
}

export interface AutomationStatusResponse {
  checkedAtUtc: string;
  benchmark: {
    filename: string;
    exists: boolean;
    totalCases: number;
    valid: boolean;
    sha256: string | null;
    sizeBytes: number;
    errors: string[];
  };
  files: {
    evaluateScript: boolean;
    syncHfScript: boolean;
    kaggleNotebook: boolean;
    hfCard: boolean;
    readme: boolean;
    verifyRepoScript: boolean;
    onDiskPredictions: boolean;
  };
  localHfCard: {
    valid: boolean;
    sizeBytes: number;
    missingTokens: string[];
  };
  remoteHf: {
    checked: boolean;
    reachable: boolean;
    repoId: string;
    repoUrl: string;
    adapterFilesPresent: boolean;
    verifiedFiles: string[];
    loraRank: number | null;
    loraAlpha: number | null;
    baseModel: string | null;
    readmeSynced: boolean;
    readmeBytes: number | null;
    readmeSnippet: string | null;
    error: string | null;
  };
  kaggle: {
    handle: string;
    url: string;
    notebookAvailable: boolean;
  };
  environment: {
    hasCudaGpu: boolean;
    hasServerHfToken: boolean;
    canRunLocalGpuEval: boolean;
  };
}


