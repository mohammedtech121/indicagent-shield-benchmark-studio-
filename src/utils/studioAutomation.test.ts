import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import type { AutomationStatusResponse, BenchmarkCase } from '../types/benchmark';
import { buildSampleEvalPredictions } from './evalResults';
import {
  CANONICAL_BASE_MODEL,
  CANONICAL_DATASET_SHA256,
  CANONICAL_HF_ADAPTER,
  CANONICAL_KAGGLE_MODEL,
  DEFAULT_EXPERIMENT_CONFIG,
  EMPTY_IMPORTED_BUNDLE,
  buildConfiguredKaggleNotebook,
  buildExperimentCliCommand,
  buildExperimentConfigManifest,
  classifyArtifactFilename,
  computeExperimentReleaseStatus,
  getDefaultAdapterRef,
  parseCompanionArtifact,
  validateArtifactBundle,
  validateExperimentConfig,
} from './studioAutomation';

function loadBenchmark(): BenchmarkCase[] {
  const jsonlPath = path.resolve(process.cwd(), 'indicagent_bench.jsonl');
  return fs
    .readFileSync(jsonlPath, 'utf-8')
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as BenchmarkCase);
}

test('validateExperimentConfig accepts canonical config and catches invalid inputs', () => {
  const ok = validateExperimentConfig(DEFAULT_EXPERIMENT_CONFIG, 100);
  assert.equal(ok.valid, true);
  assert.equal(ok.errors.length, 0);
  assert.equal(ok.recommendedBatchSize, 8);

  const bad = validateExperimentConfig(
    {
      ...DEFAULT_EXPERIMENT_CONFIG,
      baseModel: '',
      adapterRef: '',
      seed: -5,
      batchSize: 64,
    },
    99,
  );
  assert.equal(bad.valid, false);
  assert.ok(bad.errors.length >= 4);

  const cpuWarn = validateExperimentConfig(
    {
      ...DEFAULT_EXPERIMENT_CONFIG,
      targetHardware: 'cpu_fallback',
      loadIn4bit: false,
      batchSize: 4,
    },
    100,
  );
  assert.equal(cpuWarn.valid, true);
  assert.ok(cpuWarn.warnings.some((w) => w.includes('CPU mode cannot produce ACTUAL GPU EVALUATION')));
});

test('buildConfiguredKaggleNotebook and buildExperimentConfigManifest produce valid Kaggle packages', () => {
  const nb = buildConfiguredKaggleNotebook(
    {
      ...DEFAULT_EXPERIMENT_CONFIG,
      adapterSource: 'huggingface',
      adapterRef: getDefaultAdapterRef('huggingface'),
      seed: 123,
      batchSize: 4,
    },
    CANONICAL_DATASET_SHA256,
  ) as { nbformat: number; cells: Array<{ cell_type: string; source: string[] }> };

  assert.equal(nb.nbformat, 4);
  assert.equal(nb.cells.length, 7);
  const fullSource = nb.cells.map((c) => c.source.join('')).join('\n');
  assert.ok(fullSource.includes(CANONICAL_BASE_MODEL));
  assert.ok(fullSource.includes(CANONICAL_HF_ADAPTER));
  assert.ok(fullSource.includes(CANONICAL_DATASET_SHA256));
  assert.ok(fullSource.includes('eval_metadata.json'));
  assert.ok(fullSource.includes('eval_summary.md'));
  assert.ok(fullSource.includes('eval_logs.jsonl'));
  assert.ok(fullSource.includes('benchmark_comparison.png'));

  const manifest = buildExperimentConfigManifest(
    DEFAULT_EXPERIMENT_CONFIG,
    CANONICAL_DATASET_SHA256,
    100,
  );
  assert.equal((manifest.models as Record<string, string>).base_model, CANONICAL_BASE_MODEL);
  assert.equal(
    (manifest.models as Record<string, string>).canonical_kaggle_handle,
    CANONICAL_KAGGLE_MODEL,
  );

  const cli = buildExperimentCliCommand(DEFAULT_EXPERIMENT_CONFIG);
  assert.ok(cli.includes('kagglehub.model_download'));
  assert.ok(cli.includes('--seed 42'));
  assert.ok(cli.includes('--load_in_4bit'));
});

test('classifyArtifactFilename and parseCompanionArtifact handle both Phase 3.5 and Phase 4 naming conventions', () => {
  assert.equal(classifyArtifactFilename('eval_predictions.json'), 'predictions');
  assert.equal(classifyArtifactFilename('eval_metadata.json'), 'metadata');
  assert.equal(classifyArtifactFilename('evaluation_metadata.json'), 'metadata');
  assert.equal(classifyArtifactFilename('eval_summary.md'), 'summary');
  assert.equal(classifyArtifactFilename('evaluation_summary.json'), 'summary');
  assert.equal(classifyArtifactFilename('eval_logs.jsonl'), 'logs');
  assert.equal(classifyArtifactFilename('evaluation_logs.txt'), 'logs');
  assert.equal(classifyArtifactFilename('benchmark_comparison.png'), 'chart');
  assert.equal(classifyArtifactFilename('notes.csv'), 'unknown');

  const metaArtifact = parseCompanionArtifact(
    'metadata',
    'eval_metadata.json',
    120,
    JSON.stringify({
      baseline_model: CANONICAL_BASE_MODEL,
      custom_model: CANONICAL_KAGGLE_MODEL,
      dataset_sha256: CANONICAL_DATASET_SHA256,
      execution_environment: { device: 'cuda', cuda_available: true, gpu_name: 'Tesla T4' },
    }),
  );
  assert.equal(metaArtifact.valid, true);

  const logsArtifact = parseCompanionArtifact(
    'logs',
    'eval_logs.jsonl',
    80,
    '{"index":1,"event":"started"}\n{"index":2,"event":"done"}\n',
  );
  assert.equal(logsArtifact.valid, true);
  assert.equal(logsArtifact.lineCount, 2);

  const badLogs = parseCompanionArtifact('logs', 'eval_logs.jsonl', 20, '{not-json\n');
  assert.equal(badLogs.valid, false);
});

test('validateArtifactBundle verifies SHA-256, 100 IDs, CUDA provenance, and flags mismatches', () => {
  const cases = loadBenchmark();
  const sample = buildSampleEvalPredictions(cases);

  // 1. Preloaded demo must NEVER pass as ACTUAL GPU EVALUATION
  const demoAudit = validateArtifactBundle(
    cases,
    sample,
    'sample',
    'eval_predictions.sample.json',
    EMPTY_IMPORTED_BUNDLE,
    CANONICAL_DATASET_SHA256,
  );
  assert.equal(demoAudit.baseAudit.isActualGpuEvaluation, false);
  assert.equal(demoAudit.baseAudit.provenanceLabel, 'Preloaded Demo Predictions');
  assert.equal(demoAudit.loadedArtifactCount, 0);

  // 2. Full 5-artifact uploaded CUDA GPU bundle with matching SHA-256
  const gpuPayload = {
    ...sample,
    metadata: {
      ...sample.metadata,
      is_sample_preview: false,
      dataset_sha256: CANONICAL_DATASET_SHA256,
      evaluation_provenance: 'actual_gpu_evaluation',
      execution_environment: {
        device: 'cuda',
        cuda_available: true,
        gpu_name: 'Tesla T4',
      },
    },
  };
  const fullBundle = {
    predictionsFilename: 'eval_predictions.json',
    metadata: parseCompanionArtifact(
      'metadata',
      'eval_metadata.json',
      200,
      JSON.stringify({
        baseline_model: CANONICAL_BASE_MODEL,
        custom_model: CANONICAL_KAGGLE_MODEL,
        dataset_sha256: CANONICAL_DATASET_SHA256,
        execution_environment: { device: 'cuda', cuda_available: true, gpu_name: 'Tesla T4' },
      }),
    ),
    summary: parseCompanionArtifact('summary', 'eval_summary.md', 64, '# Summary\n94% pass'),
    logs: parseCompanionArtifact('logs', 'eval_logs.jsonl', 64, '{"event":"ok"}\n'),
    chart: parseCompanionArtifact(
      'chart',
      'benchmark_comparison.png',
      4096,
      'data:image/png;base64,iVBORw0KGgo=',
    ),
  };

  const gpuAudit = validateArtifactBundle(
    cases,
    gpuPayload,
    'uploaded',
    'eval_predictions.json',
    fullBundle,
    CANONICAL_DATASET_SHA256,
  );
  assert.equal(gpuAudit.allChecksPassed, true);
  assert.equal(gpuAudit.loadedArtifactCount, 5);
  assert.equal(gpuAudit.datasetSha256Matches, true);
  assert.equal(gpuAudit.metadataCrossCheckOk, true);
  assert.equal(gpuAudit.baseAudit.isActualGpuEvaluation, true);
  assert.equal(gpuAudit.baseAudit.provenanceLabel, 'ACTUAL GPU EVALUATION');

  // 3. SHA-256 mismatch fails validation cleanly
  const badShaAudit = validateArtifactBundle(
    cases,
    {
      ...gpuPayload,
      metadata: { ...gpuPayload.metadata, dataset_sha256: 'deadbeef' },
    },
    'uploaded',
    'eval_predictions.json',
    fullBundle,
    CANONICAL_DATASET_SHA256,
  );
  assert.equal(badShaAudit.datasetSha256Matches, false);
  assert.equal(badShaAudit.allChecksPassed, false);
});

test('computeExperimentReleaseStatus enforces truthful statuses before and after GPU import', () => {
  const cases = loadBenchmark();
  const sample = buildSampleEvalPredictions(cases);

  const mockAutoStatus: AutomationStatusResponse = {
    checkedAtUtc: '2026-12-06T00:00:00Z',
    benchmark: {
      filename: 'indicagent_bench.jsonl',
      exists: true,
      totalCases: 100,
      valid: true,
      sha256: CANONICAL_DATASET_SHA256,
      sizeBytes: 155009,
      errors: [],
    },
    files: {
      evaluateScript: true,
      syncHfScript: true,
      kaggleNotebook: true,
      hfCard: true,
      readme: true,
      verifyRepoScript: true,
      onDiskPredictions: false,
    },
    localHfCard: { valid: true, sizeBytes: 13805, missingTokens: [] },
    remoteHf: {
      checked: true,
      reachable: true,
      repoId: CANONICAL_HF_ADAPTER,
      repoUrl: `https://huggingface.co/${CANONICAL_HF_ADAPTER}`,
      adapterFilesPresent: true,
      verifiedFiles: ['adapter_config.json', 'adapter_model.safetensors'],
      loraRank: 48,
      loraAlpha: 96,
      baseModel: CANONICAL_BASE_MODEL,
      readmeSynced: false,
      readmeBytes: 2681,
      readmeSnippet: 'license: other',
      error: null,
    },
    kaggle: {
      handle: CANONICAL_KAGGLE_MODEL,
      url: 'https://www.kaggle.com/models/mohammedkhan7/adaption_indi-b61a5365-e1a5-416c-9626-56624f3cfb74',
      notebookAvailable: true,
    },
    environment: {
      hasCudaGpu: false,
      hasServerHfToken: false,
      canRunLocalGpuEval: false,
    },
  };

  // Before GPU import: must NOT falsely mark GPU execution, predictions, import, report, or HF docs as COMPLETED
  const before = computeExperimentReleaseStatus({
    cases,
    evalData: sample,
    evalSource: 'sample',
    evalFilename: 'eval_predictions.sample.json',
    config: DEFAULT_EXPERIMENT_CONFIG,
    bundle: EMPTY_IMPORTED_BUNDLE,
    automationStatus: mockAutoStatus,
  });
  const byId = Object.fromEntries(before.rows.map((r) => [r.id, r.status]));
  assert.equal(byId.benchmark_integrity, 'COMPLETED');
  assert.equal(byId.model_availability, 'COMPLETED');
  assert.equal(byId.kaggle_readiness, 'READY');
  assert.equal(byId.gpu_execution, 'NEEDS USER ACTION');
  assert.equal(byId.prediction_completeness, 'NOT RUN');
  assert.equal(byId.dashboard_import, 'NEEDS USER ACTION');
  assert.equal(byId.hf_documentation, 'NEEDS USER ACTION');

  // After verified CUDA GPU import + verified remote HF README sync: all 9 gates COMPLETED
  const gpuPayload = {
    ...sample,
    metadata: {
      ...sample.metadata,
      is_sample_preview: false,
      dataset_sha256: CANONICAL_DATASET_SHA256,
      evaluation_provenance: 'actual_gpu_evaluation',
      execution_environment: { device: 'cuda', cuda_available: true, gpu_name: 'Tesla T4' },
    },
  };
  const after = computeExperimentReleaseStatus({
    cases,
    evalData: gpuPayload,
    evalSource: 'uploaded',
    evalFilename: 'eval_predictions.json',
    config: DEFAULT_EXPERIMENT_CONFIG,
    bundle: { ...EMPTY_IMPORTED_BUNDLE, predictionsFilename: 'eval_predictions.json' },
    automationStatus: {
      ...mockAutoStatus,
      remoteHf: { ...mockAutoStatus.remoteHf, readmeSynced: true, readmeBytes: 13805 },
    },
  });
  assert.equal(after.completedCount, 9);
  assert.equal(after.totalCount, 9);
});
