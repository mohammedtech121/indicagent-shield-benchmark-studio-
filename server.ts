import 'dotenv/config';
import express from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { GoogleGenAI } from '@google/genai';
import type {
  AutomationStatusResponse,
  BenchmarkCase,
  BenchmarkCategory,
  BenchmarkLanguage,
  ImportedArtifactBundle,
  SemanticMatch,
} from './src/types/benchmark';
import {
  HF_MODEL_REPO,
  HF_MODEL_URL,
  KAGGLE_MODEL_HANDLE,
  KAGGLE_MODEL_URL,
} from './src/utils/judgeDemo';
import {
  formatCaseForEmbedding,
  rankByCosineSimilarity,
  validateBenchmarkCases,
} from './src/utils/benchmark';
import {
  buildSampleEvalPredictions,
  parseEvalPredictionsJson,
} from './src/utils/evalResults';
import {
  EMPTY_IMPORTED_BUNDLE,
  parseCompanionArtifact,
} from './src/utils/studioAutomation';

const execFileAsync = promisify(execFile);

const ROOT_DIR = process.cwd();
const SCRIPT_PATH = path.resolve(ROOT_DIR, 'build_benchmark.py');
const EVAL_SCRIPT_PATH = path.resolve(ROOT_DIR, 'evaluate_indicagent.py');
const JSONL_PATH = path.resolve(ROOT_DIR, 'indicagent_bench.jsonl');
const README_PATH = path.resolve(ROOT_DIR, 'README.md');
const HF_CARD_PATH = path.resolve(ROOT_DIR, 'HF_MODEL_DATASET_CARD.md');
const EVAL_PREDICTIONS_PATH = path.resolve(ROOT_DIR, 'eval_predictions.json');
const EVAL_METADATA_PATH = path.resolve(ROOT_DIR, 'eval_metadata.json');
const EVAL_SUMMARY_PATH = path.resolve(ROOT_DIR, 'eval_summary.md');
const EVAL_LOGS_PATH = path.resolve(ROOT_DIR, 'eval_logs.jsonl');
const EVAL_CHART_PATH = path.resolve(ROOT_DIR, 'benchmark_comparison.png');
const KAGGLE_NOTEBOOK_PATH = path.resolve(ROOT_DIR, 'kaggle_gpu_eval.ipynb');
const SYNC_HF_SCRIPT_PATH = path.resolve(ROOT_DIR, 'sync_hf_readme.py');
const VERIFY_REPO_PATH = path.resolve(ROOT_DIR, 'verify_repo.py');
const PORT = Number(process.env.PORT) || 3000;

const REQUIRED_HF_CARD_TOKENS = [
  'Qwen/Qwen3.5-2B',
  '48',
  '96',
  'indicagent_bench.jsonl',
  HF_MODEL_REPO,
  KAGGLE_MODEL_HANDLE,
] as const;

let cachedRemoteHfCheck: {
  checkedAtMs: number;
  result: AutomationStatusResponse['remoteHf'];
} | null = null;

async function fetchJsonWithTimeout(url: string, timeoutMs = 6000): Promise<unknown> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { Accept: 'application/json', 'User-Agent': 'IndicAgent-Shield-Studio/4.0' },
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

async function fetchTextWithTimeout(url: string, timeoutMs = 6000): Promise<string> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { 'User-Agent': 'IndicAgent-Shield-Studio/4.0' },
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return await res.text();
  } finally {
    clearTimeout(timer);
  }
}

async function checkRemoteHuggingFace(
  forceRefresh = false,
): Promise<AutomationStatusResponse['remoteHf']> {
  const now = Date.now();
  if (!forceRefresh && cachedRemoteHfCheck && now - cachedRemoteHfCheck.checkedAtMs < 60_000) {
    return cachedRemoteHfCheck.result;
  }

  try {
    const meta = (await fetchJsonWithTimeout(
      `https://huggingface.co/api/models/${HF_MODEL_REPO}`,
    )) as { siblings?: Array<{ rfilename?: string }> };

    const siblings = new Set(
      (meta.siblings ?? [])
        .map((s) => (typeof s?.rfilename === 'string' ? s.rfilename : ''))
        .filter(Boolean),
    );
    const requiredFiles = ['adapter_config.json', 'adapter_model.safetensors'];
    const verifiedFiles = requiredFiles.filter((f) => siblings.has(f));

    let loraRank: number | null = null;
    let loraAlpha: number | null = null;
    let baseModel: string | null = null;
    if (siblings.has('adapter_config.json')) {
      try {
        const cfg = (await fetchJsonWithTimeout(
          `https://huggingface.co/${HF_MODEL_REPO}/raw/main/adapter_config.json`,
        )) as { r?: number; lora_alpha?: number; base_model_name_or_path?: string };
        loraRank = typeof cfg.r === 'number' ? cfg.r : null;
        loraAlpha = typeof cfg.lora_alpha === 'number' ? cfg.lora_alpha : null;
        baseModel =
          typeof cfg.base_model_name_or_path === 'string' ? cfg.base_model_name_or_path : null;
      } catch {
        // Keep metadata partial if raw config times out
      }
    }

    let readmeSynced = false;
    let readmeBytes: number | null = null;
    let readmeSnippet: string | null = null;
    try {
      const readmeText = await fetchTextWithTimeout(
        `https://huggingface.co/${HF_MODEL_REPO}/raw/main/README.md`,
      );
      readmeBytes = Buffer.byteLength(readmeText, 'utf-8');
      readmeSnippet = readmeText.slice(0, 260).trim();
      readmeSynced =
        readmeText.includes('IndicAgent-Shield') &&
        readmeText.includes('indicagent_bench.jsonl') &&
        readmeText.includes('Qwen/Qwen3.5-2B');
    } catch {
      readmeSynced = false;
    }

    const result: AutomationStatusResponse['remoteHf'] = {
      checked: true,
      reachable: true,
      repoId: HF_MODEL_REPO,
      repoUrl: HF_MODEL_URL,
      adapterFilesPresent: verifiedFiles.length === requiredFiles.length,
      verifiedFiles,
      loraRank,
      loraAlpha,
      baseModel,
      readmeSynced,
      readmeBytes,
      readmeSnippet,
      error: null,
    };
    cachedRemoteHfCheck = { checkedAtMs: now, result };
    return result;
  } catch (err) {
    const result: AutomationStatusResponse['remoteHf'] = {
      checked: true,
      reachable: false,
      repoId: HF_MODEL_REPO,
      repoUrl: HF_MODEL_URL,
      adapterFilesPresent: false,
      verifiedFiles: [],
      loraRank: null,
      loraAlpha: null,
      baseModel: null,
      readmeSynced: false,
      readmeBytes: null,
      readmeSnippet: null,
      error: err instanceof Error ? err.message : 'Unable to reach Hugging Face Hub',
    };
    cachedRemoteHfCheck = { checkedAtMs: now, result };
    return result;
  }
}

async function buildAutomationStatus(forceRefreshHf = false): Promise<AutomationStatusResponse> {
  const benchExists = fs.existsSync(JSONL_PATH);
  let benchSha256: string | null = null;
  let benchSize = 0;
  let totalCases = 0;
  let benchValid = false;
  let benchErrors: string[] = [];

  if (benchExists) {
    const rawBuf = fs.readFileSync(JSONL_PATH);
    benchSize = rawBuf.length;
    benchSha256 = crypto.createHash('sha256').update(rawBuf).digest('hex');
    try {
      const { cases } = await loadBenchmarkCases(false);
      const report = validateBenchmarkCases(cases);
      totalCases = report.total;
      benchValid = report.valid && report.total === 100;
      benchErrors = report.errors;
    } catch (err) {
      benchErrors = [err instanceof Error ? err.message : 'Failed to parse indicagent_bench.jsonl'];
    }
  } else {
    benchErrors = ['indicagent_bench.jsonl not found'];
  }

  let hfCardValid = false;
  let hfCardSize = 0;
  let missingTokens: string[] = [...REQUIRED_HF_CARD_TOKENS];
  if (fs.existsSync(HF_CARD_PATH)) {
    const cardText = fs.readFileSync(HF_CARD_PATH, 'utf-8');
    hfCardSize = Buffer.byteLength(cardText, 'utf-8');
    missingTokens = REQUIRED_HF_CARD_TOKENS.filter((tok) => !cardText.includes(tok));
    hfCardValid = missingTokens.length === 0;
  }

  const remoteHf = await checkRemoteHuggingFace(forceRefreshHf);
  const hasServerHfToken = Boolean(
    process.env.HF_TOKEN?.trim() || process.env.HUGGINGFACE_HUB_TOKEN?.trim(),
  );

  return {
    checkedAtUtc: new Date().toISOString(),
    benchmark: {
      filename: 'indicagent_bench.jsonl',
      exists: benchExists,
      totalCases,
      valid: benchValid,
      sha256: benchSha256,
      sizeBytes: benchSize,
      errors: benchErrors,
    },
    files: {
      evaluateScript: fs.existsSync(EVAL_SCRIPT_PATH),
      syncHfScript: fs.existsSync(SYNC_HF_SCRIPT_PATH),
      kaggleNotebook: fs.existsSync(KAGGLE_NOTEBOOK_PATH),
      hfCard: fs.existsSync(HF_CARD_PATH),
      readme: fs.existsSync(README_PATH),
      verifyRepoScript: fs.existsSync(VERIFY_REPO_PATH),
      onDiskPredictions: fs.existsSync(EVAL_PREDICTIONS_PATH),
    },
    localHfCard: {
      valid: hfCardValid,
      sizeBytes: hfCardSize,
      missingTokens,
    },
    remoteHf,
    kaggle: {
      handle: KAGGLE_MODEL_HANDLE,
      url: KAGGLE_MODEL_URL,
      notebookAvailable: fs.existsSync(KAGGLE_NOTEBOOK_PATH),
    },
    environment: {
      hasCudaGpu: false,
      hasServerHfToken,
      canRunLocalGpuEval: false,
    },
  };
}

const SUBMISSION_CHECKLIST_FILES = [
  'app.py',
  'evaluate_indicagent.py',
  'build_benchmark.py',
  'indicagent_bench.jsonl',
  'verify_repo.py',
  'README.md',
  'HF_MODEL_DATASET_CARD.md',
] as const;

function inspectRepoFiles(): Record<string, boolean> {
  const status: Record<string, boolean> = {};
  for (const filename of SUBMISSION_CHECKLIST_FILES) {
    status[filename] = fs.existsSync(path.resolve(ROOT_DIR, filename));
  }
  return status;
}

let cachedCases: BenchmarkCase[] | null = null;
let lastValidationOutput = '';
let cachedEmbeddings: Array<{ item: BenchmarkCase; vector: number[] }> | null = null;

function createGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured on the server. Add your key in Settings > Secrets to use Gemini Embedding 2 semantic search.',
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function runPythonGenerator(): Promise<string> {
  const { stdout, stderr } = await execFileAsync('python3', [SCRIPT_PATH], {
    cwd: ROOT_DIR,
    timeout: 15000,
    maxBuffer: 2 * 1024 * 1024,
  });
  if (stderr && stderr.trim()) {
    console.warn('[build_benchmark.py stderr]:', stderr.trim());
  }
  return stdout.trim();
}

async function loadBenchmarkCases(forceRebuild = false): Promise<{
  cases: BenchmarkCase[];
  validationOutput: string;
}> {
  if (forceRebuild || !fs.existsSync(JSONL_PATH)) {
    lastValidationOutput = await runPythonGenerator();
    cachedCases = null;
    cachedEmbeddings = null;
  }

  if (!cachedCases) {
    const raw = fs.readFileSync(JSONL_PATH, 'utf-8');
    const lines = raw
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean);
    cachedCases = lines.map((line) => JSON.parse(line) as BenchmarkCase);
    if (!lastValidationOutput) {
      const report = validateBenchmarkCases(cachedCases);
      lastValidationOutput = [
        'IndicAgent-Shield Benchmark Ready',
        `Validated rows   : ${report.total} / 100 (json.loads OK)`,
        `Categories       : DAG=${report.categoryCounts.EXECUTE_DAG}, SEC=${report.categoryCounts.SECURITY_BLOCK}, ERR=${report.categoryCounts.RECOVER_FROM_ERROR}, OTP=${report.categoryCounts.NEEDS_CONFIRMATION}, ABS=${report.categoryCounts.ABSTAIN_MISSING_INFO}`,
      ].join('\n');
    }
  }

  return {
    cases: cachedCases,
    validationOutput: lastValidationOutput,
  };
}

async function ensureBenchmarkEmbeddings(
  ai: GoogleGenAI,
  cases: BenchmarkCase[],
): Promise<Array<{ item: BenchmarkCase; vector: number[] }>> {
  if (cachedEmbeddings && cachedEmbeddings.length === cases.length) {
    return cachedEmbeddings;
  }

  const batchSize = 20;
  const indexed: Array<{ item: BenchmarkCase; vector: number[] }> = [];

  for (let i = 0; i < cases.length; i += batchSize) {
    const slice = cases.slice(i, i + batchSize);
    const texts = slice.map((c) => formatCaseForEmbedding(c));

    const result = await ai.models.embedContent({
      model: 'gemini-embedding-2',
      contents: texts,
    });

    const vectors = result.embeddings ?? [];
    if (vectors.length !== slice.length) {
      throw new Error(
        `Embedding count mismatch from gemini-embedding-2: expected ${slice.length}, received ${vectors.length}.`,
      );
    }

    for (let j = 0; j < slice.length; j++) {
      const values = vectors[j]?.values ?? [];
      indexed.push({ item: slice[j], vector: values });
    }
  }

  cachedEmbeddings = indexed;
  return indexed;
}

const ALLOWED_SEMANTIC_MIME_RE =
  /^(image\/(png|jpeg|jpg|webp|gif)|audio\/(mpeg|mp3|wav|ogg|webm|mp4))$/i;
const MAX_SEMANTIC_QUERY_CHARS = 4000;
const MAX_SEMANTIC_MEDIA_BASE64_CHARS = 14_000_000; // ~10 MB binary payload

function verifyAdminBearerToken(req: express.Request): { ok: boolean; reason?: string } {
  const configuredSecret = process.env.ADMIN_API_SECRET?.trim();
  if (!configuredSecret) {
    return {
      ok: false,
      reason:
        'ADMIN_API_SECRET is not configured on the server. Administrative write endpoints are disabled by default.',
    };
  }
  const authHeader = req.headers.authorization;
  if (typeof authHeader !== 'string' || !authHeader.startsWith('Bearer ')) {
    return { ok: false, reason: 'Missing Bearer authorization header.' };
  }
  const provided = authHeader.slice('Bearer '.length).trim();
  const expectedBuf = Buffer.from(configuredSecret, 'utf-8');
  const providedBuf = Buffer.from(provided, 'utf-8');
  if (expectedBuf.length !== providedBuf.length) {
    return { ok: false, reason: 'Invalid authorization token.' };
  }
  if (!crypto.timingSafeEqual(expectedBuf, providedBuf)) {
    return { ok: false, reason: 'Invalid authorization token.' };
  }
  return { ok: true };
}

export function createApiApp(): express.Express {
  const app = express();
  app.disable('x-powered-by');
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });
  app.use(express.json({ limit: '15mb' }));

  app.get('/api/benchmark', async (_req, res) => {
    try {
      const { cases, validationOutput } = await loadBenchmarkCases(false);
      const report = validateBenchmarkCases(cases);
      const scriptSource = fs.readFileSync(SCRIPT_PATH, 'utf-8');
      const evalScriptSource = fs.existsSync(EVAL_SCRIPT_PATH)
        ? fs.readFileSync(EVAL_SCRIPT_PATH, 'utf-8')
        : '';
      const readmeSource = fs.existsSync(README_PATH) ? fs.readFileSync(README_PATH, 'utf-8') : '';
      const hfCardSource = fs.existsSync(HF_CARD_PATH)
        ? fs.readFileSync(HF_CARD_PATH, 'utf-8')
        : '';
      res.json({
        cases,
        total: report.total,
        categoryCounts: report.categoryCounts as Record<BenchmarkCategory, number>,
        languageCounts: report.languageCounts as Record<BenchmarkLanguage, number>,
        scriptSource,
        evalScriptSource,
        readmeSource,
        hfCardSource,
        validationOutput,
        repoFiles: inspectRepoFiles(),
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to load benchmark dataset.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/benchmark/rebuild', async (_req, res) => {
    if (process.env.VERCEL === '1') {
      res.status(501).json({
        error:
          'Benchmark regeneration requires a local Python runtime. Pre-validated indicagent_bench.jsonl is served read-only in serverless deployments.',
      });
      return;
    }
    try {
      const { cases, validationOutput } = await loadBenchmarkCases(true);
      const report = validateBenchmarkCases(cases);
      const scriptSource = fs.readFileSync(SCRIPT_PATH, 'utf-8');
      const evalScriptSource = fs.existsSync(EVAL_SCRIPT_PATH)
        ? fs.readFileSync(EVAL_SCRIPT_PATH, 'utf-8')
        : '';
      const readmeSource = fs.existsSync(README_PATH) ? fs.readFileSync(README_PATH, 'utf-8') : '';
      const hfCardSource = fs.existsSync(HF_CARD_PATH)
        ? fs.readFileSync(HF_CARD_PATH, 'utf-8')
        : '';
      res.json({
        cases,
        total: report.total,
        categoryCounts: report.categoryCounts,
        languageCounts: report.languageCounts,
        scriptSource,
        evalScriptSource,
        readmeSource,
        hfCardSource,
        validationOutput,
        repoFiles: inspectRepoFiles(),
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to run build_benchmark.py.';
      res.status(500).json({ error: message });
    }
  });

  app.get('/api/download/script', (_req, res) => {
    if (!fs.existsSync(SCRIPT_PATH)) {
      res.status(404).json({ error: 'build_benchmark.py not found.' });
      return;
    }
    res.download(SCRIPT_PATH, 'build_benchmark.py');
  });

  app.get('/api/download/eval-script', (_req, res) => {
    if (!fs.existsSync(EVAL_SCRIPT_PATH)) {
      res.status(404).json({ error: 'evaluate_indicagent.py not found.' });
      return;
    }
    res.download(EVAL_SCRIPT_PATH, 'evaluate_indicagent.py');
  });

  app.get('/api/download/readme', (_req, res) => {
    if (!fs.existsSync(README_PATH)) {
      res.status(404).json({ error: 'README.md not found.' });
      return;
    }
    res.download(README_PATH, 'README.md');
  });

  app.get('/api/download/hf-card', (_req, res) => {
    if (!fs.existsSync(HF_CARD_PATH)) {
      res.status(404).json({ error: 'HF_MODEL_DATASET_CARD.md not found.' });
      return;
    }
    res.download(HF_CARD_PATH, 'HF_MODEL_DATASET_CARD.md');
  });

  app.get('/api/download/kaggle-notebook', (_req, res) => {
    if (!fs.existsSync(KAGGLE_NOTEBOOK_PATH)) {
      res.status(404).json({ error: 'kaggle_gpu_eval.ipynb not found.' });
      return;
    }
    res.download(KAGGLE_NOTEBOOK_PATH, 'kaggle_gpu_eval.ipynb');
  });

  app.get('/api/download/sync-hf-script', (_req, res) => {
    if (!fs.existsSync(SYNC_HF_SCRIPT_PATH)) {
      res.status(404).json({ error: 'sync_hf_readme.py not found.' });
      return;
    }
    res.download(SYNC_HF_SCRIPT_PATH, 'sync_hf_readme.py');
  });

  app.get('/api/automation/status', async (_req, res) => {
    try {
      const status = await buildAutomationStatus(false);
      res.json(status);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Failed to inspect Studio automation status.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/automation/verify-hf', async (_req, res) => {
    try {
      const status = await buildAutomationStatus(true);
      res.json(status);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Failed to verify remote Hugging Face repository.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/automation/sync-hf-readme', async (req, res) => {
    const authCheck = verifyAdminBearerToken(req);
    if (!authCheck.ok) {
      res.status(403).json({ error: authCheck.reason ?? 'Forbidden.' });
      return;
    }
    if (process.env.VERCEL === '1') {
      res.status(501).json({
        error:
          'Remote Hugging Face README synchronization runs via local Python CLI (python3 sync_hf_readme.py) and is disabled in serverless deployments.',
      });
      return;
    }
    const token = (
      process.env.HF_TOKEN?.trim() ||
      process.env.HUGGINGFACE_HUB_TOKEN?.trim() ||
      ''
    );
    if (!token) {
      return res.status(400).json({
        error: 'HF_TOKEN is not configured in the server environment secrets.',
      });
    }
    const redact = (text: string): string =>
      token ? text.split(token).join('[REDACTED]') : text;

    try {
      const { stdout, stderr } = await execFileAsync(
        'python3',
        [SYNC_HF_SCRIPT_PATH],
        {
          cwd: ROOT_DIR,
          env: process.env,
          timeout: 60_000,
        },
      );
      const status = await buildAutomationStatus(true);
      res.json({
        ok: true,
        stdout: redact(stdout),
        stderr: redact(stderr),
        status,
      });
    } catch (err) {
      const errObj = err as { message?: string; stdout?: string; stderr?: string };
      const detail = redact(
        [errObj.message, errObj.stderr, errObj.stdout].filter(Boolean).join('\n').trim() ||
          'Failed to synchronize README.md to Hugging Face Hub.',
      );
      res.status(500).json({ error: detail });
    }
  });

  app.get('/api/eval-results', async (_req, res) => {
    try {
      if (fs.existsSync(EVAL_PREDICTIONS_PATH)) {
        const raw = JSON.parse(fs.readFileSync(EVAL_PREDICTIONS_PATH, 'utf-8')) as unknown;
        const parsed = parseEvalPredictionsJson(raw);
        const bundle: ImportedArtifactBundle = {
          ...EMPTY_IMPORTED_BUNDLE,
          predictionsFilename: 'eval_predictions.json',
        };
        if (fs.existsSync(EVAL_METADATA_PATH)) {
          const text = fs.readFileSync(EVAL_METADATA_PATH, 'utf-8');
          const stat = fs.statSync(EVAL_METADATA_PATH);
          bundle.metadata = parseCompanionArtifact('metadata', 'eval_metadata.json', stat.size, text);
        }
        if (fs.existsSync(EVAL_SUMMARY_PATH)) {
          const text = fs.readFileSync(EVAL_SUMMARY_PATH, 'utf-8');
          const stat = fs.statSync(EVAL_SUMMARY_PATH);
          bundle.summary = parseCompanionArtifact('summary', 'eval_summary.md', stat.size, text);
        }
        if (fs.existsSync(EVAL_LOGS_PATH)) {
          const text = fs.readFileSync(EVAL_LOGS_PATH, 'utf-8');
          const stat = fs.statSync(EVAL_LOGS_PATH);
          bundle.logs = parseCompanionArtifact('logs', 'eval_logs.jsonl', stat.size, text);
        }
        if (fs.existsSync(EVAL_CHART_PATH)) {
          const buf = fs.readFileSync(EVAL_CHART_PATH);
          const dataUrl = `data:image/png;base64,${buf.toString('base64')}`;
          bundle.chart = parseCompanionArtifact('chart', 'benchmark_comparison.png', buf.length, dataUrl);
        }
        res.json({
          source: 'disk',
          filename: 'eval_predictions.json',
          data: parsed,
          bundle,
        });
        return;
      }
      const { cases } = await loadBenchmarkCases(false);
      const sample = buildSampleEvalPredictions(cases);
      res.json({
        source: 'sample',
        filename: 'eval_predictions.sample.json',
        data: sample,
      });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Failed to load evaluation predictions.';
      res.status(500).json({ error: message });
    }
  });

  app.get('/api/download/eval-predictions', async (_req, res) => {
    try {
      if (fs.existsSync(EVAL_PREDICTIONS_PATH)) {
        res.download(EVAL_PREDICTIONS_PATH, 'eval_predictions.json');
        return;
      }
      const { cases } = await loadBenchmarkCases(false);
      const sample = buildSampleEvalPredictions(cases);
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Content-Disposition', 'attachment; filename="eval_predictions.json"');
      res.send(JSON.stringify(sample, null, 2));
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Failed to prepare eval_predictions.json download.';
      res.status(500).json({ error: message });
    }
  });

  app.get('/api/download/jsonl', async (_req, res) => {
    try {
      await loadBenchmarkCases(false);
      res.download(JSONL_PATH, 'indicagent_bench.jsonl');
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to prepare JSONL download.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/semantic-search', async (req, res) => {
    const startedAt = Date.now();
    try {
      if (!req.body || typeof req.body !== 'object' || Array.isArray(req.body)) {
        res.status(400).json({ error: 'Invalid JSON request body.' });
        return;
      }

      const { query, media, topK } = req.body as {
        query?: unknown;
        media?: { data?: unknown; mimeType?: unknown; name?: unknown } | null;
        topK?: unknown;
      };

      if (query !== undefined && typeof query !== 'string') {
        res.status(400).json({ error: 'Query must be a string.' });
        return;
      }

      const trimmedQuery = typeof query === 'string' ? query.trim() : '';
      if (trimmedQuery.length > MAX_SEMANTIC_QUERY_CHARS) {
        res.status(400).json({
          error: `Search query exceeds maximum length of ${MAX_SEMANTIC_QUERY_CHARS} characters.`,
        });
        return;
      }

      let validatedMedia: { data: string; mimeType: string; name?: string } | null = null;
      if (media !== undefined && media !== null) {
        if (typeof media !== 'object' || Array.isArray(media)) {
          res.status(400).json({ error: 'Media attachment must be a valid object.' });
          return;
        }
        if (
          typeof media.mimeType !== 'string' ||
          !ALLOWED_SEMANTIC_MIME_RE.test(media.mimeType.trim())
        ) {
          res.status(400).json({
            error:
              'Unsupported media MIME type. Allowed types: PNG, JPEG, WebP, GIF, MP3, WAV, OGG, WebM, MP4 audio.',
          });
          return;
        }
        if (
          typeof media.data !== 'string' ||
          media.data.trim().length === 0 ||
          media.data.length > MAX_SEMANTIC_MEDIA_BASE64_CHARS
        ) {
          res.status(400).json({
            error: 'Media payload must be non-empty base64 data under 10 MB.',
          });
          return;
        }
        validatedMedia = {
          data: media.data.trim(),
          mimeType: media.mimeType.trim().toLowerCase(),
          name:
            typeof media.name === 'string'
              ? media.name.trim().slice(0, 120)
              : undefined,
        };
      }

      if (!trimmedQuery && !validatedMedia) {
        res.status(400).json({
          error: 'Provide a search query or attach an image/audio sample to run semantic matching.',
        });
        return;
      }

      const ai = createGeminiClient();
      const { cases } = await loadBenchmarkCases(false);
      const indexed = await ensureBenchmarkEmbeddings(ai, cases);

      const queryParts: Array<string | { inlineData: { data: string; mimeType: string } }> = [];
      if (trimmedQuery) {
        queryParts.push(trimmedQuery);
      }
      if (validatedMedia) {
        queryParts.push({
          inlineData: {
            data: validatedMedia.data,
            mimeType: validatedMedia.mimeType,
          },
        });
      }

      const queryEmbeddingResult = await ai.models.embedContent({
        model: 'gemini-embedding-2',
        contents: queryParts.length === 1 ? queryParts[0] : queryParts,
      });

      const queryVector = queryEmbeddingResult.embeddings?.[0]?.values;
      if (!queryVector || queryVector.length === 0) {
        throw new Error('gemini-embedding-2 returned an empty query embedding vector.');
      }

      const limit = Math.min(Math.max(Number(topK) || 12, 1), 30);
      const ranked = rankByCosineSimilarity(queryVector, indexed, limit);

      const matches: SemanticMatch[] = ranked.map(({ item, score }) => ({
        id: item.id,
        score: Number(score.toFixed(4)),
        category: item.category,
        language: item.language,
        user_request: item.user_request,
      }));

      res.json({
        model: 'gemini-embedding-2',
        querySummary: [
          trimmedQuery || null,
          validatedMedia
            ? `[${validatedMedia.mimeType}${validatedMedia.name ? `: ${validatedMedia.name}` : ''}]`
            : null,
        ]
          .filter(Boolean)
          .join(' + '),
        indexedCount: indexed.length,
        matches,
        latencyMs: Date.now() - startedAt,
      });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Semantic search failed via gemini-embedding-2.';
      const status =
        /API_KEY|PERMISSION_DENIED|403|401/i.test(message)
          ? 403
          : /RESOURCE_EXHAUSTED|429/i.test(message)
            ? 429
            : 500;
      res.status(status).json({ error: message });
    }
  });

  return app;
}

async function startServer() {
  const app = createApiApp();

  const isProd = process.env.NODE_ENV === 'production' && fs.existsSync(path.resolve(ROOT_DIR, 'dist'));
  if (isProd) {
    app.use(express.static(path.resolve(ROOT_DIR, 'dist')));
    app.get('*', (_req, res) => {
      res.sendFile(path.resolve(ROOT_DIR, 'dist', 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`IndicAgent-Shield server listening on http://localhost:${PORT}`);
  });
}

const isDirectRun =
  !process.env.VERCEL &&
  process.argv[1] != null &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isDirectRun) {
  startServer().catch((err) => {
    console.error('Fatal server startup error:', err);
    process.exit(1);
  });
}
