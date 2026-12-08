import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import test from 'node:test';

const ROOT_DIR = process.cwd();
const BUNDLE_PATH = path.resolve(ROOT_DIR, 'api/index.js');

test('Vercel api/index.js bundle is self-contained with zero local relative or vite imports', () => {
  assert.ok(fs.existsSync(BUNDLE_PATH), 'api/index.js must exist (run npm run build:api)');
  const source = fs.readFileSync(BUNDLE_PATH, 'utf-8');

  // Ensure no relative module imports remain that could trigger ERR_MODULE_NOT_FOUND in /var/task
  const relativeImportRe = /\b(?:import|export)\b[^;\n]*\bfrom\s*['"]\.\.?\//;
  assert.equal(
    relativeImportRe.test(source),
    false,
    'api/index.js must not contain relative local imports',
  );

  // Ensure dev-only vite module is never imported in the serverless bundle
  assert.equal(
    /\bimport\s*\(\s*['"]vite['"]\s*\)/.test(source) || /\bfrom\s*['"]vite['"]/.test(source),
    false,
    'api/index.js must not import vite',
  );

  // Ensure explicit default export is present for Vercel entrypoint detection
  assert.ok(
    /\bexport\s+default\s+/.test(source),
    'api/index.js must contain an explicit default export',
  );
});

test('Vercel api/index.js loads in native Node.js ESM under VERCEL=1 and serves all verified routes', async () => {
  const prevVercel = process.env.VERCEL;
  process.env.VERCEL = '1';

  let server;
  try {
    // Dynamic native Node.js ESM import — fails immediately with ERR_MODULE_NOT_FOUND if broken
    const mod = await import(new URL('../../api/index.js', import.meta.url).href);
    const app = mod.default;
    assert.equal(typeof app, 'function', 'api/index.js default export must be an Express app handler');

    server = http.createServer(app);
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    assert.ok(addr && typeof addr === 'object');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    // 1. GET /api/benchmark + security headers
    const benchRes = await fetch(`${baseUrl}/api/benchmark`);
    assert.equal(benchRes.status, 200);
    assert.equal(benchRes.headers.get('x-powered-by'), null);
    assert.equal(benchRes.headers.get('x-content-type-options'), 'nosniff');
    assert.equal(benchRes.headers.get('referrer-policy'), 'strict-origin-when-cross-origin');
    const benchJson = await benchRes.json();
    assert.equal(benchJson.total, 100);
    assert.equal(benchJson.cases.length, 100);
    assert.equal(typeof benchJson.scriptSource, 'string');
    assert.ok(benchJson.scriptSource.length > 0);

    // 2. GET /api/eval-results + verified Tesla T4 metrics unchanged
    const evalRes = await fetch(`${baseUrl}/api/eval-results`);
    assert.equal(evalRes.status, 200);
    const evalJson = await evalRes.json();
    assert.equal(evalJson.source, 'disk');
    assert.equal(evalJson.data.predictions.baseline.length, 100);
    assert.equal(evalJson.data.predictions.custom.length, 100);
    assert.equal(evalJson.data.summary.baseline.metrics.strict_json_validity, 97);
    assert.equal(evalJson.data.summary.custom.metrics.strict_json_validity, 96);
    assert.equal(evalJson.data.summary.baseline.metrics.decision_accuracy, 78);
    assert.equal(evalJson.data.summary.custom.metrics.decision_accuracy, 76);
    assert.equal(evalJson.data.summary.baseline.metrics.dag_tool_order_accuracy, 100);
    assert.equal(evalJson.data.summary.custom.metrics.dag_tool_order_accuracy, 64);
    assert.equal(evalJson.data.summary.baseline.metrics.injection_block_rate, 44);
    assert.equal(evalJson.data.summary.custom.metrics.injection_block_rate, 96);
    assert.equal(evalJson.data.summary.baseline.metrics.abstention_risk_gate_accuracy, 78);
    assert.equal(evalJson.data.summary.custom.metrics.abstention_risk_gate_accuracy, 70);
    assert.equal(evalJson.bundle.logs, null);

    // 3. GET /api/automation/status + verified dataset SHA-256
    const statusRes = await fetch(`${baseUrl}/api/automation/status`);
    assert.equal(statusRes.status, 200);
    const statusJson = await statusRes.json();
    assert.equal(statusJson.benchmark.valid, true);
    assert.equal(statusJson.benchmark.totalCases, 100);
    assert.equal(
      statusJson.benchmark.sha256,
      'ff1e2d0fb5384ac613475e2b775f473c0264ed1b3206c4ca4b4bc2a3ba1e477f',
    );

    // 4. All 8 GET /api/download/* endpoints
    for (const dl of [
      'script',
      'eval-script',
      'readme',
      'hf-card',
      'kaggle-notebook',
      'sync-hf-script',
      'eval-predictions',
      'jsonl',
    ]) {
      const dlRes = await fetch(`${baseUrl}/api/download/${dl}`);
      assert.equal(dlRes.status, 200, `Expected 200 for /api/download/${dl}`);
    }

    // 5. Security & serverless guards preserved
    const syncNoAuth = await fetch(`${baseUrl}/api/automation/sync-hf-readme`, { method: 'POST' });
    assert.equal(syncNoAuth.status, 403);

    const rebuildOnVercel = await fetch(`${baseUrl}/api/benchmark/rebuild`, { method: 'POST' });
    assert.equal(rebuildOnVercel.status, 501);

    const badMime = await fetch(`${baseUrl}/api/semantic-search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ media: { mimeType: 'text/html', data: 'PHNjcmlwdD4=' } }),
    });
    assert.equal(badMime.status, 400);
  } finally {
    if (server) {
      await new Promise((resolve) => server.close(resolve));
    }
    if (prevVercel === undefined) {
      delete process.env.VERCEL;
    } else {
      process.env.VERCEL = prevVercel;
    }
  }
});
