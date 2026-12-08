import test from 'node:test';
import assert from 'node:assert/strict';
import { deflateRawSync } from 'node:zlib';
import { expandUploadedFiles, extractFilesFromZipBuffer, isZipFile } from './zipBundle';

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc ^= bytes[i];
    for (let bit = 0; bit < 8; bit++) {
      crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function buildTestZip(
  entries: Array<{ name: string; content: Uint8Array; method: 0 | 8 }>,
): Uint8Array {
  const encoder = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const centralParts: Uint8Array[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.name);
    const uncompressed = entry.content;
    const compressed =
      entry.method === 8 ? new Uint8Array(deflateRawSync(uncompressed)) : uncompressed;
    const checksum = crc32(uncompressed);

    const localHeader = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(localHeader.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0, true);
    lv.setUint16(8, entry.method, true);
    lv.setUint32(14, checksum, true);
    lv.setUint32(18, compressed.length, true);
    lv.setUint32(22, uncompressed.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    localHeader.set(nameBytes, 30);

    localParts.push(localHeader, compressed);

    const centralHeader = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(centralHeader.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0, true);
    cv.setUint16(10, entry.method, true);
    cv.setUint32(16, checksum, true);
    cv.setUint32(20, compressed.length, true);
    cv.setUint32(24, uncompressed.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint32(42, offset, true);
    centralHeader.set(nameBytes, 46);

    centralParts.push(centralHeader);
    offset += localHeader.length + compressed.length;
  }

  const centralDirSize = centralParts.reduce((sum, part) => sum + part.length, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralDirSize, true);
  ev.setUint32(16, offset, true);

  const totalLen = offset + centralDirSize + eocd.length;
  const out = new Uint8Array(totalLen);
  let cursor = 0;
  for (const part of [...localParts, ...centralParts, eocd]) {
    out.set(part, cursor);
    cursor += part.length;
  }
  return out;
}

test('extractFilesFromZipBuffer extracts both ZIP_DEFLATED and ZIP_STORED 5-artifact bundles', async () => {
  const enc = new TextEncoder();
  const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4]);
  const zipBytes = buildTestZip([
    { name: 'kaggle_working/', content: new Uint8Array(0), method: 0 },
    { name: '__MACOSX/._eval_predictions.json', content: enc.encode('junk'), method: 0 },
    {
      name: 'kaggle_working/eval_predictions.json',
      content: enc.encode('{"metadata":{"evaluation_provenance":"actual_gpu_evaluation"}}'),
      method: 8,
    },
    {
      name: 'kaggle_working/eval_metadata.json',
      content: enc.encode('{"hardware":{"gpu_name":"Tesla T4"}}'),
      method: 8,
    },
    {
      name: 'eval_summary.md',
      content: enc.encode('# IndicAgent-Shield Summary\nPrompt injection: 96%'),
      method: 8,
    },
    {
      name: 'eval_logs.jsonl',
      content: enc.encode('{"case_id":"hi_001","ok":true}\n'),
      method: 0,
    },
    {
      name: 'benchmark_comparison.png',
      content: pngBytes,
      method: 8,
    },
  ]);

  const extracted = await extractFilesFromZipBuffer(zipBytes);
  assert.equal(extracted.length, 5);
  assert.deepEqual(
    extracted.map((e) => e.name),
    [
      'eval_predictions.json',
      'eval_metadata.json',
      'eval_summary.md',
      'eval_logs.jsonl',
      'benchmark_comparison.png',
    ],
  );

  const dec = new TextDecoder();
  assert.match(dec.decode(extracted[0].bytes), /actual_gpu_evaluation/);
  assert.match(dec.decode(extracted[1].bytes), /Tesla T4/);
  assert.match(dec.decode(extracted[2].bytes), /96%/);
  assert.deepEqual(extracted[4].bytes, pngBytes);
});

test('expandUploadedFiles expands .zip into File objects while preserving regular files', async () => {
  const enc = new TextEncoder();
  const zipBytes = buildTestZip([
    { name: 'eval_summary.md', content: enc.encode('# Real GPU Eval'), method: 8 },
    { name: 'eval_logs.jsonl', content: enc.encode('{"id":1}\n'), method: 8 },
  ]);
  const zipFile = new File([zipBytes.buffer as ArrayBuffer], 'indicagent_gpu_eval_bundle.zip', {
    type: 'application/zip',
  });
  const looseFile = new File([enc.encode('{"ok":true}').buffer as ArrayBuffer], 'eval_metadata.json', {
    type: 'application/json',
  });

  assert.equal(isZipFile(zipFile), true);
  assert.equal(isZipFile(looseFile), false);

  const expanded = await expandUploadedFiles([zipFile, looseFile]);
  assert.equal(expanded.length, 3);
  assert.deepEqual(
    expanded.map((f) => f.name),
    ['eval_summary.md', 'eval_logs.jsonl', 'eval_metadata.json'],
  );
  assert.equal(await expanded[0].text(), '# Real GPU Eval');
  assert.equal(expanded[0].type, 'text/markdown');
});

test('extractFilesFromZipBuffer rejects corrupt or non-ZIP files cleanly', async () => {
  const notAZip = new TextEncoder().encode('{"not": "a zip file"}');
  await assert.rejects(
    () => extractFilesFromZipBuffer(notAZip),
    /Invalid or corrupted ZIP archive/,
  );
});
