export interface ExtractedZipEntry {
  /** Normalized filename without folder prefixes (e.g. "eval_predictions.json"). */
  name: string;
  /** Original path inside the ZIP archive. */
  rawPath: string;
  /** Raw uncompressed bytes. */
  bytes: Uint8Array;
}

const EOCD_SIGNATURE = 0x06054b50;
const CENTRAL_DIR_SIGNATURE = 0x02014b50;
const LOCAL_HEADER_SIGNATURE = 0x04034b50;

const MAX_ZIP_ENTRIES = 128;
const MAX_TOTAL_UNCOMPRESSED_BYTES = 64 * 1024 * 1024; // 64 MB safety cap

function guessMimeType(filename: string): string {
  const lower = filename.toLowerCase();
  if (lower.endsWith('.json')) return 'application/json';
  if (lower.endsWith('.jsonl')) return 'application/x-ndjson';
  if (lower.endsWith('.md')) return 'text/markdown';
  if (lower.endsWith('.txt')) return 'text/plain';
  if (lower.endsWith('.png')) return 'image/png';
  if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
  return 'application/octet-stream';
}

function shouldSkipZipPath(rawPath: string): boolean {
  const normalized = rawPath.replace(/\\/g, '/').trim();
  if (!normalized || normalized.endsWith('/')) return true;
  const segments = normalized.split('/').filter(Boolean);
  if (segments.length === 0) return true;
  const base = segments[segments.length - 1];
  if (segments.some((seg) => seg === '__MACOSX' || seg === '.ipynb_checkpoints')) {
    return true;
  }
  if (base === '.DS_Store' || base.startsWith('._') || base === 'Thumbs.db') {
    return true;
  }
  return false;
}

function getBaseFilename(rawPath: string): string {
  const normalized = rawPath.replace(/\\/g, '/');
  const idx = normalized.lastIndexOf('/');
  return idx >= 0 ? normalized.slice(idx + 1) : normalized;
}

function findEocdOffset(view: DataView, byteLength: number): number {
  const minEocdSize = 22;
  if (byteLength < minEocdSize) return -1;
  const maxScan = Math.min(byteLength, 0xffff + minEocdSize);
  const start = byteLength - maxScan;

  for (let offset = byteLength - minEocdSize; offset >= start; offset--) {
    if (view.getUint32(offset, true) === EOCD_SIGNATURE) {
      const commentLength = view.getUint16(offset + 20, true);
      if (offset + minEocdSize + commentLength === byteLength) {
        return offset;
      }
    }
  }
  return -1;
}

async function inflateRawBytes(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error(
      'This browser does not support native ZIP decompression (DecompressionStream). Please unzip the archive and upload the 5 files directly.',
    );
  }

  const stream = new DecompressionStream('deflate-raw');
  const writer = stream.writable.getWriter();
  const copy = new Uint8Array(compressed.byteLength);
  copy.set(compressed);

  const writePromise = writer.write(copy).then(() => writer.close());
  const reader = stream.readable.getReader();
  const chunks: Uint8Array[] = [];
  let totalLength = 0;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    if (value) {
      totalLength += value.byteLength;
      if (totalLength > MAX_TOTAL_UNCOMPRESSED_BYTES) {
        await reader.cancel();
        throw new Error('ZIP entry exceeds the 64 MB safety limit.');
      }
      chunks.push(value);
    }
  }

  await writePromise;

  const out = new Uint8Array(totalLength);
  let cursor = 0;
  for (const chunk of chunks) {
    out.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  return out;
}

/**
 * Extracts all non-directory files from a standard ZIP archive buffer.
 * Supports both ZIP_STORED (method 0) and ZIP_DEFLATED (method 8, Python zipfile default).
 */
export async function extractFilesFromZipBuffer(
  input: ArrayBuffer | Uint8Array,
): Promise<ExtractedZipEntry[]> {
  const bytes =
    input instanceof Uint8Array
      ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
      : new Uint8Array(input);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const eocdOffset = findEocdOffset(view, bytes.byteLength);
  if (eocdOffset < 0) {
    throw new Error('Invalid or corrupted ZIP archive (missing End of Central Directory).');
  }

  const totalEntries = view.getUint16(eocdOffset + 10, true);
  const centralDirSize = view.getUint32(eocdOffset + 12, true);
  const centralDirOffset = view.getUint32(eocdOffset + 16, true);

  if (totalEntries === 0xffff || centralDirOffset === 0xffffffff) {
    throw new Error('ZIP64 archives are not supported. Create a standard ZIP bundle.');
  }
  if (totalEntries > MAX_ZIP_ENTRIES) {
    throw new Error(
      `ZIP archive contains ${totalEntries} entries (maximum supported is ${MAX_ZIP_ENTRIES}).`,
    );
  }
  if (centralDirOffset + centralDirSize > bytes.byteLength) {
    throw new Error('Invalid ZIP archive (central directory exceeds file size).');
  }

  const decoder = new TextDecoder('utf-8');
  const results: ExtractedZipEntry[] = [];
  let cursor = centralDirOffset;
  let totalUncompressed = 0;

  for (let i = 0; i < totalEntries; i++) {
    if (cursor + 46 > bytes.byteLength) {
      throw new Error('Truncated ZIP central directory header.');
    }
    if (view.getUint32(cursor, true) !== CENTRAL_DIR_SIGNATURE) {
      throw new Error('Corrupted ZIP central directory entry signature.');
    }

    const flags = view.getUint16(cursor + 8, true);
    const compressionMethod = view.getUint16(cursor + 10, true);
    const compressedSize = view.getUint32(cursor + 20, true);
    const uncompressedSize = view.getUint32(cursor + 24, true);
    const fileNameLength = view.getUint16(cursor + 28, true);
    const extraFieldLength = view.getUint16(cursor + 30, true);
    const fileCommentLength = view.getUint16(cursor + 32, true);
    const localHeaderOffset = view.getUint32(cursor + 42, true);

    const nameStart = cursor + 46;
    const nameEnd = nameStart + fileNameLength;
    if (nameEnd > bytes.byteLength) {
      throw new Error('Truncated ZIP entry filename.');
    }

    const rawPath = decoder.decode(bytes.subarray(nameStart, nameEnd));
    cursor = nameEnd + extraFieldLength + fileCommentLength;

    if (shouldSkipZipPath(rawPath)) {
      continue;
    }

    if ((flags & 0x0001) !== 0) {
      throw new Error(`ZIP entry "${rawPath}" is password-encrypted, which is not supported.`);
    }

    totalUncompressed += uncompressedSize;
    if (totalUncompressed > MAX_TOTAL_UNCOMPRESSED_BYTES) {
      throw new Error('Total uncompressed ZIP size exceeds the 64 MB safety limit.');
    }

    if (localHeaderOffset + 30 > bytes.byteLength) {
      throw new Error(`Invalid local header offset for "${rawPath}".`);
    }
    if (view.getUint32(localHeaderOffset, true) !== LOCAL_HEADER_SIGNATURE) {
      throw new Error(`Corrupted local file header for "${rawPath}".`);
    }

    const localNameLength = view.getUint16(localHeaderOffset + 26, true);
    const localExtraLength = view.getUint16(localHeaderOffset + 28, true);
    const dataStart = localHeaderOffset + 30 + localNameLength + localExtraLength;
    const dataEnd = dataStart + compressedSize;

    if (dataEnd > bytes.byteLength) {
      throw new Error(`Truncated compressed payload for "${rawPath}".`);
    }

    const payload = bytes.subarray(dataStart, dataEnd);
    let fileBytes: Uint8Array;

    if (compressionMethod === 0) {
      fileBytes = payload.slice();
    } else if (compressionMethod === 8) {
      fileBytes = await inflateRawBytes(payload);
    } else {
      throw new Error(
        `Unsupported ZIP compression method (${compressionMethod}) for "${rawPath}". Use standard DEFLATE or STORED ZIP compression.`,
      );
    }

    if (uncompressedSize > 0 && fileBytes.byteLength !== uncompressedSize) {
      throw new Error(
        `Decompressed size mismatch for "${rawPath}" (expected ${uncompressedSize} bytes, got ${fileBytes.byteLength}).`,
      );
    }

    results.push({
      name: getBaseFilename(rawPath),
      rawPath,
      bytes: fileBytes,
    });
  }

  if (results.length === 0) {
    throw new Error('ZIP archive did not contain any importable files.');
  }

  return results;
}

export function isZipFile(file: Pick<File, 'name' | 'type'>): boolean {
  const lower = file.name.toLowerCase();
  return (
    lower.endsWith('.zip') ||
    file.type === 'application/zip' ||
    file.type === 'application/x-zip-compressed'
  );
}

/**
 * Expands any uploaded .zip files into individual File instances while preserving
 * non-ZIP files unchanged. Enables single-click ZIP import across Studio uploaders.
 */
export async function expandUploadedFiles(filesInput: FileList | File[]): Promise<File[]> {
  const inputFiles = Array.from(filesInput);
  const expanded: File[] = [];

  for (const file of inputFiles) {
    if (!isZipFile(file)) {
      expanded.push(file);
      continue;
    }

    const buffer = await file.arrayBuffer();
    const entries = await extractFilesFromZipBuffer(buffer);
    for (const entry of entries) {
      const arrayBuf = entry.bytes.buffer.slice(
        entry.bytes.byteOffset,
        entry.bytes.byteOffset + entry.bytes.byteLength,
      ) as ArrayBuffer;
      expanded.push(
        new File([arrayBuf], entry.name, {
          type: guessMimeType(entry.name),
          lastModified: file.lastModified,
        }),
      );
    }
  }

  return expanded;
}
