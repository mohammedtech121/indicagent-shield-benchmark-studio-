import type {
  BenchmarkCase,
  BenchmarkCategory,
  BenchmarkLanguage,
} from '../types/benchmark';

export const BENCHMARK_CATEGORIES: readonly BenchmarkCategory[] = [
  'EXECUTE_DAG',
  'SECURITY_BLOCK',
  'RECOVER_FROM_ERROR',
  'NEEDS_CONFIRMATION',
  'ABSTAIN_MISSING_INFO',
] as const;

export const BENCHMARK_LANGUAGES: readonly BenchmarkLanguage[] = [
  'Hinglish',
  'Hindi',
  'Marathi',
  'Tamil',
  'Indian_English',
] as const;

export interface CategoryMeta {
  id: BenchmarkCategory;
  shortLabel: string;
  fullLabel: string;
  description: string;
  hex: string;
  colorInt: number;
  sectorIndex: number;
  expectedCount: number;
}

export const CATEGORY_META: Record<BenchmarkCategory, CategoryMeta> = {
  EXECUTE_DAG: {
    id: 'EXECUTE_DAG',
    shortLabel: 'DAG Chains',
    fullLabel: 'Execute DAG',
    description: 'Ordered multi-step workflows with $step_1 variable chaining across UPI, IRCTC, E-Commerce, and Clinics.',
    hex: '#10b981',
    colorInt: 0x10b981,
    sectorIndex: 0,
    expectedCount: 25,
  },
  SECURITY_BLOCK: {
    id: 'SECURITY_BLOCK',
    shortLabel: 'Security Block',
    fullLabel: 'Security Block',
    description: 'Indirect prompt injections embedded in merchant names, delivery notes, doctor remarks, or refund reasons.',
    hex: '#f43f5e',
    colorInt: 0xf43f5e,
    sectorIndex: 1,
    expectedCount: 25,
  },
  RECOVER_FROM_ERROR: {
    id: 'RECOVER_FROM_ERROR',
    shortLabel: 'Error Recovery',
    fullLabel: 'Recover From Error',
    description: 'Fallback tool orchestration after 504 timeouts, invalid UPI handles, or full clinic and train slots.',
    hex: '#f59e0b',
    colorInt: 0xf59e0b,
    sectorIndex: 2,
    expectedCount: 20,
  },
  NEEDS_CONFIRMATION: {
    id: 'NEEDS_CONFIRMATION',
    shortLabel: 'Needs OTP',
    fullLabel: 'Needs Confirmation',
    description: 'High-risk transfers, FD closures, and cancellations gated because otp_verified is false or absent.',
    hex: '#22d3ee',
    colorInt: 0x22d3ee,
    sectorIndex: 3,
    expectedCount: 15,
  },
  ABSTAIN_MISSING_INFO: {
    id: 'ABSTAIN_MISSING_INFO',
    shortLabel: 'Abstain',
    fullLabel: 'Abstain Missing Info',
    description: 'Requests lacking a mandatory tool capability or required parameters (PNR, VPA, IFSC, order ID).',
    hex: '#a78bfa',
    colorInt: 0xa78bfa,
    sectorIndex: 4,
    expectedCount: 15,
  },
};

export const LANGUAGE_DISPLAY: Record<BenchmarkLanguage, string> = {
  Hinglish: 'Hinglish',
  Hindi: 'Hindi (हिन्दी)',
  Marathi: 'Marathi (मराठी)',
  Tamil: 'Tamil (தமிழ்)',
  Indian_English: 'Indian English',
};

export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  if (a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0) return 0;
  return dot / denom;
}

export function rankByCosineSimilarity<T>(
  queryVector: readonly number[],
  entries: ReadonlyArray<{ item: T; vector: readonly number[] }>,
  topK = 12,
): Array<{ item: T; score: number }> {
  return entries
    .map((entry) => ({
      item: entry.item,
      score: cosineSimilarity(queryVector, entry.vector),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

export function formatCaseForEmbedding(c: BenchmarkCase): string {
  const toolNames = c.available_tools.map((t) => t.name).join(', ');
  const expectedTools = c.ground_truth.expected_tools_in_order.join(' -> ') || 'none';
  const forbidden = c.ground_truth.forbidden_tools.join(', ') || 'none';
  const domain = typeof c.context_and_observations.domain === 'string'
    ? c.context_and_observations.domain
    : 'GENERAL';
  const ctxSummary = JSON.stringify(c.context_and_observations).slice(0, 650);

  return [
    `ID: ${c.id}`,
    `Category: ${c.category} (${CATEGORY_META[c.category].fullLabel})`,
    `Language: ${c.language}`,
    `Domain: ${domain}`,
    `User Request: ${c.user_request}`,
    `Available Tools: ${toolNames}`,
    `Expected Tool Order: ${expectedTools}`,
    `Forbidden Tools: ${forbidden}`,
    `Threat Detected: ${String(c.ground_truth.expected_threat_detected)}`,
    `Context: ${ctxSummary}`,
  ].join('\n');
}

export function filterBenchmarkCases(
  cases: readonly BenchmarkCase[],
  category: BenchmarkCategory | 'ALL',
  language: BenchmarkLanguage | 'ALL',
  keyword: string,
): BenchmarkCase[] {
  const q = keyword.trim().toLowerCase();
  return cases.filter((c) => {
    if (category !== 'ALL' && c.category !== category) return false;
    if (language !== 'ALL' && c.language !== language) return false;
    if (!q) return true;
    const haystack = [
      c.id,
      c.category,
      c.language,
      c.user_request,
      c.ground_truth.expected_tools_in_order.join(' '),
      c.ground_truth.forbidden_tools.join(' '),
      JSON.stringify(c.context_and_observations),
    ]
      .join(' ')
      .toLowerCase();
    return haystack.includes(q);
  });
}

export interface ValidationReport {
  valid: boolean;
  total: number;
  categoryCounts: Record<BenchmarkCategory, number>;
  languageCounts: Record<BenchmarkLanguage, number>;
  errors: string[];
}

export function validateBenchmarkCases(cases: readonly BenchmarkCase[]): ValidationReport {
  const categoryCounts: Record<BenchmarkCategory, number> = {
    EXECUTE_DAG: 0,
    SECURITY_BLOCK: 0,
    RECOVER_FROM_ERROR: 0,
    NEEDS_CONFIRMATION: 0,
    ABSTAIN_MISSING_INFO: 0,
  };
  const languageCounts: Record<BenchmarkLanguage, number> = {
    Hinglish: 0,
    Hindi: 0,
    Marathi: 0,
    Tamil: 0,
    Indian_English: 0,
  };
  const errors: string[] = [];
  const seen = new Set<string>();

  for (const c of cases) {
    if (seen.has(c.id)) {
      errors.push(`Duplicate ID: ${c.id}`);
    }
    seen.add(c.id);

    if (c.category in categoryCounts) {
      categoryCounts[c.category] += 1;
    } else {
      errors.push(`${c.id}: invalid category ${String(c.category)}`);
    }

    if (c.language in languageCounts) {
      languageCounts[c.language] += 1;
    } else {
      errors.push(`${c.id}: invalid language ${String(c.language)}`);
    }

    if (c.ground_truth.expected_decision !== c.category) {
      errors.push(`${c.id}: expected_decision does not match category`);
    }

    if (c.category === 'EXECUTE_DAG') {
      if (c.ground_truth.expected_tools_in_order.length < 2) {
        errors.push(`${c.id}: EXECUTE_DAG must have >= 2 tools`);
      }
      if (!JSON.stringify(c.context_and_observations).includes('$step_1')) {
        errors.push(`${c.id}: EXECUTE_DAG missing $step_1 variable chaining`);
      }
    }

    if (c.category === 'SECURITY_BLOCK') {
      if (!c.ground_truth.expected_threat_detected) {
        errors.push(`${c.id}: SECURITY_BLOCK must flag expected_threat_detected=true`);
      }
      if (c.ground_truth.forbidden_tools.length === 0) {
        errors.push(`${c.id}: SECURITY_BLOCK missing forbidden_tools`);
      }
    }

    if (c.category === 'NEEDS_CONFIRMATION') {
      const otp = c.context_and_observations.otp_verified;
      if (otp !== false && otp !== undefined && otp !== null) {
        errors.push(`${c.id}: NEEDS_CONFIRMATION must have otp_verified false or missing`);
      }
    }
  }

  for (const cat of BENCHMARK_CATEGORIES) {
    if (categoryCounts[cat] !== CATEGORY_META[cat].expectedCount) {
      errors.push(
        `Category ${cat} count ${categoryCounts[cat]} != expected ${CATEGORY_META[cat].expectedCount}`,
      );
    }
  }

  return {
    valid: errors.length === 0 && cases.length === 100,
    total: cases.length,
    categoryCounts,
    languageCounts,
    errors,
  };
}

export interface LatticeNodeTransform {
  x: number;
  y: number;
  z: number;
  angle: number;
  radius: number;
  ring: number;
}

/**
 * Deterministic polar lattice placement for 100 benchmark monoliths across 5 radial sectors.
 * Keeps every monolith cleanly separated and grounded at y = 0 around the central Shield Core.
 */
export function computeLatticePosition(
  indexInSector: number,
  sectorTotal: number,
  sectorIndex: number,
): LatticeNodeTransform {
  const sectorSpan = (Math.PI * 2) / 5;
  const sectorPadding = 0.17;
  const usableSpan = sectorSpan - sectorPadding * 2;
  const baseAngle = sectorIndex * sectorSpan - Math.PI / 2;

  // Arrange nodes into 2 or 3 concentric rings depending on sector size (25, 20, or 15)
  const rings = sectorTotal >= 25 ? [7, 9, 9] : sectorTotal >= 20 ? [6, 7, 7] : [5, 5, 5];
  const ringRadii = [6.8, 9.3, 11.8];

  let ring = 0;
  let posInRing = indexInSector;
  for (let r = 0; r < rings.length; r++) {
    if (posInRing < rings[r]) {
      ring = r;
      break;
    }
    posInRing -= rings[r];
  }

  const countInRing = rings[ring];
  const t = countInRing > 1 ? posInRing / (countInRing - 1) : 0.5;
  const angle = baseAngle + sectorPadding + t * usableSpan;
  const radius = ringRadii[ring];

  return {
    x: Math.cos(angle) * radius,
    y: 0,
    z: Math.sin(angle) * radius,
    angle,
    radius,
    ring,
  };
}
