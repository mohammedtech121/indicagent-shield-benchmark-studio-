import { ChevronDown, ChevronUp } from 'lucide-react';
import type {
  BenchmarkCategory,
  BenchmarkLanguage,
  CameraPreset,
} from '../types/benchmark';
import {
  BENCHMARK_CATEGORIES,
  BENCHMARK_LANGUAGES,
  CATEGORY_META,
  LANGUAGE_DISPLAY,
} from '../utils/benchmark';

interface BottomControlDockProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  categoryFilter: BenchmarkCategory | 'ALL';
  onCategoryChange: (cat: BenchmarkCategory | 'ALL') => void;
  languageFilter: BenchmarkLanguage | 'ALL';
  onLanguageChange: (lang: BenchmarkLanguage | 'ALL') => void;
  activeCamera: CameraPreset;
  onCameraPreset: (preset: CameraPreset) => void;
  explodedFactor: number;
  onExplodedChange: (val: number) => void;
  filteredCount: number;
  totalCount: number;
}

const CAMERA_LABELS: Array<{ id: CameraPreset; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'core', label: 'Core' },
  { id: 'perimeter', label: 'Perimeter' },
  { id: 'top', label: 'Top' },
];

export function BottomControlDock({
  collapsed,
  onToggleCollapse,
  categoryFilter,
  onCategoryChange,
  languageFilter,
  onLanguageChange,
  activeCamera,
  onCameraPreset,
  explodedFactor,
  onExplodedChange,
  filteredCount,
  totalCount,
}: BottomControlDockProps) {
  return (
    <div
      className="fixed bottom-3.5 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center pointer-events-none w-[min(1180px,95vw)]"
      data-testid="bottom-control-dock"
    >
      <button
        type="button"
        onClick={onToggleCollapse}
        aria-expanded={!collapsed}
        aria-label={collapsed ? 'Show 3D Controls' : 'Hide 3D Controls'}
        className="pointer-events-auto mb-1 inline-flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium text-slate-300 hover:text-white bg-[#101827] border border-slate-700/80 transition-colors cursor-pointer whitespace-nowrap shrink-0"
      >
        {collapsed ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        <span>{collapsed ? 'Show Controls' : 'Hide Controls'}</span>
      </button>

      {!collapsed && (
        <div className="pointer-events-auto w-full rounded-xl bg-[#0f1726]/95 border border-slate-700/70 px-3.5 py-2.5 shadow-2xl">
          <div className="flex flex-wrap xl:flex-nowrap items-center justify-between gap-2.5">
            {/* Category Filter Buttons */}
            <div className="flex items-center gap-1 flex-wrap" role="group" aria-label="Filter by evaluation category">
              <button
                type="button"
                onClick={() => onCategoryChange('ALL')}
                className={`px-2 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  categoryFilter === 'ALL'
                    ? 'bg-slate-100 text-slate-950'
                    : 'text-slate-300 hover:text-white hover:bg-slate-800/80'
                }`}
              >
                All ({totalCount})
              </button>
              {BENCHMARK_CATEGORIES.map((cat) => {
                const meta = CATEGORY_META[cat];
                const isActive = categoryFilter === cat;
                return (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => onCategoryChange(cat)}
                    className={`px-2 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 ${
                      isActive
                        ? 'bg-slate-800 text-white ring-1 ring-slate-500'
                        : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
                    }`}
                  >
                    <span
                      className="w-2 h-2 rounded-xs shrink-0"
                      style={{ backgroundColor: meta.hex }}
                      aria-hidden="true"
                    />
                    <span>{meta.shortLabel}</span>
                  </button>
                );
              })}
            </div>

            {/* Right Controls: Language, Camera, Core Explode */}
            <div className="flex items-center gap-2.5 flex-wrap shrink-0">
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-400">
                <span className="sr-only">Language filter</span>
                <select
                  aria-label="Filter by language"
                  value={languageFilter}
                  onChange={(e) => onLanguageChange(e.target.value as BenchmarkLanguage | 'ALL')}
                  className="bg-[#162033] text-slate-100 text-xs rounded-md border border-slate-700 px-2 py-1 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-400 cursor-pointer"
                >
                  <option value="ALL">All Languages</option>
                  {BENCHMARK_LANGUAGES.map((lang) => (
                    <option key={lang} value={lang}>
                      {LANGUAGE_DISPLAY[lang]}
                    </option>
                  ))}
                </select>
              </label>

              <div className="h-4 w-px bg-slate-700/80 hidden sm:block" aria-hidden="true" />

              {/* Camera Presets */}
              <div className="flex items-center gap-1" role="group" aria-label="Camera presets">
                {CAMERA_LABELS.map((cam) => (
                  <button
                    key={cam.id}
                    type="button"
                    onClick={() => onCameraPreset(cam.id)}
                    className={`px-2 py-1 rounded text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                      activeCamera === cam.id
                        ? 'bg-amber-500/20 text-amber-300 ring-1 ring-amber-400/50'
                        : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/70'
                    }`}
                  >
                    {cam.label}
                  </button>
                ))}
              </div>

              <div className="h-4 w-px bg-slate-700/80 hidden sm:block" aria-hidden="true" />

              {/* Exploded Core Slider */}
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-300 whitespace-nowrap">
                <span>Core Split</span>
                <input
                  type="range"
                  aria-label="Core Split Exploded View"
                  min={0}
                  max={100}
                  step={1}
                  value={Math.round(explodedFactor * 100)}
                  onChange={(e) => onExplodedChange(Number(e.target.value) / 100)}
                  className="w-16 accent-amber-400 cursor-pointer"
                />
                <span className="font-mono tabular-nums text-slate-400 w-7 text-right">
                  {Math.round(explodedFactor * 100)}%
                </span>
              </label>
            </div>
          </div>

          <div className="mt-2 pt-1.5 border-t border-slate-800/90 flex items-center justify-between text-[11px] text-slate-400">
            <span className="font-mono tabular-nums">
              Showing {filteredCount} of {totalCount} evaluation cases in 3D lattice
            </span>
            <span className="hidden sm:inline">
              Drag to orbit · Scroll to zoom · Click any monolith to inspect JSONL ground truth
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
