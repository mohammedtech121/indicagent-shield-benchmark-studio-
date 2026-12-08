import { useEffect, useRef } from 'react';
import type {
  BenchmarkCase,
  BenchmarkCategory,
  BenchmarkLanguage,
  CameraPreset,
} from '../types/benchmark';
import { BenchmarkObservatoryScene } from '../scene/BenchmarkScene';

interface SceneViewportProps {
  cases: BenchmarkCase[];
  selectedCaseId: string | null;
  categoryFilter: BenchmarkCategory | 'ALL';
  languageFilter: BenchmarkLanguage | 'ALL';
  activeCaseIds?: ReadonlySet<string> | null;
  semanticScores: Record<string, number>;
  explodedFactor: number;
  cameraCommand: { preset: CameraPreset; seq: number } | null;
  focusCaseCommand: { caseId: string; seq: number } | null;
  onSelectCase: (caseId: string) => void;
  onHoverCase: (caseId: string | null) => void;
}

export function SceneViewport({
  cases,
  selectedCaseId,
  categoryFilter,
  languageFilter,
  activeCaseIds,
  semanticScores,
  explodedFactor,
  cameraCommand,
  focusCaseCommand,
  onSelectCase,
  onHoverCase,
}: SceneViewportProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<BenchmarkObservatoryScene | null>(null);
  const onSelectRef = useRef(onSelectCase);
  const onHoverRef = useRef(onHoverCase);

  onSelectRef.current = onSelectCase;
  onHoverRef.current = onHoverCase;

  // Mount Three.js renderer once in a dedicated isolated ref container
  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    const observatory = new BenchmarkObservatoryScene(el, {
      onSelectCase: (id) => onSelectRef.current(id),
      onHoverCase: (id) => onHoverRef.current(id),
    });
    sceneRef.current = observatory;

    return () => {
      observatory.dispose();
      sceneRef.current = null;
    };
  }, []);

  // Push reactive state changes into the stable scene without tearing down WebGL
  useEffect(() => {
    sceneRef.current?.setState({
      cases,
      selectedCaseId,
      categoryFilter,
      languageFilter,
      activeCaseIds,
      semanticScores,
      explodedFactor,
    });
  }, [cases, selectedCaseId, categoryFilter, languageFilter, activeCaseIds, semanticScores, explodedFactor]);

  useEffect(() => {
    if (cameraCommand) {
      sceneRef.current?.flyToPreset(cameraCommand.preset);
    }
  }, [cameraCommand]);

  useEffect(() => {
    if (focusCaseCommand) {
      sceneRef.current?.focusCase(focusCaseCommand.caseId);
    }
  }, [focusCaseCommand]);

  return (
    <div
      ref={mountRef}
      data-testid="threejs-viewport"
      className="relative w-full h-full overflow-hidden bg-[#080D18]"
    />
  );
}
