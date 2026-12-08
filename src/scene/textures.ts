import * as THREE from 'three';

export interface ProceduralTextureSet {
  floorColorMap: THREE.CanvasTexture;
  surfaceBumpMap: THREE.CanvasTexture;
  contactShadowMap: THREE.CanvasTexture;
  dispose: () => void;
}

export function createProceduralTextures(maxAnisotropy: number): ProceduralTextureSet {
  // 1. Radial Architectural Floor Albedo Texture (1024x1024, sRGB)
  const floorCanvas = document.createElement('canvas');
  floorCanvas.width = 1024;
  floorCanvas.height = 1024;
  const fCtx = floorCanvas.getContext('2d')!;

  const cx = 512;
  const cy = 512;

  // Deep obsidian-slate radial base gradient matching #080D18 lab atmosphere
  const bgGrad = fCtx.createRadialGradient(cx, cy, 18, cx, cy, 512);
  bgGrad.addColorStop(0, '#162238');
  bgGrad.addColorStop(0.24, '#111a2d');
  bgGrad.addColorStop(0.62, '#0c1322');
  bgGrad.addColorStop(1, '#080d18');
  fCtx.fillStyle = bgGrad;
  fCtx.fillRect(0, 0, 1024, 1024);

  // Subtle concentric brushed obsidian rings
  fCtx.strokeStyle = 'rgba(34, 211, 238, 0.035)';
  fCtx.lineWidth = 1;
  for (let r = 34; r < 500; r += 14) {
    fCtx.beginPath();
    fCtx.arc(cx, cy, r, 0, Math.PI * 2);
    fCtx.stroke();
  }

  // Major lattice rings matching r = 3.6, 6.8, 9.3, 11.8, 14.8 on a 38m floor disc (radius 19m -> 512px)
  const pxPerMeter = 512 / 19;
  const majorRadii = [3.6, 6.8, 9.3, 11.8, 14.8];
  majorRadii.forEach((meters, idx) => {
    const rPx = meters * pxPerMeter;
    fCtx.strokeStyle =
      idx === 0
        ? 'rgba(34, 211, 238, 0.42)'
        : idx === 4
          ? 'rgba(167, 139, 250, 0.28)'
          : 'rgba(148, 163, 184, 0.16)';
    fCtx.lineWidth = idx === 0 ? 2.5 : idx === 4 ? 2 : 1.4;
    fCtx.beginPath();
    fCtx.arc(cx, cy, rPx, 0, Math.PI * 2);
    fCtx.stroke();
  });

  // 5 radial sector divider lines (aligned with sector boundaries)
  const sectorColors = ['#10b981', '#f43f5e', '#f59e0b', '#22d3ee', '#a78bfa'];
  const sectorSpan = (Math.PI * 2) / 5;
  for (let s = 0; s < 5; s++) {
    const angle = s * sectorSpan - Math.PI / 2;
    const x1 = cx + Math.cos(angle) * (3.6 * pxPerMeter);
    const y1 = cy + Math.sin(angle) * (3.6 * pxPerMeter);
    const x2 = cx + Math.cos(angle) * (15.4 * pxPerMeter);
    const y2 = cy + Math.sin(angle) * (15.4 * pxPerMeter);

    fCtx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
    fCtx.lineWidth = 1.5;
    fCtx.beginPath();
    fCtx.moveTo(x1, y1);
    fCtx.lineTo(x2, y2);
    fCtx.stroke();

    // Refined colored arc accent along each sector's outer rim & inner ring
    const startA = angle + 0.08;
    const endA = angle + sectorSpan - 0.08;
    fCtx.strokeStyle = sectorColors[s];
    fCtx.globalAlpha = 0.48;
    fCtx.lineWidth = 4.5;
    fCtx.beginPath();
    fCtx.arc(cx, cy, 14.8 * pxPerMeter, startA, endA);
    fCtx.stroke();

    fCtx.globalAlpha = 0.22;
    fCtx.lineWidth = 2;
    fCtx.beginPath();
    fCtx.arc(cx, cy, 6.8 * pxPerMeter, startA + 0.03, endA - 0.03);
    fCtx.stroke();
    fCtx.globalAlpha = 1;
  }

  // Degree calibration ticks around the outer perimeter
  fCtx.strokeStyle = 'rgba(34, 211, 238, 0.22)';
  fCtx.lineWidth = 1;
  for (let deg = 0; deg < 360; deg += 3) {
    const rad = (deg * Math.PI) / 180;
    const inner = (deg % 15 === 0 ? 14.3 : 14.6) * pxPerMeter;
    const outer = 14.8 * pxPerMeter;
    fCtx.beginPath();
    fCtx.moveTo(cx + Math.cos(rad) * inner, cy + Math.sin(rad) * inner);
    fCtx.lineTo(cx + Math.cos(rad) * outer, cy + Math.sin(rad) * outer);
    fCtx.stroke();
  }

  const floorColorMap = new THREE.CanvasTexture(floorCanvas);
  floorColorMap.colorSpace = THREE.SRGBColorSpace;
  floorColorMap.anisotropy = maxAnisotropy;
  floorColorMap.needsUpdate = true;

  // 2. Micro-Relief Brushed Slate & Metal Bump Map (256x256, linear)
  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = 256;
  bumpCanvas.height = 256;
  const bCtx = bumpCanvas.getContext('2d')!;
  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, 256, 256);

  // Deterministic pseudo-random brushed grain (no Math.random flicker across reloads)
  let seed = 1337;
  const nextRand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  for (let y = 0; y < 256; y++) {
    const streakVal = Math.floor(116 + nextRand() * 26);
    bCtx.fillStyle = `rgb(${streakVal},${streakVal},${streakVal})`;
    bCtx.fillRect(0, y, 256, 1);
  }
  for (let i = 0; i < 900; i++) {
    const x = Math.floor(nextRand() * 256);
    const y = Math.floor(nextRand() * 256);
    const w = 6 + Math.floor(nextRand() * 24);
    const v = Math.floor(105 + nextRand() * 48);
    bCtx.fillStyle = `rgba(${v},${v},${v},0.35)`;
    bCtx.fillRect(x, y, w, 1);
  }

  const surfaceBumpMap = new THREE.CanvasTexture(bumpCanvas);
  surfaceBumpMap.wrapS = THREE.RepeatWrapping;
  surfaceBumpMap.wrapT = THREE.RepeatWrapping;
  surfaceBumpMap.repeat.set(6, 6);
  surfaceBumpMap.anisotropy = maxAnisotropy;
  surfaceBumpMap.needsUpdate = true;

  // 3. Soft Radial Contact Shadow Disc (256x256)
  const shadowCanvas = document.createElement('canvas');
  shadowCanvas.width = 256;
  shadowCanvas.height = 256;
  const sCtx = shadowCanvas.getContext('2d')!;
  const sGrad = sCtx.createRadialGradient(128, 128, 12, 128, 128, 126);
  sGrad.addColorStop(0, 'rgba(3, 6, 12, 0.85)');
  sGrad.addColorStop(0.55, 'rgba(3, 6, 12, 0.36)');
  sGrad.addColorStop(1, 'rgba(3, 6, 12, 0)');
  sCtx.fillStyle = sGrad;
  sCtx.fillRect(0, 0, 256, 256);

  const contactShadowMap = new THREE.CanvasTexture(shadowCanvas);
  contactShadowMap.needsUpdate = true;

  return {
    floorColorMap,
    surfaceBumpMap,
    contactShadowMap,
    dispose: () => {
      floorColorMap.dispose();
      surfaceBumpMap.dispose();
      contactShadowMap.dispose();
    },
  };
}
