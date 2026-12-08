import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import type {
  BenchmarkCase,
  BenchmarkCategory,
  BenchmarkLanguage,
  CameraPreset,
} from '../types/benchmark';
import {
  BENCHMARK_CATEGORIES,
  CATEGORY_META,
  computeLatticePosition,
} from '../utils/benchmark';
import { createProceduralTextures, type ProceduralTextureSet } from './textures';
import {
  createSectorPylons,
  createShieldCoreAssembly,
  type ShieldCoreAssembly,
} from './ShieldCoreModel';

// Pre-allocated module-scope scratch objects (zero GC allocations in render loop)
const _mat4 = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();
const _color = new THREE.Color();
const _white = new THREE.Color(0xffffff);
const _camGoal = new THREE.Vector3();
const _targetGoal = new THREE.Vector3();
const _pointer = new THREE.Vector2();

export interface SceneStateInput {
  cases: BenchmarkCase[];
  selectedCaseId: string | null;
  categoryFilter: BenchmarkCategory | 'ALL';
  languageFilter: BenchmarkLanguage | 'ALL';
  activeCaseIds?: ReadonlySet<string> | null;
  semanticScores: Record<string, number>;
  explodedFactor: number;
}

export interface BenchmarkSceneCallbacks {
  onSelectCase: (caseId: string) => void;
  onHoverCase: (caseId: string | null) => void;
}

interface NodeLayout {
  caseData: BenchmarkCase;
  x: number;
  z: number;
  angle: number;
  ring: number;
  baseHeight: number;
  currentHeight: number;
  targetHeight: number;
  currentWidth: number;
  targetWidth: number;
}

function detectSoftwareWebGL(): boolean {
  const probe = document.createElement('canvas');
  const gl = probe.getContext('webgl2');
  if (!gl) return true;
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
  const gpu = String(gl.getParameter(param));
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
}

const CAMERA_PRESETS: Record<
  CameraPreset,
  { pos: [number, number, number]; target: [number, number, number] }
> = {
  overview: { pos: [0, 12.6, 21.0], target: [0, 1.4, 0] },
  core: { pos: [4.9, 4.5, 6.4], target: [0, 2.5, 0] },
  perimeter: { pos: [-14.8, 8.8, 13.8], target: [0, 1.2, 0] },
  top: { pos: [0, 27.2, 4.6], target: [0, 0, 0] },
};

export class BenchmarkObservatoryScene {
  private container: HTMLElement;
  private callbacks: BenchmarkSceneCallbacks;
  private isSoftwareGl: boolean;
  private prefersReducedMotion: boolean;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private textures: ProceduralTextureSet;
  private shieldCore: ShieldCoreAssembly;
  private sectorPylons: { group: THREE.Group; dispose: () => void };
  private envRenderTarget: THREE.WebGLRenderTarget;

  private pedestalMesh: THREE.InstancedMesh | null = null;
  private columnMesh: THREE.InstancedMesh | null = null;
  private capMesh: THREE.InstancedMesh | null = null;
  private crownGlowMesh: THREE.InstancedMesh | null = null;
  private sharedInstancedGeos: THREE.BufferGeometry[] = [];
  private sharedInstancedMats: THREE.Material[] = [];

  private conduitGroup: THREE.Group;
  private networkGroup: THREE.Group;
  private particlePoints: THREE.Points | null = null;
  private selectionRing: THREE.Mesh;
  private hoverRing: THREE.Mesh;
  private layouts: NodeLayout[] = [];
  private currentState: SceneStateInput | null = null;

  private raycaster = new THREE.Raycaster();
  private lastHoverCheck = 0;
  private hoveredIndex = -1;

  // Transition & time state (uses performance.now() instead of deprecated THREE.Clock)
  private cameraTransitionActive = false;
  private targetExplode = 0;
  private currentExplode = 0;
  private lastFrameMs = performance.now();
  private elapsedSec = 0;
  private heightsAnimating = false;

  // Software-WebGL coalesced render queue
  private frameId = 0;
  private renderBusy = false;
  private renderDirty = false;
  private disposed = false;

  // Bound listeners & observer for clean teardown
  private resizeObserver: ResizeObserver | null = null;
  private handleResize: () => void;
  private handlePointerMove: (e: PointerEvent) => void;
  private handlePointerLeave: () => void;
  private handleClick: (e: MouseEvent) => void;
  private handleContextLost: (e: Event) => void;
  private handleContextRestored: () => void;

  constructor(container: HTMLElement, callbacks: BenchmarkSceneCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.isSoftwareGl = detectSoftwareWebGL();
    this.prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.16;
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height);
    this.renderer.shadowMap.enabled = !this.isSoftwareGl;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    const bgHex = 0x080d18;
    this.scene.background = new THREE.Color(bgHex);
    this.scene.fog = new THREE.FogExp2(bgHex, 0.0155);

    // Studio RoomEnvironment reflections on every device
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envRenderTarget = pmrem.fromScene(new RoomEnvironment(), 0.04);
    this.scene.environment = this.envRenderTarget.texture;
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.2, 160);
    const initial = CAMERA_PRESETS.overview;
    this.camera.position.set(...initial.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(...initial.target);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 5.5;
    this.controls.maxDistance = 36;
    this.controls.maxPolarAngle = Math.PI * 0.47;
    this.controls.minPolarAngle = 0.12;
    this.controls.addEventListener('start', () => {
      this.cameraTransitionActive = false;
    });
    this.controls.addEventListener('change', () => {
      this.requestRender();
    });
    this.controls.update();

    // Refined AI Research Lab Lighting Rig (1 shadow caster + cyan/purple atmospheric rim)
    const keyLight = new THREE.DirectionalLight(0xf6f0e4, 2.45);
    keyLight.position.set(13, 20, 12);
    keyLight.castShadow = !this.isSoftwareGl;
    keyLight.shadow.mapSize.width = 1024;
    keyLight.shadow.mapSize.height = 1024;
    keyLight.shadow.camera.near = 2;
    keyLight.shadow.camera.far = 48;
    const d = 18;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    this.scene.add(keyLight);

    const hemiLight = new THREE.HemisphereLight(0x9bd3f8, 0x0f172a, 1.05);
    this.scene.add(hemiLight);

    const cyanRimLight = new THREE.DirectionalLight(0x22d3ee, 0.95);
    cyanRimLight.position.set(-15, 11, -14);
    this.scene.add(cyanRimLight);

    const purpleFillLight = new THREE.DirectionalLight(0xa78bfa, 0.55);
    purpleFillLight.position.set(14, 7, -15);
    this.scene.add(purpleFillLight);

    const coreBeaconLight = new THREE.PointLight(0x22d3ee, 2.2, 16, 1.8);
    coreBeaconLight.position.set(0, 3.1, 0);
    this.scene.add(coreBeaconLight);

    // Procedural textures & grounded architectural floor
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.textures = createProceduralTextures(maxAniso);

    const floorGeo = new THREE.CircleGeometry(19.5, 64);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: this.textures.floorColorMap,
      bumpMap: this.textures.surfaceBumpMap,
      bumpScale: 0.016,
      roughness: 0.66,
      metalness: 0.26,
    });
    this.sharedInstancedGeos.push(floorGeo);
    this.sharedInstancedMats.push(floorMat);

    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.rotation.x = -Math.PI / 2;
    floorMesh.position.y = 0;
    floorMesh.receiveShadow = !this.isSoftwareGl;
    this.scene.add(floorMesh);

    // Extended deep-obsidian outer ground plane below y = -0.04 so horizon melts seamlessly into #080D18 fog
    const outerGroundGeo = new THREE.CircleGeometry(95, 48);
    const outerGroundMat = new THREE.MeshBasicMaterial({
      color: 0x060a13,
    });
    this.sharedInstancedGeos.push(outerGroundGeo);
    this.sharedInstancedMats.push(outerGroundMat);
    const outerGround = new THREE.Mesh(outerGroundGeo, outerGroundMat);
    outerGround.rotation.x = -Math.PI / 2;
    outerGround.position.y = -0.04;
    this.scene.add(outerGround);

    // Hero composite AI Guardian / Holographic Shield Monument
    this.shieldCore = createShieldCoreAssembly(
      this.textures.surfaceBumpMap,
      this.textures.contactShadowMap,
      this.isSoftwareGl,
    );
    this.scene.add(this.shieldCore.root);

    // 5 Composite Sector Gate Pylons
    const sectorColors = BENCHMARK_CATEGORIES.map((cat) => CATEGORY_META[cat].colorInt);
    this.sectorPylons = createSectorPylons(
      this.textures.surfaceBumpMap,
      this.textures.contactShadowMap,
      sectorColors,
      this.isSoftwareGl,
    );
    this.scene.add(this.sectorPylons.group);

    // Subtle ambient atmospheric data particles
    this.buildAmbientParticles();

    // Selection & Hover ground highlight rings
    const selRingGeo = new THREE.RingGeometry(0.56, 0.74, 24);
    const selRingMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.92,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    const hoverRingGeo = new THREE.RingGeometry(0.5, 0.62, 24);
    const hoverRingMat = new THREE.MeshBasicMaterial({
      color: 0xf8fafc,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.72,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    this.sharedInstancedGeos.push(selRingGeo, hoverRingGeo);
    this.sharedInstancedMats.push(selRingMat, hoverRingMat);

    this.selectionRing = new THREE.Mesh(selRingGeo, selRingMat);
    this.selectionRing.rotation.x = -Math.PI / 2;
    this.selectionRing.position.y = 0.03;
    this.selectionRing.visible = false;
    this.scene.add(this.selectionRing);

    this.hoverRing = new THREE.Mesh(hoverRingGeo, hoverRingMat);
    this.hoverRing.rotation.x = -Math.PI / 2;
    this.hoverRing.position.y = 0.035;
    this.hoverRing.visible = false;
    this.scene.add(this.hoverRing);

    this.networkGroup = new THREE.Group();
    this.scene.add(this.networkGroup);

    this.conduitGroup = new THREE.Group();
    this.scene.add(this.conduitGroup);

    // Pre-warm shaders on hardware GPUs
    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    // Bind DOM events + ResizeObserver for embedded responsive container sizing
    this.handleResize = () => {
      if (this.disposed) return;
      const w = Math.max(this.container.clientWidth, 1);
      const h = Math.max(this.container.clientHeight, 1);
      const curSize = this.renderer.getSize(_pointer);
      if (Math.round(curSize.x) === w && Math.round(curSize.y) === h) return;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
      this.renderer.render(this.scene, this.camera);
    };
    window.addEventListener('resize', this.handleResize);
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.handleResize());
      this.resizeObserver.observe(this.container);
    }

    this.handlePointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - this.lastHoverCheck < 55) return;
      this.lastHoverCheck = now;
      const idx = this.pickMonolithIndex(e.clientX, e.clientY);
      if (idx !== this.hoveredIndex) {
        this.hoveredIndex = idx;
        this.renderer.domElement.style.cursor = idx >= 0 ? 'pointer' : 'grab';
        this.updateHoverRing();
        if (this.currentState) {
          this.updateTargetHeights(this.currentState);
        }
        this.callbacks.onHoverCase(idx >= 0 ? this.layouts[idx].caseData.id : null);
        this.requestRender();
      }
    };
    this.renderer.domElement.addEventListener('pointermove', this.handlePointerMove);

    this.handlePointerLeave = () => {
      if (this.hoveredIndex !== -1) {
        this.hoveredIndex = -1;
        this.hoverRing.visible = false;
        this.renderer.domElement.style.cursor = 'grab';
        if (this.currentState) {
          this.updateTargetHeights(this.currentState);
        }
        this.callbacks.onHoverCase(null);
        this.requestRender();
      }
    };
    this.renderer.domElement.addEventListener('pointerleave', this.handlePointerLeave);

    this.handleClick = (e: MouseEvent) => {
      const idx = this.pickMonolithIndex(e.clientX, e.clientY);
      if (idx >= 0 && this.layouts[idx]) {
        const picked = this.layouts[idx];
        this.callbacks.onSelectCase(picked.caseData.id);
      }
    };
    this.renderer.domElement.addEventListener('click', this.handleClick);

    this.handleContextLost = (e: Event) => {
      e.preventDefault();
      cancelAnimationFrame(this.frameId);
      clearTimeout(this.frameId);
    };
    this.handleContextRestored = () => {
      this.requestRender();
    };
    this.renderer.domElement.addEventListener('webglcontextlost', this.handleContextLost);
    this.renderer.domElement.addEventListener('webglcontextrestored', this.handleContextRestored);

    this.requestRender();
  }

  private buildAmbientParticles(): void {
    const count = 130;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const palette = [
      new THREE.Color(0x22d3ee),
      new THREE.Color(0xa78bfa),
      new THREE.Color(0x64748b),
    ];

    let seed = 4242;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    for (let i = 0; i < count; i++) {
      const angle = rand() * Math.PI * 2;
      const radius = 3.8 + rand() * 14.5;
      const y = 0.8 + rand() * 7.5;
      positions[i * 3] = Math.cos(angle) * radius;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = Math.sin(angle) * radius;

      const c = palette[i % palette.length];
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const mat = new THREE.PointsMaterial({
      size: 0.14,
      vertexColors: true,
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
      sizeAttenuation: true,
    });

    this.sharedInstancedGeos.push(geo);
    this.sharedInstancedMats.push(mat);

    this.particlePoints = new THREE.Points(geo, mat);
    this.scene.add(this.particlePoints);
  }

  public setState(state: SceneStateInput): void {
    this.currentState = state;
    this.targetExplode = THREE.MathUtils.clamp(state.explodedFactor, 0, 1);

    const firstBuild = this.layouts.length !== state.cases.length && state.cases.length > 0;
    if (firstBuild) {
      this.buildInstancedMonoliths(state.cases);
    }

    if (this.layouts.length > 0) {
      this.updateTargetHeights(state, firstBuild || this.isSoftwareGl || this.prefersReducedMotion);
      this.rebuildSectorNetwork(state);
      this.rebuildConduits(state);
    }

    if (this.isSoftwareGl || this.prefersReducedMotion) {
      this.applyExplodeImmediate(this.targetExplode);
    }
    this.requestRender();
  }

  public flyToPreset(preset: CameraPreset): void {
    const cfg = CAMERA_PRESETS[preset];
    _camGoal.set(...cfg.pos);
    _targetGoal.set(...cfg.target);
    if (this.isSoftwareGl || this.prefersReducedMotion) {
      this.camera.position.copy(_camGoal);
      this.controls.target.copy(_targetGoal);
      this.controls.update();
      this.cameraTransitionActive = false;
      this.requestRender();
      return;
    }
    this.cameraTransitionActive = true;
    this.requestRender();
  }

  public focusCase(caseId: string): void {
    const node = this.layouts.find((l) => l.caseData.id === caseId);
    if (!node) return;
    const radialDist = Math.hypot(node.x, node.z);
    const nx = node.x / (radialDist || 1);
    const nz = node.z / (radialDist || 1);
    _targetGoal.set(node.x * 0.65, 1.35, node.z * 0.65);
    _camGoal.set(node.x + nx * 6.5, 6.2, node.z + nz * 6.5);

    if (this.isSoftwareGl || this.prefersReducedMotion) {
      this.camera.position.copy(_camGoal);
      this.controls.target.copy(_targetGoal);
      this.controls.update();
      this.cameraTransitionActive = false;
      this.requestRender();
      return;
    }
    this.cameraTransitionActive = true;
    this.requestRender();
  }

  private buildInstancedMonoliths(cases: BenchmarkCase[]): void {
    [this.pedestalMesh, this.columnMesh, this.capMesh, this.crownGlowMesh].forEach((m) => {
      if (m) this.scene.remove(m);
    });

    const sectorTotals: Record<BenchmarkCategory, number> = {
      EXECUTE_DAG: 0,
      SECURITY_BLOCK: 0,
      RECOVER_FROM_ERROR: 0,
      NEEDS_CONFIRMATION: 0,
      ABSTAIN_MISSING_INFO: 0,
    };
    cases.forEach((c) => {
      sectorTotals[c.category] += 1;
    });

    const sectorCounters: Record<BenchmarkCategory, number> = {
      EXECUTE_DAG: 0,
      SECURITY_BLOCK: 0,
      RECOVER_FROM_ERROR: 0,
      NEEDS_CONFIRMATION: 0,
      ABSTAIN_MISSING_INFO: 0,
    };

    this.layouts = cases.map((c) => {
      const meta = CATEGORY_META[c.category];
      const idx = sectorCounters[c.category]++;
      const pos = computeLatticePosition(idx, sectorTotals[c.category], meta.sectorIndex);
      const toolFactor = Math.min(c.available_tools.length, 5) * 0.16;
      const baseHeight = 0.74 + toolFactor + (c.category === 'SECURITY_BLOCK' ? 0.34 : 0);
      return {
        caseData: c,
        x: pos.x,
        z: pos.z,
        angle: pos.angle,
        ring: pos.ring,
        baseHeight,
        currentHeight: baseHeight,
        targetHeight: baseHeight,
        currentWidth: 1,
        targetWidth: 1,
      };
    });

    const count = this.layouts.length;

    // 4-part illuminated instanced monolith geometry: pedestal + column + illuminated collar + cap
    const pedestalGeo = new THREE.CylinderGeometry(0.38, 0.44, 0.18, 6);
    pedestalGeo.translate(0, 0.09, 0);
    const columnGeo = new THREE.CylinderGeometry(0.19, 0.28, 1.0, 6);
    columnGeo.translate(0, 0.5, 0);
    const crownGlowGeo = new THREE.CylinderGeometry(0.22, 0.22, 0.08, 6);
    crownGlowGeo.translate(0, 0.04, 0);
    const capGeo = new THREE.CylinderGeometry(0.12, 0.21, 0.13, 6);
    capGeo.translate(0, 0.065, 0);

    const pedestalMat = new THREE.MeshStandardMaterial({
      color: 0x182336,
      roughness: 0.76,
      metalness: 0.24,
    });
    const columnMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.3,
      metalness: 0.58,
      bumpMap: this.textures.surfaceBumpMap,
      bumpScale: 0.008,
    });
    const crownGlowMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.92,
    });
    const capMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.22,
      metalness: 0.9,
    });

    this.sharedInstancedGeos.push(pedestalGeo, columnGeo, crownGlowGeo, capGeo);
    this.sharedInstancedMats.push(pedestalMat, columnMat, crownGlowMat, capMat);

    this.pedestalMesh = new THREE.InstancedMesh(pedestalGeo, pedestalMat, count);
    this.columnMesh = new THREE.InstancedMesh(columnGeo, columnMat, count);
    this.crownGlowMesh = new THREE.InstancedMesh(crownGlowGeo, crownGlowMat, count);
    this.capMesh = new THREE.InstancedMesh(capGeo, capMat, count);

    this.pedestalMesh.castShadow = !this.isSoftwareGl;
    this.pedestalMesh.receiveShadow = !this.isSoftwareGl;
    this.columnMesh.castShadow = !this.isSoftwareGl;
    this.columnMesh.receiveShadow = !this.isSoftwareGl;
    this.capMesh.castShadow = !this.isSoftwareGl;

    this.pedestalMesh.frustumCulled = false;
    this.columnMesh.frustumCulled = false;
    this.crownGlowMesh.frustumCulled = false;
    this.capMesh.frustumCulled = false;

    this.scene.add(this.pedestalMesh);
    this.scene.add(this.columnMesh);
    this.scene.add(this.crownGlowMesh);
    this.scene.add(this.capMesh);
  }

  private updateHoverRing(): void {
    if (this.hoveredIndex >= 0 && this.layouts[this.hoveredIndex]) {
      const node = this.layouts[this.hoveredIndex];
      this.hoverRing.visible = true;
      this.hoverRing.position.set(node.x, 0.035, node.z);
      const mat = this.hoverRing.material as THREE.MeshBasicMaterial;
      mat.color.setHex(CATEGORY_META[node.caseData.category].colorInt);
    } else {
      this.hoverRing.visible = false;
    }
  }

  private updateTargetHeights(state: SceneStateInput, immediate = false): void {
    if (!this.pedestalMesh || !this.columnMesh || !this.capMesh || !this.crownGlowMesh) return;

    const hasSemantic = Object.keys(state.semanticScores).length > 0;
    let selectedLayout: NodeLayout | null = null;

    for (let i = 0; i < this.layouts.length; i++) {
      const node = this.layouts[i];
      const c = node.caseData;
      const meta = CATEGORY_META[c.category];
      const isSelected = c.id === state.selectedCaseId;
      const isHovered = i === this.hoveredIndex;
      const matchesCat = state.categoryFilter === 'ALL' || c.category === state.categoryFilter;
      const matchesLang = state.languageFilter === 'ALL' || c.language === state.languageFilter;
      const matchesSubset = !state.activeCaseIds || state.activeCaseIds.has(c.id);
      const isActive = matchesCat && matchesLang && matchesSubset;
      const semanticScore = state.semanticScores[c.id] ?? 0;
      const isSemanticHit = hasSemantic && semanticScore > 0;

      if (isSelected) selectedLayout = node;

      let heightMult = isActive ? 1.0 : 0.3;
      if (isSemanticHit) {
        heightMult = 1.25 + Math.max(0, semanticScore) * 1.65;
      }
      if (isHovered && isActive) {
        heightMult = Math.max(heightMult, 1.38);
      }
      if (isSelected) {
        heightMult = Math.max(heightMult, 1.98);
      }

      node.targetHeight = node.baseHeight * heightMult;
      node.targetWidth = isSelected
        ? 1.26
        : isHovered
          ? 1.14
          : isSemanticHit
            ? 1.12
            : isActive
              ? 1.0
              : 0.78;

      if (immediate) {
        node.currentHeight = node.targetHeight;
        node.currentWidth = node.targetWidth;
      }

      // Color tinting (dim filtered-out items cleanly, brighten selected/hovered/semantic matches)
      _color.setHex(meta.colorInt);
      if (isSelected) {
        _color.lerp(_white, 0.38);
      } else if (isHovered) {
        _color.lerp(_white, 0.22);
      } else if (hasSemantic && !isSemanticHit) {
        _color.multiplyScalar(0.2);
      } else if (!isActive) {
        _color.multiplyScalar(0.16);
      }
      this.columnMesh.setColorAt(i, _color);
      this.crownGlowMesh.setColorAt(i, _color);
    }

    if (this.columnMesh.instanceColor) {
      this.columnMesh.instanceColor.needsUpdate = true;
    }
    if (this.crownGlowMesh.instanceColor) {
      this.crownGlowMesh.instanceColor.needsUpdate = true;
    }

    if (selectedLayout) {
      this.selectionRing.visible = true;
      this.selectionRing.position.set(selectedLayout.x, 0.03, selectedLayout.z);
      const ringMat = this.selectionRing.material as THREE.MeshBasicMaterial;
      ringMat.color.setHex(CATEGORY_META[selectedLayout.caseData.category].colorInt);
    } else {
      this.selectionRing.visible = false;
    }

    this.heightsAnimating = !immediate;
    this.applyInstancedMatrices();
  }

  private applyInstancedMatrices(): void {
    if (!this.pedestalMesh || !this.columnMesh || !this.capMesh || !this.crownGlowMesh) return;

    for (let i = 0; i < this.layouts.length; i++) {
      const node = this.layouts[i];
      const h = node.currentHeight;
      const w = node.currentWidth;

      _quat.setFromAxisAngle(THREE.Object3D.DEFAULT_UP, -node.angle);

      // Pedestal
      _pos.set(node.x, 0, node.z);
      _scale.set(w, 1, w);
      _mat4.compose(_pos, _quat, _scale);
      this.pedestalMesh.setMatrixAt(i, _mat4);

      // Column
      _pos.set(node.x, 0.18, node.z);
      _scale.set(w, h, w);
      _mat4.compose(_pos, _quat, _scale);
      this.columnMesh.setMatrixAt(i, _mat4);

      // Illuminated crown ring near top of monolith
      _pos.set(node.x, 0.18 + h, node.z);
      _scale.set(w, 1, w);
      _mat4.compose(_pos, _quat, _scale);
      this.crownGlowMesh.setMatrixAt(i, _mat4);

      // Cap seated flush atop crown ring
      _pos.set(node.x, 0.26 + h, node.z);
      _scale.set(w, 1, w);
      _mat4.compose(_pos, _quat, _scale);
      this.capMesh.setMatrixAt(i, _mat4);
    }

    this.pedestalMesh.instanceMatrix.needsUpdate = true;
    this.columnMesh.instanceMatrix.needsUpdate = true;
    this.crownGlowMesh.instanceMatrix.needsUpdate = true;
    this.capMesh.instanceMatrix.needsUpdate = true;
  }

  /**
   * Builds subtle relational network connections linking adjacent active benchmark
   * nodes within each policy sector so the 3D arena reads as an interconnected research lattice.
   */
  private rebuildSectorNetwork(state: SceneStateInput): void {
    while (this.networkGroup.children.length > 0) {
      const child = this.networkGroup.children.pop()!;
      if ((child as THREE.LineSegments).isLineSegments) {
        const line = child as THREE.LineSegments;
        line.geometry.dispose();
        if (Array.isArray(line.material)) line.material.forEach((m) => m.dispose());
        else line.material.dispose();
      }
    }

    const bySectorRing = new Map<string, NodeLayout[]>();
    for (const node of this.layouts) {
      const matchesCat =
        state.categoryFilter === 'ALL' || node.caseData.category === state.categoryFilter;
      const matchesLang =
        state.languageFilter === 'ALL' || node.caseData.language === state.languageFilter;
      const matchesSubset = !state.activeCaseIds || state.activeCaseIds.has(node.caseData.id);
      if (!matchesCat || !matchesLang || !matchesSubset) continue;

      const key = `${node.caseData.category}:${node.ring}`;
      const list = bySectorRing.get(key) ?? [];
      list.push(node);
      bySectorRing.set(key, list);
    }

    const positions: number[] = [];
    const colors: number[] = [];

    for (const nodes of bySectorRing.values()) {
      nodes.sort((a, b) => a.angle - b.angle);
      for (let i = 0; i < nodes.length - 1; i++) {
        const a = nodes[i];
        const b = nodes[i + 1];
        const meta = CATEGORY_META[a.caseData.category];
        _color.setHex(meta.colorInt);

        positions.push(a.x, 0.22, a.z, b.x, 0.22, b.z);
        colors.push(_color.r, _color.g, _color.b, _color.r, _color.g, _color.b);
      }
    }

    if (positions.length === 0) return;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));

    const mat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });

    const segments = new THREE.LineSegments(geo, mat);
    this.networkGroup.add(segments);
  }

  private rebuildConduits(state: SceneStateInput): void {
    while (this.conduitGroup.children.length > 0) {
      const child = this.conduitGroup.children.pop()!;
      child.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          m.geometry.dispose();
          if (Array.isArray(m.material)) m.material.forEach((mat) => mat.dispose());
          else m.material.dispose();
        }
      });
    }

    const targets: Array<{ node: NodeLayout; isPrimary: boolean }> = [];
    if (state.selectedCaseId) {
      const sel = this.layouts.find((l) => l.caseData.id === state.selectedCaseId);
      if (sel) targets.push({ node: sel, isPrimary: true });
    }

    // Add top 5 semantic search hits as secondary conduit arcs
    const semanticIds = Object.entries(state.semanticScores)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([id]) => id);
    for (const id of semanticIds) {
      if (id === state.selectedCaseId) continue;
      const node = this.layouts.find((l) => l.caseData.id === id);
      if (node) targets.push({ node, isPrimary: false });
    }

    for (const { node, isPrimary } of targets) {
      const meta = CATEGORY_META[node.caseData.category];
      const start = new THREE.Vector3(0, 2.7 + this.targetExplode * 1.95, 0);
      const end = new THREE.Vector3(node.x, node.baseHeight * (isPrimary ? 2.02 : 1.5), node.z);
      const mid = new THREE.Vector3(
        node.x * 0.48,
        Math.max(start.y, end.y) + (isPrimary ? 2.15 : 1.35),
        node.z * 0.48,
      );

      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
      const tubeGeo = new THREE.TubeGeometry(curve, 28, isPrimary ? 0.055 : 0.028, 8, false);
      const tubeMat = new THREE.MeshStandardMaterial({
        color: meta.colorInt,
        emissive: meta.colorInt,
        emissiveIntensity: isPrimary ? 0.95 : 0.6,
        roughness: 0.25,
        metalness: 0.2,
        transparent: !isPrimary,
        opacity: isPrimary ? 1.0 : 0.72,
      });
      const tube = new THREE.Mesh(tubeGeo, tubeMat);
      this.conduitGroup.add(tube);

      // For SECURITY_BLOCK primary selection, add a rose-crimson shield interceptor ring along the conduit
      if (isPrimary && node.caseData.category === 'SECURITY_BLOCK') {
        const barrierPos = curve.getPoint(0.45);
        const tangent = curve.getTangent(0.45);
        const ringGeo = new THREE.TorusGeometry(0.68, 0.05, 12, 28);
        const ringMat = new THREE.MeshStandardMaterial({
          color: 0xf43f5e,
          emissive: 0xf43f5e,
          emissiveIntensity: 1.0,
          roughness: 0.2,
          metalness: 0.7,
        });
        const barrierRing = new THREE.Mesh(ringGeo, ringMat);
        barrierRing.position.copy(barrierPos);
        barrierRing.lookAt(barrierPos.clone().add(tangent));
        this.conduitGroup.add(barrierRing);
      }
    }
  }

  private pickMonolithIndex(clientX: number, clientY: number): number {
    if (!this.columnMesh || !this.pedestalMesh) return -1;
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return -1;
    _pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    _pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;

    this.raycaster.setFromCamera(_pointer, this.camera);
    const hits = this.raycaster.intersectObjects([this.columnMesh, this.pedestalMesh], false);
    if (hits.length > 0 && typeof hits[0].instanceId === 'number') {
      return hits[0].instanceId;
    }
    return -1;
  }

  private applyExplodeImmediate(factor: number): void {
    this.currentExplode = factor;
    for (const layer of this.shieldCore.explodedLayers) {
      layer.object.position.y = layer.baseY + layer.explodeOffsetY * factor;
      if (layer.radialDir && layer.explodeRadial) {
        const r = 1.16 + layer.explodeRadial * factor;
        layer.object.position.x = layer.radialDir.x * r;
        layer.object.position.z = layer.radialDir.z * r;
      }
    }
  }

  private afterDraw(cb: () => void): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (this.disposed) return;
      const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
      if (state === gl.UNSIGNALED) {
        this.frameId = window.setTimeout(poll, 5);
      } else {
        if (sync) gl.deleteSync(sync);
        this.frameId = window.setTimeout(cb, 80);
      }
    };
    this.frameId = window.setTimeout(poll, 5);
  }

  public requestRender(): void {
    if (this.disposed) return;
    if (this.renderBusy) {
      this.renderDirty = true;
      return;
    }
    this.renderBusy = true;

    this.frameId = requestAnimationFrame(() => {
      if (this.disposed) return;
      this.renderDirty = false;
      const now = performance.now();
      const dt = Math.min((now - this.lastFrameMs) / 1000, 0.05);
      this.lastFrameMs = now;
      this.elapsedSec += dt;

      let needsAnotherFrame = false;

      // Smooth exponential damping for exploded-view layers
      if (Math.abs(this.currentExplode - this.targetExplode) > 0.002) {
        const next = THREE.MathUtils.damp(this.currentExplode, this.targetExplode, 7.5, dt);
        this.applyExplodeImmediate(next);
        needsAnotherFrame = true;
      }

      // Smooth filter / hover / selection monolith height transitions on hardware GPU
      if (this.heightsAnimating) {
        let stillMoving = false;
        const alpha = 1 - Math.exp(-9.5 * dt);
        for (let i = 0; i < this.layouts.length; i++) {
          const node = this.layouts[i];
          const dh = Math.abs(node.targetHeight - node.currentHeight);
          const dw = Math.abs(node.targetWidth - node.currentWidth);
          if (dh > 0.004 || dw > 0.004) {
            node.currentHeight += (node.targetHeight - node.currentHeight) * alpha;
            node.currentWidth += (node.targetWidth - node.currentWidth) * alpha;
            stillMoving = true;
          } else {
            node.currentHeight = node.targetHeight;
            node.currentWidth = node.targetWidth;
          }
        }
        this.applyInstancedMatrices();
        this.heightsAnimating = stillMoving;
        if (stillMoving) needsAnotherFrame = true;
      }

      // Smooth exponential damping for camera preset/focus transitions
      if (this.cameraTransitionActive) {
        const alpha = 1 - Math.exp(-6.5 * dt);
        this.camera.position.lerp(_camGoal, alpha);
        this.controls.target.lerp(_targetGoal, alpha);
        if (
          this.camera.position.distanceTo(_camGoal) < 0.06 &&
          this.controls.target.distanceTo(_targetGoal) < 0.06
        ) {
          this.camera.position.copy(_camGoal);
          this.controls.target.copy(_targetGoal);
          this.cameraTransitionActive = false;
        } else {
          needsAnotherFrame = true;
        }
      }

      // Subtle continuous ambient motion on hardware GPUs (respects reduced motion + software GL budget)
      if (!this.isSoftwareGl && !this.prefersReducedMotion) {
        this.shieldCore.gimbalRing.rotation.z += dt * 0.34;
        this.shieldCore.outerHaloRing.rotation.z -= dt * 0.22;
        this.shieldCore.holoShell.rotation.y -= dt * 0.14;
        this.shieldCore.opticalCore.rotation.y += dt * 0.28;

        if (this.selectionRing.visible) {
          const pulse = 1 + Math.sin(this.elapsedSec * 3.0) * 0.07;
          this.selectionRing.scale.set(pulse, pulse, 1);
        }
        if (this.particlePoints) {
          this.particlePoints.rotation.y += dt * 0.025;
        }
        needsAnotherFrame = true;
      }

      const controlsChanged = this.controls.update();
      if (controlsChanged && !this.isSoftwareGl) {
        needsAnotherFrame = true;
      }

      this.renderer.render(this.scene, this.camera);

      const done = () => {
        this.renderBusy = false;
        if (this.renderDirty || needsAnotherFrame) {
          this.requestRender();
        }
      };

      if (this.isSoftwareGl) {
        this.afterDraw(done);
      } else {
        done();
      }
    });
  }

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);

    window.removeEventListener('resize', this.handleResize);
    this.resizeObserver?.disconnect();
    this.renderer.domElement.removeEventListener('pointermove', this.handlePointerMove);
    this.renderer.domElement.removeEventListener('pointerleave', this.handlePointerLeave);
    this.renderer.domElement.removeEventListener('click', this.handleClick);
    this.renderer.domElement.removeEventListener('webglcontextlost', this.handleContextLost);
    this.renderer.domElement.removeEventListener('webglcontextrestored', this.handleContextRestored);

    this.controls.dispose();
    this.shieldCore.dispose();
    this.sectorPylons.dispose();
    this.textures.dispose();
    this.envRenderTarget.dispose();
    this.sharedInstancedGeos.forEach((g) => g.dispose());
    this.sharedInstancedMats.forEach((m) => m.dispose());
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
