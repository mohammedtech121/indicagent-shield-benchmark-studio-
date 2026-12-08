import * as THREE from 'three';

export interface ShieldCoreAssembly {
  root: THREE.Group;
  gimbalRing: THREE.Mesh;
  outerHaloRing: THREE.Mesh;
  holoShell: THREE.Mesh;
  opticalCore: THREE.Mesh;
  explodedLayers: Array<{
    object: THREE.Object3D;
    baseY: number;
    explodeOffsetY: number;
    radialDir?: THREE.Vector3;
    explodeRadial?: number;
  }>;
  dispose: () => void;
}

/**
 * Builds the futuristic 12-part AI Guardian / Holographic Shield Core Monument
 * as a composite THREE.Group pivoted flush at bottom-center (y = 0) with varied
 * PBR roughness/metalness, ExtrudeGeometry bevels, LatheGeometry profiles,
 * dual counter-rotating holographic energy rings, and radial contact shadow grounding.
 */
export function createShieldCoreAssembly(
  bumpMap: THREE.Texture,
  contactShadowMap: THREE.Texture,
  isSoftwareGl: boolean,
): ShieldCoreAssembly {
  const root = new THREE.Group();
  root.name = 'IndicAgentShieldCore';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];
  const explodedLayers: ShieldCoreAssembly['explodedLayers'] = [];

  // Shared PBR Materials with distinct roughness/metalness separation (>= 0.25 delta)
  const matteObsidianMat = new THREE.MeshStandardMaterial({
    color: 0x11192a,
    roughness: 0.78,
    metalness: 0.16,
    bumpMap,
    bumpScale: 0.015,
  });
  const brushedTitaniumMat = new THREE.MeshStandardMaterial({
    color: 0x2c3b55,
    roughness: 0.34,
    metalness: 0.84,
    bumpMap,
    bumpScale: 0.01,
  });
  const cyanTrimMat = new THREE.MeshStandardMaterial({
    color: 0x22d3ee,
    emissive: 0x0e7490,
    emissiveIntensity: 0.85,
    roughness: 0.2,
    metalness: 0.75,
  });
  const purpleHaloMat = new THREE.MeshStandardMaterial({
    color: 0xa78bfa,
    emissive: 0x5b21b6,
    emissiveIntensity: 0.65,
    roughness: 0.24,
    metalness: 0.72,
    transparent: true,
    opacity: 0.88,
  });
  const graphiteArmorMat = new THREE.MeshStandardMaterial({
    color: 0x1c273b,
    roughness: 0.56,
    metalness: 0.52,
    bumpMap,
    bumpScale: 0.012,
  });
  const opticalCoreMat = new THREE.MeshPhysicalMaterial({
    color: 0x22d3ee,
    emissive: 0x0891b2,
    emissiveIntensity: 0.9,
    roughness: 0.1,
    metalness: 0.06,
    clearcoat: 1.0,
    clearcoatRoughness: 0.06,
    ior: 1.65,
    transmission: isSoftwareGl ? 0 : 0.68,
    thickness: 1.3,
    transparent: true,
    opacity: isSoftwareGl ? 0.82 : 0.95,
  });
  const holoShellMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee,
    wireframe: true,
    transparent: true,
    opacity: 0.26,
    depthWrite: false,
  });
  const contactShadowMat = new THREE.MeshBasicMaterial({
    map: contactShadowMap,
    transparent: true,
    opacity: 0.68,
    depthWrite: false,
  });

  materials.push(
    matteObsidianMat,
    brushedTitaniumMat,
    cyanTrimMat,
    purpleHaloMat,
    graphiteArmorMat,
    opticalCoreMat,
    holoShellMat,
    contactShadowMat,
  );

  // Part 1: Grounded radial contact shadow disc (y = 0.015)
  const shadowGeo = new THREE.CircleGeometry(3.9, 36);
  geometries.push(shadowGeo);
  const shadowDisc = new THREE.Mesh(shadowGeo, contactShadowMat);
  shadowDisc.rotation.x = -Math.PI / 2;
  shadowDisc.position.y = 0.015;
  root.add(shadowDisc);

  // Part 2: Chamfered Hexagonal Obsidian Base Plinth (ExtrudeGeometry with bevels)
  const hexShape = new THREE.Shape();
  const hexRadius = 2.68;
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2 + Math.PI / 6;
    const x = Math.cos(a) * hexRadius;
    const y = Math.sin(a) * hexRadius;
    if (i === 0) hexShape.moveTo(x, y);
    else hexShape.lineTo(x, y);
  }
  hexShape.closePath();

  const plinthGeo = new THREE.ExtrudeGeometry(hexShape, {
    depth: 0.36,
    bevelEnabled: true,
    bevelThickness: 0.08,
    bevelSize: 0.1,
    bevelSegments: 2,
  });
  plinthGeo.rotateX(-Math.PI / 2);
  geometries.push(plinthGeo);
  const plinthMesh = new THREE.Mesh(plinthGeo, matteObsidianMat);
  plinthMesh.position.y = 0.08;
  plinthMesh.castShadow = !isSoftwareGl;
  plinthMesh.receiveShadow = !isSoftwareGl;
  root.add(plinthMesh);

  // Part 3: Cyan Energy Calibration Collar (LatheGeometry)
  const collarPoints = [
    new THREE.Vector2(1.65, 0.0),
    new THREE.Vector2(2.08, 0.0),
    new THREE.Vector2(2.08, 0.1),
    new THREE.Vector2(1.9, 0.22),
    new THREE.Vector2(1.65, 0.22),
  ];
  const collarGeo = new THREE.LatheGeometry(collarPoints, 32);
  geometries.push(collarGeo);
  const collarMesh = new THREE.Mesh(collarGeo, cyanTrimMat);
  collarMesh.position.y = 0.44;
  collarMesh.castShadow = !isSoftwareGl;
  collarMesh.receiveShadow = !isSoftwareGl;
  root.add(collarMesh);
  explodedLayers.push({ object: collarMesh, baseY: 0.44, explodeOffsetY: 0.35 });

  // Part 4: Machined Titanium Containment Drum (LatheGeometry with stepped ribs)
  const drumPoints = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(1.56, 0.0),
    new THREE.Vector2(1.56, 0.28),
    new THREE.Vector2(1.36, 0.34),
    new THREE.Vector2(1.36, 0.56),
    new THREE.Vector2(1.48, 0.62),
    new THREE.Vector2(1.48, 0.86),
    new THREE.Vector2(1.18, 1.02),
    new THREE.Vector2(0.0, 1.02),
  ];
  const drumGeo = new THREE.LatheGeometry(drumPoints, 32);
  geometries.push(drumGeo);
  const drumMesh = new THREE.Mesh(drumGeo, brushedTitaniumMat);
  drumMesh.position.y = 0.64;
  drumMesh.castShadow = !isSoftwareGl;
  drumMesh.receiveShadow = !isSoftwareGl;
  root.add(drumMesh);
  explodedLayers.push({ object: drumMesh, baseY: 0.64, explodeOffsetY: 0.72 });

  // Parts 5 & 6: Three Counter-Cantilevered Guardian Shield Pylons + Illuminated Cyan Spine Ribs
  const pylonShape = new THREE.Shape();
  pylonShape.moveTo(0, 0);
  pylonShape.lineTo(0.62, 0);
  pylonShape.lineTo(0.46, 1.55);
  pylonShape.lineTo(0.76, 2.88);
  pylonShape.lineTo(0.32, 3.28);
  pylonShape.lineTo(-0.08, 2.35);
  pylonShape.lineTo(-0.14, 0.55);
  pylonShape.closePath();

  const pylonGeo = new THREE.ExtrudeGeometry(pylonShape, {
    depth: 0.26,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.04,
    bevelSegments: 2,
  });
  pylonGeo.translate(0, 0, -0.13);
  geometries.push(pylonGeo);

  const ribGeo = new THREE.BoxGeometry(0.075, 2.48, 0.31);
  geometries.push(ribGeo);

  for (let i = 0; i < 3; i++) {
    const angle = (i / 3) * Math.PI * 2;
    const pylonGroup = new THREE.Group();
    const dir = new THREE.Vector3(Math.cos(angle), 0, Math.sin(angle));

    const pylonMesh = new THREE.Mesh(pylonGeo, graphiteArmorMat);
    pylonMesh.castShadow = !isSoftwareGl;
    pylonMesh.receiveShadow = !isSoftwareGl;
    pylonGroup.add(pylonMesh);

    const ribMesh = new THREE.Mesh(ribGeo, cyanTrimMat);
    ribMesh.position.set(0.48, 1.58, 0);
    ribMesh.rotation.z = -0.09;
    pylonGroup.add(ribMesh);

    pylonGroup.position.set(dir.x * 1.16, 0.85, dir.z * 1.16);
    pylonGroup.rotation.y = -angle;
    root.add(pylonGroup);

    explodedLayers.push({
      object: pylonGroup,
      baseY: 0.85,
      explodeOffsetY: 1.05,
      radialDir: dir,
      explodeRadial: 1.05,
    });
  }

  // Part 7: Faceted Cyan Optical Guardian Core (suspended in center)
  const coreGeo = new THREE.OctahedronGeometry(0.84, 0);
  geometries.push(coreGeo);
  const opticalCore = new THREE.Mesh(coreGeo, opticalCoreMat);
  opticalCore.position.y = 2.7;
  opticalCore.scale.set(1, 1.42, 1);
  opticalCore.renderOrder = 2;
  root.add(opticalCore);
  explodedLayers.push({ object: opticalCore, baseY: 2.7, explodeOffsetY: 1.95 });

  // Part 8: Holographic Geodesic Shield Carapace (wireframe protective shell around the core)
  const holoGeo = new THREE.IcosahedronGeometry(1.52, 1);
  geometries.push(holoGeo);
  const holoShell = new THREE.Mesh(holoGeo, holoShellMat);
  holoShell.position.y = 2.7;
  holoShell.scale.set(1, 1.12, 1);
  root.add(holoShell);
  explodedLayers.push({ object: holoShell, baseY: 2.7, explodeOffsetY: 1.95 });

  // Part 9: Inner Cyan Gyroscopic Gimbal Ring
  const gimbalGeo = new THREE.TorusGeometry(1.62, 0.062, 16, 48);
  geometries.push(gimbalGeo);
  const gimbalRing = new THREE.Mesh(gimbalGeo, cyanTrimMat);
  gimbalRing.position.y = 2.7;
  gimbalRing.rotation.x = Math.PI / 3;
  gimbalRing.castShadow = !isSoftwareGl;
  root.add(gimbalRing);
  explodedLayers.push({ object: gimbalRing, baseY: 2.7, explodeOffsetY: 1.95 });

  // Part 10: Outer Counter-Rotating Violet Holographic Halo Ring
  const outerHaloGeo = new THREE.TorusGeometry(2.15, 0.042, 14, 56);
  geometries.push(outerHaloGeo);
  const outerHaloRing = new THREE.Mesh(outerHaloGeo, purpleHaloMat);
  outerHaloRing.position.y = 2.7;
  outerHaloRing.rotation.x = -Math.PI / 3.4;
  outerHaloRing.rotation.y = Math.PI / 5;
  root.add(outerHaloRing);
  explodedLayers.push({ object: outerHaloRing, baseY: 2.7, explodeOffsetY: 2.15 });

  // Parts 11 & 12: Upper Crown Cap + 3 Telemetry Fin Blades
  const crownGroup = new THREE.Group();
  const crownPoints = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(1.06, 0.0),
    new THREE.Vector2(0.86, 0.24),
    new THREE.Vector2(0.54, 0.34),
    new THREE.Vector2(0.24, 0.72),
    new THREE.Vector2(0.0, 0.84),
  ];
  const crownGeo = new THREE.LatheGeometry(crownPoints, 24);
  geometries.push(crownGeo);
  const crownMesh = new THREE.Mesh(crownGeo, brushedTitaniumMat);
  crownMesh.castShadow = !isSoftwareGl;
  crownGroup.add(crownMesh);

  const finGeo = new THREE.BoxGeometry(0.66, 0.055, 0.14);
  geometries.push(finGeo);
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2 + Math.PI / 3;
    const fin = new THREE.Mesh(finGeo, cyanTrimMat);
    fin.position.set(Math.cos(a) * 0.78, 0.28, Math.sin(a) * 0.78);
    fin.rotation.y = -a;
    fin.rotation.z = 0.22;
    crownGroup.add(fin);
  }

  crownGroup.position.y = 4.24;
  root.add(crownGroup);
  explodedLayers.push({ object: crownGroup, baseY: 4.24, explodeOffsetY: 2.85 });

  return {
    root,
    gimbalRing,
    outerHaloRing,
    holoShell,
    opticalCore,
    explodedLayers,
    dispose: () => {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
    },
  };
}

/**
 * Builds 5 composite architectural Sector Gate Pylons around the observatory perimeter
 * (radius 14.8m), each pivoted at bottom-center flush with y = 0.
 */
export function createSectorPylons(
  bumpMap: THREE.Texture,
  contactShadowMap: THREE.Texture,
  sectorColors: readonly number[],
  isSoftwareGl: boolean,
): { group: THREE.Group; dispose: () => void } {
  const group = new THREE.Group();
  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const padGeo = new THREE.BoxGeometry(2.3, 0.18, 0.9);
  const pillarGeo = new THREE.BoxGeometry(0.32, 3.1, 0.42);
  const bridgeGeo = new THREE.BoxGeometry(2.1, 0.22, 0.48);
  const barGeo = new THREE.BoxGeometry(1.18, 0.11, 0.16);
  const shadowGeo = new THREE.CircleGeometry(1.75, 24);
  geometries.push(padGeo, pillarGeo, bridgeGeo, barGeo, shadowGeo);

  const padMat = new THREE.MeshStandardMaterial({
    color: 0x11192a,
    roughness: 0.82,
    metalness: 0.14,
    bumpMap,
    bumpScale: 0.012,
  });
  const pillarMat = new THREE.MeshStandardMaterial({
    color: 0x26354d,
    roughness: 0.4,
    metalness: 0.78,
  });
  const bridgeMat = new THREE.MeshStandardMaterial({
    color: 0x3b4d6b,
    roughness: 0.26,
    metalness: 0.88,
  });
  const shadowMat = new THREE.MeshBasicMaterial({
    map: contactShadowMap,
    transparent: true,
    opacity: 0.52,
    depthWrite: false,
  });
  materials.push(padMat, pillarMat, bridgeMat, shadowMat);

  const sectorSpan = (Math.PI * 2) / 5;
  const radius = 14.8;

  for (let s = 0; s < 5; s++) {
    const midAngle = s * sectorSpan - Math.PI / 2 + sectorSpan / 2;
    const pylon = new THREE.Group();

    const shadow = new THREE.Mesh(shadowGeo, shadowMat);
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.y = 0.015;
    pylon.add(shadow);

    const pad = new THREE.Mesh(padGeo, padMat);
    pad.position.y = 0.09;
    pad.receiveShadow = !isSoftwareGl;
    pylon.add(pad);

    const leftPillar = new THREE.Mesh(pillarGeo, pillarMat);
    leftPillar.position.set(-0.76, 1.72, 0);
    leftPillar.castShadow = !isSoftwareGl;
    pylon.add(leftPillar);

    const rightPillar = new THREE.Mesh(pillarGeo, pillarMat);
    rightPillar.position.set(0.76, 1.72, 0);
    rightPillar.castShadow = !isSoftwareGl;
    pylon.add(rightPillar);

    const bridge = new THREE.Mesh(bridgeGeo, bridgeMat);
    bridge.position.y = 3.32;
    bridge.castShadow = !isSoftwareGl;
    pylon.add(bridge);

    const accentMat = new THREE.MeshStandardMaterial({
      color: sectorColors[s],
      emissive: sectorColors[s],
      emissiveIntensity: 1.05,
      roughness: 0.22,
      metalness: 0.1,
    });
    materials.push(accentMat);

    const lightBar = new THREE.Mesh(barGeo, accentMat);
    lightBar.position.y = 3.04;
    pylon.add(lightBar);

    pylon.position.set(Math.cos(midAngle) * radius, 0, Math.sin(midAngle) * radius);
    pylon.lookAt(0, 0, 0);
    group.add(pylon);
  }

  return {
    group,
    dispose: () => {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
    },
  };
}
