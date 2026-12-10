// @ts-check
/**
 * Calm-studio three.js viewer for video-to-scene (stage 8).
 * - Loads scene.glb, parts.json, mechanism.json (v1 rpm joints or v2 tracks + live XPBD sim),
 *   optional camera_path.json, and optional context points.ply.
 * - Zero runtime network requests; vendored three.js 0.187.0 + local sim/src/.
 * - Deterministic capture mode: `?t=<s>&capture=1` and `window.__v2s.seek(t)`.
 */

import * as THREE from "three";
import { OrbitControls } from "./vendor/three/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "./vendor/three/jsm/loaders/GLTFLoader.js";
import { PLYLoader } from "./vendor/three/jsm/loaders/PLYLoader.js";
import { RoomEnvironment } from "./vendor/three/jsm/environments/RoomEnvironment.js";
import { evaluateCameraPath, buildDefaultCameraPath } from "./cameraPath.js";
import { evaluateTrack, loadScene, trackDuration } from "./sim/src/index.js";

const consoleErrors = [];
window.addEventListener("error", (ev) => consoleErrors.push(String(ev.message || ev.error)));
window.addEventListener("unhandledrejection", (ev) => consoleErrors.push(String(ev.reason)));

const params = new URLSearchParams(window.location.search);
const isCapture = params.get("capture") === "1" || params.get("capture") === "true";
const initialTimeParam = params.has("t") ? Number(params.get("t")) : null;
const initialTrackParam = params.get("track");
const initialReverse = params.get("reverse") === "1" || params.get("reverse") === "true";
const initialLabels = params.get("labels") === "1" || params.get("labels") === "true";
const useCameraPathParam = params.has("camera") ? params.get("camera") !== "free" : isCapture;

if (isCapture) {
  document.body.classList.add("capture-mode");
}

/** @param {string} url */
async function fetchJsonOptional(url) {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

/** Convert world (+Z up) vector [x, y, z] to glTF (+Y up) [x, z, -y]. */
function worldToGltfVec3(v) {
  return new THREE.Vector3(v[0], v[2], -v[1]);
}

/**
 * Derive calm studio PBR material properties from a part's metadata & RGB color.
 * @param {any} partInfo
 * @param {THREE.Color | null} fallbackColor
 */
function buildPartMaterial(partInfo, fallbackColor) {
  const rgb = partInfo?.color;
  const col = new THREE.Color();
  if (rgb) {
    col.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
  } else if (fallbackColor) {
    col.copy(fallbackColor);
  } else {
    col.setRGB(0.76, 0.74, 0.70, THREE.SRGBColorSpace);
  }

  const label = `${partInfo?.id ?? ""} ${partInfo?.name ?? ""} ${partInfo?.how ?? ""}`.toLowerCase();
  let roughness = 0.62;
  let metalness = 0.04;

  if (/\b(pin|rivet|steel|bolt|shaft|axle|chain|pole|band|rim|hub|metal|iron)\b/.test(label)) {
    roughness = 0.28;
    metalness = 0.80;
  } else if (/\b(black|plate|back)\b/.test(label) && rgb && rgb[0] < 80 && rgb[1] < 80 && rgb[2] < 80) {
    roughness = 0.48;
    metalness = 0.06;
  } else if (/\b(ply|birch|maze|check|wood|beam|spoke|wheel)\b/.test(label)) {
    roughness = 0.72;
    metalness = 0.0;
  } else if (/\b(frame|red|paint|shackle|disc|putter)\b/.test(label)) {
    roughness = 0.52;
    metalness = 0.03;
  }

  return new THREE.MeshStandardMaterial({
    color: col,
    roughness,
    metalness,
    envMapIntensity: 0.55,
  });
}

// =====================================================================
// Renderer & Calm Studio Setup
// =====================================================================

const canvas = /** @type {HTMLCanvasElement} */ (document.getElementById("viewport"));
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  preserveDrawingBuffer: isCapture,
  powerPreference: "high-performance",
});
renderer.setPixelRatio(isCapture ? 1 : Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.96;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xe6e2d9);

const pmrem = new THREE.PMREMGenerator(renderer);
const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environment = envTex;
pmrem.dispose();

const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 0.002, 500);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

// Studio lighting: soft key + cool fill + rim + hemisphere
const hemiLight = new THREE.HemisphereLight(0xfaf8f2, 0xd8d3c8, 0.75);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfff9f0, 1.85);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.bias = -0.0004;
keyLight.shadow.normalBias = 0.012;
keyLight.shadow.radius = 3;
scene.add(keyLight);
scene.add(keyLight.target);

const fillLight = new THREE.DirectionalLight(0xe6f0fa, 0.7);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xffffff, 0.45);
scene.add(rimLight);

// Soft studio ground plane with contact shadows
const groundMat = new THREE.ShadowMaterial({ opacity: 0.26 });
const groundMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), groundMat);
groundMesh.rotation.x = -Math.PI / 2;
groundMesh.receiveShadow = true;
scene.add(groundMesh);

const groundBaseMat = new THREE.MeshStandardMaterial({
  color: 0xdcd7cd,
  roughness: 0.94,
  metalness: 0.0,
});
const groundBase = new THREE.Mesh(new THREE.CircleGeometry(1, 96), groundBaseMat);
groundBase.rotation.x = -Math.PI / 2;
groundBase.receiveShadow = false;
scene.add(groundBase);

// =====================================================================
// Scene State
// =====================================================================

const state = {
  ready: false,
  playing: !isCapture && initialTimeParam === null,
  reverse: initialReverse,
  useCameraPath: useCameraPathParam,
  showLabels: initialLabels,
  time: initialTimeParam ?? 0,
  duration: 10.0,
  activeTrackId: null,
  /** @type {any} */
  partsDoc: null,
  /** @type {any} */
  mechDoc: null,
  /** @type {any} */
  cameraPath: null,
  /** @type {Map<string, { node: THREE.Object3D, basePos: THREE.Vector3, baseQuat: THREE.Quaternion, info: any, meshes: THREE.Mesh[] }>} */
  partNodes: new Map(),
  /** @type {Map<string, { node: THREE.Object3D, basePos: THREE.Vector3, baseQuat: THREE.Quaternion, spec: any, axisGltf: THREE.Vector3 }>} */
  jointNodes: new Map(),
  /** @type {Map<string, any>} */
  tracks: new Map(),
  // Live XPBD engine state (when mechanism.json v2 has dynamic strands/bodies)
  hasDynamicSim: false,
  /** @type {any} */
  simWorld: null,
  simStepDone: 0,
  /** @type {THREE.Group} */
  simGroup: new THREE.Group(),
  /** @type {Array<{ mesh: THREE.Mesh, bodyIdx: number }>} */
  simBodyMeshes: [],
  /** @type {Array<{ strandIdx: number, linkMeshes: THREE.Mesh[] }>} */
  simStrandMeshes: [],
  selectedPartId: null,
  modelRadius: 1.0,
  modelCenter: new THREE.Vector3(),
};
scene.add(state.simGroup);

// =====================================================================
// Dynamic XPBD Meshes (strands + rigid bodies rendered live in glTF +Y up)
// =====================================================================

function buildDynamicSimVisuals(mechDoc) {
  state.simGroup.clear();
  state.simBodyMeshes = [];
  state.simStrandMeshes = [];
  if (!mechDoc || mechDoc.version !== 2) return;
  const hasStrands = Array.isArray(mechDoc.strands) && mechDoc.strands.length > 0;
  const hasDynBodies = Array.isArray(mechDoc.bodies) && mechDoc.bodies.some((b) => (b.mass ?? 1) > 0 && !b.static && !b.kinematic);
  if (!hasStrands && !hasDynBodies) return;

  state.hasDynamicSim = true;
  state.simWorld = loadScene(mechDoc);
  state.simStepDone = 0;

  // Render dynamic rigid bodies (only those not already represented as part:<id> in scene.glb)
  const w = state.simWorld;
  for (let bi = 0; bi < w.numBodies; bi++) {
    const id = w.bId[bi];
    if (state.partNodes.has(id)) continue;
    const shape = w.bShape[bi];
    let geom;
    if (shape.kind === "sphere") {
      geom = new THREE.SphereGeometry(shape.radius, 32, 24);
    } else if (shape.kind === "capsule") {
      geom = new THREE.CapsuleGeometry(shape.radius, 2 * shape.halfLength, 12, 24);
      geom.rotateX(Math.PI / 2); // local Z capsule -> align before worldToGltf
    } else if (shape.kind === "box") {
      const [hx, hy, hz] = shape.halfExtents;
      geom = new THREE.BoxGeometry(2 * hx, 2 * hz, 2 * hy);
    } else {
      // Rounded-rim disc (local Z in world -> local Y in glTF)
      geom = new THREE.CylinderGeometry(shape.radius, shape.radius, shape.height, 48);
    }
    const mat = buildPartMaterial({ id, name: id, color: shape.kind === "disc" ? [230, 110, 40] : [180, 185, 195] }, null);
    const mesh = new THREE.Mesh(geom, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    state.simGroup.add(mesh);
    state.simBodyMeshes.push({ mesh, bodyIdx: bi });
  }

  // Render strand link capsules
  const chainMat = new THREE.MeshStandardMaterial({ color: 0xb8bcc2, roughness: 0.30, metalness: 0.85 });
  const unitCyl = new THREE.CylinderGeometry(1, 1, 1, 10);
  for (let si = 0; si < w.strands.length; si++) {
    const st = w.strands[si];
    const linkMeshes = [];
    for (let j = 0; j < st.links; j++) {
      const m = new THREE.Mesh(unitCyl, chainMat);
      m.castShadow = true;
      state.simGroup.add(m);
      linkMeshes.push(m);
    }
    state.simStrandMeshes.push({ strandIdx: si, linkMeshes });
  }

  // Render static colliders if no GLB was loaded
  if (state.partNodes.size === 0 && Array.isArray(mechDoc.colliders)) {
    const steelMat = new THREE.MeshStandardMaterial({ color: 0x555b66, roughness: 0.38, metalness: 0.72 });
    for (const col of mechDoc.colliders) {
      if (col.kind === "cylinder") {
        const a = worldToGltfVec3(col.a ?? [0, 0, 0]);
        const b = worldToGltfVec3(col.b ?? [0, 0, 1]);
        const dir = new THREE.Vector3().subVectors(b, a);
        const len = dir.length();
        const rB = col.radiusBottom ?? col.radius;
        const rT = col.radiusTop ?? col.radius;
        const g = new THREE.CylinderGeometry(rT, rB, len, 40, 1, col.caps === "none");
        const m = new THREE.Mesh(g, steelMat);
        m.position.copy(a).addScaledVector(dir, 0.5);
        m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
        m.castShadow = true;
        m.receiveShadow = true;
        state.simGroup.add(m);
      } else if (col.kind === "torus" || col.kind === "ring") {
        const g = new THREE.TorusGeometry(col.majorRadius, col.minorRadius, 14, 64);
        const m = new THREE.Mesh(g, steelMat);
        m.position.copy(worldToGltfVec3(col.center));
        const ax = worldToGltfVec3(col.axis).normalize();
        m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), ax);
        m.castShadow = true;
        state.simGroup.add(m);
      }
    }
  }
  syncDynamicSimMeshes();
}

const _tmpA = new THREE.Vector3();
const _tmpB = new THREE.Vector3();
const _tmpDir = new THREE.Vector3();
const _yUp = new THREE.Vector3(0, 1, 0);
const _zUpToYUpQuat = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);

function syncDynamicSimMeshes() {
  if (!state.simWorld) return;
  const w = state.simWorld;

  for (const { mesh, bodyIdx } of state.simBodyMeshes) {
    const p3 = 3 * bodyIdx, q4 = 4 * bodyIdx;
    mesh.position.set(w.bPos[p3], w.bPos[p3 + 2], -w.bPos[p3 + 1]);
    // Convert world quaternion (w,x,y,z) to glTF frame: q_gltf = R * q_world * R^-1
    const qw = new THREE.Quaternion(w.bQuat[q4 + 1], w.bQuat[q4 + 2], w.bQuat[q4 + 3], w.bQuat[q4]);
    mesh.quaternion.copy(_zUpToYUpQuat).multiply(qw).multiply(_zUpToYUpQuat.clone().invert());
  }

  for (const { strandIdx, linkMeshes } of state.simStrandMeshes) {
    const st = w.strands[strandIdx];
    const r = Math.max(st.linkRadius * 0.55, 0.0025);
    for (let j = 0; j < st.links; j++) {
      const a = st.offset + j;
      const b = a + 1;
      _tmpA.set(w.pPos[3 * a], w.pPos[3 * a + 2], -w.pPos[3 * a + 1]);
      _tmpB.set(w.pPos[3 * b], w.pPos[3 * b + 2], -w.pPos[3 * b + 1]);
      _tmpDir.subVectors(_tmpB, _tmpA);
      const len = Math.max(_tmpDir.length(), 1e-5);
      const m = linkMeshes[j];
      m.position.copy(_tmpA).addScaledVector(_tmpDir, 0.5);
      m.scale.set(r, len, r);
      m.quaternion.setFromUnitVectors(_yUp, _tmpDir.divideScalar(len));
    }
  }
}

function advanceDynamicSimTo(targetTime) {
  if (!state.hasDynamicSim || !state.mechDoc) return;
  const dt = state.simWorld.dt;
  const targetSteps = Math.max(0, Math.round(targetTime / dt));
  if (targetSteps < state.simStepDone) {
    // Rewind deterministically from t = 0
    state.simWorld = loadScene(state.mechDoc);
    state.simStepDone = 0;
  }
  const delta = targetSteps - state.simStepDone;
  if (delta > 0) {
    state.simWorld.step(delta);
    state.simStepDone += delta;
  }
  syncDynamicSimMeshes();
}

// =====================================================================
// Deterministic Pose Evaluation (Tracks + RPM Joints + Camera + Labels)
// =====================================================================

const _rotQ = new THREE.Quaternion();

function resetAllNodesToRest() {
  for (const entry of state.jointNodes.values()) {
    entry.node.position.copy(entry.basePos);
    entry.node.quaternion.copy(entry.baseQuat);
  }
  for (const entry of state.partNodes.values()) {
    entry.node.position.copy(entry.basePos);
    entry.node.quaternion.copy(entry.baseQuat);
  }
}

function applyMechanismAt(t) {
  resetAllNodesToRest();

  // 1. Keyframed track (if active)
  if (state.activeTrackId && state.tracks.has(state.activeTrackId)) {
    const tr = state.tracks.get(state.activeTrackId);
    const sample = evaluateTrack(tr, t, { reverse: state.reverse });

    for (const [jid, val] of Object.entries(sample.joints)) {
      const j = state.jointNodes.get(jid);
      if (!j) continue;
      if (j.spec.kind === "prismatic") {
        j.node.position.copy(j.basePos).addScaledVector(j.axisGltf, val);
      } else {
        _rotQ.setFromAxisAngle(j.axisGltf, val);
        j.node.quaternion.copy(j.baseQuat).premultiply(_rotQ);
      }
    }

    for (const [bid, pose] of Object.entries(sample.bodies)) {
      const p = state.partNodes.get(bid);
      if (!p) continue;
      if (pose.pos) {
        // Track body offsets from PlyStack/mechanism.json are in world (+Z up) unless marked gltf
        const off = tr.frame === "gltf"
          ? new THREE.Vector3(pose.pos[0], pose.pos[1], pose.pos[2])
          : worldToGltfVec3(pose.pos);
        p.node.position.copy(p.basePos).add(off);
      }
      if (pose.quat) {
        const q = new THREE.Quaternion(pose.quat[1], pose.quat[2], pose.quat[3], pose.quat[0]);
        p.node.quaternion.copy(p.baseQuat).premultiply(q);
      }
    }
  } else {
    // 2. Constant-RPM joints (mechanism.json v1, e.g. De Kat winding wheel)
    for (const j of state.jointNodes.values()) {
      const rpm = j.spec.rpm;
      if (typeof rpm === "number" && Number.isFinite(rpm) && rpm !== 0) {
        const dir = state.reverse ? -1 : 1;
        const angle = dir * ((rpm * 2 * Math.PI) / 60) * t;
        _rotQ.setFromAxisAngle(j.axisGltf, angle);
        j.node.quaternion.copy(j.baseQuat).premultiply(_rotQ);
      }
    }
  }

  // 3. Live XPBD dynamic sim
  if (state.hasDynamicSim) {
    advanceDynamicSimTo(t);
  }
}

function applyCameraAt(t) {
  if (!state.useCameraPath || !state.cameraPath) return;
  const pose = evaluateCameraPath(state.cameraPath, t);
  camera.position.set(pose.pos[0], pose.pos[1], pose.pos[2]);
  camera.fov = pose.fov;
  camera.updateProjectionMatrix();
  controls.target.set(pose.target[0], pose.target[1], pose.target[2]);
  camera.lookAt(controls.target);
}

const labelsLayer = /** @type {HTMLDivElement} */ (document.getElementById("labels-layer"));
/** @type {Map<string, HTMLDivElement>} */
const labelEls = new Map();
const _projBox = new THREE.Box3();
const _projPt = new THREE.Vector3();

function updateLabels() {
  if (!state.showLabels) {
    labelsLayer.style.display = "none";
    return;
  }
  labelsLayer.style.display = "block";
  const w = window.innerWidth;
  const h = window.innerHeight;
  for (const [pid, entry] of state.partNodes.entries()) {
    let el = labelEls.get(pid);
    if (!el) {
      el = document.createElement("div");
      el.className = "part-label";
      el.textContent = entry.info?.name || pid;
      labelsLayer.appendChild(el);
      labelEls.set(pid, el);
    }
    _projBox.setFromObject(entry.node);
    if (_projBox.isEmpty()) {
      el.style.display = "none";
      continue;
    }
    _projBox.getCenter(_projPt);
    _projPt.y = _projBox.max.y;
    _projPt.project(camera);
    if (_projPt.z > 1 || _projPt.z < -1) {
      el.style.display = "none";
      continue;
    }
    el.style.display = "block";
    el.style.left = `${(_projPt.x * 0.5 + 0.5) * w}px`;
    el.style.top = `${(-_projPt.y * 0.5 + 0.5) * h}px`;
  }
}

function renderFrameAt(t) {
  state.time = t;
  applyMechanismAt(t);
  scene.updateMatrixWorld(true);
  applyCameraAt(t);
  renderer.render(scene, camera);
  updateLabels();
  syncHudReadout();
}

// =====================================================================
// Studio Framing & Lighting Fitting
// =====================================================================

function fitStudioToScene() {
  const box = new THREE.Box3();
  const expandCurrent = () => {
    scene.updateMatrixWorld(true);
    for (const entry of state.partNodes.values()) box.expandByObject(entry.node);
    if (state.simGroup.children.length > 0) box.expandByObject(state.simGroup);
  };

  // Sample assembled rest pose AND keyframe poses of active/all tracks so neither ground nor camera clips exploded/moving parts
  const savedTrack = state.activeTrackId;
  const savedRev = state.reverse;
  resetAllNodesToRest();
  expandCurrent();
  if (savedTrack && state.tracks.has(savedTrack)) {
    const tr = state.tracks.get(savedTrack);
    const dur = trackDuration(tr);
    for (const frac of [0, 0.25, 0.5, 0.75, 1.0]) {
      applyMechanismAt(frac * dur);
      expandCurrent();
    }
  }
  state.activeTrackId = savedTrack;
  state.reverse = savedRev;
  resetAllNodesToRest();

  if (box.isEmpty()) {
    box.set(new THREE.Vector3(-0.2, 0, -0.2), new THREE.Vector3(0.2, 0.4, 0.2));
  }
  const sphere = new THREE.Sphere();
  box.getBoundingSphere(sphere);
  const r = Math.max(sphere.radius, 0.05);
  state.modelRadius = r;
  state.modelCenter.copy(sphere.center);

  // Place calm studio ground right under the model's lowest point
  const groundY = box.min.y - r * 0.004;
  groundMesh.position.set(sphere.center.x, groundY + 0.0005, sphere.center.z);
  groundMesh.scale.set(r * 16, r * 16, 1);
  groundBase.position.set(sphere.center.x, groundY, sphere.center.z);
  groundBase.scale.set(r * 8, r * 8, 1);

  // Fit directional key light and shadow camera tightly to model bounds
  keyLight.position.set(sphere.center.x + r * 2.4, sphere.center.y + r * 3.4, sphere.center.z + r * 2.2);
  keyLight.target.position.copy(sphere.center);
  const sSpan = r * 2.4;
  keyLight.shadow.camera.left = -sSpan;
  keyLight.shadow.camera.right = sSpan;
  keyLight.shadow.camera.top = sSpan;
  keyLight.shadow.camera.bottom = -sSpan;
  keyLight.shadow.camera.near = r * 0.2;
  keyLight.shadow.camera.far = r * 12;
  keyLight.shadow.camera.updateProjectionMatrix();

  fillLight.position.set(sphere.center.x - r * 2.8, sphere.center.y + r * 1.4, sphere.center.z + r * 1.8);
  rimLight.position.set(sphere.center.x - r * 1.0, sphere.center.y + r * 2.2, sphere.center.z - r * 3.0);

  camera.near = Math.max(r * 0.005, 0.001);
  camera.far = Math.max(r * 60, 50);
  camera.updateProjectionMatrix();

  if (!state.cameraPath) {
    state.cameraPath = buildDefaultCameraPath(
      [sphere.center.x, sphere.center.y, sphere.center.z],
      r,
      state.duration
    );
  }
  const initCam = evaluateCameraPath(state.cameraPath, state.time);
  camera.position.set(initCam.pos[0], initCam.pos[1], initCam.pos[2]);
  camera.fov = initCam.fov;
  camera.updateProjectionMatrix();
  controls.target.set(initCam.target[0], initCam.target[1], initCam.target[2]);
  controls.update();
}

// =====================================================================
// HUD & Picking
// =====================================================================

const sliderEl = /** @type {HTMLInputElement} */ (document.getElementById("time-slider"));
const readoutEl = /** @type {HTMLSpanElement} */ (document.getElementById("time-readout"));
const btnPlay = /** @type {HTMLButtonElement} */ (document.getElementById("btn-play"));
const btnReverse = /** @type {HTMLButtonElement} */ (document.getElementById("btn-reverse"));
const btnCamera = /** @type {HTMLButtonElement} */ (document.getElementById("btn-camera"));
const btnLabels = /** @type {HTMLButtonElement} */ (document.getElementById("btn-labels"));
const trackListEl = /** @type {HTMLDivElement} */ (document.getElementById("track-list"));

function syncHudReadout() {
  sliderEl.max = String(state.duration);
  sliderEl.value = String(Math.min(state.time, state.duration));
  readoutEl.textContent = `${state.time.toFixed(2)} / ${state.duration.toFixed(2)} s`;
  btnPlay.textContent = state.playing ? "Pause" : "Play";
  btnPlay.classList.toggle("active", state.playing);
  btnReverse.classList.toggle("active", state.reverse);
  btnCamera.classList.toggle("active", state.useCameraPath);
  btnLabels.classList.toggle("active", state.showLabels);
}

function setActiveTrack(trackId, opts = {}) {
  state.activeTrackId = trackId;
  if (opts.reverse !== undefined) state.reverse = Boolean(opts.reverse);
  const tr = trackId ? state.tracks.get(trackId) : null;
  if (tr) {
    state.duration = Math.max(trackDuration(tr), 0.1);
  }
  for (const btn of trackListEl.querySelectorAll("button")) {
    btn.classList.toggle("active", btn.dataset.trackId === (trackId ?? ""));
  }
  renderFrameAt(opts.t ?? 0);
}

function populateTrackButtons() {
  trackListEl.innerHTML = "";
  for (const [tid] of state.tracks.entries()) {
    const b = document.createElement("button");
    b.textContent = tid.replace(/_/g, " ");
    b.dataset.trackId = tid;
    b.classList.toggle("active", tid === state.activeTrackId);
    b.addEventListener("click", () => setActiveTrack(tid, { t: 0 }));
    trackListEl.appendChild(b);
  }
}

btnPlay.addEventListener("click", () => {
  state.playing = !state.playing;
  syncHudReadout();
});
btnReverse.addEventListener("click", () => {
  state.reverse = !state.reverse;
  renderFrameAt(state.time);
});
btnCamera.addEventListener("click", () => {
  state.useCameraPath = !state.useCameraPath;
  renderFrameAt(state.time);
});
btnLabels.addEventListener("click", () => {
  state.showLabels = !state.showLabels;
  renderFrameAt(state.time);
});
sliderEl.addEventListener("input", () => {
  state.playing = false;
  renderFrameAt(Number(sliderEl.value));
});
controls.addEventListener("start", () => {
  if (state.useCameraPath) {
    state.useCameraPath = false;
    syncHudReadout();
  }
});

// Tap/click part inspector
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const inspCard = /** @type {HTMLDivElement} */ (document.getElementById("inspector"));
const inspName = /** @type {HTMLDivElement} */ (document.getElementById("insp-name"));
const inspProv = /** @type {HTMLDivElement} */ (document.getElementById("insp-prov"));
const inspHow = /** @type {HTMLDivElement} */ (document.getElementById("insp-how"));
const inspDims = /** @type {HTMLDivElement} */ (document.getElementById("insp-dims"));

function selectPart(partId) {
  // Clear previous highlight
  if (state.selectedPartId && state.partNodes.has(state.selectedPartId)) {
    for (const m of state.partNodes.get(state.selectedPartId).meshes) {
      if (m.material && "emissive" in m.material) m.material.emissive.setHex(0x000000);
    }
  }
  state.selectedPartId = partId;
  if (!partId || !state.partNodes.has(partId)) {
    inspCard.classList.remove("visible");
    return;
  }
  const entry = state.partNodes.get(partId);
  for (const m of entry.meshes) {
    if (m.material && "emissive" in m.material) m.material.emissive.setHex(0x003355);
  }
  const info = entry.info || {};
  inspName.textContent = info.name || partId;
  inspProv.textContent = info.provenance ? `provenance: ${info.provenance}` : `part:${partId}`;
  inspHow.textContent = info.how || "";
  if (info.bounds_m) {
    const sz = [0, 1, 2].map((i) => ((info.bounds_m[1][i] - info.bounds_m[0][i]) * 1000).toFixed(1));
    inspDims.textContent = `size: ${sz[0]} × ${sz[1]} × ${sz[2]} mm`;
  } else {
    inspDims.textContent = "";
  }
  inspCard.classList.add("visible");
}

canvas.addEventListener("pointerdown", (ev) => {
  if (isCapture) return;
  const rect = canvas.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const allMeshes = [];
  for (const entry of state.partNodes.values()) allMeshes.push(...entry.meshes);
  const hits = raycaster.intersectObjects(allMeshes, false);
  if (hits.length > 0) {
    selectPart(hits[0].object.userData.partId || null);
  } else {
    selectPart(null);
  }
});

// =====================================================================
// Load Assets & Initialize
// =====================================================================

async function init() {
  // Read manifest.json first so we never probe missing optional files (zero HTTP 404 console errors).
  const manifest = await fetchJsonOptional("./manifest.json");
  const fileSet = manifest && Array.isArray(manifest.files) ? new Set(manifest.files) : null;
  const hasFile = (name) => (fileSet ? fileSet.has(name) : true);

  const [partsDoc, mechDoc, camPath] = await Promise.all([
    hasFile("parts.json") ? fetchJsonOptional("./parts.json") : Promise.resolve(null),
    hasFile("mechanism.json") ? fetchJsonOptional("./mechanism.json") : Promise.resolve(null),
    hasFile("camera_path.json") ? fetchJsonOptional("./camera_path.json") : Promise.resolve(null),
  ]);
  state.partsDoc = partsDoc;
  state.mechDoc = mechDoc;
  state.cameraPath = camPath;

  const partInfoById = new Map();
  if (partsDoc?.parts) {
    for (const p of partsDoc.parts) partInfoById.set(p.id, p);
  }
  if (partsDoc?.title) {
    document.getElementById("scene-title").textContent = partsDoc.title;
    document.title = `${partsDoc.title} — v2s viewer`;
  }

  // Register tracks from mechanism.json
  if (mechDoc?.tracks && Array.isArray(mechDoc.tracks)) {
    for (const tr of mechDoc.tracks) {
      state.tracks.set(tr.id, tr);
    }
  }
  if (initialTrackParam && state.tracks.has(initialTrackParam)) {
    state.activeTrackId = initialTrackParam;
  } else if (mechDoc?.activeTrack && state.tracks.has(mechDoc.activeTrack)) {
    state.activeTrackId = mechDoc.activeTrack;
  } else if (state.tracks.size > 0) {
    state.activeTrackId = state.tracks.keys().next().value;
  }

  if (state.activeTrackId && state.tracks.has(state.activeTrackId)) {
    state.duration = Math.max(trackDuration(state.tracks.get(state.activeTrackId)), 0.1);
  } else if (camPath?.duration) {
    state.duration = camPath.duration;
  } else {
    state.duration = 10.0;
  }

  // Load scene.glb if present
  if (hasFile("scene.glb")) {
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync("./scene.glb");
    scene.add(gltf.scene);

    // Recover original unsanitized glTF node names (three.js GLTFLoader strips ':' via PropertyBinding.sanitizeNodeName)
    const gltfNodes = gltf.parser?.json?.nodes || [];
    const gltfAssoc = gltf.parser?.associations;
    const rawNodeName = (obj) => {
      const assoc = gltfAssoc ? gltfAssoc.get(obj) : null;
      if (assoc && typeof assoc.nodes === "number" && gltfNodes[assoc.nodes]?.name) {
        return gltfNodes[assoc.nodes].name;
      }
      return obj.name || "";
    };

    // Index joint:<id> and part:<id> nodes
    const jointSpecById = new Map();
    if (mechDoc?.joints) {
      for (const j of mechDoc.joints) jointSpecById.set(j.id, j);
    }

    gltf.scene.traverse((obj) => {
      const name = rawNodeName(obj);
      if (name.startsWith("joint:")) {
        const jid = name.slice("joint:".length);
        const spec = jointSpecById.get(jid) || { id: jid, kind: "revolute", axis: [0, 1, 0] };
        const axArr = spec.axis ?? (spec.axisA ? [spec.axisA[0], spec.axisA[2], -spec.axisA[1]] : [0, 1, 0]);
        const axisGltf = new THREE.Vector3(axArr[0], axArr[1], axArr[2]).normalize();
        state.jointNodes.set(jid, {
          node: obj,
          basePos: obj.position.clone(),
          baseQuat: obj.quaternion.clone(),
          spec,
          axisGltf,
        });
      }
      if (name.startsWith("part:")) {
        const pid = name.slice("part:".length);
        const info = partInfoById.get(pid) || null;
        const meshes = [];
        obj.traverse((child) => {
          if (child instanceof THREE.Mesh) {
            const origColor = child.material && "color" in child.material ? child.material.color : null;
            child.material = buildPartMaterial(info, origColor);
            child.castShadow = true;
            child.receiveShadow = true;
            child.userData.partId = pid;
            meshes.push(child);
          }
        });
        state.partNodes.set(pid, {
          node: obj,
          basePos: obj.position.clone(),
          baseQuat: obj.quaternion.clone(),
          info,
          meshes,
        });
      }
    });
  }

  // Optional context point cloud (points.ply)
  if (hasFile("points.ply")) {
    const plyLoader = new PLYLoader();
    const geom = await plyLoader.loadAsync("./points.ply");
    // World (+Z up) -> glTF (+Y up)
    geom.applyMatrix4(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
    const hasColor = Boolean(geom.getAttribute("color"));
    const mat = new THREE.PointsMaterial({
      size: 0.008,
      vertexColors: hasColor,
      color: hasColor ? 0xffffff : 0x8a8f99,
      opacity: 0.45,
      transparent: true,
    });
    scene.add(new THREE.Points(geom, mat));
  }

  // Build live XPBD simulation visuals if mechanism.json v2 has dynamic strands/bodies
  buildDynamicSimVisuals(mechDoc);

  fitStudioToScene();
  populateTrackButtons();

  const subtitleParts = [];
  if (state.partNodes.size > 0) subtitleParts.push(`${state.partNodes.size} parts`);
  if (state.jointNodes.size > 0) subtitleParts.push(`${state.jointNodes.size} joints`);
  if (state.tracks.size > 0) subtitleParts.push(`${state.tracks.size} tracks`);
  if (state.hasDynamicSim) subtitleParts.push("live XPBD");
  document.getElementById("scene-subtitle").textContent = subtitleParts.join(" · ") || "ready";

  // Initial deterministic render
  renderFrameAt(state.time);
  state.ready = true;
  /** @type {any} */ (window).__v2sReady = true;

  if (!isCapture) {
    let lastMs = performance.now();
    const tick = (now) => {
      requestAnimationFrame(tick);
      const dt = Math.min((now - lastMs) / 1000, 0.05);
      lastMs = now;
      if (state.playing) {
        let nextT = state.time + dt;
        if (nextT > state.duration) nextT = nextT % state.duration;
        renderFrameAt(nextT);
      } else {
        controls.update();
        renderer.render(scene, camera);
        updateLabels();
      }
    };
    requestAnimationFrame(tick);
  }
}

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderFrameAt(state.time);
});

/** Deterministic inspection & capture API */
/** @type {any} */ (window).__v2s = {
  seek(t, opts = {}) {
    if (opts.track !== undefined && opts.track !== state.activeTrackId) {
      state.activeTrackId = opts.track;
    }
    if (opts.reverse !== undefined) state.reverse = Boolean(opts.reverse);
    if (opts.labels !== undefined) state.showLabels = Boolean(opts.labels);
    if (opts.cameraPath !== undefined) state.useCameraPath = Boolean(opts.cameraPath);
    renderFrameAt(Number(t));
  },
  setTrack: setActiveTrack,
  getDuration() {
    return state.duration;
  },
  inspect() {
    const partsInJson = state.partsDoc?.parts ? state.partsDoc.parts.map((p) => p.id) : [];
    const partsInScene = Array.from(state.partNodes.keys());
    const sceneSet = new Set(partsInScene);
    const missingParts = partsInJson.filter((id) => !sceneSet.has(id));
    return {
      ready: state.ready,
      consoleErrors: [...consoleErrors],
      partsInJson,
      partsInScene,
      missingParts,
      jointsInScene: Array.from(state.jointNodes.keys()),
      trackIds: Array.from(state.tracks.keys()),
      duration: state.duration,
      hasDynamicSim: state.hasDynamicSim,
      time: state.time,
    };
  },
};

init().catch((err) => {
  consoleErrors.push(String(err?.stack || err));
  /** @type {any} */ (window).__v2sError = String(err?.stack || err);
  console.error(err);
});
