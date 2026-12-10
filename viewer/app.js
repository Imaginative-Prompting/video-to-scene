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
import { evaluateSequence, sequenceDuration } from "./sequence.js";
import { evaluateTrack, loadScene, trackDuration } from "./sim/src/index.js";

const consoleErrors = [];
window.addEventListener("error", (ev) => consoleErrors.push(String(ev.message || ev.error)));
window.addEventListener("unhandledrejection", (ev) => consoleErrors.push(String(ev.reason)));

const params = new URLSearchParams(window.location.search);
const isCapture = params.get("capture") === "1" || params.get("capture") === "true";
const initialTimeParam = params.has("t") ? Number(params.get("t")) : null;
const initialTrackParam = params.get("track");
const initialSequenceParam = params.get("sequence");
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

/** Deterministic 32-bit string hash (FNV-1a). */
function hashString(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

/** Deterministic 2D integer hash -> [0, 1). */
function hash2(ix, iy, seed) {
  let n = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041)) | 0;
  n = ((n ^ (n >>> 13)) * 1274126177) | 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

/** Smooth 2D value noise on a periodic tile of period (px, py). */
function periodicNoise2(x, y, px, py, seed) {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const u = fx * fx * (3 - 2 * fx);
  const v = fy * fy * (3 - 2 * fy);
  const ix0 = ((x0 % px) + px) % px;
  const iy0 = ((y0 % py) + py) % py;
  const ix1 = (ix0 + 1) % px;
  const iy1 = (iy0 + 1) % py;
  const a = hash2(ix0, iy0, seed);
  const b = hash2(ix1, iy0, seed);
  const c = hash2(ix0, iy1, seed);
  const d = hash2(ix1, iy1, seed);
  return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
}

/** Cache of deterministic procedural textures keyed by (kind, rgb, seed). */
const proceduralTexCache = new Map();

/**
 * Deterministic fine, low-contrast birch ply wood-grain CanvasTexture (512x512 sRGB, zero Math.random).
 * @param {[number,number,number]} rgb
 * @param {number} seed
 */
function getBirchGrainTexture(rgb, seed) {
  const key = `birch512:${rgb[0]},${rgb[1]},${rgb[2]}:${seed & 7}`;
  if (proceduralTexCache.has(key)) return proceduralTexCache.get(key);

  const size = 512;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(size, size);
  const data = img.data;
  const s = (seed & 7) + 17;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const v = y / size;
      // Fine elongated birch pores & subtle organic cathedrals (low contrast +-3.2%, no broad stripes)
      const warp = periodicNoise2(u * 4, v * 8, 4, 8, s) * 0.18;
      const fineFibers = periodicNoise2(u * 10, v * 96, 10, 96, s + 31) - 0.5;
      const microPores = periodicNoise2(u * 24, v * 160, 24, 160, s + 59) - 0.5;
      const softWave = Math.sin((v * 22 + warp * 2.5) * Math.PI * 2) * 0.5;
      const broadMottle = periodicNoise2(u * 3, v * 6, 3, 6, s + 97) - 0.5;
      const delta = fineFibers * 0.036 + microPores * 0.022 + softWave * 0.016 + broadMottle * 0.020;
      const mulR = 1 + delta * 1.04;
      const mulG = 1 + delta * 1.0;
      const mulB = 1 + delta * 0.90;
      const idx = (y * size + x) * 4;
      data[idx] = Math.max(0, Math.min(255, Math.round(rgb[0] * mulR)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round(rgb[1] * mulG)));
      data[idx + 2] = Math.max(0, Math.min(255, Math.round(rgb[2] * mulB)));
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  proceduralTexCache.set(key, tex);
  return tex;
}

/**
 * Deterministic opaque brushed stainless-steel CanvasTexture (fine lathe/brushed lines).
 * @param {[number,number,number]} rgb
 */
function getBrushedSteelTexture(rgb) {
  const key = `steel:${rgb[0]},${rgb[1]},${rgb[2]}`;
  if (proceduralTexCache.has(key)) return proceduralTexCache.get(key);

  const size = 256;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(size, size);
  const data = img.data;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      // Subtle radial/brushed micro-striations so machined steel caps read solid & metallic, never glassy
      const brush = periodicNoise2(u * 4, v * 96, 4, 96, 211) - 0.5;
      const micro = periodicNoise2(u * 24, v * 24, 24, 24, 239) - 0.5;
      const mul = 0.86 + brush * 0.08 + micro * 0.03;
      const idx = (y * size + x) * 4;
      data[idx] = Math.max(0, Math.min(255, Math.round(rgb[0] * mul)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round(rgb[1] * mul)));
      data[idx + 2] = Math.max(0, Math.min(255, Math.round(rgb[2] * mul)));
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  proceduralTexCache.set(key, tex);
  return tex;
}

/**
 * Deterministic subtle laser-cut ply side-edge texture (layered ply striations + gentle char variation).
 * @param {[number,number,number]} rgb
 */
function getLaserEdgeTexture(rgb) {
  const key = `edge:${rgb[0]},${rgb[1]},${rgb[2]}`;
  if (proceduralTexCache.has(key)) return proceduralTexCache.get(key);

  const size = 128;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(size, size);
  const data = img.data;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    const plyBand = Math.sin(v * Math.PI * 6) * 0.06;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const n = periodicNoise2(u * 16, v * 16, 16, 16, 101) - 0.5;
      const mul = 1 + plyBand + n * 0.08;
      const idx = (y * size + x) * 4;
      data[idx] = Math.max(0, Math.min(255, Math.round(rgb[0] * mul)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round(rgb[1] * mul)));
      data[idx + 2] = Math.max(0, Math.min(255, Math.round(rgb[2] * mul)));
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  proceduralTexCache.set(key, tex);
  return tex;
}

/**
 * Classify material kind from explicit `partInfo.material`, color, and part label.
 * @param {any} partInfo
 * @param {[number,number,number] | null} rgb
 */
function classifyMaterialKind(partInfo, rgb) {
  if (typeof partInfo?.material === "string" && partInfo.material.trim()) {
    return partInfo.material.trim().toLowerCase();
  }
  const label = `${partInfo?.id ?? ""} ${partInfo?.name ?? ""} ${partInfo?.how ?? ""}`.toLowerCase();
  if (/\b(acrylic|glass|clear|window)\b/.test(label)) return "acrylic";
  if (/\b(pin|rivet|steel|bolt|screw|metal|iron|chain)\b/.test(label)) return "steel";
  if (rgb && rgb[0] < 55 && rgb[1] < 55 && rgb[2] < 55 && Math.max(...rgb) - Math.min(...rgb) < 18) {
    return "matte_black";
  }
  if (/\b(ply|birch|maze|check|spacer)\b/.test(label)) return "birch_ply";
  if (/\b(frame|paint|shackle|maroon|red|disc|putter)\b/.test(label)) return "painted_wood";
  if (/\b(wood|timber|beam|spoke|wheel|vane|plank|sail)\b/.test(label)) return "wood";
  if (rgb && rgb[0] > 140 && rgb[1] > 115 && rgb[0] >= rgb[1] && rgb[1] >= rgb[2]) {
    return "birch_ply";
  }
  return "default";
}

/**
 * Derive studio PBR material(s) from part metadata & footage-sampled sRGB color.
 * @param {any} partInfo
 * @param {THREE.Color | null} fallbackColor
 */
function buildPartMaterials(partInfo, fallbackColor) {
  /** @type {[number,number,number] | null} */
  let rgb = Array.isArray(partInfo?.color) && partInfo.color.length >= 3
    ? [Number(partInfo.color[0]), Number(partInfo.color[1]), Number(partInfo.color[2])]
    : null;

  const col = new THREE.Color();
  if (rgb) {
    col.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
  } else if (fallbackColor) {
    col.copy(fallbackColor);
    const s = fallbackColor.clone();
    rgb = [Math.round(s.r * 255), Math.round(s.g * 255), Math.round(s.b * 255)];
  } else {
    rgb = [194, 188, 178];
    col.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
  }

  const kind = classifyMaterialKind(partInfo, rgb);
  const seed = hashString(String(partInfo?.id || partInfo?.name || "part"));

  let roughness = 0.78;
  let metalness = 0.0;
  let envMapIntensity = 0.0;
  let specularIntensity = 0.16;
  let map = null;
  let transparent = false;
  let opacity = typeof partInfo?.opacity === "number" ? partInfo.opacity : 1.0;

  if (kind === "steel" || kind === "metal") {
    roughness = 0.36;
    metalness = 0.84;
    envMapIntensity = 0.58;
    specularIntensity = 1.0;
    map = getBrushedSteelTexture(rgb);
    col.setRGB(1, 1, 1);
  } else if (kind === "matte_black") {
    roughness = 0.94;
    metalness = 0.0;
    envMapIntensity = 0.0;
    specularIntensity = 0.05;
  } else if (kind === "birch_ply" || kind === "wood") {
    roughness = 0.84;
    metalness = 0.0;
    envMapIntensity = 0.0;
    specularIntensity = 0.10;
    map = getBirchGrainTexture(rgb, seed);
    col.setRGB(1, 1, 1);
  } else if (kind === "painted_wood") {
    roughness = 0.72;
    metalness = 0.0;
    envMapIntensity = 0.0;
    specularIntensity = 0.14;
  } else if (kind === "acrylic") {
    roughness = 0.12;
    metalness = 0.0;
    envMapIntensity = 0.95;
    specularIntensity = 1.0;
    if (typeof partInfo?.opacity !== "number") opacity = 0.88;
    transparent = opacity < 0.99;
  }

  if (typeof partInfo?.roughness === "number") roughness = partInfo.roughness;
  if (typeof partInfo?.metalness === "number") metalness = partInfo.metalness;
  if (opacity < 0.99) transparent = true;

  const faceMat = new THREE.MeshPhysicalMaterial({
    color: col,
    map,
    roughness,
    metalness,
    envMap: (kind === "steel" || kind === "metal" || kind === "acrylic") ? envTex : null,
    envMapIntensity,
    specularIntensity,
    transparent,
    opacity,
    vertexColors: true,
  });

  let edgeMat = null;
  if (Array.isArray(partInfo?.edge_color) && partInfo.edge_color.length >= 3) {
    const ec = /** @type {[number,number,number]} */ ([
      Number(partInfo.edge_color[0]),
      Number(partInfo.edge_color[1]),
      Number(partInfo.edge_color[2]),
    ]);
    edgeMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(1, 1, 1),
      map: getLaserEdgeTexture(ec),
      roughness: 0.88,
      metalness: 0.0,
      envMapIntensity: 0.0,
      specularIntensity: 0.08,
      vertexColors: true,
    });
  } else if (kind === "birch_ply" || kind === "painted_wood") {
    const ec = /** @type {[number,number,number]} */ (
      kind === "birch_ply"
        ? [Math.round(rgb[0] * 0.50), Math.round(rgb[1] * 0.36), Math.round(rgb[2] * 0.28)]
        : [Math.round(rgb[0] * 0.62), Math.round(rgb[1] * 0.48), Math.round(rgb[2] * 0.42)]
    );
    edgeMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(1, 1, 1),
      map: getLaserEdgeTexture(ec),
      roughness: 0.88,
      metalness: 0.0,
      envMapIntensity: 0.0,
      specularIntensity: 0.08,
      vertexColors: true,
    });
  }

  return { faceMat, edgeMat, kind };
}

/**
 * Prepare geometry for deterministic planar UVs (when missing) and split flat laser-cut ply
 * triangles into face group (0: |ny| >= 0.55) vs side-edge group (1: |ny| < 0.55).
 * @param {THREE.Mesh} mesh
 * @param {THREE.MeshStandardMaterial} faceMat
 * @param {THREE.MeshStandardMaterial | null} edgeMat
 * @param {boolean} forceEdgeSplit
 */
function configureMeshMaterialsAndUVs(mesh, faceMat, edgeMat, forceEdgeSplit) {
  let geom = mesh.geometry;
  if (!geom || !geom.getAttribute("position")) {
    mesh.material = faceMat;
    return;
  }
  geom.computeBoundingBox();
  const bb = geom.boundingBox;
  const sx = bb.max.x - bb.min.x;
  const sy = bb.max.y - bb.min.y;
  const sz = bb.max.z - bb.min.z;
  const maxHoriz = Math.max(sx, sz, 1e-4);
  const isFlatPly = sy > 1e-5 && sy < maxHoriz * 0.28;
  const doEdgeSplit = Boolean(edgeMat && (forceEdgeSplit || isFlatPly));

  if (doEdgeSplit) {
    if (geom.index) geom = geom.toNonIndexed();
    geom.computeVertexNormals();
    const pos = geom.getAttribute("position");
    const nrm = geom.getAttribute("normal");
    const triCount = Math.floor(pos.count / 3);
    const faceIdx = [];
    const edgeIdx = [];
    const vA = new THREE.Vector3();
    const vB = new THREE.Vector3();
    const vC = new THREE.Vector3();
    const e1 = new THREE.Vector3();
    const e2 = new THREE.Vector3();
    const fn = new THREE.Vector3();

    for (let t = 0; t < triCount; t++) {
      const i0 = t * 3;
      vA.fromBufferAttribute(pos, i0);
      vB.fromBufferAttribute(pos, i0 + 1);
      vC.fromBufferAttribute(pos, i0 + 2);
      e1.subVectors(vB, vA);
      e2.subVectors(vC, vA);
      fn.crossVectors(e1, e2);
      const len = fn.length();
      const ny = len > 1e-12 ? Math.abs(fn.y / len) : Math.abs(nrm.getY(i0));
      if (ny >= 0.55) faceIdx.push(t);
      else edgeIdx.push(t);
    }

    if (faceIdx.length > 0 && edgeIdx.length > 0) {
      const totalV = (faceIdx.length + edgeIdx.length) * 3;
      const newPos = new Float32Array(totalV * 3);
      const newNrm = new Float32Array(totalV * 3);
      const newUv = new Float32Array(totalV * 2);
      const grainScale = Math.max(maxHoriz * 0.48, 0.03);
      const edgeScale = Math.max(sy, 0.002);
      let outV = 0;

      const copyTri = (t, isEdge) => {
        for (let k = 0; k < 3; k++) {
          const si = t * 3 + k;
          const px = pos.getX(si), py = pos.getY(si), pz = pos.getZ(si);
          newPos[outV * 3] = px;
          newPos[outV * 3 + 1] = py;
          newPos[outV * 3 + 2] = pz;
          newNrm[outV * 3] = nrm.getX(si);
          newNrm[outV * 3 + 1] = nrm.getY(si);
          newNrm[outV * 3 + 2] = nrm.getZ(si);
          if (isEdge) {
            newUv[outV * 2] = (px + pz) / (edgeScale * 4);
            newUv[outV * 2 + 1] = (py - bb.min.y) / edgeScale;
          } else {
            newUv[outV * 2] = (px - bb.min.x) / grainScale;
            newUv[outV * 2 + 1] = (pz - bb.min.z) / grainScale;
          }
          outV++;
        }
      };

      for (const t of faceIdx) copyTri(t, false);
      const edgeStart = outV;
      for (const t of edgeIdx) copyTri(t, true);

      const splitGeom = new THREE.BufferGeometry();
      splitGeom.setAttribute("position", new THREE.BufferAttribute(newPos, 3));
      splitGeom.setAttribute("normal", new THREE.BufferAttribute(newNrm, 3));
      splitGeom.setAttribute("uv", new THREE.BufferAttribute(newUv, 2));
      splitGeom.clearGroups();
      splitGeom.addGroup(0, edgeStart, 0);
      splitGeom.addGroup(edgeStart, outV - edgeStart, 1);
      mesh.geometry = splitGeom;
      mesh.material = [faceMat, edgeMat];
      return;
    }
  }

  if (!geom.getAttribute("uv")) {
    const pos = geom.getAttribute("position");
    const uvs = new Float32Array(pos.count * 2);
    const scale = Math.max(maxHoriz * 0.48, 0.03);
    for (let i = 0; i < pos.count; i++) {
      uvs[i * 2] = (pos.getX(i) - bb.min.x) / scale;
      uvs[i * 2 + 1] = (pos.getZ(i) - bb.min.z) / scale;
    }
    geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  }
  mesh.geometry = geom;
  mesh.material = faceMat;
}

/**
 * Deterministic per-vertex Ambient Occlusion baked at load time (ground contact + inter-ply
 * stacking occlusion + interior slot/hole cavity shading). Purely analytical, 100% bit-exact.
 * @param {number} groundY
 * @param {number} modelRadius
 */
function bakeDeterministicAO(groundY, modelRadius) {
  scene.updateMatrixWorld(true);
  const partBoxes = [];
  for (const [pid, entry] of state.partNodes.entries()) {
    const b = new THREE.Box3().setFromObject(entry.node);
    if (!b.isEmpty()) partBoxes.push({ pid, box: b });
  }
  const margin = modelRadius * 0.015;
  const stackDecay = Math.max(modelRadius * 0.075, 0.004);
  const groundDecay = Math.max(modelRadius * 0.055, 0.003);
  const vW = new THREE.Vector3();
  const nW = new THREE.Vector3();
  const normMat = new THREE.Matrix3();

  for (const [pid, entry] of state.partNodes.entries()) {
    const selfBox = new THREE.Box3().setFromObject(entry.node);
    const selfCx = 0.5 * (selfBox.min.x + selfBox.max.x);
    const selfCz = 0.5 * (selfBox.min.z + selfBox.max.z);

    for (const mesh of entry.meshes) {
      const geom = mesh.geometry;
      const pos = geom.getAttribute("position");
      if (!pos) continue;
      if (!geom.getAttribute("normal")) geom.computeVertexNormals();
      const nrm = geom.getAttribute("normal");
      normMat.getNormalMatrix(mesh.matrixWorld);

      const colors = new Float32Array(pos.count * 3);
      for (let i = 0; i < pos.count; i++) {
        vW.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
        nW.fromBufferAttribute(nrm, i).applyMatrix3(normMat).normalize();

        let ao = 1.0;

        // 1. Ground-plane contact occlusion
        const dyGround = Math.max(0, vW.y - groundY);
        const downFactor = Math.max(0, Math.min(1, 0.65 - nW.y * 0.65));
        ao *= 1.0 - 0.34 * downFactor * Math.exp(-dyGround / groundDecay);

        // 2. Smooth inter-part stacking crevice AO (smoothly fades near AABB edges so flat faces never show boxy steps)
        let stackOcc = 0.0;
        for (const other of partBoxes) {
          if (other.pid === pid) continue;
          const ob = other.box;
          const dOutX = Math.max(ob.min.x - vW.x, vW.x - ob.max.x, 0);
          const dOutZ = Math.max(ob.min.z - vW.z, vW.z - ob.max.z, 0);
          const dOutXZ = Math.hypot(dOutX, dOutZ);
          const xzWeight = Math.exp(-dOutXZ / Math.max(margin * 2.5, 0.002));
          if (xzWeight < 0.02) continue;
          const gapAbove = ob.min.y - vW.y;
          if (gapAbove >= -0.001 && gapAbove < stackDecay * 4.0) {
            const upWeight = 0.4 + 0.6 * Math.max(0, nW.y);
            stackOcc = Math.max(stackOcc, 0.14 * xzWeight * upWeight * Math.exp(-Math.max(gapAbove, 0) / stackDecay));
          }
          const gapBelow = vW.y - ob.max.y;
          if (gapBelow >= -0.001 && gapBelow < stackDecay * 3.0) {
            const dnWeight = 0.4 + 0.6 * Math.max(0, -nW.y);
            stackOcc = Math.max(stackOcc, 0.12 * xzWeight * dnWeight * Math.exp(-Math.max(gapBelow, 0) / stackDecay));
          }
        }
        ao *= 1.0 - stackOcc;

        // 3. Interior cutout / cavity micro-occlusion
        if (Math.abs(nW.y) < 0.5) {
          const toCenterX = selfCx - vW.x;
          const toCenterZ = selfCz - vW.z;
          const cLen = Math.hypot(toCenterX, toCenterZ);
          if (cLen > 1e-5) {
            const inward = (nW.x * toCenterX + nW.z * toCenterZ) / cLen;
            if (inward > 0.15) {
              ao *= 1.0 - 0.14 * inward;
            }
          }
        }

        ao = Math.max(0.46, Math.min(1.0, ao));
        colors[i * 3] = ao;
        colors[i * 3 + 1] = ao;
        colors[i * 3 + 2] = ao;
      }
      geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    }
  }
}

// =====================================================================
// Renderer & Seamless Studio Cyclorama Setup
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
// AgX tone mapping with calibrated D65 studio lights & controlled environmentIntensity (preserves cool maroon hue without orange shift)
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = 0.98;
renderer.shadowMap.enabled = true;
// PCFSoftShadowMap avoids VSM light-bleeding artifacts between closely stacked plies
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const STUDIO_BG = 0xebe7df;
const scene = new THREE.Scene();
scene.background = new THREE.Color(STUDIO_BG);

const pmrem = new THREE.PMREMGenerator(renderer);
const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environment = envTex;
scene.environmentIntensity = 0.18;
pmrem.dispose();

const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 0.002, 500);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

// Neutral D65 studio lighting: wide softbox SpotLight key (gentle spatial falloff across flat faces) +
// soft overhead stacking shadow + balanced hemisphere + fill + rim
const hemiLight = new THREE.HemisphereLight(0xfcfcfc, 0xdddad4, 0.92);
scene.add(hemiLight);

const keyLight = new THREE.SpotLight(0xffffff, 2.6, 0, Math.PI / 3, 0.95, 1.15);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(4096, 4096);
keyLight.shadow.bias = -0.00012;
keyLight.shadow.normalBias = 0.0004;
keyLight.shadow.radius = 3.0;
scene.add(keyLight);
scene.add(keyLight.target);

// Soft overhead softbox light: casts grounding shadow directly underneath + dark shadows between stacked plies
const overheadLight = new THREE.DirectionalLight(0xfcfcfc, 0.34);
overheadLight.castShadow = true;
overheadLight.shadow.mapSize.set(2048, 2048);
overheadLight.shadow.bias = -0.00018;
overheadLight.shadow.normalBias = 0.0004;
overheadLight.shadow.radius = 4.0;
scene.add(overheadLight);
scene.add(overheadLight.target);

const fillLight = new THREE.DirectionalLight(0xf4f7fc, 0.78);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xffffff, 0.36);
scene.add(rimLight);

// Seamless cyclorama shadow catcher (exact background match everywhere outside contact shadow -> zero horizon line)
const groundMat = new THREE.ShadowMaterial({ opacity: 0.36 });
const groundMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), groundMat);
groundMesh.rotation.x = -Math.PI / 2;
groundMesh.receiveShadow = true;
scene.add(groundMesh);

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
  activeSequenceId: null,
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
  /** @type {Map<string, any>} */
  sequences: new Map(),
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
    const mat = buildPartMaterials({ id, name: id, color: shape.kind === "disc" ? [230, 110, 40] : [180, 185, 195] }, null).faceMat;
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
    entry.node.scale.copy(entry.baseScale);
    entry.node.visible = !entry.info?.hidden_by_default;
  }
}

function getTrackDurationById(trackId) {
  const tr = state.tracks.get(trackId);
  return tr ? trackDuration(tr) : 0;
}

function applyTrackPose(tr, localTime, reverseFlag) {
  const sample = evaluateTrack(tr, localTime, { reverse: reverseFlag });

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
    if (pose.scale) {
      // World Z-up [sx, sy, sz] -> glTF Y-up [sx, sz, sy] unless marked gltf
      const isZero = Math.abs(pose.scale[0]) < 1e-6 || Math.abs(pose.scale[1]) < 1e-6 || Math.abs(pose.scale[2]) < 1e-6;
      p.node.visible = !isZero;
      if (!isZero) {
        if (tr.frame === "gltf") {
          p.node.scale.set(p.baseScale.x * pose.scale[0], p.baseScale.y * pose.scale[1], p.baseScale.z * pose.scale[2]);
        } else {
          p.node.scale.set(p.baseScale.x * pose.scale[0], p.baseScale.y * pose.scale[2], p.baseScale.z * pose.scale[1]);
        }
      }
    }
  }
}

function applyMechanismAt(t) {
  resetAllNodesToRest();

  // 1. Named sequence timeline (if active)
  if (state.activeSequenceId && state.sequences.has(state.activeSequenceId)) {
    const seq = state.sequences.get(state.activeSequenceId);
    const dur = Math.max(sequenceDuration(seq), 1e-6);
    const tEff = state.reverse ? dur - Math.max(0, Math.min(dur, t)) : t;
    const ev = evaluateSequence(seq, getTrackDurationById, tEff);
    if (ev.trackId && state.tracks.has(ev.trackId)) {
      applyTrackPose(state.tracks.get(ev.trackId), ev.localTime, false);
    }
  } else if (state.activeTrackId && state.tracks.has(state.activeTrackId)) {
    // 2. Single keyframed track (if active)
    const tr = state.tracks.get(state.activeTrackId);
    applyTrackPose(tr, t, state.reverse);
  } else {
    // 3. Constant-RPM joints (mechanism.json v1, e.g. De Kat winding wheel)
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

  // 4. Live XPBD dynamic sim
  if (state.hasDynamicSim) {
    advanceDynamicSimTo(t);
  }
}

function applyCameraAt(t) {
  if (!state.useCameraPath) return;
  let pose = null;
  if (state.activeSequenceId && state.sequences.has(state.activeSequenceId)) {
    const seq = state.sequences.get(state.activeSequenceId);
    const dur = Math.max(sequenceDuration(seq), 1e-6);
    const tEff = state.reverse ? dur - Math.max(0, Math.min(dur, t)) : t;
    const ev = evaluateSequence(seq, getTrackDurationById, tEff);
    pose = ev.camera;
  }
  if (!pose && state.cameraPath) {
    pose = evaluateCameraPath(state.cameraPath, t);
  }
  if (!pose) return;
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

// Clean timed on-screen callout annotations driven by sequence.json `annotations` array
const _annoLayer = document.createElement("div");
_annoLayer.id = "annotations-layer";
_annoLayer.style.cssText = "position:fixed;inset:0;pointer-events:none;z-index:8;overflow:hidden;";
const _annoCanvas = document.createElement("canvas");
_annoCanvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;";
_annoLayer.appendChild(_annoCanvas);
const _annoBoxWrap = document.createElement("div");
_annoBoxWrap.style.cssText = "position:absolute;inset:0;";
_annoLayer.appendChild(_annoBoxWrap);
document.body.appendChild(_annoLayer);
const _annoProj = new THREE.Vector3();
const _annoBox = new THREE.Box3();

function updateAnnotations(t) {
  _annoBoxWrap.innerHTML = "";
  const w = window.innerWidth;
  const h = window.innerHeight;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (_annoCanvas.width !== Math.round(w * dpr) || _annoCanvas.height !== Math.round(h * dpr)) {
    _annoCanvas.width = Math.round(w * dpr);
    _annoCanvas.height = Math.round(h * dpr);
  }
  const ctx = _annoCanvas.getContext("2d");
  if (ctx) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
  }
  if (_idPassBackup || _shadowPassBackup) {
    _annoLayer.style.display = "none";
    return;
  }
  const seq = state.activeSequenceId ? state.sequences.get(state.activeSequenceId) : null;
  const annos = seq && Array.isArray(seq.annotations) ? seq.annotations : null;
  if (!annos || annos.length === 0) {
    _annoLayer.style.display = "none";
    return;
  }
  const dur = Math.max(sequenceDuration(seq), 1e-6);
  const tEff = state.reverse ? dur - Math.max(0, Math.min(dur, t)) : t;
  const uiScale = Math.max(1, h / 1080);
  let anyVisible = false;

  for (const a of annos) {
    const t0 = Number(a.start ?? 0);
    const t1 = Number(a.end ?? dur);
    const fade = Math.max(0.01, Number(a.fade ?? 0.35));
    if (tEff < t0 || tEff > t1) continue;
    let alpha = 1.0;
    if (tEff - t0 < fade) alpha = (tEff - t0) / fade;
    else if (t1 - tEff < fade) alpha = (t1 - tEff) / fade;
    alpha = alpha * alpha * (3 - 2 * alpha);
    if (alpha <= 0.01) continue;

    const targets = Array.isArray(a.targets) ? a.targets : (a.target ? [a.target] : []);
    const anchors = [];
    for (const pid of targets) {
      const entry = state.partNodes.get(pid);
      if (!entry) continue;
      _annoBox.setFromObject(entry.node);
      if (_annoBox.isEmpty()) continue;
      _annoBox.getCenter(_annoProj);
      if (Array.isArray(a.anchorOffset)) {
        _annoProj.x += Number(a.anchorOffset[0] || 0);
        _annoProj.y += Number(a.anchorOffset[1] || 0);
        _annoProj.z += Number(a.anchorOffset[2] || 0);
      }
      _annoProj.project(camera);
      if (_annoProj.z > 1) continue;
      anchors.push([(_annoProj.x * 0.5 + 0.5) * w, (-_annoProj.y * 0.5 + 0.5) * h]);
    }
    if (anchors.length === 0) continue;
    anyVisible = true;

    const mx = anchors.reduce((s, p) => s + p[0], 0) / anchors.length;
    const my = anchors.reduce((s, p) => s + p[1], 0) / anchors.length;
    const lx = Array.isArray(a.screenPos) ? Number(a.screenPos[0]) * w : mx + Number(a.offsetPx?.[0] ?? 180) * uiScale;
    const ly = Array.isArray(a.screenPos) ? Number(a.screenPos[1]) * h : my + Number(a.offsetPx?.[1] ?? 0) * uiScale;
    const onRight = lx >= mx;

    const pill = document.createElement("div");
    pill.style.cssText = [
      "position:absolute",
      `left:${lx.toFixed(1)}px`,
      `top:${ly.toFixed(1)}px`,
      `transform:translate(${onRight ? "0%" : "-100%"}, -50%)`,
      `opacity:${alpha.toFixed(3)}`,
      `padding:${(10 * uiScale).toFixed(1)}px ${(18 * uiScale).toFixed(1)}px`,
      `border-radius:${(7 * uiScale).toFixed(1)}px`,
      "background:rgba(28,24,22,0.86)",
      "color:#f6f2eb",
      "font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','Helvetica Neue',sans-serif",
      `font-size:${(18 * uiScale).toFixed(1)}px`,
      "font-weight:500",
      "letter-spacing:0.015em",
      "white-space:nowrap",
      `border:${(1 * uiScale).toFixed(1)}px solid rgba(255,255,255,0.18)`,
      "box-shadow:0 4px 18px rgba(0,0,0,0.18)",
    ].join(";");
    if (a.subtext) {
      const mainSpan = document.createElement("span");
      mainSpan.textContent = String(a.text || "");
      const subSpan = document.createElement("span");
      subSpan.textContent = "  ·  " + String(a.subtext);
      subSpan.style.cssText = "opacity:0.78;font-weight:400;";
      pill.appendChild(mainSpan);
      pill.appendChild(subSpan);
    } else {
      pill.textContent = String(a.text || "");
    }
    _annoBoxWrap.appendChild(pill);

    if (ctx) {
      const kneeX = onRight ? lx - 18 * uiScale : lx + 18 * uiScale;
      for (const [ax, ay] of anchors) {
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(kneeX, ly);
        ctx.lineTo(lx, ly);
        ctx.strokeStyle = `rgba(246,242,235,${(0.50 * alpha).toFixed(3)})`;
        ctx.lineWidth = 3.2 * uiScale;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(kneeX, ly);
        ctx.lineTo(lx, ly);
        ctx.strokeStyle = `rgba(38,32,28,${(0.84 * alpha).toFixed(3)})`;
        ctx.lineWidth = 1.6 * uiScale;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(ax, ay, 3.8 * uiScale, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(42,36,32,${(0.94 * alpha).toFixed(3)})`;
        ctx.fill();
        ctx.strokeStyle = `rgba(246,242,235,${(0.92 * alpha).toFixed(3)})`;
        ctx.lineWidth = 1.4 * uiScale;
        ctx.stroke();
      }
    }
  }
  _annoLayer.style.display = anyVisible ? "block" : "none";
}

function renderFrameAt(t) {
  state.time = t;
  applyMechanismAt(t);
  scene.updateMatrixWorld(true);
  applyCameraAt(t);
  renderer.render(scene, camera);
  updateLabels();
  updateAnnotations(t);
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

  // Sample assembled rest pose AND keyframe poses of active sequence/track so neither ground nor shadow frustum clips moving parts
  const savedSeq = state.activeSequenceId;
  const savedTrack = state.activeTrackId;
  const savedRev = state.reverse;
  resetAllNodesToRest();
  expandCurrent();
  if (savedSeq && state.sequences.has(savedSeq)) {
    const seq = state.sequences.get(savedSeq);
    const dur = sequenceDuration(seq);
    for (let i = 0; i <= 16; i++) {
      applyMechanismAt((i / 16) * dur);
      expandCurrent();
    }
  } else if (savedTrack && state.tracks.has(savedTrack)) {
    const tr = state.tracks.get(savedTrack);
    const dur = trackDuration(tr);
    for (const frac of [0, 0.25, 0.5, 0.75, 1.0]) {
      applyMechanismAt(frac * dur);
      expandCurrent();
    }
  }
  state.activeSequenceId = savedSeq;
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

  // Place seamless cyclorama shadow catcher right under the model's lowest point
  const groundY = box.min.y - r * 0.002;
  groundMesh.position.set(sphere.center.x, groundY, sphere.center.z);
  groundMesh.scale.set(r * 24, r * 24, 1);

  // Bake deterministic inter-ply, contact, and cavity AO at assembled rest pose
  if (state.partNodes.size > 0) {
    bakeDeterministicAO(groundY, r);
  }

  // Fit softbox SpotLight key (with gentle spatial falloff across wide flat faces) + overhead shadow camera
  const shadowSpan = r * 1.45;
  const scaledNormalBias = Math.max(r * 0.0022, 0.0001);

  const keyDist = r * 3.1;
  keyLight.position.set(sphere.center.x + r * 1.95, sphere.center.y + r * 2.35, sphere.center.z + r * 1.55);
  keyLight.target.position.copy(sphere.center);
  // Scale SpotLight intensity for distance^decay so lit-face irradiance stays scale-invariant across 5 cm locks and 1 m wheels
  keyLight.intensity = 2.55 * Math.pow(keyDist, keyLight.decay);
  keyLight.distance = r * 14;
  keyLight.shadow.normalBias = scaledNormalBias;
  keyLight.shadow.camera.near = r * 0.4;
  keyLight.shadow.camera.far = r * 10;
  keyLight.shadow.camera.fov = 58;
  keyLight.shadow.camera.updateProjectionMatrix();

  overheadLight.position.set(sphere.center.x + r * 0.15, sphere.center.y + r * 3.8, sphere.center.z + r * 0.25);
  overheadLight.target.position.copy(sphere.center);
  overheadLight.shadow.normalBias = scaledNormalBias;
  overheadLight.shadow.camera.left = -shadowSpan;
  overheadLight.shadow.camera.right = shadowSpan;
  overheadLight.shadow.camera.top = shadowSpan;
  overheadLight.shadow.camera.bottom = -shadowSpan;
  overheadLight.shadow.camera.near = r * 0.3;
  overheadLight.shadow.camera.far = r * 10;
  overheadLight.shadow.camera.updateProjectionMatrix();

  fillLight.position.set(sphere.center.x - r * 2.8, sphere.center.y + r * 1.4, sphere.center.z + r * 1.8);
  rimLight.position.set(sphere.center.x - r * 1.0, sphere.center.y + r * 2.2, sphere.center.z - r * 3.0);

  camera.near = Math.max(r * 0.005, 0.001);
  camera.far = Math.max(r * 60, 50);
  camera.updateProjectionMatrix();

  const boxSizeVec = new THREE.Vector3();
  box.getSize(boxSizeVec);
  const boxCenterVec = new THREE.Vector3();
  box.getCenter(boxCenterVec);

  if (!state.cameraPath) {
    state.cameraPath = buildDefaultCameraPath(
      [boxCenterVec.x, boxCenterVec.y, boxCenterVec.z],
      r,
      state.duration,
      [boxSizeVec.x, boxSizeVec.y, boxSizeVec.z],
      camera.aspect
    );
  }
  let initCam = null;
  if (state.activeSequenceId && state.sequences.has(state.activeSequenceId)) {
    const ev = evaluateSequence(state.sequences.get(state.activeSequenceId), getTrackDurationById, state.time);
    initCam = ev.camera;
  }
  if (!initCam) {
    initCam = evaluateCameraPath(state.cameraPath, state.time);
  }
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

function syncTrackButtons() {
  for (const btn of trackListEl.querySelectorAll("button")) {
    const isSeq = Boolean(btn.dataset.sequenceId);
    const active = isSeq
      ? btn.dataset.sequenceId === (state.activeSequenceId ?? "")
      : !state.activeSequenceId && btn.dataset.trackId === (state.activeTrackId ?? "");
    btn.classList.toggle("active", active);
  }
}

function setActiveSequence(seqId, opts = {}) {
  state.activeSequenceId = seqId;
  state.activeTrackId = null;
  if (opts.reverse !== undefined) state.reverse = Boolean(opts.reverse);
  const seq = seqId ? state.sequences.get(seqId) : null;
  if (seq) {
    state.duration = Math.max(sequenceDuration(seq), 0.1);
  }
  syncTrackButtons();
  renderFrameAt(opts.t ?? 0);
}

function setActiveTrack(trackId, opts = {}) {
  state.activeSequenceId = null;
  state.activeTrackId = trackId;
  if (opts.reverse !== undefined) state.reverse = Boolean(opts.reverse);
  const tr = trackId ? state.tracks.get(trackId) : null;
  if (tr) {
    state.duration = Math.max(trackDuration(tr), 0.1);
  }
  syncTrackButtons();
  renderFrameAt(opts.t ?? 0);
}

function populateTrackButtons() {
  trackListEl.innerHTML = "";
  for (const [sid, seq] of state.sequences.entries()) {
    const b = document.createElement("button");
    b.textContent = seq.name || sid.replace(/_/g, " ");
    b.dataset.sequenceId = sid;
    b.addEventListener("click", () => setActiveSequence(sid, { t: 0 }));
    trackListEl.appendChild(b);
  }
  for (const [tid] of state.tracks.entries()) {
    const b = document.createElement("button");
    b.textContent = tid.replace(/_/g, " ");
    b.dataset.trackId = tid;
    b.addEventListener("click", () => setActiveTrack(tid, { t: 0 }));
    trackListEl.appendChild(b);
  }
  syncTrackButtons();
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
  const setEmissive = (mesh, hex) => {
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const mat of mats) {
      if (mat && "emissive" in mat) mat.emissive.setHex(hex);
    }
  };
  // Clear previous highlight
  if (state.selectedPartId && state.partNodes.has(state.selectedPartId)) {
    for (const m of state.partNodes.get(state.selectedPartId).meshes) setEmissive(m, 0x000000);
  }
  state.selectedPartId = partId;
  if (!partId || !state.partNodes.has(partId)) {
    inspCard.classList.remove("visible");
    return;
  }
  const entry = state.partNodes.get(partId);
  for (const m of entry.meshes) setEmissive(m, 0x003355);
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

  const [partsDoc, mechDoc, camPath, seqDoc] = await Promise.all([
    hasFile("parts.json") ? fetchJsonOptional("./parts.json") : Promise.resolve(null),
    hasFile("mechanism.json") ? fetchJsonOptional("./mechanism.json") : Promise.resolve(null),
    hasFile("camera_path.json") ? fetchJsonOptional("./camera_path.json") : Promise.resolve(null),
    hasFile("sequence.json") ? fetchJsonOptional("./sequence.json") : Promise.resolve(null),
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

  // Register named sequences from sequence.json and/or mechanism.json
  const registerSeq = (s) => {
    if (s && typeof s === "object" && Array.isArray(s.segments)) {
      const id = String(s.id || "default");
      state.sequences.set(id, { ...s, id });
    }
  };
  if (Array.isArray(seqDoc)) {
    for (const s of seqDoc) registerSeq(s);
  } else if (seqDoc && Array.isArray(seqDoc.sequences)) {
    for (const s of seqDoc.sequences) registerSeq(s);
  } else if (seqDoc) {
    registerSeq(seqDoc);
  }
  if (Array.isArray(mechDoc?.sequences)) {
    for (const s of mechDoc.sequences) registerSeq(s);
  }

  if (initialSequenceParam && state.sequences.has(initialSequenceParam)) {
    state.activeSequenceId = initialSequenceParam;
  } else if (initialTrackParam && state.tracks.has(initialTrackParam)) {
    state.activeTrackId = initialTrackParam;
  } else if (state.sequences.size > 0) {
    const pref = seqDoc?.activeSequence || mechDoc?.activeSequence;
    state.activeSequenceId = pref && state.sequences.has(pref) ? pref : state.sequences.keys().next().value;
  } else if (mechDoc?.activeTrack && state.tracks.has(mechDoc.activeTrack)) {
    state.activeTrackId = mechDoc.activeTrack;
  } else if (state.tracks.size > 0) {
    state.activeTrackId = state.tracks.keys().next().value;
  }

  if (state.activeSequenceId && state.sequences.has(state.activeSequenceId)) {
    state.duration = Math.max(sequenceDuration(state.sequences.get(state.activeSequenceId)), 0.1);
  } else if (state.activeTrackId && state.tracks.has(state.activeTrackId)) {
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
            const { faceMat, edgeMat } = buildPartMaterials(info, origColor);
            const forceSplit = Boolean(Array.isArray(info?.edge_color) && info.edge_color.length >= 3);
            configureMeshMaterialsAndUVs(child, faceMat, edgeMat, forceSplit);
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
          baseScale: obj.scale.clone(),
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
  if (state.sequences.size > 0) subtitleParts.push(`${state.sequences.size} sequence${state.sequences.size > 1 ? "s" : ""}`);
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
let _idPassBackup = null;

function enterIdPass() {
  if (_idPassBackup) return Array.from(state.partNodes.keys());
  const partOrder = Array.from(state.partNodes.keys());
  const keyDir = keyLight.position.clone().sub(keyLight.target.position).normalize();
  const savedMats = [];
  const savedBg = scene.background;
  const savedTm = renderer.toneMapping;
  const savedGroundVis = groundMesh.visible;

  scene.background = new THREE.Color(0x000000);
  renderer.toneMapping = THREE.NoToneMapping;
  groundMesh.visible = false;
  _annoLayer.style.display = "none";

  partOrder.forEach((pid, i) => {
    const idx = i + 1;
    const r = (idx & 255) / 255;
    const g = ((idx >> 8) & 255) / 255;
    const entry = state.partNodes.get(pid);
    for (const m of entry.meshes) {
      const hasSplitEdge = Array.isArray(m.material);
      savedMats.push([m, m.material]);
      m.material = new THREE.ShaderMaterial({
        uniforms: {
          uIdColor: { value: new THREE.Vector2(r, g) },
          uKeyDir: { value: keyDir },
          uExcludeSideEdges: { value: hasSplitEdge ? 1.0 : 0.0 },
        },
        vertexShader: `
          varying vec3 vWorldNormal;
          varying vec3 vLocalNormal;
          void main() {
            vLocalNormal = normalize(normal);
            vWorldNormal = normalize(mat3(modelMatrix) * normal);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `,
        fragmentShader: `
          uniform vec2 uIdColor;
          uniform vec3 uKeyDir;
          uniform float uExcludeSideEdges;
          varying vec3 vWorldNormal;
          varying vec3 vLocalNormal;
          void main() {
            float ndl = clamp(dot(normalize(vWorldNormal), normalize(uKeyDir)), 0.0, 1.0);
            float faceOk = (uExcludeSideEdges > 0.5) ? step(0.55, abs(normalize(vLocalNormal).y)) : 1.0;
            float litByte = (ndl >= 0.25 && faceOk > 0.5) ? ndl : 0.0;
            gl_FragColor = vec4(uIdColor.x, uIdColor.y, litByte, 1.0);
          }
        `,
        toneMapped: false,
      });
    }
  });

  renderer.render(scene, camera);
  _idPassBackup = { savedMats, savedBg, savedTm, savedGroundVis };
  return partOrder;
}

function exitIdPass() {
  if (!_idPassBackup) return;
  for (const [m, mat] of _idPassBackup.savedMats) {
    if (m.material && typeof m.material.dispose === "function") m.material.dispose();
    m.material = mat;
  }
  scene.background = _idPassBackup.savedBg;
  renderer.toneMapping = _idPassBackup.savedTm;
  groundMesh.visible = _idPassBackup.savedGroundVis;
  _idPassBackup = null;
  renderer.render(scene, camera);
  updateAnnotations(state.time);
}

let _shadowPassBackup = null;

function enterShadowPass() {
  if (_shadowPassBackup) return;
  const savedMats = [];
  const savedBg = scene.background;
  const savedTm = renderer.toneMapping;
  const savedExp = renderer.toneMappingExposure;
  const savedEnv = scene.environment;
  const savedGroundVis = groundMesh.visible;
  const savedLights = [
    [hemiLight, hemiLight.intensity],
    [overheadLight, overheadLight.intensity],
    [fillLight, fillLight.intensity],
    [rimLight, rimLight.intensity],
    [keyLight, keyLight.intensity],
  ];

  scene.background = new THREE.Color(0x000000);
  scene.environment = null;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.toneMappingExposure = 1.0;
  groundMesh.visible = false;
  _annoLayer.style.display = "none";
  hemiLight.intensity = 0;
  overheadLight.intensity = 0;
  fillLight.intensity = 0;
  rimLight.intensity = 0;

  // Calibrate keyLight to exact pi * d^decay so unshadowed white diffuse radiance equals N·L_key
  const d = keyLight.position.distanceTo(keyLight.target.position);
  keyLight.intensity = Math.PI * Math.pow(d, keyLight.decay);

  const whiteMat = new THREE.MeshLambertMaterial({ color: 0xffffff });
  for (const entry of state.partNodes.values()) {
    for (const m of entry.meshes) {
      savedMats.push([m, m.material]);
      m.material = whiteMat;
    }
  }
  renderer.render(scene, camera);
  _shadowPassBackup = { savedMats, savedBg, savedTm, savedExp, savedEnv, savedGroundVis, savedLights, whiteMat };
}

function exitShadowPass() {
  if (!_shadowPassBackup) return;
  for (const [m, mat] of _shadowPassBackup.savedMats) m.material = mat;
  _shadowPassBackup.whiteMat.dispose();
  scene.background = _shadowPassBackup.savedBg;
  scene.environment = _shadowPassBackup.savedEnv;
  renderer.toneMapping = _shadowPassBackup.savedTm;
  renderer.toneMappingExposure = _shadowPassBackup.savedExp;
  groundMesh.visible = _shadowPassBackup.savedGroundVis;
  for (const [lt, val] of _shadowPassBackup.savedLights) lt.intensity = val;
  _shadowPassBackup = null;
  renderer.render(scene, camera);
  updateAnnotations(state.time);
}

/** @type {any} */ (window).__v2s = {
  seek(t, opts = {}) {
    if (opts.sequence !== undefined) {
      state.activeSequenceId = opts.sequence;
      if (opts.sequence) state.activeTrackId = null;
    }
    if (opts.track !== undefined && opts.track !== state.activeTrackId) {
      state.activeTrackId = opts.track;
      if (opts.track) state.activeSequenceId = null;
    }
    if (opts.reverse !== undefined) state.reverse = Boolean(opts.reverse);
    if (opts.labels !== undefined) state.showLabels = Boolean(opts.labels);
    if (opts.cameraPath !== undefined) state.useCameraPath = Boolean(opts.cameraPath);
    renderFrameAt(Number(t));
  },
  enterIdPass,
  exitIdPass,
  enterShadowPass,
  exitShadowPass,
  setTrack: setActiveTrack,
  setSequence: setActiveSequence,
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
      sequenceIds: Array.from(state.sequences.keys()),
      activeSequenceId: state.activeSequenceId,
      duration: state.duration,
      hasDynamicSim: state.hasDynamicSim,
      time: state.time,
      toneMapping: "AgX",
      outputColorSpace: "srgb",
    };
  },
};

init().catch((err) => {
  consoleErrors.push(String(err?.stack || err));
  /** @type {any} */ (window).__v2sError = String(err?.stack || err);
  console.error(err);
});
