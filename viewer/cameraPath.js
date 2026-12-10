// @ts-check
/**
 * Deterministic keyframed camera path interpolation (linear, smoothstep, catmullrom).
 * Pure ES module, zero dependencies.
 */

/**
 * @typedef {{ t: number, pos: [number,number,number], target: [number,number,number], fov?: number }} CameraKeyframe
 * @typedef {{ duration?: number, interpolation?: "linear" | "smoothstep" | "catmullrom", keyframes: CameraKeyframe[] }} CameraPathSpec
 */

/** @param {number} x @param {number} lo @param {number} hi */
function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

/**
 * Catmull-Rom spline evaluation for scalar values p0, p1, p2, p3 at u in [0, 1].
 * @param {number} p0
 * @param {number} p1
 * @param {number} p2
 * @param {number} p3
 * @param {number} u
 */
function catmullRom1(p0, p1, p2, p3, u) {
  const u2 = u * u;
  const u3 = u2 * u;
  return 0.5 * (
    2 * p1 +
    (-p0 + p2) * u +
    (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
    (-p0 + 3 * p1 - 3 * p2 + p3) * u3
  );
}

/**
 * Evaluate a keyframed camera path at time `t` (seconds).
 * @param {CameraPathSpec} path
 * @param {number} t
 * @returns {{ pos: [number,number,number], target: [number,number,number], fov: number }}
 */
export function evaluateCameraPath(path, t) {
  const kfs = path.keyframes;
  if (!kfs || kfs.length === 0) {
    return { pos: [0, 0.2, 0.5], target: [0, 0, 0], fov: 35 };
  }
  if (kfs.length === 1 || t <= kfs[0].t) {
    const k = kfs[0];
    return { pos: [...k.pos], target: [...k.target], fov: k.fov ?? 35 };
  }
  const last = kfs[kfs.length - 1];
  if (t >= last.t) {
    return { pos: [...last.pos], target: [...last.target], fov: last.fov ?? 35 };
  }

  let lo = 0;
  let hi = kfs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (kfs[mid].t <= t) lo = mid;
    else hi = mid;
  }

  const k1 = kfs[lo];
  const k2 = kfs[hi];
  const span = k2.t - k1.t;
  let u = span > 1e-12 ? clamp((t - k1.t) / span, 0, 1) : 1;
  const mode = path.interpolation ?? "catmullrom";

  if (mode === "catmullrom" && kfs.length >= 3) {
    const k0 = kfs[Math.max(0, lo - 1)];
    const k3 = kfs[Math.min(kfs.length - 1, hi + 1)];
    /** @type {[number,number,number]} */
    const pos = [
      catmullRom1(k0.pos[0], k1.pos[0], k2.pos[0], k3.pos[0], u),
      catmullRom1(k0.pos[1], k1.pos[1], k2.pos[1], k3.pos[1], u),
      catmullRom1(k0.pos[2], k1.pos[2], k2.pos[2], k3.pos[2], u),
    ];
    /** @type {[number,number,number]} */
    const target = [
      catmullRom1(k0.target[0], k1.target[0], k2.target[0], k3.target[0], u),
      catmullRom1(k0.target[1], k1.target[1], k2.target[1], k3.target[1], u),
      catmullRom1(k0.target[2], k1.target[2], k2.target[2], k3.target[2], u),
    ];
    const fov = catmullRom1(k0.fov ?? 35, k1.fov ?? 35, k2.fov ?? 35, k3.fov ?? 35, u);
    return { pos, target, fov: clamp(fov, 15, 75) };
  }

  if (mode === "smoothstep") {
    u = u * u * (3 - 2 * u);
  }
  return {
    pos: [
      k1.pos[0] + u * (k2.pos[0] - k1.pos[0]),
      k1.pos[1] + u * (k2.pos[1] - k1.pos[1]),
      k1.pos[2] + u * (k2.pos[2] - k1.pos[2]),
    ],
    target: [
      k1.target[0] + u * (k2.target[0] - k1.target[0]),
      k1.target[1] + u * (k2.target[1] - k1.target[1]),
      k1.target[2] + u * (k2.target[2] - k1.target[2]),
    ],
    fov: (k1.fov ?? 35) + u * ((k2.fov ?? 35) - (k1.fov ?? 35)),
  };
}

/**
 * Compute camera distance along unit view direction `dir` (from target toward camera)
 * so an axis-aligned box of size `boxSize = [sx, sy, sz]` fills `targetFillH` of viewport height
 * (and stays within `maxFillW` of viewport width at `aspect`).
 * @param {[number,number,number]} boxSize
 * @param {[number,number,number]} dir
 * @param {number} fovDeg
 * @param {number} aspect
 * @param {number} targetFillH
 * @param {number} maxFillW
 */
function solveBoxFitDistance(boxSize, dir, fovDeg, aspect, targetFillH, maxFillW) {
  const hx = Math.max(boxSize[0] * 0.5, 1e-4);
  const hy = Math.max(boxSize[1] * 0.5, 1e-4);
  const hz = Math.max(boxSize[2] * 0.5, 1e-4);

  const dx = dir[0], dy = dir[1], dz = dir[2];
  let rx = dz, ry = 0, rz = -dx;
  const rLen = Math.hypot(rx, ry, rz);
  if (rLen > 1e-9) {
    rx /= rLen; rz /= rLen;
  } else {
    rx = 1; ry = 0; rz = 0;
  }
  const ux = dy * rz - dz * ry;
  const uy = dz * rx - dx * rz;
  const uz = dx * ry - dy * rx;

  const projR = Math.abs(rx) * hx + Math.abs(ry) * hy + Math.abs(rz) * hz;
  const projU = Math.abs(ux) * hx + Math.abs(uy) * hy + Math.abs(uz) * hz;
  const projD = Math.abs(dx) * hx + Math.abs(dy) * hy + Math.abs(dz) * hz;

  const tanHalfV = Math.tan((fovDeg * Math.PI) / 360);
  const tanHalfH = tanHalfV * aspect;

  const distV = projU / (targetFillH * tanHalfV) + projD * 0.45;
  const distH = projR / (maxFillW * tanHalfH) + projD * 0.45;
  return Math.max(distV, distH);
}

/**
 * Generate a calm studio hero orbit + gentle three-quarter reveal path from a scene's glTF bounds.
 * Targets ~60% of viewport height when `boxSize` is supplied.
 * @param {[number,number,number]} center
 * @param {number} radius
 * @param {number} [duration=10]
 * @param {[number,number,number]} [boxSize]
 * @param {number} [aspect=16/9]
 * @returns {CameraPathSpec}
 */
export function buildDefaultCameraPath(center, radius, duration = 10.0, boxSize, aspect = 16 / 9) {
  const r = Math.max(radius, 0.05);
  const fov = 34;
  const cx = center[0], cy = center[1], cz = center[2];
  /** @type {[number,number,number]} */
  const bSize = boxSize && boxSize.length === 3 ? boxSize : [r * 1.4, r * 1.4, r * 1.4];

  const horiz = Math.max(bSize[0], bSize[2], 1e-4);
  const flatness = bSize[1] / horiz;
  const baseElevRad = flatness < 0.45 ? 0.62 : 0.42;

  const angles = [-0.52, -0.18, 0.22, 0.56, 0.14];
  const elevMods = [1.0, 0.94, 0.90, 1.04, 0.96];
  const fillMods = [0.68, 0.70, 0.72, 0.68, 0.70];

  const keyframes = angles.map((ang, idx) => {
    const frac = idx / (angles.length - 1);
    const el = baseElevRad * elevMods[idx];
    const cosEl = Math.cos(el);
    /** @type {[number,number,number]} */
    const dir = [Math.sin(ang) * cosEl, Math.sin(el), Math.cos(ang) * cosEl];
    const d = solveBoxFitDistance(bSize, dir, fov, aspect, fillMods[idx], 0.78);
    return {
      t: Number((frac * duration).toFixed(4)),
      pos: /** @type {[number,number,number]} */ ([
        Number((cx + dir[0] * d).toFixed(6)),
        Number((cy + dir[1] * d).toFixed(6)),
        Number((cz + dir[2] * d).toFixed(6)),
      ]),
      target: /** @type {[number,number,number]} */ ([cx, cy, cz]),
      fov,
    };
  });
  return { duration, interpolation: "catmullrom", keyframes };
}
