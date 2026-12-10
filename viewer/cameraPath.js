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
 * Generate a calm studio hero orbit + gentle three-quarter reveal path from a scene's glTF bounding sphere.
 * @param {[number,number,number]} center
 * @param {number} radius
 * @param {number} [duration=10]
 * @returns {CameraPathSpec}
 */
export function buildDefaultCameraPath(center, radius, duration = 10.0) {
  const r = Math.max(radius, 0.05);
  const dist = r * 3.1;
  const elev = r * 0.62;
  const cx = center[0], cy = center[1], cz = center[2];
  const angles = [-0.55, -0.18, 0.25, 0.62, 0.12];
  const dists = [dist * 1.05, dist * 0.96, dist * 0.92, dist * 1.02, dist * 1.0];
  const elevs = [elev * 0.9, elev * 1.05, elev * 0.75, elev * 1.15, elev * 0.95];

  const keyframes = angles.map((ang, idx) => {
    const frac = idx / (angles.length - 1);
    const d = dists[idx];
    return {
      t: Number((frac * duration).toFixed(4)),
      pos: /** @type {[number,number,number]} */ ([
        Number((cx + d * Math.sin(ang)).toFixed(6)),
        Number((cy + elevs[idx]).toFixed(6)),
        Number((cz + d * Math.cos(ang)).toFixed(6)),
      ]),
      target: /** @type {[number,number,number]} */ ([cx, cy, cz]),
      fov: 34,
    };
  });
  return { duration, interpolation: "catmullrom", keyframes };
}
