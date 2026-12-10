// @ts-check
/**
 * Rigid body shapes (sphere, capsule, box, rounded-rim disc):
 * analytical inertia tensors, local signed distances, and capsule contact queries.
 */

import { clamp, closestPointSegment, closestSegments, quatInvRotate, quatRotate } from "./math.js";

/**
 * @typedef {{ kind: "sphere", radius: number }} SphereShape
 * @typedef {{ kind: "capsule", radius: number, halfLength: number }} CapsuleShape
 * @typedef {{ kind: "box", halfExtents: [number, number, number] }} BoxShape
 * @typedef {{ kind: "disc", radius: number, height: number, rimRadius: number, coreR: number, coreH: number }} DiscShape
 * @typedef {SphereShape | CapsuleShape | BoxShape | DiscShape} BodyShape
 */

/**
 * Normalize and enrich a shape definition from JSON.
 * @param {any} raw
 * @returns {BodyShape}
 */
export function normalizeShape(raw) {
  switch (raw.kind) {
    case "sphere":
      return { kind: "sphere", radius: raw.radius };
    case "capsule": {
      const halfLength = raw.halfLength !== undefined ? raw.halfLength : 0.5 * (raw.length ?? 0);
      return { kind: "capsule", radius: raw.radius, halfLength };
    }
    case "box": {
      const he = raw.halfExtents
        ? [raw.halfExtents[0], raw.halfExtents[1], raw.halfExtents[2]]
        : [0.5 * raw.size[0], 0.5 * raw.size[1], 0.5 * raw.size[2]];
      return { kind: "box", halfExtents: /** @type {[number, number, number]} */ (he) };
    }
    case "disc": {
      const R = raw.radius;
      const H = raw.height;
      const halfH = 0.5 * H;
      const rimRadius = raw.rimRadius !== undefined ? clamp(raw.rimRadius, 1e-5, Math.min(halfH, R)) : Math.min(halfH, R);
      return {
        kind: "disc",
        radius: R,
        height: H,
        rimRadius,
        coreR: Math.max(0, R - rimRadius),
        coreH: Math.max(0, halfH - rimRadius),
      };
    }
    default:
      throw new Error(`Unknown rigid body shape kind: ${raw.kind}`);
  }
}

/**
 * Bounding sphere radius of a rigid body shape.
 * @param {BodyShape} shape
 * @returns {number}
 */
export function shapeBoundingRadius(shape) {
  switch (shape.kind) {
    case "sphere":
      return shape.radius;
    case "capsule":
      return shape.halfLength + shape.radius;
    case "box":
      return Math.hypot(shape.halfExtents[0], shape.halfExtents[1], shape.halfExtents[2]);
    case "disc":
      return Math.hypot(shape.radius, 0.5 * shape.height);
  }
}

/**
 * Local axis-aligned half-extents of a rigid body shape.
 * @param {BodyShape} shape
 * @returns {[number, number, number]}
 */
export function shapeLocalHalfExtents(shape) {
  switch (shape.kind) {
    case "sphere":
      return [shape.radius, shape.radius, shape.radius];
    case "capsule":
      return [shape.radius, shape.radius, shape.halfLength + shape.radius];
    case "box":
      return [shape.halfExtents[0], shape.halfExtents[1], shape.halfExtents[2]];
    case "disc":
      return [shape.radius, shape.radius, 0.5 * shape.height];
  }
}

/**
 * Analytical principal moments of inertia [Ix, Iy, Iz] for a homogeneous solid of given mass and shape.
 * @param {BodyShape} shape
 * @param {number} mass
 * @returns {[number, number, number]}
 */
export function shapeInertia(shape, mass) {
  if (!(mass > 0)) return [0, 0, 0];
  switch (shape.kind) {
    case "sphere": {
      const I = 0.4 * mass * shape.radius * shape.radius;
      return [I, I, I];
    }
    case "box": {
      const [hx, hy, hz] = shape.halfExtents;
      return [
        (mass * (hy * hy + hz * hz)) / 3,
        (mass * (hx * hx + hz * hz)) / 3,
        (mass * (hx * hx + hy * hy)) / 3,
      ];
    }
    case "capsule": {
      const R = shape.radius;
      const hl = shape.halfLength;
      const vc = 2 * Math.PI * R * R * hl;
      const vs = (4 / 3) * Math.PI * R * R * R;
      const vt = vc + vs;
      const mc = mass * (vc / vt);
      const ms = mass * (vs / vt);
      const Iz = mc * 0.5 * R * R + ms * 0.4 * R * R;
      const Ix = mc * (0.25 * R * R + (hl * hl) / 3) + ms * (0.4 * R * R + hl * hl + 0.75 * R * hl);
      return [Ix, Ix, Iz];
    }
    case "disc": {
      const R = shape.radius;
      const H = shape.height;
      const Iz = 0.5 * mass * R * R;
      const Ix = mass * (0.25 * R * R + (H * H) / 12);
      return [Ix, Ix, Iz];
    }
  }
}

/**
 * Exact signed distance from a body-local point (px, py, pz) to a shape's surface, plus outward unit normal.
 * Writes [sd, nx, ny, nz] into out[0..3].
 * @param {BodyShape} shape
 * @param {number} px
 * @param {number} py
 * @param {number} pz
 * @param {Float64Array} out
 */
export function shapeLocalSD(shape, px, py, pz, out) {
  switch (shape.kind) {
    case "sphere": {
      const d = Math.hypot(px, py, pz);
      out[0] = d - shape.radius;
      if (d > 1e-12) {
        out[1] = px / d; out[2] = py / d; out[3] = pz / d;
      } else {
        out[1] = 0; out[2] = 0; out[3] = 1;
      }
      return;
    }
    case "capsule": {
      const cz = clamp(pz, -shape.halfLength, shape.halfLength);
      const dz = pz - cz;
      const d = Math.hypot(px, py, dz);
      out[0] = d - shape.radius;
      if (d > 1e-12) {
        out[1] = px / d; out[2] = py / d; out[3] = dz / d;
      } else {
        out[1] = 1; out[2] = 0; out[3] = 0;
      }
      return;
    }
    case "box": {
      const [hx, hy, hz] = shape.halfExtents;
      const cx = clamp(px, -hx, hx);
      const cy = clamp(py, -hy, hy);
      const cz = clamp(pz, -hz, hz);
      const dx = px - cx, dy = py - cy, dz = pz - cz;
      const d = Math.hypot(dx, dy, dz);
      if (d > 1e-12) {
        out[0] = d;
        out[1] = dx / d; out[2] = dy / d; out[3] = dz / d;
      } else {
        const fx = hx - Math.abs(px);
        const fy = hy - Math.abs(py);
        const fz = hz - Math.abs(pz);
        if (fx <= fy && fx <= fz) {
          out[0] = -fx;
          out[1] = px >= 0 ? 1 : -1; out[2] = 0; out[3] = 0;
        } else if (fy <= fz) {
          out[0] = -fy;
          out[1] = 0; out[2] = py >= 0 ? 1 : -1; out[3] = 0;
        } else {
          out[0] = -fz;
          out[1] = 0; out[2] = 0; out[3] = pz >= 0 ? 1 : -1;
        }
      }
      return;
    }
    case "disc": {
      const rho = Math.hypot(px, py);
      const dr = rho - shape.coreR;
      const dzAbs = Math.abs(pz) - shape.coreH;
      if (dr > 0 || dzAbs > 0) {
        const or = dr > 0 ? dr : 0;
        const oz = dzAbs > 0 ? dzAbs : 0;
        const dCore = Math.hypot(or, oz);
        out[0] = dCore - shape.rimRadius;
        const nr = or / dCore;
        const nz = (pz >= 0 ? 1 : -1) * (oz / dCore);
        if (rho > 1e-12) {
          out[1] = nr * (px / rho);
          out[2] = nr * (py / rho);
        } else {
          out[1] = 0;
          out[2] = 0;
        }
        out[3] = nz;
      } else if (dzAbs >= dr) {
        out[0] = dzAbs - shape.rimRadius;
        out[1] = 0; out[2] = 0; out[3] = pz >= 0 ? 1 : -1;
      } else {
        out[0] = dr - shape.rimRadius;
        if (rho > 1e-12) {
          out[1] = px / rho; out[2] = py / rho; out[3] = 0;
        } else {
          out[1] = 1; out[2] = 0; out[3] = 0;
        }
      }
      return;
    }
  }
}

// Reusable scratch buffers for capsule contact queries (single-threaded JS).
const _al = new Float64Array(3);
const _bl = new Float64Array(3);
const _sd = new Float64Array(4);
const _seg = new Float64Array(6);
const _wNorm = new Float64Array(3);
const _wPt = new Float64Array(3);

const PHI_INV = 0.6180339887498949;

/**
 * Find deepest contact between a rigid body (pose bx,by,bz, qw,qx,qy,qz) and a world-space capsule
 * (segment a->b with radius rCap).
 * If overlapping (depth > 0), writes:
 *   out[0] = depth (> 0)
 *   out[1..3] = unit normal n pointing FROM capsule TO body (direction to push body)
 *   out[4..6] = world contact point on body surface (relative to world origin)
 *   out[7] = u in [0, 1] along capsule segment a->b
 * Returns true if contact exists.
 *
 * @param {BodyShape} shape
 * @param {number} bx
 * @param {number} by
 * @param {number} bz
 * @param {number} qw
 * @param {number} qx
 * @param {number} qy
 * @param {number} qz
 * @param {number} ax
 * @param {number} ay
 * @param {number} az
 * @param {number} cx
 * @param {number} cy
 * @param {number} cz
 * @param {number} rCap
 * @param {Float64Array} out - length >= 8
 * @param {number} [margin=0] - detect contacts with sd < rCap + margin (still reports depth = rCap - sd)
 * @returns {boolean}
 */
export function bodyVsCapsule(
  shape,
  bx, by, bz,
  qw, qx, qy, qz,
  ax, ay, az,
  cx, cy, cz,
  rCap,
  out,
  margin = 0
) {
  // Transform capsule endpoints to body-local coordinates
  quatInvRotate(qw, qx, qy, qz, ax - bx, ay - by, az - bz, _al, 0);
  quatInvRotate(qw, qx, qy, qz, cx - bx, cy - by, cz - bz, _bl, 0);
  const alx = _al[0], aly = _al[1], alz = _al[2];
  const blx = _bl[0], bly = _bl[1], blz = _bl[2];

  const threshold = rCap + margin;

  // Quick local AABB reject
  let ex, ey, ez;
  if (shape.kind === "sphere") {
    ex = ey = ez = shape.radius + threshold;
  } else if (shape.kind === "capsule") {
    ex = ey = shape.radius + threshold;
    ez = shape.halfLength + shape.radius + threshold;
  } else if (shape.kind === "box") {
    ex = shape.halfExtents[0] + threshold;
    ey = shape.halfExtents[1] + threshold;
    ez = shape.halfExtents[2] + threshold;
  } else {
    ex = ey = shape.radius + threshold;
    ez = 0.5 * shape.height + threshold;
  }
  if (Math.min(alx, blx) > ex || Math.max(alx, blx) < -ex) return false;
  if (Math.min(aly, bly) > ey || Math.max(aly, bly) < -ey) return false;
  if (Math.min(alz, blz) > ez || Math.max(alz, blz) < -ez) return false;

  let uBest = 0;
  let sdBest = Infinity;
  let nlx = 0, nly = 0, nlz = 1;

  if (shape.kind === "sphere") {
    closestPointSegment(0, 0, 0, alx, aly, alz, blx, bly, blz, _seg);
    uBest = _seg[0];
    const px = alx + uBest * (blx - alx);
    const py = aly + uBest * (bly - aly);
    const pz = alz + uBest * (blz - alz);
    const d = Math.sqrt(_seg[4]);
    sdBest = d - shape.radius;
    if (sdBest >= threshold) return false;
    if (d > 1e-12) {
      nlx = px / d; nly = py / d; nlz = pz / d;
    } else {
      nlx = 0; nly = 0; nlz = 1;
    }
  } else if (shape.kind === "capsule") {
    closestSegments(0, 0, -shape.halfLength, 0, 0, shape.halfLength, alx, aly, alz, blx, bly, blz, _seg);
    uBest = _seg[1];
    // _seg[2..4] = P_body - P_cap, so outward from body is -_seg[2..4]
    const d = Math.sqrt(_seg[5]);
    sdBest = d - shape.radius;
    if (sdBest >= threshold) return false;
    if (d > 1e-12) {
      nlx = -_seg[2] / d; nly = -_seg[3] / d; nlz = -_seg[4] / d;
    } else {
      nlx = 1; nly = 0; nlz = 0;
    }
  } else {
    // Convex 1D minimization of shapeLocalSD along segment u in [0, 1]
    const dx = blx - alx, dy = bly - aly, dz = blz - alz;
    let bestIdx = 0;
    let bestVal = Infinity;
    for (let i = 0; i <= 4; i++) {
      const u = 0.25 * i;
      shapeLocalSD(shape, alx + u * dx, aly + u * dy, alz + u * dz, _sd);
      if (_sd[0] < bestVal) {
        bestVal = _sd[0];
        bestIdx = i;
      }
    }
    let lo = Math.max(0, 0.25 * (bestIdx - 1));
    let hi = Math.min(1, 0.25 * (bestIdx + 1));
    let x1 = hi - PHI_INV * (hi - lo);
    let x2 = lo + PHI_INV * (hi - lo);
    shapeLocalSD(shape, alx + x1 * dx, aly + x1 * dy, alz + x1 * dz, _sd);
    let f1 = _sd[0];
    shapeLocalSD(shape, alx + x2 * dx, aly + x2 * dy, alz + x2 * dz, _sd);
    let f2 = _sd[0];
    for (let it = 0; it < 12; it++) {
      if (f1 < f2) {
        hi = x2;
        x2 = x1;
        f2 = f1;
        x1 = hi - PHI_INV * (hi - lo);
        shapeLocalSD(shape, alx + x1 * dx, aly + x1 * dy, alz + x1 * dz, _sd);
        f1 = _sd[0];
      } else {
        lo = x1;
        x1 = x2;
        f1 = f2;
        x2 = lo + PHI_INV * (hi - lo);
        shapeLocalSD(shape, alx + x2 * dx, aly + x2 * dy, alz + x2 * dz, _sd);
        f2 = _sd[0];
      }
    }
    uBest = f1 < f2 ? x1 : x2;
    // Also check exact endpoints in case minimum is strictly at 0 or 1
    if (uBest < 1e-3) {
      shapeLocalSD(shape, alx, aly, alz, _sd);
      if (_sd[0] <= (f1 < f2 ? f1 : f2)) uBest = 0;
    } else if (uBest > 1 - 1e-3) {
      shapeLocalSD(shape, blx, bly, blz, _sd);
      if (_sd[0] <= (f1 < f2 ? f1 : f2)) uBest = 1;
    }
    shapeLocalSD(shape, alx + uBest * dx, aly + uBest * dy, alz + uBest * dz, _sd);
    sdBest = _sd[0];
    if (sdBest >= threshold) return false;
    nlx = _sd[1]; nly = _sd[2]; nlz = _sd[3];
  }

  const depth = rCap - sdBest;
  // Local point on capsule centerline at uBest
  const plx = alx + uBest * (blx - alx);
  const ply = aly + uBest * (bly - aly);
  const plz = alz + uBest * (blz - alz);
  // Closest point on body surface (local)
  const slx = plx - sdBest * nlx;
  const sly = ply - sdBest * nly;
  const slz = plz - sdBest * nlz;

  // Normal pushing body away from capsule is -R * n_local
  quatRotate(qw, qx, qy, qz, -nlx, -nly, -nlz, _wNorm, 0);
  quatRotate(qw, qx, qy, qz, slx, sly, slz, _wPt, 0);

  out[0] = depth;
  out[1] = _wNorm[0];
  out[2] = _wNorm[1];
  out[3] = _wNorm[2];
  out[4] = bx + _wPt[0];
  out[5] = by + _wPt[1];
  out[6] = bz + _wPt[2];
  out[7] = uBest;
  return true;
}
