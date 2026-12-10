// @ts-check
/**
 * Mesh-free static colliders:
 * - plane (point/offset + normal)
 * - capsule (segment a->b + radius)
 * - cylinder (open or capped cylinder or frustum shell; outside, inside, or both)
 * - torus (ring: center, axis, majorRadius, minorRadius)
 *
 * Provides contact queries against:
 * 1. spheres / points (particles)
 * 2. capsules (strand links)
 * 3. rigid bodies (sphere, capsule, box, disc)
 */

import { clamp, closestPointSegment, closestSegments, orthoBasis, quatRotate, unit3 } from "./math.js";
import { bodyVsCapsule, shapeBoundingRadius, shapeLocalSD } from "./shapes.js";

/**
 * @typedef {{
 *   id: string, kind: "plane", normal: [number,number,number], offset: number, material: string
 * }} PlaneCollider
 * @typedef {{
 *   id: string, kind: "capsule", a: [number,number,number], b: [number,number,number], radius: number, material: string
 * }} CapsuleCollider
 * @typedef {{
 *   id: string, kind: "cylinder",
 *   a: [number,number,number], b: [number,number,number],
 *   axis: [number,number,number], length: number,
 *   radiusBottom: number, radiusTop: number,
 *   caps: "none" | "bottom" | "top" | "both",
 *   side: "outside" | "inside" | "both",
 *   wallThickness: number,
 *   material: string
 * }} CylinderCollider
 * @typedef {{
 *   id: string, kind: "torus",
 *   center: [number,number,number], axis: [number,number,number],
 *   u: [number,number,number], v: [number,number,number],
 *   majorRadius: number, minorRadius: number, material: string
 * }} TorusCollider
 * @typedef {PlaneCollider | CapsuleCollider | CylinderCollider | TorusCollider} StaticCollider
 */

const _basis = new Float64Array(6);

/**
 * Normalize a static collider specification from JSON.
 * @param {any} raw
 * @param {string} defaultMaterial
 * @returns {StaticCollider}
 */
export function normalizeCollider(raw, defaultMaterial = "default") {
  const id = String(raw.id ?? "collider");
  const material = String(raw.material ?? defaultMaterial);
  switch (raw.kind) {
    case "plane": {
      const n = unit3(raw.normal[0], raw.normal[1], raw.normal[2]);
      let offset = 0;
      if (typeof raw.offset === "number") {
        offset = raw.offset;
      } else if (Array.isArray(raw.point)) {
        offset = raw.point[0] * n[0] + raw.point[1] * n[1] + raw.point[2] * n[2];
      }
      return { id, kind: "plane", normal: n, offset, material };
    }
    case "capsule":
      return {
        id,
        kind: "capsule",
        a: [raw.a[0], raw.a[1], raw.a[2]],
        b: [raw.b[0], raw.b[1], raw.b[2]],
        radius: raw.radius,
        material,
      };
    case "cylinder": {
      let a, b;
      if (raw.a && raw.b) {
        a = [raw.a[0], raw.a[1], raw.a[2]];
        b = [raw.b[0], raw.b[1], raw.b[2]];
      } else {
        const ax = unit3(raw.axis[0], raw.axis[1], raw.axis[2]);
        const h2 = 0.5 * raw.height;
        const c = raw.center;
        a = [c[0] - ax[0] * h2, c[1] - ax[1] * h2, c[2] - ax[2] * h2];
        b = [c[0] + ax[0] * h2, c[1] + ax[1] * h2, c[2] + ax[2] * h2];
      }
      const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
      const length = Math.hypot(dx, dy, dz);
      const axis = length > 1e-12 ? /** @type {[number,number,number]} */ ([dx / length, dy / length, dz / length]) : /** @type {[number,number,number]} */ ([0, 0, 1]);
      const rBot = raw.radiusBottom !== undefined ? raw.radiusBottom : raw.radius;
      const rTop = raw.radiusTop !== undefined ? raw.radiusTop : raw.radius;
      return {
        id,
        kind: "cylinder",
        a: /** @type {[number,number,number]} */ (a),
        b: /** @type {[number,number,number]} */ (b),
        axis,
        length,
        radiusBottom: rBot,
        radiusTop: rTop,
        caps: raw.caps ?? "none",
        side: raw.side ?? "outside",
        wallThickness: raw.wallThickness ?? 0,
        material,
      };
    }
    case "torus":
    case "ring": {
      const axis = unit3(raw.axis[0], raw.axis[1], raw.axis[2]);
      orthoBasis(axis[0], axis[1], axis[2], _basis, 0);
      return {
        id,
        kind: "torus",
        center: [raw.center[0], raw.center[1], raw.center[2]],
        axis,
        u: [_basis[0], _basis[1], _basis[2]],
        v: [_basis[3], _basis[4], _basis[5]],
        majorRadius: raw.majorRadius,
        minorRadius: raw.minorRadius,
        material,
      };
    }
    default:
      throw new Error(`Unknown static collider kind: ${raw.kind}`);
  }
}

const _seg = new Float64Array(6);
const _tmp3 = new Float64Array(3);
const _tmp4 = new Float64Array(4);
const _capOut = new Float64Array(8);
const _loc = new Float64Array(3);
const _wNorm = new Float64Array(3);
const _wPt = new Float64Array(3);

/**
 * Contact between a sphere (px, py, pz, radius) and a static collider.
 * Writes [depth, nx, ny, nz] into out[0..3], where n pushes sphere out of collider.
 * Returns true if depth > 0.
 *
 * @param {StaticCollider} col
 * @param {number} px
 * @param {number} py
 * @param {number} pz
 * @param {number} radius
 * @param {Float64Array} out
 * @returns {boolean}
 */
export function sphereVsCollider(col, px, py, pz, radius, out) {
  switch (col.kind) {
    case "plane": {
      const [nx, ny, nz] = col.normal;
      const dist = px * nx + py * ny + pz * nz - col.offset;
      const depth = radius - dist;
      if (!(depth > 0)) return false;
      out[0] = depth; out[1] = nx; out[2] = ny; out[3] = nz;
      return true;
    }
    case "capsule": {
      closestPointSegment(px, py, pz, col.a[0], col.a[1], col.a[2], col.b[0], col.b[1], col.b[2], _seg);
      const d = Math.sqrt(_seg[4]);
      const sumR = radius + col.radius;
      if (d >= sumR) return false;
      out[0] = sumR - d;
      if (d > 1e-12) {
        out[1] = _seg[1] / d; out[2] = _seg[2] / d; out[3] = _seg[3] / d;
      } else {
        out[1] = 1; out[2] = 0; out[3] = 0;
      }
      return true;
    }
    case "torus": {
      const rx = px - col.center[0], ry = py - col.center[1], rz = pz - col.center[2];
      const [ax, ay, az] = col.axis;
      const h = rx * ax + ry * ay + rz * az;
      // Radial projection onto ring plane
      const qx = rx - h * ax, qy = ry - h * ay, qz = rz - h * az;
      const rho = Math.hypot(qx, qy, qz);
      // Closest point on centerline circle
      let cx, cy, cz;
      if (rho > 1e-12) {
        const s = col.majorRadius / rho;
        cx = col.center[0] + qx * s;
        cy = col.center[1] + qy * s;
        cz = col.center[2] + qz * s;
      } else {
        cx = col.center[0] + col.u[0] * col.majorRadius;
        cy = col.center[1] + col.u[1] * col.majorRadius;
        cz = col.center[2] + col.u[2] * col.majorRadius;
      }
      const dx = px - cx, dy = py - cy, dz = pz - cz;
      const d = Math.hypot(dx, dy, dz);
      const sumR = radius + col.minorRadius;
      if (d >= sumR) return false;
      out[0] = sumR - d;
      if (d > 1e-12) {
        out[1] = dx / d; out[2] = dy / d; out[3] = dz / d;
      } else {
        out[1] = ax; out[2] = ay; out[3] = az;
      }
      return true;
    }
    case "cylinder": {
      return sphereVsCylinder(col, px, py, pz, radius, out);
    }
  }
}

/**
 * Sphere vs cylinder/frustum shell (outside, inside, or both; optional caps).
 * @param {CylinderCollider} col
 * @param {number} px
 * @param {number} py
 * @param {number} pz
 * @param {number} radius
 * @param {Float64Array} out
 * @returns {boolean}
 */
function sphereVsCylinder(col, px, py, pz, radius, out) {
  const [ax, ay, az] = col.axis;
  const rx = px - col.a[0], ry = py - col.a[1], rz = pz - col.a[2];
  const s = rx * ax + ry * ay + rz * az;
  const L = col.length;
  const rMax = Math.max(col.radiusBottom, col.radiusTop);
  const halfWall = 0.5 * col.wallThickness;

  // Quick axial reject
  if (s < -radius - halfWall || s > L + radius + halfWall) return false;

  const qx = rx - s * ax, qy = ry - s * ay, qz = rz - s * az;
  const rho = Math.hypot(qx, qy, qz);
  const radX = rho > 1e-12 ? qx / rho : 1;
  const radY = rho > 1e-12 ? qy / rho : 0;
  const radZ = rho > 1e-12 ? qz / rho : 0;

  const t = L > 1e-12 ? clamp(s / L, 0, 1) : 0;
  const wallR = col.radiusBottom + t * (col.radiusTop - col.radiusBottom);

  // Slope of frustum wall: dr/ds
  const slope = L > 1e-12 ? (col.radiusTop - col.radiusBottom) / L : 0;
  const invNormSlope = 1 / Math.hypot(1, slope);

  // Inside mode (e.g. basket band or tray keeping chains/disc inside)
  if (col.side === "inside") {
    let bestDepth = 0;
    let bnx = 0, bny = 0, bnz = 0;

    // Wall (inside): keep sphere inside radius <= wallR - radius - halfWall while axially within [0, L]
    if (s >= 0 && s <= L) {
      const signedDistWall = (wallR - halfWall - rho) * invNormSlope;
      const dWall = radius - signedDistWall;
      if (dWall > bestDepth) {
        bestDepth = dWall;
        // Inward normal: (-rad + slope * axis) / sqrt(1 + slope^2)
        bnx = (-radX + slope * ax) * invNormSlope;
        bny = (-radY + slope * ay) * invNormSlope;
        bnz = (-radZ + slope * az) * invNormSlope;
      }
    }
    // Bottom cap (keeps sphere above s = 0 while within bottom radius)
    if ((col.caps === "bottom" || col.caps === "both") && rho <= col.radiusBottom + radius) {
      const dBot = radius + halfWall - s;
      if (dBot > bestDepth && s > -radius - halfWall - 0.05) {
        bestDepth = dBot;
        bnx = ax; bny = ay; bnz = az;
      }
    }
    // Top cap (keeps sphere below s = L while within top radius)
    if ((col.caps === "top" || col.caps === "both") && rho <= col.radiusTop + radius) {
      const dTop = radius + halfWall - (L - s);
      if (dTop > bestDepth && s < L + radius + halfWall + 0.05) {
        bestDepth = dTop;
        bnx = -ax; bny = -ay; bnz = -az;
      }
    }
    if (!(bestDepth > 0)) return false;
    out[0] = bestDepth; out[1] = bnx; out[2] = bny; out[3] = bnz;
    return true;
  }

  // Outside solid cylinder/frustum mode (e.g. pole, hub, collar sleeve)
  if (col.side === "outside") {
    if (rho > rMax + radius + halfWall) return false;
    // Signed distance to solid capped cylinder/frustum
    const dRadial = (rho - (wallR + halfWall)) * invNormSlope;
    const dBot = -s - halfWall;
    const dTop = s - L - halfWall;
    const dAxial = Math.max(dBot, dTop);

    if (dRadial > 0 && dAxial > 0) {
      // Corner region (only if capped; if open, still treat end rim smoothly)
      const dist = Math.hypot(dRadial, dAxial);
      if (dist >= radius) return false;
      const depth = radius - dist;
      const wR = dRadial / dist;
      const wA = dAxial / dist;
      const aSign = dTop >= dBot ? 1 : -1;
      const outNx = (radX - slope * ax) * invNormSlope;
      const outNy = (radY - slope * ay) * invNormSlope;
      const outNz = (radZ - slope * az) * invNormSlope;
      const nx = wR * outNx + wA * aSign * ax;
      const ny = wR * outNy + wA * aSign * ay;
      const nz = wR * outNz + wA * aSign * az;
      const nl = Math.hypot(nx, ny, nz) || 1;
      out[0] = depth; out[1] = nx / nl; out[2] = ny / nl; out[3] = nz / nl;
      return true;
    }

    // Either radially outside, axially outside, or inside
    if (col.caps === "none" && (s < 0 || s > L)) {
      // Open shell outside: only collide near the wall rim
      if (Math.abs(rho - wallR) > radius + halfWall) return false;
    }
    const sd = Math.max(dRadial, dAxial);
    if (sd >= radius) return false;
    out[0] = radius - sd;
    if (dRadial >= dAxial || col.caps === "none") {
      out[1] = (radX - slope * ax) * invNormSlope;
      out[2] = (radY - slope * ay) * invNormSlope;
      out[3] = (radZ - slope * az) * invNormSlope;
    } else if (dTop >= dBot) {
      out[1] = ax; out[2] = ay; out[3] = az;
    } else {
      out[1] = -ax; out[2] = -ay; out[3] = -az;
    }
    return true;
  }

  // Thin shell "both" sides (e.g. hollow band or open tray wall hit from inside OR outside)
  if (rho > rMax + radius + halfWall) return false;
  // Distance to finite cylindrical/conical wall surface
  const sClamped = clamp(s, 0, L);
  const tC = L > 1e-12 ? sClamped / L : 0;
  const rC = col.radiusBottom + tC * (col.radiusTop - col.radiusBottom);
  const drWall = rho - rC;
  const dsWall = s - sClamped;
  let distWall, wnx, wny, wnz;
  if (s >= 0 && s <= L) {
    distWall = Math.abs(drWall) * invNormSlope;
    const sign = drWall >= 0 ? 1 : -1;
    wnx = sign * (radX - slope * ax) * invNormSlope;
    wny = sign * (radY - slope * ay) * invNormSlope;
    wnz = sign * (radZ - slope * az) * invNormSlope;
  } else {
    distWall = Math.hypot(drWall, dsWall);
    if (distWall > 1e-12) {
      wnx = (drWall * radX + dsWall * ax) / distWall;
      wny = (drWall * radY + dsWall * ay) / distWall;
      wnz = (drWall * radZ + dsWall * az) / distWall;
    } else {
      wnx = dsWall >= 0 ? ax : -ax;
      wny = dsWall >= 0 ? ay : -ay;
      wnz = dsWall >= 0 ? az : -az;
    }
  }
  let bestDepth = radius + halfWall - distWall;
  let bnx = wnx, bny = wny, bnz = wnz;

  // Check caps as thin disks if present
  if ((col.caps === "bottom" || col.caps === "both") && rho <= col.radiusBottom + radius) {
    const dCap = Math.abs(s);
    const depthCap = radius + halfWall - dCap;
    if (depthCap > bestDepth) {
      bestDepth = depthCap;
      const sg = s >= 0 ? 1 : -1;
      bnx = sg * ax; bny = sg * ay; bnz = sg * az;
    }
  }
  if ((col.caps === "top" || col.caps === "both") && rho <= col.radiusTop + radius) {
    const dCap = Math.abs(s - L);
    const depthCap = radius + halfWall - dCap;
    if (depthCap > bestDepth) {
      bestDepth = depthCap;
      const sg = s >= L ? 1 : -1;
      bnx = sg * ax; bny = sg * ay; bnz = sg * az;
    }
  }

  if (!(bestDepth > 0)) return false;
  out[0] = bestDepth; out[1] = bnx; out[2] = bny; out[3] = bnz;
  return true;
}

/**
 * Contact between a capsule segment (a->b, radius) — e.g. a strand link — and a static collider.
 * Writes [depth, nx, ny, nz, u] into out[0..4], where u in [0, 1] is along a->b.
 * Returns true if depth > 0.
 *
 * @param {StaticCollider} col
 * @param {number} ax
 * @param {number} ay
 * @param {number} az
 * @param {number} bx
 * @param {number} by
 * @param {number} bz
 * @param {number} radius
 * @param {Float64Array} out
 * @returns {boolean}
 */
export function capsuleVsCollider(col, ax, ay, az, bx, by, bz, radius, out) {
  switch (col.kind) {
    case "plane": {
      const [nx, ny, nz] = col.normal;
      const da = ax * nx + ay * ny + az * nz - col.offset;
      const db = bx * nx + by * ny + bz * nz - col.offset;
      const u = da <= db ? 0 : 1;
      const depth = radius - (u === 0 ? da : db);
      if (!(depth > 0)) return false;
      out[0] = depth; out[1] = nx; out[2] = ny; out[3] = nz; out[4] = u;
      return true;
    }
    case "capsule": {
      closestSegments(ax, ay, az, bx, by, bz, col.a[0], col.a[1], col.a[2], col.b[0], col.b[1], col.b[2], _seg);
      const d = Math.sqrt(_seg[5]);
      const sumR = radius + col.radius;
      if (d >= sumR) return false;
      out[0] = sumR - d;
      if (d > 1e-12) {
        out[1] = _seg[2] / d; out[2] = _seg[3] / d; out[3] = _seg[4] / d;
      } else {
        out[1] = 1; out[2] = 0; out[3] = 0;
      }
      out[4] = _seg[0];
      return true;
    }
    case "torus":
    case "cylinder": {
      // Sample 3 points along the link (0, 0.5, 1) — links are short (~4 cm) so checking endpoints + midpoint
      // catches thin rings/edges cleanly with minimal cost; refine around deepest if midpoint wins.
      let bestDepth = 0;
      let bnx = 0, bny = 0, bnz = 0, bu = 0;
      const dx = bx - ax, dy = by - ay, dz = bz - az;
      for (let k = 0; k < 3; k++) {
        const u = 0.5 * k;
        if (sphereVsCollider(col, ax + u * dx, ay + u * dy, az + u * dz, radius, _tmp4)) {
          if (_tmp4[0] > bestDepth) {
            bestDepth = _tmp4[0];
            bnx = _tmp4[1]; bny = _tmp4[2]; bnz = _tmp4[3];
            bu = u;
          }
        }
      }
      if (!(bestDepth > 0)) return false;
      out[0] = bestDepth; out[1] = bnx; out[2] = bny; out[3] = bnz; out[4] = bu;
      return true;
    }
  }
}

/**
 * Emit up to maxContacts contacts between a rigid body and a static collider.
 * Each contact is written as 7 floats into `contacts` at offset `count * 7`:
 *   [depth, nx, ny, nz, px, py, pz]
 * where (nx, ny, nz) pushes the rigid body away from the collider and (px, py, pz) is the world contact point.
 * Returns the number of contacts added.
 *
 * @param {import("./shapes.js").BodyShape} shape
 * @param {number} bx
 * @param {number} by
 * @param {number} bz
 * @param {number} qw
 * @param {number} qx
 * @param {number} qy
 * @param {number} qz
 * @param {StaticCollider} col
 * @param {Float64Array} contacts - flat buffer, stride 7
 * @param {number} startCount - existing count in contacts
 * @param {number} maxCount - maximum total count in contacts
 * @returns {number} number of contacts emitted
 */
export function bodyVsCollider(shape, bx, by, bz, qw, qx, qy, qz, col, contacts, startCount, maxCount) {
  let added = 0;
  const emit = (depth, nx, ny, nz, px, py, pz) => {
    if (!(depth > 0) || startCount + added >= maxCount) return;
    const o = (startCount + added) * 7;
    contacts[o] = depth;
    contacts[o + 1] = nx;
    contacts[o + 2] = ny;
    contacts[o + 3] = nz;
    contacts[o + 4] = px;
    contacts[o + 5] = py;
    contacts[o + 6] = pz;
    added++;
  };

  const bRad = shapeBoundingRadius(shape);

  if (col.kind === "plane") {
    const [nx, ny, nz] = col.normal;
    const centerDist = bx * nx + by * ny + bz * nz - col.offset;
    if (centerDist > bRad) return 0;

    if (shape.kind === "sphere") {
      const depth = shape.radius - centerDist;
      if (depth > 0) {
        emit(depth, nx, ny, nz, bx - nx * shape.radius, by - ny * shape.radius, bz - nz * shape.radius);
      }
      return added;
    }
    if (shape.kind === "capsule") {
      // Check both hemisphere centers along local +Z / -Z
      quatRotate(qw, qx, qy, qz, 0, 0, shape.halfLength, _tmp3, 0);
      const ax = bx - _tmp3[0], ay = by - _tmp3[1], az = bz - _tmp3[2];
      const cx = bx + _tmp3[0], cy = by + _tmp3[1], cz = bz + _tmp3[2];
      const da = ax * nx + ay * ny + az * nz - col.offset;
      const dc = cx * nx + cy * ny + cz * nz - col.offset;
      if (shape.radius - da > 0) {
        emit(shape.radius - da, nx, ny, nz, ax - nx * shape.radius, ay - ny * shape.radius, az - nz * shape.radius);
      }
      if (shape.radius - dc > 0) {
        emit(shape.radius - dc, nx, ny, nz, cx - nx * shape.radius, cy - ny * shape.radius, cz - nz * shape.radius);
      }
      return added;
    }
    if (shape.kind === "box") {
      const [hx, hy, hz] = shape.halfExtents;
      for (let sx = -1; sx <= 1; sx += 2) {
        for (let sy = -1; sy <= 1; sy += 2) {
          for (let sz = -1; sz <= 1; sz += 2) {
            quatRotate(qw, qx, qy, qz, sx * hx, sy * hy, sz * hz, _tmp3, 0);
            const wx = bx + _tmp3[0], wy = by + _tmp3[1], wz = bz + _tmp3[2];
            const dist = wx * nx + wy * ny + wz * nz - col.offset;
            if (dist < 0) emit(-dist, nx, ny, nz, wx, wy, wz);
          }
        }
      }
      return added;
    }
    if (shape.kind === "disc") {
      // Plane normal in disc local frame: q^-1 * n
      // Using conjugate of q:
      const tx = 2 * (-qy * nz + qz * ny);
      const ty = 2 * (-qz * nx + qx * nz);
      const tz = 2 * (-qx * ny + qy * nx);
      const nlx = nx + qw * tx + (-qy * tz + qz * ty);
      const nly = ny + qw * ty + (-qz * tx + qx * tz);
      const nlz = nz + qw * tz + (-qx * ty + qy * tx);

      const rhoN = Math.hypot(nlx, nly);
      const zSign = nlz >= 0 ? -1 : 1; // bottom face is toward -n_local
      const cz = zSign * shape.coreH;

      if (rhoN < 0.08 && shape.coreR > 1e-6) {
        // Nearly flat on plane: emit 4 evenly-spaced contacts around the flat face circle,
        // anchored at the deepest azimuth so small tilts level cleanly and flat rests stay rock-solid.
        const phi0 = rhoN > 1e-9 ? Math.atan2(-nly, -nlx) : 0;
        for (let k = 0; k < 4; k++) {
          const ang = phi0 + k * (0.5 * Math.PI);
          const lx = shape.coreR * Math.cos(ang) - shape.rimRadius * nlx;
          const ly = shape.coreR * Math.sin(ang) - shape.rimRadius * nly;
          const lz = cz - shape.rimRadius * nlz;
          quatRotate(qw, qx, qy, qz, lx, ly, lz, _tmp3, 0);
          const wx = bx + _tmp3[0], wy = by + _tmp3[1], wz = bz + _tmp3[2];
          const dist = wx * nx + wy * ny + wz * nz - col.offset;
          if (dist < 0) emit(-dist, nx, ny, nz, wx, wy, wz);
        }
      } else {
        // Tilted or edge-on: deepest support point on the rim
        const rx = rhoN > 1e-12 ? -nlx / rhoN : 1;
        const ry = rhoN > 1e-12 ? -nly / rhoN : 0;
        if (Math.abs(nlz) < 0.05 && shape.coreH > 1e-6) {
          // Edge-on: check both rim edges
          for (const sz of [-shape.coreH, shape.coreH]) {
            const lx = shape.coreR * rx - shape.rimRadius * nlx;
            const ly = shape.coreR * ry - shape.rimRadius * nly;
            const lz = sz - shape.rimRadius * nlz;
            quatRotate(qw, qx, qy, qz, lx, ly, lz, _tmp3, 0);
            const wx = bx + _tmp3[0], wy = by + _tmp3[1], wz = bz + _tmp3[2];
            const dist = wx * nx + wy * ny + wz * nz - col.offset;
            if (dist < 0) emit(-dist, nx, ny, nz, wx, wy, wz);
          }
        } else {
          const lx = shape.coreR * rx - shape.rimRadius * nlx;
          const ly = shape.coreR * ry - shape.rimRadius * nly;
          const lz = cz - shape.rimRadius * nlz;
          quatRotate(qw, qx, qy, qz, lx, ly, lz, _tmp3, 0);
          const wx = bx + _tmp3[0], wy = by + _tmp3[1], wz = bz + _tmp3[2];
          const dist = wx * nx + wy * ny + wz * nz - col.offset;
          if (dist < 0) emit(-dist, nx, ny, nz, wx, wy, wz);
        }
      }
      return added;
    }
  }

  if (col.kind === "capsule") {
    if (bodyVsCapsule(shape, bx, by, bz, qw, qx, qy, qz, col.a[0], col.a[1], col.a[2], col.b[0], col.b[1], col.b[2], col.radius, _capOut)) {
      emit(_capOut[0], _capOut[1], _capOut[2], _capOut[3], _capOut[4], _capOut[5], _capOut[6]);
    }
    return added;
  }

  if (col.kind === "torus") {
    // Quick bounding sphere check
    const dx = bx - col.center[0], dy = by - col.center[1], dz = bz - col.center[2];
    const maxD = col.majorRadius + col.minorRadius + bRad;
    if (dx * dx + dy * dy + dz * dz > maxD * maxD) return 0;

    if (shape.kind === "sphere") {
      if (sphereVsCollider(col, bx, by, bz, shape.radius, _tmp4)) {
        emit(_tmp4[0], _tmp4[1], _tmp4[2], _tmp4[3], bx - _tmp4[1] * shape.radius, by - _tmp4[2] * shape.radius, bz - _tmp4[3] * shape.radius);
      }
      return added;
    }

    // General body vs torus: sample torus centerline ring at 24 points, refine local minima with golden section.
    const N = 24;
    const step = (2 * Math.PI) / N;
    const sdVals = _ringSd;
    const [cx0, cy0, cz0] = col.center;
    const [ux, uy, uz] = col.u;
    const [vx, vy, vz] = col.v;
    const R = col.majorRadius;

    for (let i = 0; i < N; i++) {
      const ang = i * step;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      const px = cx0 + R * (ca * ux + sa * vx) - bx;
      const py = cy0 + R * (ca * uy + sa * vy) - by;
      const pz = cz0 + R * (ca * uz + sa * vz) - bz;
      // Rotate into body local
      const tx = 2 * (-qy * pz + qz * py);
      const ty = 2 * (-qz * px + qx * pz);
      const tz = 2 * (-qx * py + qy * px);
      const lx = px + qw * tx + (-qy * tz + qz * ty);
      const ly = py + qw * ty + (-qz * tx + qx * tz);
      const lz = pz + qw * tz + (-qx * ty + qy * tx);
      shapeLocalSD(shape, lx, ly, lz, _tmp4);
      sdVals[i] = _tmp4[0];
    }

    for (let i = 0; i < N; i++) {
      const prev = sdVals[(i + N - 1) % N];
      const cur = sdVals[i];
      const next = sdVals[(i + 1) % N];
      if (cur <= prev && cur <= next && cur < col.minorRadius + R * step) {
        // Golden section refine in [(i-1)*step, (i+1)*step]
        let lo = (i - 1) * step;
        let hi = (i + 1) * step;
        const evalAng = (ang) => {
          const ca = Math.cos(ang), sa = Math.sin(ang);
          const px = cx0 + R * (ca * ux + sa * vx) - bx;
          const py = cy0 + R * (ca * uy + sa * vy) - by;
          const pz = cz0 + R * (ca * uz + sa * vz) - bz;
          const tx = 2 * (-qy * pz + qz * py);
          const ty = 2 * (-qz * px + qx * pz);
          const tz = 2 * (-qx * py + qy * px);
          _loc[0] = px + qw * tx + (-qy * tz + qz * ty);
          _loc[1] = py + qw * ty + (-qz * tx + qx * tz);
          _loc[2] = pz + qw * tz + (-qx * ty + qy * tx);
          shapeLocalSD(shape, _loc[0], _loc[1], _loc[2], _tmp4);
          return _tmp4[0];
        };
        const phi = 0.6180339887498949;
        let x1 = hi - phi * (hi - lo);
        let x2 = lo + phi * (hi - lo);
        let f1 = evalAng(x1);
        let f2 = evalAng(x2);
        for (let it = 0; it < 10; it++) {
          if (f1 < f2) {
            hi = x2; x2 = x1; f2 = f1; x1 = hi - phi * (hi - lo); f1 = evalAng(x1);
          } else {
            lo = x1; x1 = x2; f1 = f2; x2 = lo + phi * (hi - lo); f2 = evalAng(x2);
          }
        }
        const bestAng = f1 < f2 ? x1 : x2;
        const sd = evalAng(bestAng);
        const depth = col.minorRadius - sd;
        if (depth > 0) {
          const nlx = _tmp4[1], nly = _tmp4[2], nlz = _tmp4[3];
          const slx = _loc[0] - sd * nlx;
          const sly = _loc[1] - sd * nly;
          const slz = _loc[2] - sd * nlz;
          quatRotate(qw, qx, qy, qz, -nlx, -nly, -nlz, _wNorm, 0);
          quatRotate(qw, qx, qy, qz, slx, sly, slz, _wPt, 0);
          emit(depth, _wNorm[0], _wNorm[1], _wNorm[2], bx + _wPt[0], by + _wPt[1], bz + _wPt[2]);
        }
      }
    }
    return added;
  }

  if (col.kind === "cylinder") {
    // Quick axial & radial cull
    const [ax, ay, az] = col.axis;
    const rx = bx - col.a[0], ry = by - col.a[1], rz = bz - col.a[2];
    const s = rx * ax + ry * ay + rz * az;
    const rMax = Math.max(col.radiusBottom, col.radiusTop);
    const halfWall = 0.5 * col.wallThickness;
    if (s < -bRad - halfWall || s > col.length + bRad + halfWall) return 0;
    const qx = rx - s * ax, qy = ry - s * ay, qz = rz - s * az;
    const rho = Math.hypot(qx, qy, qz);
    if (rho > rMax + bRad + halfWall) return 0;

    if (shape.kind === "sphere") {
      if (sphereVsCylinder(col, bx, by, bz, shape.radius, _tmp4)) {
        emit(_tmp4[0], _tmp4[1], _tmp4[2], _tmp4[3], bx - _tmp4[1] * shape.radius, by - _tmp4[2] * shape.radius, bz - _tmp4[3] * shape.radius);
      }
      return added;
    }

    // For outside solid cylinder (e.g., pole) against non-sphere, also test the cylinder axis segment as a capsule
    // when uniform radius, OR sample surface support points of the rigid body against sphereVsCylinder!
    if (shape.kind === "disc") {
      // Exact capsule check for uniform-radius outside cylinder (e.g. a pole) so a thin pole never slips between rim samples.
      if (col.side === "outside" && Math.abs(col.radiusBottom - col.radiusTop) < 1e-9) {
        const effR = col.radiusBottom + halfWall;
        if (bodyVsCapsule(shape, bx, by, bz, qw, qx, qy, qz, col.a[0], col.a[1], col.a[2], col.b[0], col.b[1], col.b[2], effR, _capOut)) {
          const u = _capOut[7];
          const okEnd = col.caps === "both" || (u > 1e-6 && u < 1 - 1e-6) || (u <= 1e-6 && col.caps === "bottom") || (u >= 1 - 1e-6 && col.caps === "top");
          if (okEnd) {
            emit(_capOut[0], _capOut[1], _capOut[2], _capOut[3], _capOut[4], _capOut[5], _capOut[6]);
            return added;
          }
        }
      }

      // Sample 16 points around the disc rim + center (top and bottom faces when coreH > 0)
      // Each sample point is a sphere of radius rimRadius at the core boundary.
      const N = 16;
      const step = (2 * Math.PI) / N;
      const cR = shape.coreR;
      const cH = shape.coreH;
      const rRim = shape.rimRadius;
      // Check center first (for bottom/top cap hits)
      if (cH > 1e-6) {
        for (const sz of [-cH, cH]) {
          quatRotate(qw, qx, qy, qz, 0, 0, sz, _tmp3, 0);
          const px = bx + _tmp3[0], py = by + _tmp3[1], pz = bz + _tmp3[2];
          if (sphereVsCylinder(col, px, py, pz, rRim, _tmp4)) {
            emit(_tmp4[0], _tmp4[1], _tmp4[2], _tmp4[3], px - _tmp4[1] * rRim, py - _tmp4[2] * rRim, pz - _tmp4[3] * rRim);
          }
        }
      } else {
        if (sphereVsCylinder(col, bx, by, bz, rRim, _tmp4)) {
          emit(_tmp4[0], _tmp4[1], _tmp4[2], _tmp4[3], bx - _tmp4[1] * rRim, by - _tmp4[2] * rRim, bz - _tmp4[3] * rRim);
        }
      }
      // Rim samples (at z = 0 if coreH is tiny, else both ±cH)
      const zList = cH > 1e-5 ? [-cH, cH] : [0];
      for (const sz of zList) {
        for (let i = 0; i < N; i++) {
          const ang = i * step;
          quatRotate(qw, qx, qy, qz, cR * Math.cos(ang), cR * Math.sin(ang), sz, _tmp3, 0);
          const px = bx + _tmp3[0], py = by + _tmp3[1], pz = bz + _tmp3[2];
          if (sphereVsCylinder(col, px, py, pz, rRim, _tmp4)) {
            emit(_tmp4[0], _tmp4[1], _tmp4[2], _tmp4[3], px - _tmp4[1] * rRim, py - _tmp4[2] * rRim, pz - _tmp4[3] * rRim);
          }
        }
      }
      return added;
    }

    if (shape.kind === "capsule") {
      quatRotate(qw, qx, qy, qz, 0, 0, shape.halfLength, _tmp3, 0);
      for (const sg of [-1, 0, 1]) {
        const px = bx + sg * _tmp3[0], py = by + sg * _tmp3[1], pz = bz + sg * _tmp3[2];
        if (sphereVsCylinder(col, px, py, pz, shape.radius, _tmp4)) {
          emit(_tmp4[0], _tmp4[1], _tmp4[2], _tmp4[3], px - _tmp4[1] * shape.radius, py - _tmp4[2] * shape.radius, pz - _tmp4[3] * shape.radius);
        }
      }
      return added;
    }

    if (shape.kind === "box") {
      const [hx, hy, hz] = shape.halfExtents;
      for (let sx = -1; sx <= 1; sx += 2) {
        for (let sy = -1; sy <= 1; sy += 2) {
          for (let sz = -1; sz <= 1; sz += 2) {
            quatRotate(qw, qx, qy, qz, sx * hx, sy * hy, sz * hz, _tmp3, 0);
            const px = bx + _tmp3[0], py = by + _tmp3[1], pz = bz + _tmp3[2];
            if (sphereVsCylinder(col, px, py, pz, 0, _tmp4)) {
              emit(_tmp4[0], _tmp4[1], _tmp4[2], _tmp4[3], px, py, pz);
            }
          }
        }
      }
      return added;
    }
  }

  return added;
}

const _ringSd = new Float64Array(24);
