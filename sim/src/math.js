// @ts-check
/**
 * Vector, quaternion, inertia, and segment geometry helpers.
 * Pure ES module, zero dependencies, allocation-free hot-path primitives.
 */

/** @typedef {[number, number, number]} Vec3 */
/** @typedef {[number, number, number, number]} Quat */

/**
 * Clamp x into [lo, hi].
 * @param {number} x
 * @param {number} lo
 * @param {number} hi
 * @returns {number}
 */
export function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

/**
 * Normalize a 3-vector in place or return a new unit array.
 * @param {number} x
 * @param {number} y
 * @param {number} z
 * @returns {Vec3}
 */
export function unit3(x, y, z) {
  const l = Math.hypot(x, y, z);
  if (l < 1e-15) return [0, 0, 1];
  return [x / l, y / l, z / l];
}

/**
 * Build an orthonormal basis (u, v, n) given unit normal n.
 * @param {number} nx
 * @param {number} ny
 * @param {number} nz
 * @param {Float64Array} out - writes [ux, uy, uz, vx, vy, vz] starting at offset
 * @param {number} [offset=0]
 */
export function orthoBasis(nx, ny, nz, out, offset = 0) {
  // Choose axis least aligned with n
  let ax = 0, ay = 0, az = 0;
  if (Math.abs(nx) < 0.9) ax = 1;
  else ay = 1;
  // u = normalize(n x a)
  let ux = ny * az - nz * ay;
  let uy = nz * ax - nx * az;
  let uz = nx * ay - ny * ax;
  const ul = Math.hypot(ux, uy, uz);
  ux /= ul; uy /= ul; uz /= ul;
  // v = n x u
  const vx = ny * uz - nz * uy;
  const vy = nz * ux - nx * uz;
  const vz = nx * uy - ny * ux;
  out[offset] = ux;
  out[offset + 1] = uy;
  out[offset + 2] = uz;
  out[offset + 3] = vx;
  out[offset + 4] = vy;
  out[offset + 5] = vz;
}

/**
 * Rotate vector (vx, vy, vz) by unit quaternion (qw, qx, qy, qz): q * v * q^-1.
 * Writes result into out[off..off+2].
 * @param {number} qw
 * @param {number} qx
 * @param {number} qy
 * @param {number} qz
 * @param {number} vx
 * @param {number} vy
 * @param {number} vz
 * @param {Float64Array} out
 * @param {number} [off=0]
 */
export function quatRotate(qw, qx, qy, qz, vx, vy, vz, out, off = 0) {
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  out[off] = vx + qw * tx + (qy * tz - qz * ty);
  out[off + 1] = vy + qw * ty + (qz * tx - qx * tz);
  out[off + 2] = vz + qw * tz + (qx * ty - qy * tx);
}

/**
 * Rotate vector (vx, vy, vz) by inverse (conjugate) of unit quaternion (qw, qx, qy, qz).
 * Writes result into out[off..off+2].
 * @param {number} qw
 * @param {number} qx
 * @param {number} qy
 * @param {number} qz
 * @param {number} vx
 * @param {number} vy
 * @param {number} vz
 * @param {Float64Array} out
 * @param {number} [off=0]
 */
export function quatInvRotate(qw, qx, qy, qz, vx, vy, vz, out, off = 0) {
  const tx = 2 * (-qy * vz + qz * vy);
  const ty = 2 * (-qz * vx + qx * vz);
  const tz = 2 * (-qx * vy + qy * vx);
  out[off] = vx + qw * tx + (-qy * tz + qz * ty);
  out[off + 1] = vy + qw * ty + (-qz * tx + qx * tz);
  out[off + 2] = vz + qw * tz + (-qx * ty + qy * tx);
}

/**
 * Multiply two quaternions a * b and write into out[off..off+3].
 * @param {number} aw
 * @param {number} ax
 * @param {number} ay
 * @param {number} az
 * @param {number} bw
 * @param {number} bx
 * @param {number} by
 * @param {number} bz
 * @param {Float64Array} out
 * @param {number} [off=0]
 */
export function quatMul(aw, ax, ay, az, bw, bx, by, bz, out, off = 0) {
  out[off] = aw * bw - ax * bx - ay * by - az * bz;
  out[off + 1] = aw * bx + ax * bw + ay * bz - az * by;
  out[off + 2] = aw * by - ax * bz + ay * bw + az * bx;
  out[off + 3] = aw * bz + ax * by - ay * bx + az * bw;
}

/**
 * Normalize quaternion at buf[off..off+3] in place.
 * @param {Float64Array} buf
 * @param {number} off
 */
export function quatNormalizeInPlace(buf, off) {
  const w = buf[off], x = buf[off + 1], y = buf[off + 2], z = buf[off + 3];
  const l = Math.hypot(w, x, y, z);
  if (l < 1e-15) {
    buf[off] = 1; buf[off + 1] = 0; buf[off + 2] = 0; buf[off + 3] = 0;
    return;
  }
  const inv = 1 / l;
  buf[off] = w * inv;
  buf[off + 1] = x * inv;
  buf[off + 2] = y * inv;
  buf[off + 3] = z * inv;
}

/**
 * Build a unit quaternion from axis (assumed unit) and angle (radians).
 * @param {Vec3} axis
 * @param {number} angle
 * @returns {Quat}
 */
export function quatFromAxisAngle(axis, angle) {
  const [ux, uy, uz] = unit3(axis[0], axis[1], axis[2]);
  const half = 0.5 * angle;
  const s = Math.sin(half);
  return [Math.cos(half), ux * s, uy * s, uz * s];
}

/**
 * Apply small world rotation vector (dtx, dty, dtz) to quaternion stored at buf[off..off+3]:
 * q <- normalize(q + 0.5 * (0, dtheta) * q).
 * @param {Float64Array} buf
 * @param {number} off
 * @param {number} dtx
 * @param {number} dty
 * @param {number} dtz
 */
export function quatApplyWorldDelta(buf, off, dtx, dty, dtz) {
  const qw = buf[off], qx = buf[off + 1], qy = buf[off + 2], qz = buf[off + 3];
  const nw = qw + 0.5 * (-dtx * qx - dty * qy - dtz * qz);
  const nx = qx + 0.5 * (dtx * qw + dty * qz - dtz * qy);
  const ny = qy + 0.5 * (dty * qw + dtz * qx - dtx * qz);
  const nz = qz + 0.5 * (dtz * qw + dtx * qy - dty * qx);
  const l = Math.hypot(nw, nx, ny, nz);
  if (l > 1e-15) {
    const inv = 1 / l;
    buf[off] = nw * inv;
    buf[off + 1] = nx * inv;
    buf[off + 2] = ny * inv;
    buf[off + 3] = nz * inv;
  }
}

/**
 * Compute world-frame I^-1 * v for a body with unit quaternion (qw, qx, qy, qz)
 * and body-frame inverse principal inertia (iix, iiy, iiz).
 * Writes result into out[off..off+2].
 * @param {number} qw
 * @param {number} qx
 * @param {number} qy
 * @param {number} qz
 * @param {number} iix
 * @param {number} iiy
 * @param {number} iiz
 * @param {number} vx
 * @param {number} vy
 * @param {number} vz
 * @param {Float64Array} out
 * @param {number} [off=0]
 */
export function invInertiaMulWorld(qw, qx, qy, qz, iix, iiy, iiz, vx, vy, vz, out, off = 0) {
  // v_body = q^-1 * v
  const tx = 2 * (-qy * vz + qz * vy);
  const ty = 2 * (-qz * vx + qx * vz);
  const tz = 2 * (-qx * vy + qy * vx);
  const bx = (vx + qw * tx + (-qy * tz + qz * ty)) * iix;
  const by = (vy + qw * ty + (-qz * tx + qx * tz)) * iiy;
  const bz = (vz + qw * tz + (-qx * ty + qy * tx)) * iiz;
  // out = q * b
  const sx = 2 * (qy * bz - qz * by);
  const sy = 2 * (qz * bx - qx * bz);
  const sz = 2 * (qx * by - qy * bx);
  out[off] = bx + qw * sx + (qy * sz - qz * sy);
  out[off + 1] = by + qw * sy + (qz * sx - qx * sz);
  out[off + 2] = bz + qw * sz + (qx * sy - qy * sx);
}

/**
 * Generalized inverse mass of a rigid body for a point impulse along unit vector n at world lever r:
 * w_gen = invMass + (r x n) . (I_world^-1 * (r x n)).
 * @param {number} invMass
 * @param {number} qw
 * @param {number} qx
 * @param {number} qy
 * @param {number} qz
 * @param {number} iix
 * @param {number} iiy
 * @param {number} iiz
 * @param {number} rx
 * @param {number} ry
 * @param {number} rz
 * @param {number} nx
 * @param {number} ny
 * @param {number} nz
 * @returns {number}
 */
export function bodyGenInvMass(invMass, qw, qx, qy, qz, iix, iiy, iiz, rx, ry, rz, nx, ny, nz) {
  if (invMass === 0) return 0;
  const cx = ry * nz - rz * ny;
  const cy = rz * nx - rx * nz;
  const cz = rx * ny - ry * nx;
  // c_body = q^-1 * c
  const tx = 2 * (-qy * cz + qz * cy);
  const ty = 2 * (-qz * cx + qx * cz);
  const tz = 2 * (-qx * cy + qy * cx);
  const bx = cx + qw * tx + (-qy * tz + qz * ty);
  const by = cy + qw * ty + (-qz * tx + qx * tz);
  const bz = cz + qw * tz + (-qx * ty + qy * tx);
  return invMass + bx * bx * iix + by * by * iiy + bz * bz * iiz;
}

/**
 * Angular generalized inverse mass along unit vector n: n . (I_world^-1 * n).
 * @param {number} qw
 * @param {number} qx
 * @param {number} qy
 * @param {number} qz
 * @param {number} iix
 * @param {number} iiy
 * @param {number} iiz
 * @param {number} nx
 * @param {number} ny
 * @param {number} nz
 * @returns {number}
 */
export function bodyAngInvMass(qw, qx, qy, qz, iix, iiy, iiz, nx, ny, nz) {
  const tx = 2 * (-qy * nz + qz * ny);
  const ty = 2 * (-qz * nx + qx * nz);
  const tz = 2 * (-qx * ny + qy * nx);
  const bx = nx + qw * tx + (-qy * tz + qz * ty);
  const by = ny + qw * ty + (-qz * tx + qx * tz);
  const bz = nz + qw * tz + (-qx * ty + qy * tx);
  return bx * bx * iix + by * by * iiy + bz * bz * iiz;
}

/**
 * Closest points between two line segments P1(s) = a1 + s*(b1-a1) and P2(t) = a2 + t*(b2-a2),
 * s, t in [0, 1].
 * Writes [s, t, dx, dy, dz, distSq] into out[0..5], where (dx, dy, dz) = P1(s) - P2(t).
 * @param {number} a1x
 * @param {number} a1y
 * @param {number} a1z
 * @param {number} b1x
 * @param {number} b1y
 * @param {number} b1z
 * @param {number} a2x
 * @param {number} a2y
 * @param {number} a2z
 * @param {number} b2x
 * @param {number} b2y
 * @param {number} b2z
 * @param {Float64Array} out
 */
export function closestSegments(a1x, a1y, a1z, b1x, b1y, b1z, a2x, a2y, a2z, b2x, b2y, b2z, out) {
  const d1x = b1x - a1x, d1y = b1y - a1y, d1z = b1z - a1z;
  const d2x = b2x - a2x, d2y = b2y - a2y, d2z = b2z - a2z;
  const rx = a1x - a2x, ry = a1y - a2y, rz = a1z - a2z;
  const a = d1x * d1x + d1y * d1y + d1z * d1z;
  const e = d2x * d2x + d2y * d2y + d2z * d2z;
  const f = d2x * rx + d2y * ry + d2z * rz;

  let s = 0, t = 0;
  if (a <= 1e-18 && e <= 1e-18) {
    s = 0; t = 0;
  } else if (a <= 1e-18) {
    s = 0;
    t = clamp(f / e, 0, 1);
  } else {
    const c = d1x * rx + d1y * ry + d1z * rz;
    if (e <= 1e-18) {
      t = 0;
      s = clamp(-c / a, 0, 1);
    } else {
      const b = d1x * d2x + d1y * d2y + d1z * d2z;
      const denom = a * e - b * b;
      s = denom > 1e-18 ? clamp((b * f - c * e) / denom, 0, 1) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp(-c / a, 0, 1);
      } else if (t > 1) {
        t = 1;
        s = clamp((b - c) / a, 0, 1);
      }
    }
  }
  const dx = a1x + s * d1x - (a2x + t * d2x);
  const dy = a1y + s * d1y - (a2y + t * d2y);
  const dz = a1z + s * d1z - (a2z + t * d2z);
  out[0] = s;
  out[1] = t;
  out[2] = dx;
  out[3] = dy;
  out[4] = dz;
  out[5] = dx * dx + dy * dy + dz * dz;
}

/**
 * Closest point on segment A-B to point P.
 * Writes [u, dx, dy, dz, distSq] into out[0..4], where (dx, dy, dz) = P - (A + u*(B-A)).
 * @param {number} px
 * @param {number} py
 * @param {number} pz
 * @param {number} ax
 * @param {number} ay
 * @param {number} az
 * @param {number} bx
 * @param {number} by
 * @param {number} bz
 * @param {Float64Array} out
 */
export function closestPointSegment(px, py, pz, ax, ay, az, bx, by, bz, out) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const lenSq = abx * abx + aby * aby + abz * abz;
  let u = 0;
  if (lenSq > 1e-18) {
    u = clamp(((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / lenSq, 0, 1);
  }
  const dx = px - (ax + u * abx);
  const dy = py - (ay + u * aby);
  const dz = pz - (az + u * abz);
  out[0] = u;
  out[1] = dx;
  out[2] = dy;
  out[3] = dz;
  out[4] = dx * dx + dy * dy + dz * dz;
}
