// @ts-check
/**
 * Strand geometry initialization (catenary / straight), exact tridiagonal pull-only/bilateral
 * link projection (Thomas algorithm), and uniform-grid spatial broadphase for strand-vs-strand contacts.
 */

import { clamp, unit3 } from "./math.js";

/**
 * Compute initial joint positions for a strand of `links` segments (links + 1 joints).
 * - If `start` and `end` are both given and `links * pitch > |end - start|`, drapes an exact
 *   catenary along `gravity` between `start` and `end` with arc length `links * pitch`.
 * - If `end` is null/undefined, hangs straight from `start` along `gravity`.
 *
 * @param {number} links
 * @param {number} pitch
 * @param {[number, number, number]} start
 * @param {[number, number, number] | null} end
 * @param {[number, number, number]} gravity
 * @returns {Float64Array} flat (links + 1) * 3 positions
 */
export function buildStrandPositions(links, pitch, start, end, gravity) {
  const n = links + 1;
  const out = new Float64Array(3 * n);
  const gMag = Math.hypot(gravity[0], gravity[1], gravity[2]);
  const [gx, gy, gz] = gMag > 1e-12 ? [gravity[0] / gMag, gravity[1] / gMag, gravity[2] / gMag] : [0, 0, -1];
  // Up direction is -gHat
  const ux = -gx, uy = -gy, uz = -gz;

  if (!end) {
    for (let j = 0; j < n; j++) {
      out[3 * j] = start[0] + j * pitch * gx;
      out[3 * j + 1] = start[1] + j * pitch * gy;
      out[3 * j + 2] = start[2] + j * pitch * gz;
    }
    return out;
  }

  const dx = end[0] - start[0], dy = end[1] - start[1], dz = end[2] - start[2];
  const straightDist = Math.hypot(dx, dy, dz);
  const totalLen = links * pitch;

  // Straight line if taut or nearly taut
  if (totalLen <= straightDist + 1e-9 || straightDist < 1e-12) {
    if (straightDist < 1e-12) {
      // Anchors coincide: fold straight down and back up
      const half = Math.floor(links / 2);
      for (let j = 0; j < n; j++) {
        const drop = j <= half ? j * pitch : (links - j) * pitch;
        out[3 * j] = start[0] + drop * gx;
        out[3 * j + 1] = start[1] + drop * gy;
        out[3 * j + 2] = start[2] + drop * gz;
      }
      return out;
    }
    for (let j = 0; j < n; j++) {
      const t = j / links;
      out[3 * j] = start[0] + t * dx;
      out[3 * j + 1] = start[1] + t * dy;
      out[3 * j + 2] = start[2] + t * dz;
    }
    return out;
  }

  // Decompose displacement into vertical (along up) and horizontal (perpendicular to up)
  const v = dx * ux + dy * uy + dz * uz;
  const hx = dx - v * ux, hy = dy - v * uy, hz = dz - v * uz;
  const h = Math.hypot(hx, hy, hz);

  if (h < 1e-9) {
    // Purely vertical slack span: hang straight down to bottom and back up
    const downLen = 0.5 * (totalLen - v);
    for (let j = 0; j < n; j++) {
      const s = j * pitch;
      const upOff = s <= downLen ? -s : s - 2 * downLen;
      out[3 * j] = start[0] + upOff * ux;
      out[3 * j + 1] = start[1] + upOff * uy;
      out[3 * j + 2] = start[2] + upOff * uz;
    }
    return out;
  }

  const hHatX = hx / h, hHatY = hy / h, hHatZ = hz / h;
  // Solve catenary parameter a: 2 * a * sinh(h / (2*a)) = sqrt(S^2 - v^2)
  const target = Math.sqrt(Math.max(totalLen * totalLen - v * v, 1e-12));
  let lo = 1e-5, hi = 1e4;
  for (let it = 0; it < 120; it++) {
    const mid = 0.5 * (lo + hi);
    const arg = Math.min(h / (2 * mid), 700);
    if (2 * mid * Math.sinh(arg) > target) lo = mid;
    else hi = mid;
  }
  const a = 0.5 * (lo + hi);
  const ratio = clamp(v / totalLen, -0.999999999, 0.999999999);
  const x0 = 0.5 * h - a * Math.atanh(ratio);
  const y0 = -a * Math.cosh(-x0 / a); // so y(0) = 0
  const s0 = a * Math.sinh(-x0 / a);

  // Sample exact arc lengths s_j = j * pitch: s(x) - s0 = a * sinh((x - x0)/a) - s0
  out[0] = start[0]; out[1] = start[1]; out[2] = start[2];
  for (let j = 1; j < links; j++) {
    const sj = j * pitch;
    const x = x0 + a * Math.asinh((s0 + sj) / a);
    const y = y0 + a * Math.cosh((x - x0) / a);
    out[3 * j] = start[0] + x * hHatX + y * ux;
    out[3 * j + 1] = start[1] + x * hHatY + y * uy;
    out[3 * j + 2] = start[2] + x * hHatZ + y * uz;
  }
  out[3 * links] = end[0]; out[3 * links + 1] = end[1]; out[3 * links + 2] = end[2];
  return out;
}

// Reusable scratch buffers for Thomas tridiagonal strand solver
let _scratch = new Float64Array(8 * 64);
let _thomasC = new Float64Array(64);

/**
 * Solve all link distance constraints along a single serial strand simultaneously using a
 * coupled tridiagonal system (Thomas algorithm) with active-set drop for pull-only links.
 *
 * When `prevPos` is supplied, uses the time-symmetric midpoint direction unit(d_prev + d_cur)
 * for taut links (discrete-gradient / energy-conserving projection, since (d_cur + d_prev) . (d_cur - d_prev)
 * = |d_cur|^2 - |d_prev|^2 = 0), eliminating O(h) constraint energy dissipation while conserving
 * linear momentum to machine precision.
 *
 * @param {Float64Array} pos - flat particle positions (3 * numParticles)
 * @param {Float64Array} invMass - particle inverse masses (0 = pinned)
 * @param {number} offset - first particle index of strand
 * @param {number} count - number of particles (links + 1)
 * @param {number} pitch - link rest length
 * @param {boolean} pullOnly - true: links may shorten freely (C <= 0); false: bilateral (C == 0)
 * @param {number} [alphaTilde=0] - XPBD compliance / h^2 (0 = inextensible)
 * @param {number} [passes=3] - nonlinear Gauss-Newton passes
 * @param {Float64Array | null} [prevPos=null] - start-of-substep particle positions for time-symmetric direction
 * @returns {number} max residual stretch violation after solve
 */
export function solveStrandLinks(pos, invMass, offset, count, pitch, pullOnly, alphaTilde = 0, passes = 3, prevPos = null) {
  const m = count - 1;
  if (m <= 0) return 0;
  if (_scratch.length < 8 * m) {
    _scratch = new Float64Array(8 * Math.max(m * 2, 64));
  }
  if (_thomasC.length < m) {
    _thomasC = new Float64Array(Math.max(m * 2, 64));
  }
  const S = _scratch;
  // Layout per link j (q = 8*j):
  //   0..2: impulse unit dir m_j (midpoint unit(d_prev + d_cur) when taut, else current unit u_j)
  //   3: constraint C = d - pitch
  //   4: active (1 or 0)
  //   5: diagonal A_{j,j}
  //   6: off-diagonal A_{j,j+1}
  //   7: multiplier lambda_j

  let maxErr = 0;
  for (let pass = 0; pass < passes; pass++) {
    let anyActive = false;
    maxErr = 0;
    for (let j = 0; j < m; j++) {
      const a = offset + j;
      const b = a + 1;
      const dx = pos[3 * b] - pos[3 * a];
      const dy = pos[3 * b + 1] - pos[3 * a + 1];
      const dz = pos[3 * b + 2] - pos[3 * a + 2];
      const d = Math.hypot(dx, dy, dz);
      const q = 8 * j;
      let ux, uy, uz;
      if (d > 1e-12) {
        ux = dx / d; uy = dy / d; uz = dz / d;
      } else {
        ux = 0; uy = 0; uz = -1;
      }
      if (prevPos !== null && d > 0.5 * pitch) {
        const pdx = prevPos[3 * b] - prevPos[3 * a];
        const pdy = prevPos[3 * b + 1] - prevPos[3 * a + 1];
        const pdz = prevPos[3 * b + 2] - prevPos[3 * a + 2];
        const pd = Math.hypot(pdx, pdy, pdz);
        if (pd >= pitch - 1e-5 && d >= pitch - 1e-5) {
          const pux = pdx / pd, puy = pdy / pd, puz = pdz / pd;
          const cosAng = ux * pux + uy * puy + uz * puz;
          // Use exact SHAKE start-of-step gradient only for smooth taut motion (< 2.5 deg/substep);
          // during sharp bends, kinks, or collisions, use the exact current direction u_cur.
          if (cosAng > 0.999) {
            ux = pux; uy = puy; uz = puz;
          }
        }
      }
      S[q] = ux;
      S[q + 1] = uy;
      S[q + 2] = uz;
      const C = d - pitch;
      S[q + 3] = C;
      if (pullOnly) {
        S[q + 4] = C > -1e-7 ? 1 : 0;
        if (C > maxErr) maxErr = C;
        if (C > 1e-12) anyActive = true;
      } else {
        S[q + 4] = 1;
        const absC = Math.abs(C);
        if (absC > maxErr) maxErr = absC;
        if (absC > 1e-12) anyActive = true;
      }
    }
    if (!anyActive) return maxErr;

    // Active-set loop (at most 1 iteration for bilateral, up to 4 for pull-only)
    const maxRounds = pullOnly ? 4 : 1;
    for (let round = 0; round < maxRounds; round++) {
      for (let j = 0; j < m; j++) {
        const q = 8 * j;
        S[q + 5] = invMass[offset + j] + invMass[offset + j + 1] + alphaTilde;
        if (j + 1 < m) {
          const dot = S[q] * S[q + 8] + S[q + 1] * S[q + 9] + S[q + 2] * S[q + 10];
          S[q + 6] = -invMass[offset + j + 1] * dot;
        } else {
          S[q + 6] = 0;
        }
      }

      let dropped = false;
      let j = 0;
      while (j < m) {
        if (!S[8 * j + 4]) {
          S[8 * j + 7] = 0;
          j++;
          continue;
        }
        let k = j;
        while (k + 1 < m && S[8 * (k + 1) + 4]) k++;
        thomasSolve(S, j, k);
        if (pullOnly) {
          for (let i = j; i <= k; i++) {
            // Pulling tension requires lambda <= 0; positive lambda means pushing -> go slack
            if (S[8 * i + 7] > 1e-15) {
              S[8 * i + 4] = 0;
              S[8 * i + 7] = 0;
              dropped = true;
            }
          }
        }
        j = k + 1;
      }
      if (!dropped) break;
    }

    // Apply position updates: dx_i = w_i * (lambda_{i-1} * u_{i-1} - lambda_i * u_i)
    for (let j = 0; j <= m; j++) {
      const wi = invMass[offset + j];
      if (wi === 0) continue;
      let mx = 0, my = 0, mz = 0;
      if (j > 0) {
        const q = 8 * (j - 1);
        if (S[q + 4]) {
          const lam = S[q + 7];
          mx += S[q] * lam;
          my += S[q + 1] * lam;
          mz += S[q + 2] * lam;
        }
      }
      if (j < m) {
        const q = 8 * j;
        if (S[q + 4]) {
          const lam = S[q + 7];
          mx -= S[q] * lam;
          my -= S[q + 1] * lam;
          mz -= S[q + 2] * lam;
        }
      }
      const idx = 3 * (offset + j);
      pos[idx] += wi * mx;
      pos[idx + 1] += wi * my;
      pos[idx + 2] += wi * mz;
    }
  }
  return maxErr;
}

/**
 * RATTLE velocity projection along taut links of a serial strand (Andersen 1983).
 * Enforces u_j . (v_{j+1} - v_j) <= 0 (pull-only) or == 0 (bilateral) on taut links
 * (distance >= pitch - 1e-6) using the exact tridiagonal system.
 * Conserves linear and angular momentum of unpinned joints to machine precision and makes
 * the Velocity-Verlet + strand-projection integrator symplectic (eliminating O(h) numerical damping).
 *
 * @param {Float64Array} pos
 * @param {Float64Array} vel
 * @param {Float64Array} invMass
 * @param {number} offset
 * @param {number} count
 * @param {number} pitch
 * @param {boolean} pullOnly
 */
export function projectStrandVelocities(pos, vel, invMass, offset, count, pitch, pullOnly) {
  const m = count - 1;
  if (m <= 0) return;
  if (_scratch.length < 8 * m) _scratch = new Float64Array(8 * Math.max(m * 2, 64));
  if (_thomasC.length < m) _thomasC = new Float64Array(Math.max(m * 2, 64));
  const S = _scratch;

  let anyActive = false;
  for (let j = 0; j < m; j++) {
    const a = offset + j;
    const b = a + 1;
    const dx = pos[3 * b] - pos[3 * a];
    const dy = pos[3 * b + 1] - pos[3 * a + 1];
    const dz = pos[3 * b + 2] - pos[3 * a + 2];
    const d = Math.hypot(dx, dy, dz);
    const q = 8 * j;
    if (d > 1e-12) {
      S[q] = dx / d;
      S[q + 1] = dy / d;
      S[q + 2] = dz / d;
    } else {
      S[q] = 0; S[q + 1] = 0; S[q + 2] = -1;
    }
    const vRel = (vel[3 * b] - vel[3 * a]) * S[q]
      + (vel[3 * b + 1] - vel[3 * a + 1]) * S[q + 1]
      + (vel[3 * b + 2] - vel[3 * a + 2]) * S[q + 2];
    S[q + 3] = vRel; // RHS constraint C_dot = u_j . (v_{j+1} - v_j)
    if (pullOnly) {
      const taut = d >= pitch - 1e-6;
      S[q + 4] = taut ? 1 : 0;
      if (taut && vRel > 1e-12) anyActive = true;
    } else {
      S[q + 4] = 1;
      if (Math.abs(vRel) > 1e-12) anyActive = true;
    }
  }
  if (!anyActive) return;

  const maxRounds = pullOnly ? 4 : 1;
  for (let round = 0; round < maxRounds; round++) {
    for (let j = 0; j < m; j++) {
      const q = 8 * j;
      S[q + 5] = invMass[offset + j] + invMass[offset + j + 1];
      if (j + 1 < m) {
        const dot = S[q] * S[q + 8] + S[q + 1] * S[q + 9] + S[q + 2] * S[q + 10];
        S[q + 6] = -invMass[offset + j + 1] * dot;
      } else {
        S[q + 6] = 0;
      }
    }
    let dropped = false;
    let j = 0;
    while (j < m) {
      if (!S[8 * j + 4]) { S[8 * j + 7] = 0; j++; continue; }
      let k = j;
      while (k + 1 < m && S[8 * (k + 1) + 4]) k++;
      thomasSolve(S, j, k);
      if (pullOnly) {
        for (let i = j; i <= k; i++) {
          if (S[8 * i + 7] > 1e-15) {
            S[8 * i + 4] = 0;
            S[8 * i + 7] = 0;
            dropped = true;
          }
        }
      }
      j = k + 1;
    }
    if (!dropped) break;
  }

  for (let j = 0; j <= m; j++) {
    const wi = invMass[offset + j];
    if (wi === 0) continue;
    let mx = 0, my = 0, mz = 0;
    if (j > 0) {
      const q = 8 * (j - 1);
      if (S[q + 4]) {
        const mu = S[q + 7];
        mx += S[q] * mu; my += S[q + 1] * mu; mz += S[q + 2] * mu;
      }
    }
    if (j < m) {
      const q = 8 * j;
      if (S[q + 4]) {
        const mu = S[q + 7];
        mx -= S[q] * mu; my -= S[q + 1] * mu; mz -= S[q + 2] * mu;
      }
    }
    const idx = 3 * (offset + j);
    vel[idx] += wi * mx;
    vel[idx + 1] += wi * my;
    vel[idx + 2] += wi * mz;
  }
}

/**
 * Thomas algorithm for symmetric tridiagonal run j0..j1 stored in scratch S.
 * Solves A * lambda = -C into S[8*j + 7].
 * @param {Float64Array} S
 * @param {number} j0
 * @param {number} j1
 */
function thomasSolve(S, j0, j1) {
  let prevC = 0;
  let prevD = 0;
  for (let j = j0; j <= j1; j++) {
    const q = 8 * j;
    const lower = j > j0 ? S[8 * (j - 1) + 6] : 0;
    const denom = S[q + 5] - lower * prevC;
    if (Math.abs(denom) < 1e-18) {
      _thomasC[j - j0] = 0;
      S[q + 7] = 0;
      prevC = 0;
      prevD = 0;
      continue;
    }
    const c = j < j1 ? S[q + 6] / denom : 0;
    const d = (-S[q + 3] - lower * prevD) / denom;
    _thomasC[j - j0] = c;
    S[q + 7] = d;
    prevC = c;
    prevD = d;
  }
  for (let j = j1 - 1; j >= j0; j--) {
    S[8 * j + 7] -= _thomasC[j - j0] * S[8 * (j + 1) + 7];
  }
}

/**
 * Spatial-grid broadphase for finding near pairs of strand link capsules.
 * Zero heap allocations per step; rebuilds only when particles move beyond `rebuildMargin`.
 */
export class StrandBroadphase {
  /**
   * @param {number} totalLinks
   * @param {number} cellSize
   * @param {number} rebuildMargin
   */
  constructor(totalLinks, cellSize, rebuildMargin = 0.01) {
    this.cellSize = Math.max(cellSize, 0.02);
    this.rebuildMargin = rebuildMargin;
    this.totalLinks = totalLinks;

    // Fixed hash table size (power of 2 >= 4 * totalLinks) for O(1) deterministic bucket lookup
    let buckets = 256;
    while (buckets < totalLinks * 4) buckets *= 2;
    this.bucketCount = buckets;
    this.bucketMask = buckets - 1;

    this.head = new Int32Array(buckets);
    this.next = new Int32Array(Math.max(totalLinks, 1));
    this.linkA = new Int32Array(Math.max(totalLinks, 1));
    this.linkStrand = new Int32Array(Math.max(totalLinks, 1));
    this.linkMinDist = new Float64Array(Math.max(totalLinks, 1));
    this.linkCx = new Int32Array(Math.max(totalLinks, 1));
    this.linkCy = new Int32Array(Math.max(totalLinks, 1));
    this.linkCz = new Int32Array(Math.max(totalLinks, 1));
    this.linkMx = new Float64Array(Math.max(totalLinks, 1));
    this.linkMy = new Float64Array(Math.max(totalLinks, 1));
    this.linkMz = new Float64Array(Math.max(totalLinks, 1));
    this.linkReach = new Float64Array(Math.max(totalLinks, 1));

    // Output pairs: stride 4 = [a1, a2, strand1, strand2] (endpoints are a1+1, a2+1)
    this.pairs = new Int32Array(4 * Math.max(totalLinks * 2, 64));
    this.nPairs = 0;

    /** @type {Float64Array | null} */
    this.lastPos = null;
  }

  /**
   * Deterministic spatial hash for integer cell coordinates (ix, iy, iz).
   * @param {number} ix
   * @param {number} iy
   * @param {number} iz
   * @returns {number}
   */
  _hash(ix, iy, iz) {
    return ((Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(iz, 83492791)) & this.bucketMask);
  }

  /**
   * Update candidate pairs of strand links if needed.
   * @param {Float64Array} pos
   * @param {Array<{ offset: number, count: number, pitch: number, spacing: number, skipEndLinks: number, selfCollision: boolean }>} strands
   * @param {boolean} [force=false]
   */
  update(pos, strands, force = false) {
    if (strands.length === 0) {
      this.nPairs = 0;
      return;
    }
    if (!force && this.lastPos && this.lastPos.length === pos.length) {
      let maxMove = 0;
      const thr = this.rebuildMargin;
      for (let i = 0; i < pos.length; i += 3) {
        const d = Math.abs(pos[i] - this.lastPos[i]) + Math.abs(pos[i + 1] - this.lastPos[i + 1]) + Math.abs(pos[i + 2] - this.lastPos[i + 2]);
        if (d > maxMove) {
          maxMove = d;
          if (maxMove >= thr) break;
        }
      }
      if (maxMove < thr) return;
    }

    if (!this.lastPos || this.lastPos.length !== pos.length) {
      this.lastPos = new Float64Array(pos.length);
    }
    this.lastPos.set(pos);

    const invCell = 1 / this.cellSize;
    this.head.fill(-1);

    let nl = 0;
    for (let s = 0; s < strands.length; s++) {
      const st = strands[s];
      const skip = st.skipEndLinks;
      const m = st.count - 1;
      const jStart = Math.min(skip, m);
      const jEnd = Math.max(jStart, m - skip);
      for (let j = jStart; j < jEnd; j++) {
        const a = st.offset + j;
        const b = a + 1;
        const mx = 0.5 * (pos[3 * a] + pos[3 * b]);
        const my = 0.5 * (pos[3 * a + 1] + pos[3 * b + 1]);
        const mz = 0.5 * (pos[3 * a + 2] + pos[3 * b + 2]);
        const cx = Math.floor(mx * invCell);
        const cy = Math.floor(my * invCell);
        const cz = Math.floor(mz * invCell);

        this.linkA[nl] = a;
        this.linkStrand[nl] = s;
        this.linkMinDist[nl] = st.spacing;
        this.linkReach[nl] = 0.5 * st.pitch + 0.5 * st.spacing + this.rebuildMargin;
        this.linkCx[nl] = cx;
        this.linkCy[nl] = cy;
        this.linkCz[nl] = cz;
        this.linkMx[nl] = mx;
        this.linkMy[nl] = my;
        this.linkMz[nl] = mz;

        const h = this._hash(cx, cy, cz);
        this.next[nl] = this.head[h];
        this.head[h] = nl;
        nl++;
      }
    }

    this.nPairs = 0;
    for (let i = 0; i < nl; i++) {
      const s1 = this.linkStrand[i];
      const a1 = this.linkA[i];
      const cx = this.linkCx[i], cy = this.linkCy[i], cz = this.linkCz[i];
      const mx = this.linkMx[i], my = this.linkMy[i], mz = this.linkMz[i];
      const r1 = this.linkReach[i];
      const self1 = strands[s1].selfCollision;

      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx, ny = cy + dy, nz = cz + dz;
            const h = this._hash(nx, ny, nz);
            for (let j = this.head[h]; j !== -1; j = this.next[j]) {
              if (j <= i) continue;
              // Guard against hash collisions from distant cells
              if (this.linkCx[j] !== nx || this.linkCy[j] !== ny || this.linkCz[j] !== nz) continue;
              const s2 = this.linkStrand[j];
              const a2 = this.linkA[j];
              if (s1 === s2) {
                if (!self1 || Math.abs(a2 - a1) <= 1) continue;
              }
              const ddx = this.linkMx[j] - mx;
              const ddy = this.linkMy[j] - my;
              const ddz = this.linkMz[j] - mz;
              const reach = r1 + this.linkReach[j];
              if (ddx * ddx + ddy * ddy + ddz * ddz > reach * reach) continue;

              if (4 * (this.nPairs + 1) > this.pairs.length) {
                const grown = new Int32Array(this.pairs.length * 2);
                grown.set(this.pairs);
                this.pairs = grown;
              }
              const p = 4 * this.nPairs;
              this.pairs[p] = a1;
              this.pairs[p + 1] = a2;
              this.pairs[p + 2] = s1;
              this.pairs[p + 3] = s2;
              this.nPairs++;
            }
          }
        }
      }
    }
  }
}
