// @ts-check
/**
 * Core deterministic XPBD World:
 * - Particles, rigid bodies (sphere, capsule, box, disc), strands (pull-only / bilateral),
 *   static colliders (plane, capsule, cylinder shell, torus), springs, distance constraints,
 *   attachments, revolute & prismatic joints.
 * - Material-pair Coulomb friction & restitution.
 * - Fixed time step & substep count; zero heap allocations inside the substep loop.
 */

import {
  bodyGenInvMass,
  closestSegments,
  invInertiaMulWorld,
  quatApplyWorldDelta,
  quatFromAxisAngle,
  quatInvRotate,
  quatMul,
  quatNormalizeInPlace,
  quatRotate,
} from "./math.js";
import { evaluateTrack } from "./tracks.js";
import { bodyVsCapsule, normalizeShape, shapeBoundingRadius, shapeInertia } from "./shapes.js";
import { bodyVsCollider, capsuleVsCollider, normalizeCollider, sphereVsCollider } from "./colliders.js";
import { buildStrandPositions, projectStrandVelocities, solveStrandLinks, StrandBroadphase } from "./strands.js";
import {
  initJointFrames,
  solveAttachment,
  solveDistanceConstraint,
  solveJointPosition,
  solveJointVelocity,
  solveSpring,
} from "./constraints.js";

// Scratch buffers for hot-path math (module-level, single-threaded JS)
const _vec3a = new Float64Array(3);
const _vec3b = new Float64Array(3);
const _vec3c = new Float64Array(3);
const _capOut = new Float64Array(8);
const _colOut = new Float64Array(5);
const _segOut = new Float64Array(6);

/**
 * Resolve material pair (friction, restitution) between two material names.
 * Uses explicit override if defined; otherwise geometric mean for friction and arithmetic mean for restitution.
 */
export class MaterialTable {
  /**
   * @param {Record<string, { friction?: number, restitution?: number }>} [materials]
   * @param {Array<{ a: string, b: string, friction?: number, restitution?: number }>} [pairs]
   */
  constructor(materials = {}, pairs = []) {
    /** @type {Map<string, { friction: number, restitution: number }>} */
    this.materials = new Map();
    this.materials.set("default", { friction: 0.3, restitution: 0.0 });
    for (const [name, def] of Object.entries(materials)) {
      this.materials.set(name, {
        friction: def.friction ?? 0.3,
        restitution: def.restitution ?? 0.0,
      });
    }
    /** @type {Map<string, { friction: number, restitution: number }>} */
    this.pairs = new Map();
    /** @type {Map<string, { friction: number, restitution: number }>} */
    this._cache = new Map();
    for (const p of pairs) {
      this.setPair(p.a, p.b, p.friction, p.restitution);
    }
  }

  /**
   * @param {string} a
   * @param {string} b
   * @returns {string}
   */
  _key(a, b) {
    return a <= b ? `${a}\0${b}` : `${b}\0${a}`;
  }

  /**
   * @param {string} a
   * @param {string} b
   * @param {number | undefined} friction
   * @param {number | undefined} restitution
   */
  setPair(a, b, friction, restitution) {
    const base = this.get(a, b);
    this.pairs.set(this._key(a, b), {
      friction: friction !== undefined ? friction : base.friction,
      restitution: restitution !== undefined ? restitution : base.restitution,
    });
    this._cache.clear();
  }

  /**
   * @param {string} a
   * @param {string} b
   * @returns {{ friction: number, restitution: number }}
   */
  get(a, b) {
    const key = this._key(a, b);
    const cached = this._cache.get(key);
    if (cached) return cached;
    const explicit = this.pairs.get(key);
    if (explicit) {
      this._cache.set(key, explicit);
      return explicit;
    }
    const ma = this.materials.get(a) ?? this.materials.get("default");
    const mb = this.materials.get(b) ?? this.materials.get("default");
    const res = {
      friction: Math.sqrt(Math.max(0, ma.friction * mb.friction)),
      restitution: 0.5 * (ma.restitution + mb.restitution),
    };
    this._cache.set(key, res);
    return res;
  }
}

export class World {
  /**
   * @param {object} [opts]
   * @param {[number, number, number]} [opts.gravity]
   * @param {number} [opts.step]
   * @param {number} [opts.substeps]
   * @param {number} [opts.iterations]
   * @param {number} [opts.bounceThreshold] - override bounce threshold (m/s); default 2 * |g| * h
   * @param {Record<string, { friction?: number, restitution?: number }>} [opts.materials]
   * @param {Array<{ a: string, b: string, friction?: number, restitution?: number }>} [opts.materialPairs]
   */
  constructor(opts = {}) {
    /** @type {[number, number, number]} */
    this.gravity = opts.gravity ? [opts.gravity[0], opts.gravity[1], opts.gravity[2]] : [0, 0, -9.81];
    this.dt = opts.step ?? 1 / 120;
    this.substeps = opts.substeps ?? 8;
    this.iterations = opts.iterations ?? 2;
    this.bounceThresholdOverride = opts.bounceThreshold;

    this.stepCount = 0;
    this.time = 0;

    this.materials = new MaterialTable(opts.materials, opts.materialPairs);

    // --- Particle SoA buffers ---
    this.numParticles = 0;
    this._pCap = 64;
    this.pPos = new Float64Array(3 * this._pCap);
    this.pPrev = new Float64Array(3 * this._pCap);
    this.pVel = new Float64Array(3 * this._pCap);
    this.pPreVel = new Float64Array(3 * this._pCap);
    this.pInvMass = new Float64Array(this._pCap);
    this.pRadius = new Float64Array(this._pCap);
    this.pDamping = new Float64Array(this._pCap);
    /** @type {string[]} */
    this.pMaterial = [];
    /** @type {boolean[]} */
    this.pStandalone = [];
    /** @type {Map<string, number>} */
    this.particleById = new Map();

    // --- Rigid body SoA buffers ---
    this.numBodies = 0;
    this._bCap = 16;
    this.bPos = new Float64Array(3 * this._bCap);
    this.bPrevPos = new Float64Array(3 * this._bCap);
    this.bQuat = new Float64Array(4 * this._bCap);
    this.bPrevQuat = new Float64Array(4 * this._bCap);
    this.bVel = new Float64Array(3 * this._bCap);
    this.bPreVel = new Float64Array(3 * this._bCap);
    this.bOmega = new Float64Array(3 * this._bCap);
    this.bPreOmega = new Float64Array(3 * this._bCap);
    this.bInvMass = new Float64Array(this._bCap);
    this.bInertia = new Float64Array(3 * this._bCap);
    this.bInvInertia = new Float64Array(3 * this._bCap);
    this.bLinDamping = new Float64Array(this._bCap);
    this.bAngDamping = new Float64Array(this._bCap);
    this.bBoundRad = new Float64Array(this._bCap);
    /** @type {string[]} */
    this.bId = [];
    /** @type {import("./shapes.js").BodyShape[]} */
    this.bShape = [];
    /** @type {string[]} */
    this.bMaterial = [];
    /** @type {Map<string, number>} */
    this.bodyById = new Map();

    // --- Strands ---
    /**
     * @type {Array<{
     *   id: string, offset: number, count: number, links: number,
     *   pitch: number, linkMass: number, linkRadius: number, spacing: number,
     *   pullOnly: boolean, compliance: number, airDamping: number,
     *   material: string, skipEndLinks: number, selfCollision: boolean
     * }>}
     */
    this.strands = [];
    /** @type {Map<string, number>} */
    this.strandById = new Map();
    /** @type {StrandBroadphase | null} */
    this._broadphase = null;
    this._broadphaseDirty = true;

    // --- Static colliders ---
    /** @type {import("./colliders.js").StaticCollider[]} */
    this.colliders = [];
    /** @type {Array<[number, number, number, number, number, number]>} */
    this.colliderBounds = [];
    /** @type {Map<string, number>} */
    this.colliderById = new Map();

    // --- Constraints ---
    /** @type {any[]} */
    this.distanceConstraints = [];
    /** @type {any[]} */
    this.springs = [];
    /** @type {any[]} */
    this.attachments = [];
    /** @type {Set<string>} */
    this._bodyParticleIgnore = new Set();
    /** @type {any[]} */
    this.joints = [];
    /** @type {Map<string, number>} */
    this.jointById = new Map();

    // --- Keyframed tracks (kinematic joint & body playback) ---
    /** @type {Map<string, import("./tracks.js").TrackSpec>} */
    this.tracks = new Map();
    /** @type {{ trackId: string, opts: import("./tracks.js").TrackPlayOptions } | null} */
    this.activeTrack = null;

    // --- Contact scratch buffers (grown on demand, zero allocs in steady state) ---
    // Rigid body vs static collider: stride 15:
    //   [bi, colIdx, lx, ly, lz, nx, ny, nz, surfRef, lamN, vnPre, accumJn, rx, ry, rz]
    this._bcContacts = new Float64Array(15 * 64);
    this._nBcContacts = 0;
    this._rawBc = new Float64Array(7 * 32);

    // Rigid body vs strand link: stride 14:
    //   [bi, a, b, strandIdx, u, nx, ny, nz, rx, ry, rz, lamN, vnPre, active]
    this._blContacts = new Float64Array(14 * 128);
    this._nBlContacts = 0;

    // Strand vs strand active contacts this substep: stride 11:
    //   [a1, a2, s1, s2, s, t, nx, ny, nz, lamN, vnPre]
    this._ssContacts = new Float64Array(11 * 256);
    this._nSsContacts = 0;

    // Strand link / particle vs static collider contacts this substep: stride 10:
    //   [a, b, colIdx, strandIdx (-1 for standalone), u, nx, ny, nz, lamN, vnPre]
    this._scContacts = new Float64Array(10 * 256);
    this._nScContacts = 0;
  }

  /** @param {number} needed */
  _ensureParticleCap(needed) {
    if (needed <= this._pCap) return;
    let cap = this._pCap;
    while (cap < needed) cap *= 2;
    const grow = (arr, stride) => {
      const next = new Float64Array(cap * stride);
      next.set(arr);
      return next;
    };
    this.pPos = grow(this.pPos, 3);
    this.pPrev = grow(this.pPrev, 3);
    this.pVel = grow(this.pVel, 3);
    this.pPreVel = grow(this.pPreVel, 3);
    this.pInvMass = grow(this.pInvMass, 1);
    this.pRadius = grow(this.pRadius, 1);
    this.pDamping = grow(this.pDamping, 1);
    this._pCap = cap;
  }

  /** @param {number} needed */
  _ensureBodyCap(needed) {
    if (needed <= this._bCap) return;
    let cap = this._bCap;
    while (cap < needed) cap *= 2;
    const grow = (arr, stride) => {
      const next = new Float64Array(cap * stride);
      next.set(arr);
      return next;
    };
    this.bPos = grow(this.bPos, 3);
    this.bPrevPos = grow(this.bPrevPos, 3);
    this.bQuat = grow(this.bQuat, 4);
    this.bPrevQuat = grow(this.bPrevQuat, 4);
    this.bVel = grow(this.bVel, 3);
    this.bPreVel = grow(this.bPreVel, 3);
    this.bOmega = grow(this.bOmega, 3);
    this.bPreOmega = grow(this.bPreOmega, 3);
    this.bInvMass = grow(this.bInvMass, 1);
    this.bInertia = grow(this.bInertia, 3);
    this.bInvInertia = grow(this.bInvInertia, 3);
    this.bLinDamping = grow(this.bLinDamping, 1);
    this.bAngDamping = grow(this.bAngDamping, 1);
    this.bBoundRad = grow(this.bBoundRad, 1);
    this._bCap = cap;
  }

  /**
   * Add a particle.
   * @param {object} spec
   * @param {string} [spec.id]
   * @param {[number, number, number]} spec.pos
   * @param {[number, number, number]} [spec.vel]
   * @param {number} [spec.mass] - 0 or Infinity for pinned
   * @param {number} [spec.invMass] - overrides mass if given
   * @param {number} [spec.radius]
   * @param {number} [spec.damping]
   * @param {string} [spec.material]
   * @param {boolean} [spec.standalone]
   * @returns {number} particle index
   */
  addParticle(spec) {
    const idx = this.numParticles;
    this._ensureParticleCap(idx + 1);
    this.numParticles++;
    const p3 = 3 * idx;
    this.pPos[p3] = spec.pos[0]; this.pPos[p3 + 1] = spec.pos[1]; this.pPos[p3 + 2] = spec.pos[2];
    this.pPrev[p3] = spec.pos[0]; this.pPrev[p3 + 1] = spec.pos[1]; this.pPrev[p3 + 2] = spec.pos[2];
    const v = spec.vel ?? [0, 0, 0];
    this.pVel[p3] = v[0]; this.pVel[p3 + 1] = v[1]; this.pVel[p3 + 2] = v[2];
    this.pPreVel[p3] = v[0]; this.pPreVel[p3 + 1] = v[1]; this.pPreVel[p3 + 2] = v[2];
    if (spec.invMass !== undefined) {
      this.pInvMass[idx] = spec.invMass;
    } else if (spec.mass === 0 || spec.mass === Infinity || spec.mass === undefined) {
      this.pInvMass[idx] = spec.mass === undefined ? 1 : 0;
    } else {
      this.pInvMass[idx] = 1 / spec.mass;
    }
    this.pRadius[idx] = spec.radius ?? 0;
    this.pDamping[idx] = spec.damping ?? 0;
    this.pMaterial[idx] = spec.material ?? "default";
    this.pStandalone[idx] = spec.standalone ?? true;
    if (spec.id) this.particleById.set(spec.id, idx);
    return idx;
  }

  /**
   * Add a rigid body.
   * @param {object} spec
   * @param {string} [spec.id]
   * @param {any} spec.shape
   * @param {number} [spec.mass] - 0 for static/kinematic
   * @param {[number, number, number]} [spec.inertia] - optional body-frame principal inertia [Ix, Iy, Iz]
   * @param {[number, number, number]} [spec.pos]
   * @param {[number, number, number, number]} [spec.quat] - [w, x, y, z]
   * @param {[number, number, number]} [spec.vel]
   * @param {[number, number, number]} [spec.omega] - world angular velocity (rad/s)
   * @param {number} [spec.linearDamping]
   * @param {number} [spec.angularDamping]
   * @param {string} [spec.material]
   * @returns {number} body index
   */
  addBody(spec) {
    const idx = this.numBodies;
    this._ensureBodyCap(idx + 1);
    this.numBodies++;

    const shape = normalizeShape(spec.shape);
    const id = String(spec.id ?? `body_${idx}`);
    const p3 = 3 * idx;
    const q4 = 4 * idx;
    const pos = spec.pos ?? [0, 0, 0];
    const quat = spec.quat ?? [1, 0, 0, 0];
    const vel = spec.vel ?? [0, 0, 0];
    const omega = spec.omega ?? [0, 0, 0];

    this.bPos[p3] = pos[0]; this.bPos[p3 + 1] = pos[1]; this.bPos[p3 + 2] = pos[2];
    this.bPrevPos[p3] = pos[0]; this.bPrevPos[p3 + 1] = pos[1]; this.bPrevPos[p3 + 2] = pos[2];
    this.bQuat[q4] = quat[0]; this.bQuat[q4 + 1] = quat[1]; this.bQuat[q4 + 2] = quat[2]; this.bQuat[q4 + 3] = quat[3];
    quatNormalizeInPlace(this.bQuat, q4);
    this.bPrevQuat[q4] = this.bQuat[q4]; this.bPrevQuat[q4 + 1] = this.bQuat[q4 + 1];
    this.bPrevQuat[q4 + 2] = this.bQuat[q4 + 2]; this.bPrevQuat[q4 + 3] = this.bQuat[q4 + 3];

    this.bVel[p3] = vel[0]; this.bVel[p3 + 1] = vel[1]; this.bVel[p3 + 2] = vel[2];
    this.bPreVel[p3] = vel[0]; this.bPreVel[p3 + 1] = vel[1]; this.bPreVel[p3 + 2] = vel[2];
    this.bOmega[p3] = omega[0]; this.bOmega[p3 + 1] = omega[1]; this.bOmega[p3 + 2] = omega[2];
    this.bPreOmega[p3] = omega[0]; this.bPreOmega[p3 + 1] = omega[1]; this.bPreOmega[p3 + 2] = omega[2];

    const mass = spec.mass ?? 1;
    const isDynamic = mass > 0 && Number.isFinite(mass) && !spec.static && !spec.kinematic;
    this.bInvMass[idx] = isDynamic ? 1 / mass : 0;

    const inertia = spec.inertia ?? shapeInertia(shape, isDynamic ? mass : 0);
    this.bInertia[p3] = inertia[0]; this.bInertia[p3 + 1] = inertia[1]; this.bInertia[p3 + 2] = inertia[2];
    this.bInvInertia[p3] = isDynamic && inertia[0] > 0 ? 1 / inertia[0] : 0;
    this.bInvInertia[p3 + 1] = isDynamic && inertia[1] > 0 ? 1 / inertia[1] : 0;
    this.bInvInertia[p3 + 2] = isDynamic && inertia[2] > 0 ? 1 / inertia[2] : 0;

    this.bLinDamping[idx] = spec.linearDamping ?? 0;
    this.bAngDamping[idx] = spec.angularDamping ?? 0;
    this.bBoundRad[idx] = shapeBoundingRadius(shape);
    this.bId[idx] = id;
    this.bShape[idx] = shape;
    this.bMaterial[idx] = spec.material ?? "default";
    this.bodyById.set(id, idx);
    return idx;
  }

  /**
   * Add a static collider.
   * @param {any} spec
   * @returns {number} collider index
   */
  addCollider(spec) {
    const col = normalizeCollider(spec, "default");
    const idx = this.colliders.length;
    this.colliders.push(col);
    this.colliderBounds.push(computeColliderAABB(col));
    this.colliderById.set(col.id, idx);
    return idx;
  }

  /**
   * Add a strand of N links (N + 1 joints).
   * Each link of mass `linkMass` contributes `linkMass / 2` to each of its two endpoint joints
   * (so interior joints have mass `linkMass`, free end joints have `0.5 * linkMass`, and pinned anchors have invMass 0).
   *
   * @param {object} spec
   * @param {string} [spec.id]
   * @param {number} spec.links
   * @param {number} spec.pitch
   * @param {number} spec.linkMass
   * @param {number} [spec.linkRadius]
   * @param {number} [spec.spacing] - minimum strand-strand centerline spacing (defaults to 2 * linkRadius)
   * @param {any} spec.start - [x,y,z] (pinned world point), or { kind: "world"|"body"|"free", ... }
   * @param {any} [spec.end] - [x,y,z] (pinned world point), null (free hanging), or { kind: "world"|"body"|"free", ... }
   * @param {"pull" | "bilateral"} [spec.mode]
   * @param {number} [spec.compliance]
   * @param {number} [spec.airDamping]
   * @param {string} [spec.material]
   * @param {number} [spec.skipEndLinks]
   * @param {boolean} [spec.selfCollision]
   * @param {Array<[number, number, number]>} [spec.positions] - optional explicit (links + 1) initial positions
   * @returns {number} strand index
   */
  addStrand(spec) {
    const links = spec.links;
    const count = links + 1;
    const pitch = spec.pitch;
    const linkMass = spec.linkMass;
    const linkRadius = spec.linkRadius ?? 0.01;
    const spacing = spec.spacing ?? 2 * linkRadius;
    const airDamping = spec.airDamping ?? 0;
    const material = spec.material ?? "default";
    const id = String(spec.id ?? `strand_${this.strands.length}`);

    const parseAnchor = (anc) => {
      if (anc === null || anc === undefined) return { kind: "free", point: null };
      if (Array.isArray(anc)) return { kind: "world", point: [anc[0], anc[1], anc[2]] };
      if (anc.kind === "free") return { kind: "free", point: anc.point ? [anc.point[0], anc.point[1], anc.point[2]] : null };
      if (anc.kind === "world") return { kind: "world", point: [anc.point[0], anc.point[1], anc.point[2]] };
      if (anc.kind === "body") {
        const bi = typeof anc.body === "number" ? anc.body : this.bodyById.get(anc.body);
        if (bi === undefined) throw new Error(`Strand ${id}: unknown anchor body "${anc.body}"`);
        const lp = anc.localPoint ?? [0, 0, 0];
        const p3 = 3 * bi, q4 = 4 * bi;
        quatRotate(this.bQuat[q4], this.bQuat[q4 + 1], this.bQuat[q4 + 2], this.bQuat[q4 + 3], lp[0], lp[1], lp[2], _vec3a, 0);
        return {
          kind: "body",
          bodyIndex: bi,
          localPoint: [lp[0], lp[1], lp[2]],
          point: [this.bPos[p3] + _vec3a[0], this.bPos[p3 + 1] + _vec3a[1], this.bPos[p3 + 2] + _vec3a[2]],
        };
      }
      throw new Error(`Strand ${id}: unsupported anchor kind "${anc.kind}"`);
    };

    const startAnc = parseAnchor(spec.start);
    const endAnc = parseAnchor(spec.end);

    /** @type {Float64Array} */
    let positions;
    if (spec.positions) {
      positions = new Float64Array(3 * count);
      for (let j = 0; j < count; j++) {
        positions[3 * j] = spec.positions[j][0];
        positions[3 * j + 1] = spec.positions[j][1];
        positions[3 * j + 2] = spec.positions[j][2];
      }
    } else {
      const startPt = startAnc.point ?? [0, 0, 0];
      const endPt = endAnc.point;
      positions = buildStrandPositions(links, pitch, /** @type {[number,number,number]} */ (startPt), /** @type {[number,number,number] | null} */ (endPt), this.gravity);
    }

    const offset = this.numParticles;
    for (let j = 0; j < count; j++) {
      let mass;
      if (j === 0) {
        mass = startAnc.kind === "world" ? 0 : 0.5 * linkMass;
      } else if (j === links) {
        mass = endAnc.kind === "world" ? 0 : 0.5 * linkMass;
      } else {
        mass = linkMass;
      }
      this.addParticle({
        pos: [positions[3 * j], positions[3 * j + 1], positions[3 * j + 2]],
        mass,
        radius: linkRadius,
        damping: airDamping,
        material,
        standalone: false,
      });
    }

    // Attach ends to dynamic bodies if requested
    if (startAnc.kind === "body") {
      this.addAttachment({ particle: offset, target: { kind: "body", index: startAnc.bodyIndex, localPoint: startAnc.localPoint } });
    }
    if (endAnc.kind === "body") {
      this.addAttachment({ particle: offset + links, target: { kind: "body", index: endAnc.bodyIndex, localPoint: endAnc.localPoint } });
    }

    const sIdx = this.strands.length;
    this.strands.push({
      id,
      offset,
      count,
      links,
      pitch,
      linkMass,
      linkRadius,
      spacing,
      pullOnly: (spec.mode ?? "pull") === "pull",
      compliance: spec.compliance ?? 0,
      airDamping,
      material,
      skipEndLinks: spec.skipEndLinks ?? 0,
      selfCollision: spec.selfCollision ?? false,
    });
    this.strandById.set(id, sIdx);
    this._broadphaseDirty = true;
    return sIdx;
  }

  /**
   * Add a standalone distance constraint.
   * @param {any} spec
   */
  addDistanceConstraint(spec) {
    this.distanceConstraints.push({
      id: spec.id ?? `dist_${this.distanceConstraints.length}`,
      a: spec.a,
      b: spec.b,
      restLength: spec.restLength,
      mode: spec.mode ?? "bilateral",
      compliance: spec.compliance ?? 0,
      lambda: 0,
    });
  }

  /**
   * Add a compliant distance spring with stiffness (N/m) and damping (N*s/m).
   * @param {any} spec
   */
  addSpring(spec) {
    this.springs.push({
      id: spec.id ?? `spring_${this.springs.length}`,
      a: spec.a,
      b: spec.b,
      restLength: spec.restLength,
      stiffness: spec.stiffness,
      damping: spec.damping ?? 0,
      mode: spec.mode ?? "bilateral",
      lambda: 0,
    });
  }

  /**
   * Add a particle attachment constraint.
   * @param {any} spec
   */
  addAttachment(spec) {
    this.attachments.push({
      id: spec.id ?? `attach_${this.attachments.length}`,
      particle: spec.particle,
      target: spec.target,
      compliance: spec.compliance ?? 0,
    });
    if (spec.target && spec.target.kind === "body") {
      this._bodyParticleIgnore.add(`${spec.target.index}:${spec.particle}`);
    }
  }

  /**
   * Add a revolute or prismatic rigid-body joint.
   * @param {any} spec
   */
  addJoint(spec) {
    const bodyA = spec.bodyA === null || spec.bodyA === undefined
      ? -1
      : typeof spec.bodyA === "number" ? spec.bodyA : this.bodyById.get(spec.bodyA);
    const bodyB = typeof spec.bodyB === "number" ? spec.bodyB : this.bodyById.get(spec.bodyB);
    if (bodyA === undefined) throw new Error(`Joint ${spec.id}: unknown bodyA "${spec.bodyA}"`);
    if (bodyB === undefined) throw new Error(`Joint ${spec.id}: unknown bodyB "${spec.bodyB}"`);

    const joint = {
      id: spec.id ?? `joint_${this.joints.length}`,
      kind: spec.kind,
      bodyA,
      bodyB,
      anchorA: spec.anchorA ? [...spec.anchorA] : [0, 0, 0],
      anchorB: spec.anchorB ? [...spec.anchorB] : [0, 0, 0],
      axisA: spec.axisA ? [...spec.axisA] : [0, 0, 1],
      axisB: spec.axisB ? [...spec.axisB] : (spec.axisA ? [...spec.axisA] : [0, 0, 1]),
      limits: spec.limits ? [spec.limits[0], spec.limits[1]] : null,
      drive: spec.drive ? { ...spec.drive } : null,
      kinematic: Boolean(spec.kinematic),
      compliance: spec.compliance ?? 0,
      refA: [1, 0, 0],
      refB: [1, 0, 0],
      qRel0: [1, 0, 0, 0],
    };
    initJointFrames(this, joint);
    const idx = this.joints.length;
    this.joints.push(joint);
    this.jointById.set(joint.id, idx);
    return idx;
  }

  /**
   * Register a keyframed track by its `id`.
   * @param {import("./tracks.js").TrackSpec} track
   */
  addTrack(track) {
    this.tracks.set(track.id, track);
  }

  /**
   * Activate a registered keyframed track for deterministic playback during `step()`.
   * Immediately applies the track pose at the current `this.time`.
   * @param {string} trackId
   * @param {import("./tracks.js").TrackPlayOptions} [opts]
   */
  playTrack(trackId, opts = {}) {
    if (!this.tracks.has(trackId)) {
      throw new Error(`Unknown track "${trackId}"`);
    }
    this.activeTrack = { trackId, opts: { ...opts } };
    this.applyTrackAt(trackId, this.time, this.activeTrack.opts);
  }

  /** Stop active track playback. */
  stopTrack() {
    this.activeTrack = null;
  }

  /**
   * Set the exact pose of a prismatic or revolute joint's child body (`bodyB`) relative to `bodyA`
   * (or world if `bodyA === -1`) for joint coordinate `value` (metres for prismatic, radians for revolute).
   * @param {string | number} jointRef
   * @param {number} value
   */
  setJointValue(jointRef, value) {
    const ji = typeof jointRef === "number" ? jointRef : this.jointById.get(jointRef);
    if (ji === undefined) throw new Error(`Unknown joint "${jointRef}"`);
    const j = this.joints[ji];
    const biA = j.bodyA;
    const biB = j.bodyB;

    let pAx = 0, pAy = 0, pAz = 0;
    let qaW = 1, qaX = 0, qaY = 0, qaZ = 0;
    if (biA >= 0) {
      const p3 = 3 * biA, q4 = 4 * biA;
      pAx = this.bPos[p3]; pAy = this.bPos[p3 + 1]; pAz = this.bPos[p3 + 2];
      qaW = this.bQuat[q4]; qaX = this.bQuat[q4 + 1]; qaY = this.bQuat[q4 + 2]; qaZ = this.bQuat[q4 + 3];
    }

    // World anchorA and world axis
    quatRotate(qaW, qaX, qaY, qaZ, j.anchorA[0], j.anchorA[1], j.anchorA[2], _vec3a, 0);
    const wAncX = pAx + _vec3a[0], wAncY = pAy + _vec3a[1], wAncZ = pAz + _vec3a[2];
    quatRotate(qaW, qaX, qaY, qaZ, j.axisA[0], j.axisA[1], j.axisA[2], _vec3b, 0);
    const wAx = _vec3b[0], wAy = _vec3b[1], wAz = _vec3b[2];

    // Base orientation qBase = qA * qRel0
    const qBase = new Float64Array(4);
    quatMul(qaW, qaX, qaY, qaZ, j.qRel0[0], j.qRel0[1], j.qRel0[2], j.qRel0[3], qBase, 0);

    const pB3 = 3 * biB, qB4 = 4 * biB;
    if (j.kind === "prismatic") {
      this.bQuat[qB4] = qBase[0]; this.bQuat[qB4 + 1] = qBase[1];
      this.bQuat[qB4 + 2] = qBase[2]; this.bQuat[qB4 + 3] = qBase[3];
      quatNormalizeInPlace(this.bQuat, qB4);
      quatRotate(this.bQuat[qB4], this.bQuat[qB4 + 1], this.bQuat[qB4 + 2], this.bQuat[qB4 + 3], j.anchorB[0], j.anchorB[1], j.anchorB[2], _vec3c, 0);
      this.bPos[pB3] = wAncX + value * wAx - _vec3c[0];
      this.bPos[pB3 + 1] = wAncY + value * wAy - _vec3c[1];
      this.bPos[pB3 + 2] = wAncZ + value * wAz - _vec3c[2];
    } else {
      const qRot = quatFromAxisAngle([wAx, wAy, wAz], value);
      quatMul(qRot[0], qRot[1], qRot[2], qRot[3], qBase[0], qBase[1], qBase[2], qBase[3], this.bQuat, qB4);
      quatNormalizeInPlace(this.bQuat, qB4);
      quatRotate(this.bQuat[qB4], this.bQuat[qB4 + 1], this.bQuat[qB4 + 2], this.bQuat[qB4 + 3], j.anchorB[0], j.anchorB[1], j.anchorB[2], _vec3c, 0);
      this.bPos[pB3] = wAncX - _vec3c[0];
      this.bPos[pB3 + 1] = wAncY - _vec3c[1];
      this.bPos[pB3 + 2] = wAncZ - _vec3c[2];
    }
  }

  /**
   * Evaluate `trackId` at time `t` and apply all joint values (in topological parent-before-child order)
   * and body poses directly to the world.
   * @param {string} trackId
   * @param {number} t
   * @param {import("./tracks.js").TrackPlayOptions} [opts]
   */
  applyTrackAt(trackId, t, opts = {}) {
    const track = this.tracks.get(trackId);
    if (!track) throw new Error(`Unknown track "${trackId}"`);
    const sample = evaluateTrack(track, t, opts);

    // Apply joint values in joint declaration order (or topological parent-before-child order)
    if (sample.joints && Object.keys(sample.joints).length > 0) {
      for (let ji = 0; ji < this.joints.length; ji++) {
        const jid = this.joints[ji].id;
        if (jid in sample.joints) {
          this.setJointValue(ji, sample.joints[jid]);
        }
      }
    }
    if (sample.bodies) {
      for (const [bid, pose] of Object.entries(sample.bodies)) {
        const bi = this.bodyById.get(bid);
        if (bi === undefined) continue;
        const p3 = 3 * bi, q4 = 4 * bi;
        if (pose.pos) {
          this.bPos[p3] = pose.pos[0];
          this.bPos[p3 + 1] = pose.pos[1];
          this.bPos[p3 + 2] = pose.pos[2];
        }
        if (pose.quat) {
          this.bQuat[q4] = pose.quat[0];
          this.bQuat[q4 + 1] = pose.quat[1];
          this.bQuat[q4 + 2] = pose.quat[2];
          this.bQuat[q4 + 3] = pose.quat[3];
          quatNormalizeInPlace(this.bQuat, q4);
        }
      }
    }
    return sample;
  }

  /**
   * Advance the simulation by `nSteps` fixed steps (`dt` each, `substeps` per step).
   * @param {number} [nSteps=1]
   */
  step(nSteps = 1) {
    const h = this.dt / this.substeps;
    for (let s = 0; s < nSteps; s++) {
      const stepBaseTime = this.stepCount * this.dt;
      for (let sub = 0; sub < this.substeps; sub++) {
        this._substep(h, stepBaseTime + (sub + 1) * h);
      }
      this.stepCount++;
      this.time = this.stepCount * this.dt;
    }
  }

  /**
   * One XPBD substep of duration `h`.
   * @param {number} h
   * @param {number} [subEndTime]
   */
  _substep(h, subEndTime = this.time + h) {
    const gx = this.gravity[0], gy = this.gravity[1], gz = this.gravity[2];
    const gMag = Math.hypot(gx, gy, gz);
    const bounceThresh = this.bounceThresholdOverride !== undefined ? this.bounceThresholdOverride : 2 * gMag * h;

    // -----------------------------------------------------------------
    // 1. Predict particles and rigid bodies (Velocity-Verlet half-step gravity)
    // -----------------------------------------------------------------
    const halfH = 0.5 * h;
    const np = this.numParticles;
    const pPos = this.pPos, pPrev = this.pPrev, pVel = this.pVel, pPreVel = this.pPreVel;
    const pInvMass = this.pInvMass, pDamping = this.pDamping;
    for (let i = 0; i < np; i++) {
      const i3 = 3 * i;
      pPrev[i3] = pPos[i3];
      pPrev[i3 + 1] = pPos[i3 + 1];
      pPrev[i3 + 2] = pPos[i3 + 2];
      if (pInvMass[i] === 0) {
        pPreVel[i3] = 0; pPreVel[i3 + 1] = 0; pPreVel[i3 + 2] = 0;
        continue;
      }
      // Half-step gravity + half-step damping for symplectic second-order accuracy
      let vx = pVel[i3] + gx * halfH;
      let vy = pVel[i3 + 1] + gy * halfH;
      let vz = pVel[i3 + 2] + gz * halfH;
      const d = pDamping[i];
      if (d > 0) {
        const keep = Math.exp(-d * halfH);
        vx *= keep; vy *= keep; vz *= keep;
      }
      pVel[i3] = vx; pVel[i3 + 1] = vy; pVel[i3 + 2] = vz;
      // Pre-solve impact velocity includes full step gravity
      pPreVel[i3] = vx + gx * halfH;
      pPreVel[i3 + 1] = vy + gy * halfH;
      pPreVel[i3 + 2] = vz + gz * halfH;
      pPos[i3] += vx * h;
      pPos[i3 + 1] += vy * h;
      pPos[i3 + 2] += vz * h;
    }

    const nb = this.numBodies;
    const bPos = this.bPos, bPrevPos = this.bPrevPos;
    const bQuat = this.bQuat, bPrevQuat = this.bPrevQuat;
    const bVel = this.bVel, bPreVel = this.bPreVel;
    const bOmega = this.bOmega, bPreOmega = this.bPreOmega;
    const bInvMass = this.bInvMass, bInertia = this.bInertia, bInvInertia = this.bInvInertia;
    for (let b = 0; b < nb; b++) {
      const p3 = 3 * b, q4 = 4 * b;
      bPrevPos[p3] = bPos[p3]; bPrevPos[p3 + 1] = bPos[p3 + 1]; bPrevPos[p3 + 2] = bPos[p3 + 2];
      bPrevQuat[q4] = bQuat[q4]; bPrevQuat[q4 + 1] = bQuat[q4 + 1];
      bPrevQuat[q4 + 2] = bQuat[q4 + 2]; bPrevQuat[q4 + 3] = bQuat[q4 + 3];
      if (bInvMass[b] === 0) {
        bPreVel[p3] = 0; bPreVel[p3 + 1] = 0; bPreVel[p3 + 2] = 0;
        bPreOmega[p3] = 0; bPreOmega[p3 + 1] = 0; bPreOmega[p3 + 2] = 0;
        continue;
      }
      let vx = bVel[p3] + gx * halfH;
      let vy = bVel[p3 + 1] + gy * halfH;
      let vz = bVel[p3 + 2] + gz * halfH;
      const ld = this.bLinDamping[b];
      if (ld > 0) {
        const keep = Math.exp(-ld * halfH);
        vx *= keep; vy *= keep; vz *= keep;
      }
      bVel[p3] = vx; bVel[p3 + 1] = vy; bVel[p3 + 2] = vz;
      bPreVel[p3] = vx + gx * halfH;
      bPreVel[p3 + 1] = vy + gy * halfH;
      bPreVel[p3 + 2] = vz + gz * halfH;
      bPos[p3] += vx * h;
      bPos[p3 + 1] += vy * h;
      bPos[p3 + 2] += vz * h;

      // Angular prediction with gyroscopic term in body frame
      const qw = bQuat[q4], qx = bQuat[q4 + 1], qy = bQuat[q4 + 2], qz = bQuat[q4 + 3];
      quatInvRotate(qw, qx, qy, qz, bOmega[p3], bOmega[p3 + 1], bOmega[p3 + 2], _vec3a, 0);
      const obx = _vec3a[0], oby = _vec3a[1], obz = _vec3a[2];
      const Ix = bInertia[p3], Iy = bInertia[p3 + 1], Iz = bInertia[p3 + 2];
      const Lx = Ix * obx, Ly = Iy * oby, Lz = Iz * obz;
      // -omega_b x L_b
      const gxT = -(oby * Lz - obz * Ly);
      const gyT = -(obz * Lx - obx * Lz);
      const gzT = -(obx * Ly - oby * Lx);
      let nObx = obx + h * bInvInertia[p3] * gxT;
      let nOby = oby + h * bInvInertia[p3 + 1] * gyT;
      let nObz = obz + h * bInvInertia[p3 + 2] * gzT;
      const ad = this.bAngDamping[b];
      if (ad > 0) {
        const keep = Math.exp(-ad * h);
        nObx *= keep; nOby *= keep; nObz *= keep;
      }
      quatRotate(qw, qx, qy, qz, nObx, nOby, nObz, _vec3b, 0);
      bOmega[p3] = _vec3b[0]; bOmega[p3 + 1] = _vec3b[1]; bOmega[p3 + 2] = _vec3b[2];
      bPreOmega[p3] = _vec3b[0]; bPreOmega[p3 + 1] = _vec3b[1]; bPreOmega[p3 + 2] = _vec3b[2];
      quatApplyWorldDelta(bQuat, q4, _vec3b[0] * h, _vec3b[1] * h, _vec3b[2] * h);
    }

    // Apply active keyframed track poses to kinematic joints/bodies at substep target time
    if (this.activeTrack) {
      this.applyTrackAt(this.activeTrack.trackId, subEndTime, this.activeTrack.opts);
      const invHTrack = 1 / h;
      for (let b = 0; b < nb; b++) {
        if (bInvMass[b] !== 0) continue;
        const p3 = 3 * b, q4 = 4 * b;
        bVel[p3] = (bPos[p3] - bPrevPos[p3]) * invHTrack;
        bVel[p3 + 1] = (bPos[p3 + 1] - bPrevPos[p3 + 1]) * invHTrack;
        bVel[p3 + 2] = (bPos[p3 + 2] - bPrevPos[p3 + 2]) * invHTrack;
        bPreVel[p3] = bVel[p3]; bPreVel[p3 + 1] = bVel[p3 + 1]; bPreVel[p3 + 2] = bVel[p3 + 2];
        // Kinematic angular velocity from dq = q * conj(qPrev)
        const qw = bQuat[q4], qx = bQuat[q4 + 1], qy = bQuat[q4 + 2], qz = bQuat[q4 + 3];
        const pw = bPrevQuat[q4], px = -bPrevQuat[q4 + 1], py = -bPrevQuat[q4 + 2], pz = -bPrevQuat[q4 + 3];
        let dw = qw * pw - qx * px - qy * py - qz * pz;
        let dx = qw * px + qx * pw + qy * pz - qz * py;
        let dy = qw * py - qx * pz + qy * pw + qz * px;
        let dz = qw * pz + qx * py - qy * px + qz * pw;
        if (dw < 0) { dw = -dw; dx = -dx; dy = -dy; dz = -dz; }
        const sinHalf = Math.hypot(dx, dy, dz);
        const scale = sinHalf > 1e-12 ? (2 * Math.atan2(sinHalf, dw)) / (sinHalf * h) : 2 * invHTrack;
        bOmega[p3] = dx * scale; bOmega[p3 + 1] = dy * scale; bOmega[p3 + 2] = dz * scale;
        bPreOmega[p3] = bOmega[p3]; bPreOmega[p3 + 1] = bOmega[p3 + 1]; bPreOmega[p3 + 2] = bOmega[p3 + 2];
      }
    }

    // Reset per-substep Lagrange multipliers for compliant constraints
    for (let i = 0; i < this.distanceConstraints.length; i++) this.distanceConstraints[i].lambda = 0;
    for (let i = 0; i < this.springs.length; i++) this.springs[i].lambda = 0;

    // -----------------------------------------------------------------
    // 2. Contact discovery & broadphase
    // -----------------------------------------------------------------
    if (this.strands.length > 0) {
      if (this._broadphaseDirty || !this._broadphase) {
        let totalLinks = 0;
        let maxCell = 0.04;
        for (let s = 0; s < this.strands.length; s++) {
          totalLinks += this.strands[s].links;
          const c = this.strands[s].pitch + this.strands[s].spacing + 0.02;
          if (c > maxCell) maxCell = c;
        }
        this._broadphase = new StrandBroadphase(totalLinks, maxCell, 0.01);
        this._broadphaseDirty = false;
        this._broadphase.update(pPos, this.strands, true);
      } else {
        this._broadphase.update(pPos, this.strands, false);
      }
    }

    this._nBcContacts = 0;
    this._nBlContacts = 0;
    this._nSsContacts = 0;
    this._nScContacts = 0;

    this._findBodyColliderContacts();
    this._findBodyLinkContacts();

    // -----------------------------------------------------------------
    // 3. Position solve iterations
    // -----------------------------------------------------------------
    const iters = this.iterations;
    const h2 = h * h;
    for (let it = 0; it < iters; it++) {
      if (this._nBlContacts > 0) this._projectBodyLinkContacts();
      if (this._nBcContacts > 0) this._projectBodyColliderContacts();

      for (let i = 0; i < this.joints.length; i++) {
        if (!this.joints[i].kinematic) solveJointPosition(this, this.joints[i], h);
      }
      for (let i = 0; i < this.springs.length; i++) solveSpring(this, this.springs[i], h);
      for (let i = 0; i < this.distanceConstraints.length; i++) solveDistanceConstraint(this, this.distanceConstraints[i], h);
      for (let i = 0; i < this.attachments.length; i++) solveAttachment(this, this.attachments[i], h);

      for (let s = 0; s < this.strands.length; s++) {
        const st = this.strands[s];
        const alphaTilde = st.compliance > 0 ? st.compliance / h2 : 0;
        const useSymplectic = it === 0 && this._nBlContacts === 0;
        solveStrandLinks(pPos, pInvMass, st.offset, st.count, st.pitch, st.pullOnly, alphaTilde, it === 0 ? 3 : 2, useSymplectic ? pPrev : null);
      }

      if (this._broadphase && this._broadphase.nPairs > 0) {
        this._projectStrandStrand(it === 0);
      }
      if (this.colliders.length > 0) {
        this._projectParticlesAndStrandsVsColliders(it === 0);
      }
    }

    // -----------------------------------------------------------------
    // 4. Derive velocities from position moves + second half-step gravity (Velocity Verlet)
    // -----------------------------------------------------------------
    const invH = 1 / h;
    for (let i = 0; i < np; i++) {
      if (pInvMass[i] === 0) continue;
      const i3 = 3 * i;
      let vx = (pPos[i3] - pPrev[i3]) * invH;
      let vy = (pPos[i3 + 1] - pPrev[i3 + 1]) * invH;
      let vz = (pPos[i3 + 2] - pPrev[i3 + 2]) * invH;
      const d = pDamping[i];
      if (d > 0) {
        const keep = Math.exp(-d * halfH);
        vx *= keep; vy *= keep; vz *= keep;
      }
      pVel[i3] = vx + gx * halfH;
      pVel[i3 + 1] = vy + gy * halfH;
      pVel[i3 + 2] = vz + gz * halfH;
    }

    for (let b = 0; b < nb; b++) {
      if (bInvMass[b] === 0) continue;
      const p3 = 3 * b, q4 = 4 * b;
      let vx = (bPos[p3] - bPrevPos[p3]) * invH;
      let vy = (bPos[p3 + 1] - bPrevPos[p3 + 1]) * invH;
      let vz = (bPos[p3 + 2] - bPrevPos[p3 + 2]) * invH;
      const ld = this.bLinDamping[b];
      if (ld > 0) {
        const keep = Math.exp(-ld * halfH);
        vx *= keep; vy *= keep; vz *= keep;
      }
      bVel[p3] = vx + gx * halfH;
      bVel[p3 + 1] = vy + gy * halfH;
      bVel[p3 + 2] = vz + gz * halfH;

      // dq = q * conj(qPrev)
      const qw = bQuat[q4], qx = bQuat[q4 + 1], qy = bQuat[q4 + 2], qz = bQuat[q4 + 3];
      const pw = bPrevQuat[q4], px = -bPrevQuat[q4 + 1], py = -bPrevQuat[q4 + 2], pz = -bPrevQuat[q4 + 3];
      let dw = qw * pw - qx * px - qy * py - qz * pz;
      let dx = qw * px + qx * pw + qy * pz - qz * py;
      let dy = qw * py - qx * pz + qy * pw + qz * px;
      let dz = qw * pz + qx * py - qy * px + qz * pw;
      if (dw < 0) {
        dw = -dw; dx = -dx; dy = -dy; dz = -dz;
      }
      const sinHalf = Math.hypot(dx, dy, dz);
      const scale = sinHalf > 1e-12 ? (2 * Math.atan2(sinHalf, dw)) / (sinHalf * h) : 2 * invH;
      bOmega[p3] = dx * scale;
      bOmega[p3 + 1] = dy * scale;
      bOmega[p3 + 2] = dz * scale;
    }

    // -----------------------------------------------------------------
    // 5. Velocity pass: RATTLE strand tangent projection, restitution, friction, joint drives
    // -----------------------------------------------------------------
    if (this._nBlContacts > 0) this._solveBodyLinkVelocities(h, bounceThresh);
    if (this._nBcContacts > 0) this._solveBodyColliderVelocities(h, bounceThresh);
    if (this._nSsContacts > 0) this._solveStrandStrandVelocities(h, bounceThresh);
    if (this._nScContacts > 0) this._solveStrandColliderVelocities(h, bounceThresh);

    // RATTLE velocity projection on taut strand links (eliminates O(h) constraint damping)
    for (let s = 0; s < this.strands.length; s++) {
      const st = this.strands[s];
      if (st.compliance === 0) {
        projectStrandVelocities(pPos, pVel, pInvMass, st.offset, st.count, st.pitch, st.pullOnly);
      }
    }

    for (let i = 0; i < this.joints.length; i++) {
      if (!this.joints[i].kinematic) solveJointVelocity(this, this.joints[i], h);
    }
  }

  // ===================================================================
  // Rigid body vs static collider contacts
  // ===================================================================

  _findBodyColliderContacts() {
    const nb = this.numBodies;
    const nc = this.colliders.length;
    if (nb === 0 || nc === 0) return;
    for (let bi = 0; bi < nb; bi++) {
      if (this.bInvMass[bi] === 0) continue;
      const p3 = 3 * bi, q4 = 4 * bi;
      const bx = this.bPos[p3], by = this.bPos[p3 + 1], bz = this.bPos[p3 + 2];
      const qw = this.bQuat[q4], qx = this.bQuat[q4 + 1], qy = this.bQuat[q4 + 2], qz = this.bQuat[q4 + 3];
      const shape = this.bShape[bi];
      const bRad = this.bBoundRad[bi];
      for (let ci = 0; ci < nc; ci++) {
        const cb = this.colliderBounds[ci];
        if (bx + bRad < cb[0] || bx - bRad > cb[3] ||
            by + bRad < cb[1] || by - bRad > cb[4] ||
            bz + bRad < cb[2] || bz - bRad > cb[5]) {
          continue;
        }
        const count = bodyVsCollider(shape, bx, by, bz, qw, qx, qy, qz, this.colliders[ci], this._rawBc, 0, 32);
        for (let k = 0; k < count; k++) {
          const ro = 7 * k;
          const depth = this._rawBc[ro];
          const nx = this._rawBc[ro + 1], ny = this._rawBc[ro + 2], nz = this._rawBc[ro + 3];
          const px = this._rawBc[ro + 4], py = this._rawBc[ro + 5], pz = this._rawBc[ro + 6];
          const rx = px - bx, ry = py - by, rz = pz - bz;
          // Store body-local contact point so multi-contact manifolds track body rotation across iterations
          quatInvRotate(qw, qx, qy, qz, rx, ry, rz, _vec3a, 0);
          // Pre-solve relative normal velocity at contact point
          const vx = this.bPreVel[p3] + (this.bPreOmega[p3 + 1] * rz - this.bPreOmega[p3 + 2] * ry);
          const vy = this.bPreVel[p3 + 1] + (this.bPreOmega[p3 + 2] * rx - this.bPreOmega[p3] * rz);
          const vz = this.bPreVel[p3 + 2] + (this.bPreOmega[p3] * ry - this.bPreOmega[p3 + 1] * rx);
          const vnPre = vx * nx + vy * ny + vz * nz;

          if ((this._nBcContacts + 1) * 15 > this._bcContacts.length) {
            const grown = new Float64Array(this._bcContacts.length * 2);
            grown.set(this._bcContacts);
            this._bcContacts = grown;
          }
          const o = this._nBcContacts * 15;
          this._bcContacts[o] = bi;
          this._bcContacts[o + 1] = ci;
          this._bcContacts[o + 2] = _vec3a[0];
          this._bcContacts[o + 3] = _vec3a[1];
          this._bcContacts[o + 4] = _vec3a[2];
          this._bcContacts[o + 5] = nx;
          this._bcContacts[o + 6] = ny;
          this._bcContacts[o + 7] = nz;
          this._bcContacts[o + 8] = px * nx + py * ny + pz * nz + depth;
          this._bcContacts[o + 9] = 0; // accumulated lambdaN
          this._bcContacts[o + 10] = vnPre;
          this._bcContacts[o + 11] = 0; // accumulated jn in velocity pass
          this._bcContacts[o + 12] = rx;
          this._bcContacts[o + 13] = ry;
          this._bcContacts[o + 14] = rz;
          this._nBcContacts++;
        }
      }
    }
  }

  _projectBodyColliderContacts() {
    const c = this._bcContacts;
    const bPos = this.bPos, bQuat = this.bQuat, bInvMass = this.bInvMass, bInvInertia = this.bInvInertia;
    for (let k = 0; k < this._nBcContacts; k++) {
      const o = 15 * k;
      const bi = c[o];
      const p3 = 3 * bi, q4 = 4 * bi;
      const qw = bQuat[q4], qx = bQuat[q4 + 1], qy = bQuat[q4 + 2], qz = bQuat[q4 + 3];
      // Rotate local contact point by CURRENT body orientation
      quatRotate(qw, qx, qy, qz, c[o + 2], c[o + 3], c[o + 4], _vec3b, 0);
      const rx = _vec3b[0], ry = _vec3b[1], rz = _vec3b[2];
      const nx = c[o + 5], ny = c[o + 6], nz = c[o + 7];
      const surfRef = c[o + 8];
      const curProj = (bPos[p3] + rx) * nx + (bPos[p3 + 1] + ry) * ny + (bPos[p3 + 2] + rz) * nz;
      const depth = surfRef - curProj;
      if (!(depth > 0)) continue;

      const w = bodyGenInvMass(
        bInvMass[bi], qw, qx, qy, qz,
        bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2],
        rx, ry, rz, nx, ny, nz
      );
      if (w === 0) continue;
      const dLam = depth / w;
      c[o + 9] += dLam;

      const px = dLam * nx, py = dLam * ny, pz = dLam * nz;
      bPos[p3] += bInvMass[bi] * px;
      bPos[p3 + 1] += bInvMass[bi] * py;
      bPos[p3 + 2] += bInvMass[bi] * pz;
      const tx = ry * pz - rz * py, ty = rz * px - rx * pz, tz = rx * py - ry * px;
      invInertiaMulWorld(
        qw, qx, qy, qz,
        bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2],
        tx, ty, tz, _vec3a, 0
      );
      quatApplyWorldDelta(bQuat, q4, _vec3a[0], _vec3a[1], _vec3a[2]);
    }
  }

  /**
   * @param {number} h
   * @param {number} bounceThresh
   */
  _solveBodyColliderVelocities(h, bounceThresh) {
    const c = this._bcContacts;
    const bVel = this.bVel, bOmega = this.bOmega, bQuat = this.bQuat;
    const bInvMass = this.bInvMass, bInvInertia = this.bInvInertia;
    const nC = this._nBcContacts;
    const invH = 1 / h;

    // Refresh current world lever arms and reset accumulated velocity normal impulses
    for (let k = 0; k < nC; k++) {
      const o = 15 * k;
      c[o + 11] = 0;
      if (!(c[o + 9] > 0)) continue;
      const bi = c[o], q4 = 4 * bi;
      quatRotate(bQuat[q4], bQuat[q4 + 1], bQuat[q4 + 2], bQuat[q4 + 3], c[o + 2], c[o + 3], c[o + 4], _vec3b, 0);
      c[o + 12] = _vec3b[0];
      c[o + 13] = _vec3b[1];
      c[o + 14] = _vec3b[2];
    }

    // Pass 1: Projected Gauss-Seidel normal velocity impulses across the contact manifold
    const pgsIters = nC > 1 ? 6 : 1;
    for (let it = 0; it < pgsIters; it++) {
      for (let k = 0; k < nC; k++) {
        const o = 15 * k;
        const lamN = c[o + 9];
        if (!(lamN > 0)) continue;
        const bi = c[o], ci = c[o + 1];
        const p3 = 3 * bi, q4 = 4 * bi;
        const nx = c[o + 5], ny = c[o + 6], nz = c[o + 7];
        const rx = c[o + 12], ry = c[o + 13], rz = c[o + 14];
        const vnPre = c[o + 10];
        const mat = this.materials.get(this.bMaterial[bi], this.colliders[ci].material);

        const vx = bVel[p3] + (bOmega[p3 + 1] * rz - bOmega[p3 + 2] * ry);
        const vy = bVel[p3 + 1] + (bOmega[p3 + 2] * rx - bOmega[p3] * rz);
        const vz = bVel[p3 + 2] + (bOmega[p3] * ry - bOmega[p3 + 1] * rx);
        const vn = vx * nx + vy * ny + vz * nz;

        const wn = bodyGenInvMass(
          bInvMass[bi],
          bQuat[q4], bQuat[q4 + 1], bQuat[q4 + 2], bQuat[q4 + 3],
          bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2],
          rx, ry, rz, nx, ny, nz
        );
        if (wn === 0) continue;

        const targetVn = -vnPre > bounceThresh ? -mat.restitution * vnPre : 0;
        const dJn = (targetVn - vn) / wn;
        const oldJn = c[o + 11];
        const newJn = Math.max(-lamN * invH, oldJn + dJn);
        const delta = newJn - oldJn;
        if (Math.abs(delta) < 1e-15) continue;
        c[o + 11] = newJn;

        const Jx = delta * nx, Jy = delta * ny, Jz = delta * nz;
        bVel[p3] += bInvMass[bi] * Jx;
        bVel[p3 + 1] += bInvMass[bi] * Jy;
        bVel[p3 + 2] += bInvMass[bi] * Jz;
        const tx = ry * Jz - rz * Jy, ty = rz * Jx - rx * Jz, tz = rx * Jy - ry * Jx;
        invInertiaMulWorld(
          bQuat[q4], bQuat[q4 + 1], bQuat[q4 + 2], bQuat[q4 + 3],
          bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2],
          tx, ty, tz, _vec3a, 0
        );
        bOmega[p3] += _vec3a[0];
        bOmega[p3 + 1] += _vec3a[1];
        bOmega[p3 + 2] += _vec3a[2];
      }
    }

    // Pass 2: Coulomb tangential friction bounded by mu * (lamN/h + accumJn)
    for (let k = 0; k < nC; k++) {
      const o = 15 * k;
      const lamN = c[o + 9];
      if (!(lamN > 0)) continue;
      const bi = c[o], ci = c[o + 1];
      const mat = this.materials.get(this.bMaterial[bi], this.colliders[ci].material);
      if (!(mat.friction > 0)) continue;
      const totalJn = lamN * invH + c[o + 11];
      if (!(totalJn > 0)) continue;

      const p3 = 3 * bi, q4 = 4 * bi;
      const nx = c[o + 5], ny = c[o + 6], nz = c[o + 7];
      const rx = c[o + 12], ry = c[o + 13], rz = c[o + 14];

      const vx = bVel[p3] + (bOmega[p3 + 1] * rz - bOmega[p3 + 2] * ry);
      const vy = bVel[p3 + 1] + (bOmega[p3 + 2] * rx - bOmega[p3] * rz);
      const vz = bVel[p3 + 2] + (bOmega[p3] * ry - bOmega[p3 + 1] * rx);
      const vn = vx * nx + vy * ny + vz * nz;

      let vtx = vx - vn * nx, vty = vy - vn * ny, vtz = vz - vn * nz;
      const vt = Math.hypot(vtx, vty, vtz);
      if (vt <= 1e-12) continue;
      vtx /= vt; vty /= vt; vtz /= vt;

      const wt = bodyGenInvMass(
        bInvMass[bi],
        bQuat[q4], bQuat[q4 + 1], bQuat[q4 + 2], bQuat[q4 + 3],
        bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2],
        rx, ry, rz, vtx, vty, vtz
      );
      if (wt === 0) continue;
      const jt = Math.min(vt / wt, mat.friction * totalJn);
      const Jx = -jt * vtx, Jy = -jt * vty, Jz = -jt * vtz;

      bVel[p3] += bInvMass[bi] * Jx;
      bVel[p3 + 1] += bInvMass[bi] * Jy;
      bVel[p3 + 2] += bInvMass[bi] * Jz;
      const tx = ry * Jz - rz * Jy, ty = rz * Jx - rx * Jz, tz = rx * Jy - ry * Jx;
      invInertiaMulWorld(
        bQuat[q4], bQuat[q4 + 1], bQuat[q4 + 2], bQuat[q4 + 3],
        bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2],
        tx, ty, tz, _vec3a, 0
      );
      bOmega[p3] += _vec3a[0];
      bOmega[p3 + 1] += _vec3a[1];
      bOmega[p3 + 2] += _vec3a[2];
    }
  }

  // ===================================================================
  // Rigid body vs strand links (capsules)
  // ===================================================================

  _findBodyLinkContacts() {
    const nb = this.numBodies;
    const ns = this.strands.length;
    if (nb === 0 || ns === 0) return;
    const pPos = this.pPos;

    for (let bi = 0; bi < nb; bi++) {
      const p3 = 3 * bi, q4 = 4 * bi;
      const bx = this.bPos[p3], by = this.bPos[p3 + 1], bz = this.bPos[p3 + 2];
      const qw = this.bQuat[q4], qx = this.bQuat[q4 + 1], qy = this.bQuat[q4 + 2], qz = this.bQuat[q4 + 3];
      const shape = this.bShape[bi];
      const bRad = this.bBoundRad[bi];

      for (let s = 0; s < ns; s++) {
        const st = this.strands[s];
        const reach = bRad + st.linkRadius + st.pitch + 0.005;
        const reachSq = reach * reach;
        const m = st.links;
        for (let j = 0; j < m; j++) {
          const a = st.offset + j;
          const b = a + 1;
          if (this._bodyParticleIgnore.size > 0 &&
              (this._bodyParticleIgnore.has(`${bi}:${a}`) || this._bodyParticleIgnore.has(`${bi}:${b}`))) {
            continue;
          }
          const ax = pPos[3 * a], ay = pPos[3 * a + 1], az = pPos[3 * a + 2];
          const dx = ax - bx, dy = ay - by, dz = az - bz;
          if (dx * dx + dy * dy + dz * dz > reachSq) continue;

          if (!bodyVsCapsule(shape, bx, by, bz, qw, qx, qy, qz, ax, ay, az, pPos[3 * b], pPos[3 * b + 1], pPos[3 * b + 2], st.linkRadius, _capOut, 0.002)) {
            continue;
          }
          const nx = _capOut[1], ny = _capOut[2], nz = _capOut[3];
          const rx = _capOut[4] - bx, ry = _capOut[5] - by, rz = _capOut[6] - bz;
          const u = _capOut[7];

          // Pre-solve relative normal velocity (body minus link) along n
          const vbx = this.bPreVel[p3] + (this.bPreOmega[p3 + 1] * rz - this.bPreOmega[p3 + 2] * ry);
          const vby = this.bPreVel[p3 + 1] + (this.bPreOmega[p3 + 2] * rx - this.bPreOmega[p3] * rz);
          const vbz = this.bPreVel[p3 + 2] + (this.bPreOmega[p3] * ry - this.bPreOmega[p3 + 1] * rx);
          const vlx = (1 - u) * this.pPreVel[3 * a] + u * this.pPreVel[3 * b];
          const vly = (1 - u) * this.pPreVel[3 * a + 1] + u * this.pPreVel[3 * b + 1];
          const vlz = (1 - u) * this.pPreVel[3 * a + 2] + u * this.pPreVel[3 * b + 2];
          const vnPre = (vbx - vlx) * nx + (vby - vly) * ny + (vbz - vlz) * nz;

          if ((this._nBlContacts + 1) * 14 > this._blContacts.length) {
            const grown = new Float64Array(this._blContacts.length * 2);
            grown.set(this._blContacts);
            this._blContacts = grown;
          }
          const o = this._nBlContacts * 14;
          this._blContacts[o] = bi;
          this._blContacts[o + 1] = a;
          this._blContacts[o + 2] = b;
          this._blContacts[o + 3] = s;
          this._blContacts[o + 4] = u;
          this._blContacts[o + 5] = nx;
          this._blContacts[o + 6] = ny;
          this._blContacts[o + 7] = nz;
          this._blContacts[o + 8] = rx;
          this._blContacts[o + 9] = ry;
          this._blContacts[o + 10] = rz;
          this._blContacts[o + 11] = 0; // accumulated lambdaN
          this._blContacts[o + 12] = vnPre;
          this._blContacts[o + 13] = 0;
          this._nBlContacts++;
        }
      }
    }
  }

  _projectBodyLinkContacts() {
    const c = this._blContacts;
    const bPos = this.bPos, bQuat = this.bQuat, bInvMass = this.bInvMass, bInvInertia = this.bInvInertia;
    const pPos = this.pPos, pInvMass = this.pInvMass;

    for (let k = 0; k < this._nBlContacts; k++) {
      const o = 14 * k;
      const bi = c[o], a = c[o + 1], b = c[o + 2], s = c[o + 3];
      const st = this.strands[s];
      const p3 = 3 * bi, q4 = 4 * bi;
      const bx = bPos[p3], by = bPos[p3 + 1], bz = bPos[p3 + 2];
      const qw = bQuat[q4], qx = bQuat[q4 + 1], qy = bQuat[q4 + 2], qz = bQuat[q4 + 3];

      if (!bodyVsCapsule(this.bShape[bi], bx, by, bz, qw, qx, qy, qz, pPos[3 * a], pPos[3 * a + 1], pPos[3 * a + 2], pPos[3 * b], pPos[3 * b + 1], pPos[3 * b + 2], st.linkRadius, _capOut, 0)) {
        continue;
      }
      const depth = _capOut[0];
      if (!(depth > 0)) continue;
      const nx = _capOut[1], ny = _capOut[2], nz = _capOut[3];
      const rx = _capOut[4] - bx, ry = _capOut[5] - by, rz = _capOut[6] - bz;
      const u = _capOut[7];

      const wb = bodyGenInvMass(
        bInvMass[bi], qw, qx, qy, qz,
        bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2],
        rx, ry, rz, nx, ny, nz
      );
      const wa = pInvMass[a] * (1 - u) * (1 - u);
      const wbe = pInvMass[b] * u * u;
      const W = wb + wa + wbe;
      if (W === 0) continue;

      const dLam = depth / W;
      c[o + 4] = u;
      c[o + 5] = nx; c[o + 6] = ny; c[o + 7] = nz;
      c[o + 8] = rx; c[o + 9] = ry; c[o + 10] = rz;
      c[o + 11] += dLam;

      // Push link joints along -n (exact momentum pair with body)
      const ka = pInvMass[a] * (1 - u) * dLam;
      const kb = pInvMass[b] * u * dLam;
      pPos[3 * a] -= ka * nx; pPos[3 * a + 1] -= ka * ny; pPos[3 * a + 2] -= ka * nz;
      pPos[3 * b] -= kb * nx; pPos[3 * b + 1] -= kb * ny; pPos[3 * b + 2] -= kb * nz;

      // Push rigid body along +n and rotate by I^-1 (r x dLam*n)
      if (bInvMass[bi] > 0) {
        const px = dLam * nx, py = dLam * ny, pz = dLam * nz;
        bPos[p3] += bInvMass[bi] * px;
        bPos[p3 + 1] += bInvMass[bi] * py;
        bPos[p3 + 2] += bInvMass[bi] * pz;
        const tx = ry * pz - rz * py, ty = rz * px - rx * pz, tz = rx * py - ry * px;
        invInertiaMulWorld(
          qw, qx, qy, qz,
          bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2],
          tx, ty, tz, _vec3a, 0
        );
        quatApplyWorldDelta(bQuat, q4, _vec3a[0], _vec3a[1], _vec3a[2]);
      }
    }
  }

  /**
   * @param {number} h
   * @param {number} bounceThresh
   */
  _solveBodyLinkVelocities(h, bounceThresh) {
    const c = this._blContacts;
    const bVel = this.bVel, bOmega = this.bOmega, bQuat = this.bQuat;
    const bInvMass = this.bInvMass, bInvInertia = this.bInvInertia;
    const pVel = this.pVel, pInvMass = this.pInvMass;

    for (let k = 0; k < this._nBlContacts; k++) {
      const o = 14 * k;
      const lamN = c[o + 11];
      if (!(lamN > 0)) continue;
      const bi = c[o], a = c[o + 1], b = c[o + 2], s = c[o + 3];
      const u = c[o + 4];
      const nx = c[o + 5], ny = c[o + 6], nz = c[o + 7];
      const rx = c[o + 8], ry = c[o + 9], rz = c[o + 10];
      const vnPre = c[o + 12];
      const mat = this.materials.get(this.bMaterial[bi], this.strands[s].material);

      const p3 = 3 * bi, q4 = 4 * bi;
      const vbx = bVel[p3] + (bOmega[p3 + 1] * rz - bOmega[p3 + 2] * ry);
      const vby = bVel[p3 + 1] + (bOmega[p3 + 2] * rx - bOmega[p3] * rz);
      const vbz = bVel[p3 + 2] + (bOmega[p3] * ry - bOmega[p3 + 1] * rx);
      const vlx = (1 - u) * pVel[3 * a] + u * pVel[3 * b];
      const vly = (1 - u) * pVel[3 * a + 1] + u * pVel[3 * b + 1];
      const vlz = (1 - u) * pVel[3 * a + 2] + u * pVel[3 * b + 2];

      const vrx = vbx - vlx, vry = vby - vly, vrz = vbz - vlz;
      const vn = vrx * nx + vry * ny + vrz * nz;

      const qw = bQuat[q4], qx = bQuat[q4 + 1], qy = bQuat[q4 + 2], qz = bQuat[q4 + 3];
      const wb = bodyGenInvMass(bInvMass[bi], qw, qx, qy, qz, bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2], rx, ry, rz, nx, ny, nz);
      const wl = pInvMass[a] * (1 - u) * (1 - u) + pInvMass[b] * u * u;
      const Wn = wb + wl;
      if (Wn === 0) continue;

      const targetVn = -vnPre > bounceThresh ? -mat.restitution * vnPre : 0;
      const jn = (targetVn - vn) / Wn;

      let vtx = vrx - vn * nx, vty = vry - vn * ny, vtz = vrz - vn * nz;
      const vt = Math.hypot(vtx, vty, vtz);
      let jt = 0;
      if (vt > 1e-12 && mat.friction > 0) {
        vtx /= vt; vty /= vt; vtz /= vt;
        const wbt = bodyGenInvMass(bInvMass[bi], qw, qx, qy, qz, bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2], rx, ry, rz, vtx, vty, vtz);
        const Wt = wbt + wl;
        const totalJn = lamN / h + Math.max(0, jn);
        jt = Math.min(vt / Wt, mat.friction * totalJn);
      } else {
        vtx = 0; vty = 0; vtz = 0;
      }

      const Jx = jn * nx - jt * vtx;
      const Jy = jn * ny - jt * vty;
      const Jz = jn * nz - jt * vtz;

      if (bInvMass[bi] > 0) {
        bVel[p3] += bInvMass[bi] * Jx;
        bVel[p3 + 1] += bInvMass[bi] * Jy;
        bVel[p3 + 2] += bInvMass[bi] * Jz;
        const tx = ry * Jz - rz * Jy, ty = rz * Jx - rx * Jz, tz = rx * Jy - ry * Jx;
        invInertiaMulWorld(qw, qx, qy, qz, bInvInertia[p3], bInvInertia[p3 + 1], bInvInertia[p3 + 2], tx, ty, tz, _vec3a, 0);
        bOmega[p3] += _vec3a[0];
        bOmega[p3 + 1] += _vec3a[1];
        bOmega[p3 + 2] += _vec3a[2];
      }
      const ia = pInvMass[a] * (1 - u);
      const ib = pInvMass[b] * u;
      pVel[3 * a] -= ia * Jx; pVel[3 * a + 1] -= ia * Jy; pVel[3 * a + 2] -= ia * Jz;
      pVel[3 * b] -= ib * Jx; pVel[3 * b + 1] -= ib * Jy; pVel[3 * b + 2] -= ib * Jz;
    }
  }

  // ===================================================================
  // Strand vs strand contacts (capsule-capsule)
  // ===================================================================

  /** @param {boolean} record */
  _projectStrandStrand(record) {
    const bp = this._broadphase;
    const pairs = bp.pairs;
    const nPairs = bp.nPairs;
    const pPos = this.pPos, pInvMass = this.pInvMass, pPreVel = this.pPreVel;
    const strands = this.strands;

    for (let k = 0; k < nPairs; k++) {
      const p4 = 4 * k;
      const a1 = pairs[p4], a2 = pairs[p4 + 1];
      const s1 = pairs[p4 + 2], s2 = pairs[p4 + 3];
      const e1 = a1 + 1, e2 = a2 + 1;
      const minDist = 0.5 * (strands[s1].spacing + strands[s2].spacing);

      closestSegments(
        pPos[3 * a1], pPos[3 * a1 + 1], pPos[3 * a1 + 2],
        pPos[3 * e1], pPos[3 * e1 + 1], pPos[3 * e1 + 2],
        pPos[3 * a2], pPos[3 * a2 + 1], pPos[3 * a2 + 2],
        pPos[3 * e2], pPos[3 * e2 + 1], pPos[3 * e2 + 2],
        _segOut
      );
      const d2 = _segOut[5];
      if (d2 >= minDist * minDist || d2 < 1e-18) continue;
      const d = Math.sqrt(d2);
      const sP = _segOut[0], tP = _segOut[1];
      const nx = _segOut[2] / d, ny = _segOut[3] / d, nz = _segOut[4] / d;

      const wa1 = pInvMass[a1] * (1 - sP) * (1 - sP);
      const we1 = pInvMass[e1] * sP * sP;
      const wa2 = pInvMass[a2] * (1 - tP) * (1 - tP);
      const we2 = pInvMass[e2] * tP * tP;
      const W = wa1 + we1 + wa2 + we2;
      if (W === 0) continue;

      const dLam = (minDist - d) / W;
      const fA1 = pInvMass[a1] * (1 - sP) * dLam;
      const fE1 = pInvMass[e1] * sP * dLam;
      const fA2 = pInvMass[a2] * (1 - tP) * dLam;
      const fE2 = pInvMass[e2] * tP * dLam;

      pPos[3 * a1] += fA1 * nx; pPos[3 * a1 + 1] += fA1 * ny; pPos[3 * a1 + 2] += fA1 * nz;
      pPos[3 * e1] += fE1 * nx; pPos[3 * e1 + 1] += fE1 * ny; pPos[3 * e1 + 2] += fE1 * nz;
      pPos[3 * a2] -= fA2 * nx; pPos[3 * a2 + 1] -= fA2 * ny; pPos[3 * a2 + 2] -= fA2 * nz;
      pPos[3 * e2] -= fE2 * nx; pPos[3 * e2 + 1] -= fE2 * ny; pPos[3 * e2 + 2] -= fE2 * nz;

      if (record) {
        const v1x = (1 - sP) * pPreVel[3 * a1] + sP * pPreVel[3 * e1];
        const v1y = (1 - sP) * pPreVel[3 * a1 + 1] + sP * pPreVel[3 * e1 + 1];
        const v1z = (1 - sP) * pPreVel[3 * a1 + 2] + sP * pPreVel[3 * e1 + 2];
        const v2x = (1 - tP) * pPreVel[3 * a2] + tP * pPreVel[3 * e2];
        const v2y = (1 - tP) * pPreVel[3 * a2 + 1] + tP * pPreVel[3 * e2 + 1];
        const v2z = (1 - tP) * pPreVel[3 * a2 + 2] + tP * pPreVel[3 * e2 + 2];
        const vnPre = (v1x - v2x) * nx + (v1y - v2y) * ny + (v1z - v2z) * nz;

        if ((this._nSsContacts + 1) * 11 > this._ssContacts.length) {
          const grown = new Float64Array(this._ssContacts.length * 2);
          grown.set(this._ssContacts);
          this._ssContacts = grown;
        }
        const o = this._nSsContacts * 11;
        this._ssContacts[o] = a1;
        this._ssContacts[o + 1] = a2;
        this._ssContacts[o + 2] = s1;
        this._ssContacts[o + 3] = s2;
        this._ssContacts[o + 4] = sP;
        this._ssContacts[o + 5] = tP;
        this._ssContacts[o + 6] = nx;
        this._ssContacts[o + 7] = ny;
        this._ssContacts[o + 8] = nz;
        this._ssContacts[o + 9] = dLam;
        this._ssContacts[o + 10] = vnPre;
        this._nSsContacts++;
      }
    }
  }

  /**
   * @param {number} h
   * @param {number} bounceThresh
   */
  _solveStrandStrandVelocities(h, bounceThresh) {
    const c = this._ssContacts;
    const pVel = this.pVel, pInvMass = this.pInvMass;
    for (let k = 0; k < this._nSsContacts; k++) {
      const o = 11 * k;
      const a1 = c[o], a2 = c[o + 1], e1 = a1 + 1, e2 = a2 + 1;
      const s1 = c[o + 2], s2 = c[o + 3];
      const sP = c[o + 4], tP = c[o + 5];
      const nx = c[o + 6], ny = c[o + 7], nz = c[o + 8];
      const lamN = c[o + 9], vnPre = c[o + 10];
      const mat = this.materials.get(this.strands[s1].material, this.strands[s2].material);

      const v1x = (1 - sP) * pVel[3 * a1] + sP * pVel[3 * e1];
      const v1y = (1 - sP) * pVel[3 * a1 + 1] + sP * pVel[3 * e1 + 1];
      const v1z = (1 - sP) * pVel[3 * a1 + 2] + sP * pVel[3 * e1 + 2];
      const v2x = (1 - tP) * pVel[3 * a2] + tP * pVel[3 * e2];
      const v2y = (1 - tP) * pVel[3 * a2 + 1] + tP * pVel[3 * e2 + 1];
      const v2z = (1 - tP) * pVel[3 * a2 + 2] + tP * pVel[3 * e2 + 2];

      const rx = v1x - v2x, ry = v1y - v2y, rz = v1z - v2z;
      const vn = rx * nx + ry * ny + rz * nz;
      const W = pInvMass[a1] * (1 - sP) * (1 - sP) + pInvMass[e1] * sP * sP + pInvMass[a2] * (1 - tP) * (1 - tP) + pInvMass[e2] * tP * tP;
      if (W === 0) continue;

      const targetVn = -vnPre > bounceThresh ? -mat.restitution * vnPre : 0;
      const jn = (targetVn - vn) / W;

      let vtx = rx - vn * nx, vty = ry - vn * ny, vtz = rz - vn * nz;
      const vt = Math.hypot(vtx, vty, vtz);
      let jt = 0;
      if (vt > 1e-12 && mat.friction > 0) {
        vtx /= vt; vty /= vt; vtz /= vt;
        const totalJn = lamN / h + Math.max(0, jn);
        jt = Math.min(vt / W, mat.friction * totalJn);
      } else {
        vtx = 0; vty = 0; vtz = 0;
      }

      const Jx = jn * nx - jt * vtx;
      const Jy = jn * ny - jt * vty;
      const Jz = jn * nz - jt * vtz;
      const fA1 = pInvMass[a1] * (1 - sP), fE1 = pInvMass[e1] * sP;
      const fA2 = pInvMass[a2] * (1 - tP), fE2 = pInvMass[e2] * tP;
      pVel[3 * a1] += fA1 * Jx; pVel[3 * a1 + 1] += fA1 * Jy; pVel[3 * a1 + 2] += fA1 * Jz;
      pVel[3 * e1] += fE1 * Jx; pVel[3 * e1 + 1] += fE1 * Jy; pVel[3 * e1 + 2] += fE1 * Jz;
      pVel[3 * a2] -= fA2 * Jx; pVel[3 * a2 + 1] -= fA2 * Jy; pVel[3 * a2 + 2] -= fA2 * Jz;
      pVel[3 * e2] -= fE2 * Jx; pVel[3 * e2 + 1] -= fE2 * Jy; pVel[3 * e2 + 2] -= fE2 * Jz;
    }
  }

  // ===================================================================
  // Strand links & standalone particles vs static colliders
  // ===================================================================

  /** @param {boolean} record */
  _projectParticlesAndStrandsVsColliders(record) {
    const pPos = this.pPos, pInvMass = this.pInvMass, pPreVel = this.pPreVel;
    const nc = this.colliders.length;
    const cBounds = this.colliderBounds;

    // Strand links as capsules (with per-strand and per-link AABB culling)
    for (let s = 0; s < this.strands.length; s++) {
      const st = this.strands[s];
      const r = st.linkRadius;
      const m = st.links;
      const o0 = st.offset;
      // Compute strand AABB once
      let sMinX = Infinity, sMinY = Infinity, sMinZ = Infinity;
      let sMaxX = -Infinity, sMaxY = -Infinity, sMaxZ = -Infinity;
      for (let j = 0; j < st.count; j++) {
        const i3 = 3 * (o0 + j);
        const x = pPos[i3], y = pPos[i3 + 1], z = pPos[i3 + 2];
        if (x < sMinX) sMinX = x; if (x > sMaxX) sMaxX = x;
        if (y < sMinY) sMinY = y; if (y > sMaxY) sMaxY = y;
        if (z < sMinZ) sMinZ = z; if (z > sMaxZ) sMaxZ = z;
      }
      sMinX -= r; sMinY -= r; sMinZ -= r;
      sMaxX += r; sMaxY += r; sMaxZ += r;

      for (let ci = 0; ci < nc; ci++) {
        const cb = cBounds[ci];
        if (sMaxX < cb[0] || sMinX > cb[3] ||
            sMaxY < cb[1] || sMinY > cb[4] ||
            sMaxZ < cb[2] || sMinZ > cb[5]) {
          continue;
        }
        const col = this.colliders[ci];
        const cb0 = cb[0] - r, cb1 = cb[1] - r, cb2 = cb[2] - r;
        const cb3 = cb[3] + r, cb4 = cb[4] + r, cb5 = cb[5] + r;
        for (let j = 0; j < m; j++) {
          const a = o0 + j;
          const b = a + 1;
          if (pInvMass[a] === 0 && pInvMass[b] === 0) continue;
          const ax = pPos[3 * a], ay = pPos[3 * a + 1], az = pPos[3 * a + 2];
          const bx = pPos[3 * b], by = pPos[3 * b + 1], bz = pPos[3 * b + 2];
          if ((az < cb2 && bz < cb2) || (az > cb5 && bz > cb5) ||
              (ax < cb0 && bx < cb0) || (ax > cb3 && bx > cb3) ||
              (ay < cb1 && by < cb1) || (ay > cb4 && by > cb4)) {
            continue;
          }
          if (!capsuleVsCollider(col, ax, ay, az, bx, by, bz, r, _colOut)) {
            continue;
          }
          const depth = _colOut[0];
          const nx = _colOut[1], ny = _colOut[2], nz = _colOut[3], u = _colOut[4];
          const W = pInvMass[a] * (1 - u) * (1 - u) + pInvMass[b] * u * u;
          if (W === 0) continue;
          const dLam = depth / W;
          const fa = pInvMass[a] * (1 - u) * dLam;
          const fb = pInvMass[b] * u * dLam;
          pPos[3 * a] += fa * nx; pPos[3 * a + 1] += fa * ny; pPos[3 * a + 2] += fa * nz;
          pPos[3 * b] += fb * nx; pPos[3 * b + 1] += fb * ny; pPos[3 * b + 2] += fb * nz;

          if (record) {
            const vx = (1 - u) * pPreVel[3 * a] + u * pPreVel[3 * b];
            const vy = (1 - u) * pPreVel[3 * a + 1] + u * pPreVel[3 * b + 1];
            const vz = (1 - u) * pPreVel[3 * a + 2] + u * pPreVel[3 * b + 2];
            this._pushScContact(a, b, ci, s, u, nx, ny, nz, dLam, vx * nx + vy * ny + vz * nz);
          }
        }
      }
    }

    // Standalone particles as spheres
    for (let i = 0; i < this.numParticles; i++) {
      if (!this.pStandalone[i] || pInvMass[i] === 0) continue;
      const r = this.pRadius[i];
      const px = pPos[3 * i], py = pPos[3 * i + 1], pz = pPos[3 * i + 2];
      for (let ci = 0; ci < nc; ci++) {
        const cb = cBounds[ci];
        if (px + r < cb[0] || px - r > cb[3] ||
            py + r < cb[1] || py - r > cb[4] ||
            pz + r < cb[2] || pz - r > cb[5]) {
          continue;
        }
        if (!sphereVsCollider(this.colliders[ci], pPos[3 * i], pPos[3 * i + 1], pPos[3 * i + 2], r, _colOut)) continue;
        const depth = _colOut[0];
        const nx = _colOut[1], ny = _colOut[2], nz = _colOut[3];
        const dLam = depth / pInvMass[i];
        pPos[3 * i] += depth * nx; pPos[3 * i + 1] += depth * ny; pPos[3 * i + 2] += depth * nz;
        if (record) {
          const vnPre = pPreVel[3 * i] * nx + pPreVel[3 * i + 1] * ny + pPreVel[3 * i + 2] * nz;
          this._pushScContact(i, i, ci, -1, 0, nx, ny, nz, dLam, vnPre);
        }
      }
    }
  }

  _pushScContact(a, b, ci, s, u, nx, ny, nz, dLam, vnPre) {
    if ((this._nScContacts + 1) * 10 > this._scContacts.length) {
      const grown = new Float64Array(this._scContacts.length * 2);
      grown.set(this._scContacts);
      this._scContacts = grown;
    }
    const o = this._nScContacts * 10;
    this._scContacts[o] = a;
    this._scContacts[o + 1] = b;
    this._scContacts[o + 2] = ci;
    this._scContacts[o + 3] = s;
    this._scContacts[o + 4] = u;
    this._scContacts[o + 5] = nx;
    this._scContacts[o + 6] = ny;
    this._scContacts[o + 7] = nz;
    this._scContacts[o + 8] = dLam;
    this._scContacts[o + 9] = vnPre;
    this._nScContacts++;
  }

  /**
   * @param {number} h
   * @param {number} bounceThresh
   */
  _solveStrandColliderVelocities(h, bounceThresh) {
    const c = this._scContacts;
    const pVel = this.pVel, pInvMass = this.pInvMass;
    for (let k = 0; k < this._nScContacts; k++) {
      const o = 10 * k;
      const a = c[o], b = c[o + 1], ci = c[o + 2], s = c[o + 3];
      const u = c[o + 4];
      const nx = c[o + 5], ny = c[o + 6], nz = c[o + 7];
      const lamN = c[o + 8], vnPre = c[o + 9];
      const matA = s >= 0 ? this.strands[s].material : this.pMaterial[a];
      const mat = this.materials.get(matA, this.colliders[ci].material);

      if (a === b) {
        const w = pInvMass[a];
        if (w === 0) continue;
        const vx = pVel[3 * a], vy = pVel[3 * a + 1], vz = pVel[3 * a + 2];
        const vn = vx * nx + vy * ny + vz * nz;
        const targetVn = -vnPre > bounceThresh ? -mat.restitution * vnPre : 0;
        const jn = (targetVn - vn) / w;
        let vtx = vx - vn * nx, vty = vy - vn * ny, vtz = vz - vn * nz;
        const vt = Math.hypot(vtx, vty, vtz);
        let jt = 0;
        if (vt > 1e-12 && mat.friction > 0) {
          vtx /= vt; vty /= vt; vtz /= vt;
          jt = Math.min(vt / w, mat.friction * (lamN / h + Math.max(0, jn)));
        } else {
          vtx = 0; vty = 0; vtz = 0;
        }
        pVel[3 * a] += w * (jn * nx - jt * vtx);
        pVel[3 * a + 1] += w * (jn * ny - jt * vty);
        pVel[3 * a + 2] += w * (jn * nz - jt * vtz);
      } else {
        const vx = (1 - u) * pVel[3 * a] + u * pVel[3 * b];
        const vy = (1 - u) * pVel[3 * a + 1] + u * pVel[3 * b + 1];
        const vz = (1 - u) * pVel[3 * a + 2] + u * pVel[3 * b + 2];
        const vn = vx * nx + vy * ny + vz * nz;
        const W = pInvMass[a] * (1 - u) * (1 - u) + pInvMass[b] * u * u;
        if (W === 0) continue;
        const targetVn = -vnPre > bounceThresh ? -mat.restitution * vnPre : 0;
        const jn = (targetVn - vn) / W;
        let vtx = vx - vn * nx, vty = vy - vn * ny, vtz = vz - vn * nz;
        const vt = Math.hypot(vtx, vty, vtz);
        let jt = 0;
        if (vt > 1e-12 && mat.friction > 0) {
          vtx /= vt; vty /= vt; vtz /= vt;
          jt = Math.min(vt / W, mat.friction * (lamN / h + Math.max(0, jn)));
        } else {
          vtx = 0; vty = 0; vtz = 0;
        }
        const Jx = jn * nx - jt * vtx, Jy = jn * ny - jt * vty, Jz = jn * nz - jt * vtz;
        const fa = pInvMass[a] * (1 - u), fb = pInvMass[b] * u;
        pVel[3 * a] += fa * Jx; pVel[3 * a + 1] += fa * Jy; pVel[3 * a + 2] += fa * Jz;
        pVel[3 * b] += fb * Jx; pVel[3 * b + 1] += fb * Jy; pVel[3 * b + 2] += fb * Jz;
      }
    }
  }

  // ===================================================================
  // Diagnostics (energy, momentum, state accessors)
  // ===================================================================

  /**
   * Compute total linear momentum [px, py, pz] of all dynamic particles and rigid bodies.
   * @returns {[number, number, number]}
   */
  totalLinearMomentum() {
    let px = 0, py = 0, pz = 0;
    for (let i = 0; i < this.numParticles; i++) {
      const w = this.pInvMass[i];
      if (w === 0) continue;
      const m = 1 / w;
      px += m * this.pVel[3 * i];
      py += m * this.pVel[3 * i + 1];
      pz += m * this.pVel[3 * i + 2];
    }
    for (let b = 0; b < this.numBodies; b++) {
      const w = this.bInvMass[b];
      if (w === 0) continue;
      const m = 1 / w;
      px += m * this.bVel[3 * b];
      py += m * this.bVel[3 * b + 1];
      pz += m * this.bVel[3 * b + 2];
    }
    return [px, py, pz];
  }

  /**
   * Compute total mechanical energy (kinetic + gravitational potential + spring potential).
   * Potential energy reference is at the origin: U_g = -m * (g . x).
   * @returns {{ kinetic: number, potential: number, spring: number, total: number }}
   */
  totalEnergy() {
    let kinetic = 0;
    let potential = 0;
    const [gx, gy, gz] = this.gravity;
    for (let i = 0; i < this.numParticles; i++) {
      const w = this.pInvMass[i];
      if (w === 0) continue;
      const m = 1 / w;
      const i3 = 3 * i;
      const vx = this.pVel[i3], vy = this.pVel[i3 + 1], vz = this.pVel[i3 + 2];
      kinetic += 0.5 * m * (vx * vx + vy * vy + vz * vz);
      potential += -m * (gx * this.pPos[i3] + gy * this.pPos[i3 + 1] + gz * this.pPos[i3 + 2]);
    }
    for (let b = 0; b < this.numBodies; b++) {
      const w = this.bInvMass[b];
      if (w === 0) continue;
      const m = 1 / w;
      const p3 = 3 * b, q4 = 4 * b;
      const vx = this.bVel[p3], vy = this.bVel[p3 + 1], vz = this.bVel[p3 + 2];
      kinetic += 0.5 * m * (vx * vx + vy * vy + vz * vz);
      quatInvRotate(this.bQuat[q4], this.bQuat[q4 + 1], this.bQuat[q4 + 2], this.bQuat[q4 + 3], this.bOmega[p3], this.bOmega[p3 + 1], this.bOmega[p3 + 2], _vec3a, 0);
      kinetic += 0.5 * (this.bInertia[p3] * _vec3a[0] * _vec3a[0] + this.bInertia[p3 + 1] * _vec3a[1] * _vec3a[1] + this.bInertia[p3 + 2] * _vec3a[2] * _vec3a[2]);
      potential += -m * (gx * this.bPos[p3] + gy * this.bPos[p3 + 1] + gz * this.bPos[p3 + 2]);
    }
    let spring = 0;
    for (const sp of this.springs) {
      const getPos = (ep) => {
        if (ep.kind === "world") return ep.point;
        if (ep.kind === "particle") return [this.pPos[3 * ep.index], this.pPos[3 * ep.index + 1], this.pPos[3 * ep.index + 2]];
        const bi = ep.index;
        const p3 = 3 * bi, q4 = 4 * bi;
        quatRotate(this.bQuat[q4], this.bQuat[q4 + 1], this.bQuat[q4 + 2], this.bQuat[q4 + 3], ep.localPoint[0], ep.localPoint[1], ep.localPoint[2], _vec3c, 0);
        return [this.bPos[p3] + _vec3c[0], this.bPos[p3 + 1] + _vec3c[1], this.bPos[p3 + 2] + _vec3c[2]];
      };
      const pa = getPos(sp.a);
      const pb = getPos(sp.b);
      const d = Math.hypot(pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]);
      const ext = d - sp.restLength;
      if (sp.mode !== "pull" || ext > 0) {
        spring += 0.5 * sp.stiffness * ext * ext;
      }
    }
    return { kinetic, potential, spring, total: kinetic + potential + spring };
  }

  /**
   * Read pose and velocity of rigid body `bi`.
   * @param {number} bi
   */
  getBodyState(bi) {
    const p3 = 3 * bi, q4 = 4 * bi;
    return {
      id: this.bId[bi],
      pos: [this.bPos[p3], this.bPos[p3 + 1], this.bPos[p3 + 2]],
      quat: [this.bQuat[q4], this.bQuat[q4 + 1], this.bQuat[q4 + 2], this.bQuat[q4 + 3]],
      vel: [this.bVel[p3], this.bVel[p3 + 1], this.bVel[p3 + 2]],
      omega: [this.bOmega[p3], this.bOmega[p3 + 1], this.bOmega[p3 + 2]],
    };
  }

  /**
   * Read joint positions of strand `si` as a flat Float64Array copy.
   * @param {number} si
   * @returns {Float64Array}
   */
  getStrandPositions(si) {
    const st = this.strands[si];
    return this.pPos.slice(3 * st.offset, 3 * (st.offset + st.count));
  }
}

/**
 * Compute conservative static axis-aligned bounding box [minX, minY, minZ, maxX, maxY, maxZ]
 * for a static collider.
 * @param {import("./colliders.js").StaticCollider} col
 * @returns {[number, number, number, number, number, number]}
 */
function computeColliderAABB(col) {
  if (col.kind === "plane") {
    const [nx, ny, nz] = col.normal;
    // Axis-aligned half-space planes get a tight bound along their normal axis
    const eps = 1e-9;
    let minX = -Infinity, minY = -Infinity, minZ = -Infinity;
    let maxX = Infinity, maxY = Infinity, maxZ = Infinity;
    if (Math.abs(nx) > 1 - eps && Math.abs(ny) < eps && Math.abs(nz) < eps) {
      if (nx > 0) maxX = col.offset; else minX = -col.offset;
    } else if (Math.abs(ny) > 1 - eps && Math.abs(nx) < eps && Math.abs(nz) < eps) {
      if (ny > 0) maxY = col.offset; else minY = -col.offset;
    } else if (Math.abs(nz) > 1 - eps && Math.abs(nx) < eps && Math.abs(ny) < eps) {
      if (nz > 0) maxZ = col.offset; else minZ = -col.offset;
    }
    return [minX, minY, minZ, maxX, maxY, maxZ];
  }
  if (col.kind === "capsule") {
    const r = col.radius;
    return [
      Math.min(col.a[0], col.b[0]) - r,
      Math.min(col.a[1], col.b[1]) - r,
      Math.min(col.a[2], col.b[2]) - r,
      Math.max(col.a[0], col.b[0]) + r,
      Math.max(col.a[1], col.b[1]) + r,
      Math.max(col.a[2], col.b[2]) + r,
    ];
  }
  if (col.kind === "cylinder") {
    const r = Math.max(col.radiusBottom, col.radiusTop) + 0.5 * col.wallThickness;
    const [ax, ay, az] = col.axis;
    const ex = r * Math.sqrt(Math.max(0, 1 - ax * ax)) + 0.5 * col.wallThickness;
    const ey = r * Math.sqrt(Math.max(0, 1 - ay * ay)) + 0.5 * col.wallThickness;
    const ez = r * Math.sqrt(Math.max(0, 1 - az * az)) + 0.5 * col.wallThickness;
    return [
      Math.min(col.a[0], col.b[0]) - ex,
      Math.min(col.a[1], col.b[1]) - ey,
      Math.min(col.a[2], col.b[2]) - ez,
      Math.max(col.a[0], col.b[0]) + ex,
      Math.max(col.a[1], col.b[1]) + ey,
      Math.max(col.a[2], col.b[2]) + ez,
    ];
  }
  // Torus
  const R = col.majorRadius;
  const r = col.minorRadius;
  const [ax, ay, az] = col.axis;
  const ex = R * Math.sqrt(Math.max(0, 1 - ax * ax)) + r;
  const ey = R * Math.sqrt(Math.max(0, 1 - ay * ay)) + r;
  const ez = R * Math.sqrt(Math.max(0, 1 - az * az)) + r;
  return [
    col.center[0] - ex,
    col.center[1] - ey,
    col.center[2] - ez,
    col.center[0] + ex,
    col.center[1] + ey,
    col.center[2] + ez,
  ];
}
