// @ts-check
/**
 * XPBD constraints (Macklin et al. 2016; Müller et al. 2020):
 * - Distance constraints (bilateral or pull-only, optional compliance)
 * - Compliant distance springs with stiffness k and damping c (world, particle, or rigid-body anchors)
 * - Particle-to-world and particle-to-body-point attachments
 * - Rigid-body joints: revolute (axis alignment, anchor lock, optional limits & drive)
 *                      prismatic (orientation lock, perpendicular lock, optional limits & drive)
 */

import {
  bodyAngInvMass,
  bodyGenInvMass,
  invInertiaMulWorld,
  orthoBasis,
  quatApplyWorldDelta,
  quatMul,
  quatRotate,
  unit3,
} from "./math.js";

const _pA = new Float64Array(3);
const _pB = new Float64Array(3);
const _prevA = new Float64Array(3);
const _prevB = new Float64Array(3);
const _rA = new Float64Array(3);
const _rB = new Float64Array(3);
const _dTheta = new Float64Array(3);
const _aA = new Float64Array(3);
const _aB = new Float64Array(3);
const _bA = new Float64Array(3);
const _bB = new Float64Array(3);
const _qTmp = new Float64Array(4);
const _qErr = new Float64Array(4);
const _basis = new Float64Array(6);

/**
 * Evaluate world point and previous world point of a constraint endpoint
 * ({ kind: "world", point } | { kind: "particle", index } | { kind: "body", index, localPoint }).
 * @param {any} world
 * @param {any} ep
 * @param {Float64Array} outPos
 * @param {Float64Array} outPrev
 * @param {Float64Array} outLever
 */
function evalEndpoint(world, ep, outPos, outPrev, outLever) {
  if (ep.kind === "world") {
    outPos[0] = ep.point[0]; outPos[1] = ep.point[1]; outPos[2] = ep.point[2];
    outPrev[0] = ep.point[0]; outPrev[1] = ep.point[1]; outPrev[2] = ep.point[2];
    outLever[0] = 0; outLever[1] = 0; outLever[2] = 0;
  } else if (ep.kind === "particle") {
    const i = 3 * ep.index;
    outPos[0] = world.pPos[i]; outPos[1] = world.pPos[i + 1]; outPos[2] = world.pPos[i + 2];
    outPrev[0] = world.pPrev[i]; outPrev[1] = world.pPrev[i + 1]; outPrev[2] = world.pPrev[i + 2];
    outLever[0] = 0; outLever[1] = 0; outLever[2] = 0;
  } else {
    const bi = ep.index;
    const p3 = 3 * bi, q4 = 4 * bi;
    const lp = ep.localPoint;
    quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], lp[0], lp[1], lp[2], outLever, 0);
    outPos[0] = world.bPos[p3] + outLever[0];
    outPos[1] = world.bPos[p3 + 1] + outLever[1];
    outPos[2] = world.bPos[p3 + 2] + outLever[2];

    quatRotate(world.bPrevQuat[q4], world.bPrevQuat[q4 + 1], world.bPrevQuat[q4 + 2], world.bPrevQuat[q4 + 3], lp[0], lp[1], lp[2], outPrev, 0);
    outPrev[0] += world.bPrevPos[p3];
    outPrev[1] += world.bPrevPos[p3 + 1];
    outPrev[2] += world.bPrevPos[p3 + 2];
  }
}

/**
 * Generalized inverse mass of an endpoint along unit direction n.
 * @param {any} world
 * @param {any} ep
 * @param {Float64Array} lever
 * @param {number} nx
 * @param {number} ny
 * @param {number} nz
 * @returns {number}
 */
function endpointInvMass(world, ep, lever, nx, ny, nz) {
  if (ep.kind === "world") return 0;
  if (ep.kind === "particle") return world.pInvMass[ep.index];
  const bi = ep.index;
  const q4 = 4 * bi, i3 = 3 * bi;
  return bodyGenInvMass(
    world.bInvMass[bi],
    world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
    world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
    lever[0], lever[1], lever[2],
    nx, ny, nz
  );
}

/**
 * Apply positional impulse (px, py, pz) to an endpoint.
 * @param {any} world
 * @param {any} ep
 * @param {Float64Array} lever
 * @param {number} px
 * @param {number} py
 * @param {number} pz
 */
function applyEndpointPosImpulse(world, ep, lever, px, py, pz) {
  if (ep.kind === "world") return;
  if (ep.kind === "particle") {
    const w = world.pInvMass[ep.index];
    if (w === 0) return;
    const i = 3 * ep.index;
    world.pPos[i] += w * px;
    world.pPos[i + 1] += w * py;
    world.pPos[i + 2] += w * pz;
    return;
  }
  const bi = ep.index;
  const w = world.bInvMass[bi];
  if (w === 0) return;
  const p3 = 3 * bi, q4 = 4 * bi, i3 = 3 * bi;
  world.bPos[p3] += w * px;
  world.bPos[p3 + 1] += w * py;
  world.bPos[p3 + 2] += w * pz;
  const tx = lever[1] * pz - lever[2] * py;
  const ty = lever[2] * px - lever[0] * pz;
  const tz = lever[0] * py - lever[1] * px;
  invInertiaMulWorld(
    world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
    world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
    tx, ty, tz, _dTheta, 0
  );
  quatApplyWorldDelta(world.bQuat, q4, _dTheta[0], _dTheta[1], _dTheta[2]);
}

/**
 * Solve a standalone distance constraint (bilateral or pull-only) between two endpoints.
 * @param {any} world
 * @param {any} c
 * @param {number} h
 */
export function solveDistanceConstraint(world, c, h) {
  evalEndpoint(world, c.a, _pA, _prevA, _rA);
  evalEndpoint(world, c.b, _pB, _prevB, _rB);
  const dx = _pB[0] - _pA[0], dy = _pB[1] - _pA[1], dz = _pB[2] - _pA[2];
  const d = Math.hypot(dx, dy, dz);
  if (d < 1e-12) return;
  const C = d - c.restLength;
  if (c.mode === "pull" && C <= 0) return;
  if (c.mode === "push" && C >= 0) return;

  const nx = dx / d, ny = dy / d, nz = dz / d;
  const wA = endpointInvMass(world, c.a, _rA, nx, ny, nz);
  const wB = endpointInvMass(world, c.b, _rB, nx, ny, nz);
  const W = wA + wB;
  if (W === 0) return;

  const alphaTilde = c.compliance > 0 ? c.compliance / (h * h) : 0;
  const dLam = (-C - alphaTilde * c.lambda) / (W + alphaTilde);
  c.lambda += dLam;
  const px = dLam * nx, py = dLam * ny, pz = dLam * nz;
  applyEndpointPosImpulse(world, c.a, _rA, -px, -py, -pz);
  applyEndpointPosImpulse(world, c.b, _rB, px, py, pz);
}

/**
 * Solve a compliant distance spring with stiffness k (N/m) and damping c (N*s/m) using XPBD
 * (Macklin et al. 2016, Eqs. 27-31).
 * @param {any} world
 * @param {any} sp
 * @param {number} h
 */
export function solveSpring(world, sp, h) {
  evalEndpoint(world, sp.a, _pA, _prevA, _rA);
  evalEndpoint(world, sp.b, _pB, _prevB, _rB);
  const dx = _pB[0] - _pA[0], dy = _pB[1] - _pA[1], dz = _pB[2] - _pA[2];
  const d = Math.hypot(dx, dy, dz);
  if (d < 1e-12) return;
  const C = d - sp.restLength;
  if (sp.mode === "pull" && C <= 0) return;

  const nx = dx / d, ny = dy / d, nz = dz / d;
  const wA = endpointInvMass(world, sp.a, _rA, nx, ny, nz);
  const wB = endpointInvMass(world, sp.b, _rB, nx, ny, nz);
  const W = wA + wB;
  if (W === 0) return;

  const k = sp.stiffness;
  if (!(k > 0)) return;
  const alphaTilde = 1 / (k * h * h);
  const gamma = sp.damping > 0 ? sp.damping / (k * h) : 0;

  // Relative displacement since substep start: (pB - prevB) - (pA - prevA)
  let dampTerm = 0;
  if (gamma > 0) {
    const rdx = (_pB[0] - _prevB[0]) - (_pA[0] - _prevA[0]);
    const rdy = (_pB[1] - _prevB[1]) - (_pA[1] - _prevA[1]);
    const rdz = (_pB[2] - _prevB[2]) - (_pA[2] - _prevA[2]);
    dampTerm = gamma * (rdx * nx + rdy * ny + rdz * nz);
  }

  const dLam = (-C - alphaTilde * sp.lambda - dampTerm) / ((1 + gamma) * W + alphaTilde);
  sp.lambda += dLam;
  const px = dLam * nx, py = dLam * ny, pz = dLam * nz;
  applyEndpointPosImpulse(world, sp.a, _rA, -px, -py, -pz);
  applyEndpointPosImpulse(world, sp.b, _rB, px, py, pz);
}

/**
 * Solve a particle-to-world or particle-to-body-point attachment (zero distance between particle and target).
 * @param {any} world
 * @param {any} att
 * @param {number} h
 */
export function solveAttachment(world, att, h) {
  const pi = att.particle;
  const p3 = 3 * pi;
  const wp = world.pInvMass[pi];

  evalEndpoint(world, att.target, _pB, _prevB, _rB);
  const dx = _pB[0] - world.pPos[p3];
  const dy = _pB[1] - world.pPos[p3 + 1];
  const dz = _pB[2] - world.pPos[p3 + 2];
  const d = Math.hypot(dx, dy, dz);
  if (d < 1e-14) return;
  const nx = dx / d, ny = dy / d, nz = dz / d;

  const wT = endpointInvMass(world, att.target, _rB, nx, ny, nz);
  const W = wp + wT;
  if (W === 0) return;

  const alphaTilde = att.compliance > 0 ? att.compliance / (h * h) : 0;
  const dLam = d / (W + alphaTilde);
  const px = dLam * nx, py = dLam * ny, pz = dLam * nz;
  if (wp > 0) {
    world.pPos[p3] += wp * px;
    world.pPos[p3 + 1] += wp * py;
    world.pPos[p3 + 2] += wp * pz;
  }
  applyEndpointPosImpulse(world, att.target, _rB, -px, -py, -pz);
}

/**
 * Apply an angular XPBD correction between bodyA (or world if -1) and bodyB along rotation vector (ax, ay, az)
 * representing the desired relative rotation of B relative to A (so B rotates by + and A by -).
 * @param {any} world
 * @param {number} biA - body A index or -1 for world
 * @param {number} biB - body B index
 * @param {number} ex
 * @param {number} ey
 * @param {number} ez
 * @param {number} alphaTilde
 */
function applyAngularCorrection(world, biA, biB, ex, ey, ez, alphaTilde) {
  const theta = Math.hypot(ex, ey, ez);
  if (theta < 1e-14) return;
  const nx = ex / theta, ny = ey / theta, nz = ez / theta;

  let wA = 0;
  if (biA >= 0 && world.bInvMass[biA] > 0) {
    const q4 = 4 * biA, i3 = 3 * biA;
    wA = bodyAngInvMass(
      world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
      world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
      nx, ny, nz
    );
  }
  let wB = 0;
  if (biB >= 0 && world.bInvMass[biB] > 0) {
    const q4 = 4 * biB, i3 = 3 * biB;
    wB = bodyAngInvMass(
      world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
      world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
      nx, ny, nz
    );
  }
  const W = wA + wB;
  if (W === 0) return;

  const dLam = theta / (W + alphaTilde);
  const px = dLam * nx, py = dLam * ny, pz = dLam * nz;

  if (wA > 0) {
    const q4 = 4 * biA, i3 = 3 * biA;
    invInertiaMulWorld(
      world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
      world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
      -px, -py, -pz, _dTheta, 0
    );
    quatApplyWorldDelta(world.bQuat, q4, _dTheta[0], _dTheta[1], _dTheta[2]);
  }
  if (wB > 0) {
    const q4 = 4 * biB, i3 = 3 * biB;
    invInertiaMulWorld(
      world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
      world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
      px, py, pz, _dTheta, 0
    );
    quatApplyWorldDelta(world.bQuat, q4, _dTheta[0], _dTheta[1], _dTheta[2]);
  }
}

/**
 * Apply positional XPBD correction between bodyA (or world) and bodyB at world levers rA, rB
 * to remove positional error delta = pB - pA (moves B by - and A by +).
 * @param {any} world
 * @param {number} biA
 * @param {number} biB
 * @param {Float64Array} rA
 * @param {Float64Array} rB
 * @param {number} dx
 * @param {number} dy
 * @param {number} dz
 * @param {number} alphaTilde
 */
function applyPositionalCorrection(world, biA, biB, rA, rB, dx, dy, dz, alphaTilde) {
  const dist = Math.hypot(dx, dy, dz);
  if (dist < 1e-14) return;
  const nx = dx / dist, ny = dy / dist, nz = dz / dist;

  let wA = 0;
  if (biA >= 0 && world.bInvMass[biA] > 0) {
    const q4 = 4 * biA, i3 = 3 * biA;
    wA = bodyGenInvMass(
      world.bInvMass[biA],
      world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
      world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
      rA[0], rA[1], rA[2], nx, ny, nz
    );
  }
  let wB = 0;
  if (biB >= 0 && world.bInvMass[biB] > 0) {
    const q4 = 4 * biB, i3 = 3 * biB;
    wB = bodyGenInvMass(
      world.bInvMass[biB],
      world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
      world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
      rB[0], rB[1], rB[2], nx, ny, nz
    );
  }
  const W = wA + wB;
  if (W === 0) return;

  const dLam = dist / (W + alphaTilde);
  const px = dLam * nx, py = dLam * ny, pz = dLam * nz;

  if (wA > 0) {
    const p3 = 3 * biA, q4 = 4 * biA, i3 = 3 * biA;
    world.bPos[p3] += world.bInvMass[biA] * px;
    world.bPos[p3 + 1] += world.bInvMass[biA] * py;
    world.bPos[p3 + 2] += world.bInvMass[biA] * pz;
    const tx = rA[1] * pz - rA[2] * py;
    const ty = rA[2] * px - rA[0] * pz;
    const tz = rA[0] * py - rA[1] * px;
    invInertiaMulWorld(
      world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
      world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
      tx, ty, tz, _dTheta, 0
    );
    quatApplyWorldDelta(world.bQuat, q4, _dTheta[0], _dTheta[1], _dTheta[2]);
  }
  if (wB > 0) {
    const p3 = 3 * biB, q4 = 4 * biB, i3 = 3 * biB;
    world.bPos[p3] -= world.bInvMass[biB] * px;
    world.bPos[p3 + 1] -= world.bInvMass[biB] * py;
    world.bPos[p3 + 2] -= world.bInvMass[biB] * pz;
    const tx = rB[1] * (-pz) - rB[2] * (-py);
    const ty = rB[2] * (-px) - rB[0] * (-pz);
    const tz = rB[0] * (-py) - rB[1] * (-px);
    invInertiaMulWorld(
      world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3],
      world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2],
      tx, ty, tz, _dTheta, 0
    );
    quatApplyWorldDelta(world.bQuat, q4, _dTheta[0], _dTheta[1], _dTheta[2]);
  }
}

/**
 * Initialize reference frames on a joint once body initial poses are loaded.
 * @param {any} world
 * @param {any} joint
 */
export function initJointFrames(world, joint) {
  // Reference vector perpendicular to axisA for measuring hinge angle
  const aA = unit3(joint.axisA[0], joint.axisA[1], joint.axisA[2]);
  const aB = unit3(joint.axisB[0], joint.axisB[1], joint.axisB[2]);
  joint.axisA = aA;
  joint.axisB = aB;

  orthoBasis(aA[0], aA[1], aA[2], _basis, 0);
  joint.refA = [_basis[0], _basis[1], _basis[2]];

  // Compute world refA at t=0 and transform into B's local frame so initial hinge angle is 0
  let wRefX = joint.refA[0], wRefY = joint.refA[1], wRefZ = joint.refA[2];
  if (joint.bodyA >= 0) {
    const q4 = 4 * joint.bodyA;
    quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], wRefX, wRefY, wRefZ, _bA, 0);
    wRefX = _bA[0]; wRefY = _bA[1]; wRefZ = _bA[2];
  }
  if (joint.bodyB >= 0) {
    const q4 = 4 * joint.bodyB;
    // Rotate by qB^-1
    const qw = world.bQuat[q4], qx = world.bQuat[q4 + 1], qy = world.bQuat[q4 + 2], qz = world.bQuat[q4 + 3];
    const tx = 2 * (-qy * wRefZ + qz * wRefY);
    const ty = 2 * (-qz * wRefX + qx * wRefZ);
    const tz = 2 * (-qx * wRefY + qy * wRefX);
    const lx = wRefX + qw * tx + (-qy * tz + qz * ty);
    const ly = wRefY + qw * ty + (-qz * tx + qx * tz);
    const lz = wRefZ + qw * tz + (-qx * ty + qy * tx);
    // Project perpendicular to axisB
    const dot = lx * aB[0] + ly * aB[1] + lz * aB[2];
    joint.refB = unit3(lx - dot * aB[0], ly - dot * aB[1], lz - dot * aB[2]);
  } else {
    joint.refB = [...joint.refA];
  }

  // For prismatic joints: record initial relative orientation qRel0 = qA^-1 * qB
  if (joint.kind === "prismatic") {
    const qaW = joint.bodyA >= 0 ? world.bQuat[4 * joint.bodyA] : 1;
    const qaX = joint.bodyA >= 0 ? world.bQuat[4 * joint.bodyA + 1] : 0;
    const qaY = joint.bodyA >= 0 ? world.bQuat[4 * joint.bodyA + 2] : 0;
    const qaZ = joint.bodyA >= 0 ? world.bQuat[4 * joint.bodyA + 3] : 0;
    const qbW = world.bQuat[4 * joint.bodyB];
    const qbX = world.bQuat[4 * joint.bodyB + 1];
    const qbY = world.bQuat[4 * joint.bodyB + 2];
    const qbZ = world.bQuat[4 * joint.bodyB + 3];
    // qRel0 = conj(qA) * qB
    quatMul(qaW, -qaX, -qaY, -qaZ, qbW, qbX, qbY, qbZ, _qTmp, 0);
    joint.qRel0 = [_qTmp[0], _qTmp[1], _qTmp[2], _qTmp[3]];
  }
}

/**
 * Solve position-level constraints for a revolute or prismatic joint (Müller et al. 2020).
 * @param {any} world
 * @param {any} j
 * @param {number} h
 */
export function solveJointPosition(world, j, h) {
  const biA = j.bodyA;
  const biB = j.bodyB;
  const alphaTilde = j.compliance > 0 ? j.compliance / (h * h) : 0;

  if (j.kind === "revolute") {
    // 1. Align hinge axes aA and aB
    if (biA >= 0) {
      const q4 = 4 * biA;
      quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], j.axisA[0], j.axisA[1], j.axisA[2], _aA, 0);
    } else {
      _aA[0] = j.axisA[0]; _aA[1] = j.axisA[1]; _aA[2] = j.axisA[2];
    }
    const qB4 = 4 * biB;
    quatRotate(world.bQuat[qB4], world.bQuat[qB4 + 1], world.bQuat[qB4 + 2], world.bQuat[qB4 + 3], j.axisB[0], j.axisB[1], j.axisB[2], _aB, 0);

    // Rotation that brings aB onto aA is aB x aA
    const ex = _aB[1] * _aA[2] - _aB[2] * _aA[1];
    const ey = _aB[2] * _aA[0] - _aB[0] * _aA[2];
    const ez = _aB[0] * _aA[1] - _aB[1] * _aA[0];
    applyAngularCorrection(world, biA, biB, ex, ey, ez, alphaTilde);

    // 2. Optional angular limits around hinge axis
    if (j.limits) {
      // Re-evaluate world axis and reference vectors
      if (biA >= 0) {
        const q4 = 4 * biA;
        quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], j.axisA[0], j.axisA[1], j.axisA[2], _aA, 0);
        quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], j.refA[0], j.refA[1], j.refA[2], _bA, 0);
      } else {
        _aA[0] = j.axisA[0]; _aA[1] = j.axisA[1]; _aA[2] = j.axisA[2];
        _bA[0] = j.refA[0]; _bA[1] = j.refA[1]; _bA[2] = j.refA[2];
      }
      quatRotate(world.bQuat[qB4], world.bQuat[qB4 + 1], world.bQuat[qB4 + 2], world.bQuat[qB4 + 3], j.refB[0], j.refB[1], j.refB[2], _bB, 0);
      const cx = _bA[1] * _bB[2] - _bA[2] * _bB[1];
      const cy = _bA[2] * _bB[0] - _bA[0] * _bB[2];
      const cz = _bA[0] * _bB[1] - _bA[1] * _bB[0];
      const sinA = cx * _aA[0] + cy * _aA[1] + cz * _aA[2];
      const cosA = _bA[0] * _bB[0] + _bA[1] * _bB[1] + _bA[2] * _bB[2];
      const angle = Math.atan2(sinA, cosA);
      let err = 0;
      if (angle < j.limits[0]) err = j.limits[0] - angle;
      else if (angle > j.limits[1]) err = j.limits[1] - angle;
      if (err !== 0) {
        applyAngularCorrection(world, biA, biB, err * _aA[0], err * _aA[1], err * _aA[2], alphaTilde);
      }
    }

    // 3. Anchor point coincidence (pB == pA)
    if (biA >= 0) {
      const p3 = 3 * biA, q4 = 4 * biA;
      quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], j.anchorA[0], j.anchorA[1], j.anchorA[2], _rA, 0);
      _pA[0] = world.bPos[p3] + _rA[0]; _pA[1] = world.bPos[p3 + 1] + _rA[1]; _pA[2] = world.bPos[p3 + 2] + _rA[2];
    } else {
      _rA[0] = 0; _rA[1] = 0; _rA[2] = 0;
      _pA[0] = j.anchorA[0]; _pA[1] = j.anchorA[1]; _pA[2] = j.anchorA[2];
    }
    const pB3 = 3 * biB;
    quatRotate(world.bQuat[qB4], world.bQuat[qB4 + 1], world.bQuat[qB4 + 2], world.bQuat[qB4 + 3], j.anchorB[0], j.anchorB[1], j.anchorB[2], _rB, 0);
    _pB[0] = world.bPos[pB3] + _rB[0]; _pB[1] = world.bPos[pB3 + 1] + _rB[1]; _pB[2] = world.bPos[pB3 + 2] + _rB[2];

    applyPositionalCorrection(world, biA, biB, _rA, _rB, _pB[0] - _pA[0], _pB[1] - _pA[1], _pB[2] - _pA[2], alphaTilde);
    return;
  }

  if (j.kind === "prismatic") {
    // 1. Lock full 3D relative orientation: target qB_target = qA * qRel0
    const qaW = biA >= 0 ? world.bQuat[4 * biA] : 1;
    const qaX = biA >= 0 ? world.bQuat[4 * biA + 1] : 0;
    const qaY = biA >= 0 ? world.bQuat[4 * biA + 2] : 0;
    const qaZ = biA >= 0 ? world.bQuat[4 * biA + 3] : 0;
    quatMul(qaW, qaX, qaY, qaZ, j.qRel0[0], j.qRel0[1], j.qRel0[2], j.qRel0[3], _qTmp, 0);
    // Rotation bringing current qB to target qTmp: qErr = qTmp * conj(qB)
    const qB4 = 4 * biB;
    quatMul(_qTmp[0], _qTmp[1], _qTmp[2], _qTmp[3], world.bQuat[qB4], -world.bQuat[qB4 + 1], -world.bQuat[qB4 + 2], -world.bQuat[qB4 + 3], _qErr, 0);
    const sg = _qErr[0] < 0 ? -2 : 2;
    applyAngularCorrection(world, biA, biB, sg * _qErr[1], sg * _qErr[2], sg * _qErr[3], alphaTilde);

    // 2. Lock perpendicular translation; optionally clamp axial slide s in [limits[0], limits[1]]
    if (biA >= 0) {
      const p3 = 3 * biA, q4 = 4 * biA;
      quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], j.axisA[0], j.axisA[1], j.axisA[2], _aA, 0);
      quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], j.anchorA[0], j.anchorA[1], j.anchorA[2], _rA, 0);
      _pA[0] = world.bPos[p3] + _rA[0]; _pA[1] = world.bPos[p3 + 1] + _rA[1]; _pA[2] = world.bPos[p3 + 2] + _rA[2];
    } else {
      _aA[0] = j.axisA[0]; _aA[1] = j.axisA[1]; _aA[2] = j.axisA[2];
      _rA[0] = 0; _rA[1] = 0; _rA[2] = 0;
      _pA[0] = j.anchorA[0]; _pA[1] = j.anchorA[1]; _pA[2] = j.anchorA[2];
    }
    const pB3 = 3 * biB;
    quatRotate(world.bQuat[qB4], world.bQuat[qB4 + 1], world.bQuat[qB4 + 2], world.bQuat[qB4 + 3], j.anchorB[0], j.anchorB[1], j.anchorB[2], _rB, 0);
    _pB[0] = world.bPos[pB3] + _rB[0]; _pB[1] = world.bPos[pB3 + 1] + _rB[1]; _pB[2] = world.bPos[pB3 + 2] + _rB[2];

    const dx = _pB[0] - _pA[0], dy = _pB[1] - _pA[1], dz = _pB[2] - _pA[2];
    const s = dx * _aA[0] + dy * _aA[1] + dz * _aA[2];
    let errAxial = 0;
    if (j.limits) {
      if (s < j.limits[0]) errAxial = s - j.limits[0];
      else if (s > j.limits[1]) errAxial = s - j.limits[1];
    }
    const ex = (dx - s * _aA[0]) + errAxial * _aA[0];
    const ey = (dy - s * _aA[1]) + errAxial * _aA[1];
    const ez = (dz - s * _aA[2]) + errAxial * _aA[2];
    applyPositionalCorrection(world, biA, biB, _rA, _rB, ex, ey, ez, alphaTilde);
  }
}

/**
 * RATTLE velocity projection for rigid-body joints (enforces zero anchor relative velocity
 * and zero relative angular velocity perpendicular to the hinge axis for revolute joints,
 * or full angular lock + perpendicular velocity lock for prismatic joints), followed by
 * any optional velocity drive.
 * @param {any} world
 * @param {any} j
 * @param {number} h
 */
export function solveJointVelocity(world, j, h) {
  const biA = j.bodyA;
  const biB = j.bodyB;
  if (j.compliance > 0) {
    solveJointDriveVelocity(world, j, h);
    return;
  }

  // World hinge/slide axis aA
  if (biA >= 0) {
    const q4 = 4 * biA;
    quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], j.axisA[0], j.axisA[1], j.axisA[2], _aA, 0);
    quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], j.anchorA[0], j.anchorA[1], j.anchorA[2], _rA, 0);
  } else {
    _aA[0] = j.axisA[0]; _aA[1] = j.axisA[1]; _aA[2] = j.axisA[2];
    _rA[0] = 0; _rA[1] = 0; _rA[2] = 0;
  }
  const qB4 = 4 * biB;
  quatRotate(world.bQuat[qB4], world.bQuat[qB4 + 1], world.bQuat[qB4 + 2], world.bQuat[qB4 + 3], j.anchorB[0], j.anchorB[1], j.anchorB[2], _rB, 0);

  const applyVelPointImpulse = (nx, ny, nz, relV) => {
    if (Math.abs(relV) < 1e-14) return;
    let wA = 0;
    if (biA >= 0 && world.bInvMass[biA] > 0) {
      const q4 = 4 * biA, i3 = 3 * biA;
      wA = bodyGenInvMass(world.bInvMass[biA], world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2], _rA[0], _rA[1], _rA[2], nx, ny, nz);
    }
    let wB = 0;
    if (world.bInvMass[biB] > 0) {
      const i3 = 3 * biB;
      wB = bodyGenInvMass(world.bInvMass[biB], world.bQuat[qB4], world.bQuat[qB4 + 1], world.bQuat[qB4 + 2], world.bQuat[qB4 + 3], world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2], _rB[0], _rB[1], _rB[2], nx, ny, nz);
    }
    const W = wA + wB;
    if (W === 0) return;
    const jImp = -relV / W;
    const Jx = jImp * nx, Jy = jImp * ny, Jz = jImp * nz;
    if (wA > 0) {
      const p3 = 3 * biA, q4 = 4 * biA;
      world.bVel[p3] -= world.bInvMass[biA] * Jx;
      world.bVel[p3 + 1] -= world.bInvMass[biA] * Jy;
      world.bVel[p3 + 2] -= world.bInvMass[biA] * Jz;
      const tx = _rA[1] * (-Jz) - _rA[2] * (-Jy), ty = _rA[2] * (-Jx) - _rA[0] * (-Jz), tz = _rA[0] * (-Jy) - _rA[1] * (-Jx);
      invInertiaMulWorld(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], world.bInvInertia[p3], world.bInvInertia[p3 + 1], world.bInvInertia[p3 + 2], tx, ty, tz, _dTheta, 0);
      world.bOmega[p3] += _dTheta[0]; world.bOmega[p3 + 1] += _dTheta[1]; world.bOmega[p3 + 2] += _dTheta[2];
    }
    if (wB > 0) {
      const p3 = 3 * biB;
      world.bVel[p3] += world.bInvMass[biB] * Jx;
      world.bVel[p3 + 1] += world.bInvMass[biB] * Jy;
      world.bVel[p3 + 2] += world.bInvMass[biB] * Jz;
      const tx = _rB[1] * Jz - _rB[2] * Jy, ty = _rB[2] * Jx - _rB[0] * Jz, tz = _rB[0] * Jy - _rB[1] * Jx;
      invInertiaMulWorld(world.bQuat[qB4], world.bQuat[qB4 + 1], world.bQuat[qB4 + 2], world.bQuat[qB4 + 3], world.bInvInertia[p3], world.bInvInertia[p3 + 1], world.bInvInertia[p3 + 2], tx, ty, tz, _dTheta, 0);
      world.bOmega[p3] += _dTheta[0]; world.bOmega[p3 + 1] += _dTheta[1]; world.bOmega[p3 + 2] += _dTheta[2];
    }
  };

  // Enforce zero relative velocity at anchor (all 3 axes for revolute, perpendicular 2 axes for prismatic)
  for (let pass = 0; pass < 2; pass++) {
    const pB3 = 3 * biB;
    const vBx = world.bVel[pB3] + (world.bOmega[pB3 + 1] * _rB[2] - world.bOmega[pB3 + 2] * _rB[1]);
    const vBy = world.bVel[pB3 + 1] + (world.bOmega[pB3 + 2] * _rB[0] - world.bOmega[pB3] * _rB[2]);
    const vBz = world.bVel[pB3 + 2] + (world.bOmega[pB3] * _rB[1] - world.bOmega[pB3 + 1] * _rB[0]);
    let vAx = 0, vAy = 0, vAz = 0;
    if (biA >= 0) {
      const pA3 = 3 * biA;
      vAx = world.bVel[pA3] + (world.bOmega[pA3 + 1] * _rA[2] - world.bOmega[pA3 + 2] * _rA[1]);
      vAy = world.bVel[pA3 + 1] + (world.bOmega[pA3 + 2] * _rA[0] - world.bOmega[pA3] * _rA[2]);
      vAz = world.bVel[pA3 + 2] + (world.bOmega[pA3] * _rA[1] - world.bOmega[pA3 + 1] * _rA[0]);
    }
    let dvx = vBx - vAx, dvy = vBy - vAy, dvz = vBz - vAz;
    if (j.kind === "prismatic") {
      const along = dvx * _aA[0] + dvy * _aA[1] + dvz * _aA[2];
      dvx -= along * _aA[0]; dvy -= along * _aA[1]; dvz -= along * _aA[2];
    }
    const mag = Math.hypot(dvx, dvy, dvz);
    if (mag > 1e-13) applyVelPointImpulse(dvx / mag, dvy / mag, dvz / mag, mag);
  }

  solveJointDriveVelocity(world, j, h);
}

/**
 * Velocity-level drive for revolute (angular speed) and prismatic (linear speed) joints.
 * @param {any} world
 * @param {any} j
 * @param {number} h
 */
export function solveJointDriveVelocity(world, j, h) {
  if (!j.drive) return;
  const biA = j.bodyA;
  const biB = j.bodyB;
  if (biA >= 0) {
    const q4 = 4 * biA;
    quatRotate(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], j.axisA[0], j.axisA[1], j.axisA[2], _aA, 0);
  } else {
    _aA[0] = j.axisA[0]; _aA[1] = j.axisA[1]; _aA[2] = j.axisA[2];
  }
  const ax = _aA[0], ay = _aA[1], az = _aA[2];

  if (j.kind === "revolute") {
    const targetW = j.drive.speed !== undefined ? j.drive.speed : ((j.drive.rpm ?? 0) * Math.PI) / 30;
    const oAx = biA >= 0 ? world.bOmega[3 * biA] : 0;
    const oAy = biA >= 0 ? world.bOmega[3 * biA + 1] : 0;
    const oAz = biA >= 0 ? world.bOmega[3 * biA + 2] : 0;
    const oBx = world.bOmega[3 * biB], oBy = world.bOmega[3 * biB + 1], oBz = world.bOmega[3 * biB + 2];
    const relW = (oBx - oAx) * ax + (oBy - oAy) * ay + (oBz - oAz) * az;
    const errW = targetW - relW;

    let wA = 0;
    if (biA >= 0 && world.bInvMass[biA] > 0) {
      const q4 = 4 * biA, i3 = 3 * biA;
      wA = bodyAngInvMass(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2], ax, ay, az);
    }
    let wB = 0;
    if (world.bInvMass[biB] > 0) {
      const q4 = 4 * biB, i3 = 3 * biB;
      wB = bodyAngInvMass(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2], ax, ay, az);
    }
    const W = wA + wB;
    if (W === 0) return;

    let jImp = errW / W;
    if (j.drive.maxTorque !== undefined) {
      const lim = j.drive.maxTorque * h;
      jImp = Math.max(-lim, Math.min(lim, jImp));
    }
    if (wA > 0) {
      const q4 = 4 * biA, i3 = 3 * biA;
      invInertiaMulWorld(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2], -jImp * ax, -jImp * ay, -jImp * az, _dTheta, 0);
      world.bOmega[3 * biA] += _dTheta[0]; world.bOmega[3 * biA + 1] += _dTheta[1]; world.bOmega[3 * biA + 2] += _dTheta[2];
    }
    if (wB > 0) {
      const q4 = 4 * biB, i3 = 3 * biB;
      invInertiaMulWorld(world.bQuat[q4], world.bQuat[q4 + 1], world.bQuat[q4 + 2], world.bQuat[q4 + 3], world.bInvInertia[i3], world.bInvInertia[i3 + 1], world.bInvInertia[i3 + 2], jImp * ax, jImp * ay, jImp * az, _dTheta, 0);
      world.bOmega[3 * biB] += _dTheta[0]; world.bOmega[3 * biB + 1] += _dTheta[1]; world.bOmega[3 * biB + 2] += _dTheta[2];
    }
  } else if (j.kind === "prismatic") {
    const targetV = j.drive.speed ?? 0;
    const vAx = biA >= 0 ? world.bVel[3 * biA] : 0;
    const vAy = biA >= 0 ? world.bVel[3 * biA + 1] : 0;
    const vAz = biA >= 0 ? world.bVel[3 * biA + 2] : 0;
    const vBx = world.bVel[3 * biB], vBy = world.bVel[3 * biB + 1], vBz = world.bVel[3 * biB + 2];
    const relV = (vBx - vAx) * ax + (vBy - vAy) * ay + (vBz - vAz) * az;
    const wA = biA >= 0 ? world.bInvMass[biA] : 0;
    const wB = world.bInvMass[biB];
    const W = wA + wB;
    if (W === 0) return;
    let jImp = (targetV - relV) / W;
    if (j.drive.maxForce !== undefined) {
      const lim = j.drive.maxForce * h;
      jImp = Math.max(-lim, Math.min(lim, jImp));
    }
    if (wA > 0) {
      world.bVel[3 * biA] -= wA * jImp * ax;
      world.bVel[3 * biA + 1] -= wA * jImp * ay;
      world.bVel[3 * biA + 2] -= wA * jImp * az;
    }
    if (wB > 0) {
      world.bVel[3 * biB] += wB * jImp * ax;
      world.bVel[3 * biB + 1] += wB * jImp * ay;
      world.bVel[3 * biB + 2] += wB * jImp * az;
    }
  }
}
