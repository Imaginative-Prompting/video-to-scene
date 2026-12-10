// @ts-check
/**
 * Deterministic per-frame recorder for comparing simulation trajectories to footage
 * and replaying captures identically in Node and the browser.
 */

/**
 * @typedef {{
 *   frame: number,
 *   t: number,
 *   bodyPos: Float64Array,
 *   bodyQuat: Float64Array,
 *   particlePos: Float64Array,
 *   bodyVel?: Float64Array,
 *   bodyOmega?: Float64Array,
 *   particleVel?: Float64Array
 * }} RecordedFrame
 *
 * @typedef {{
 *   fps: number,
 *   dt: number,
 *   substeps: number,
 *   bodyIds: string[],
 *   strandMeta: Array<{ id: string, offset: number, count: number }>,
 *   frames: RecordedFrame[]
 * }} Recording
 */

/**
 * Capture a single snapshot of `world` at frame index `frame`.
 * @param {import("./world.js").World} world
 * @param {number} frame
 * @param {boolean} [includeVelocities=false]
 * @returns {RecordedFrame}
 */
export function captureFrame(world, frame, includeVelocities = false) {
  /** @type {RecordedFrame} */
  const snap = {
    frame,
    t: world.time,
    bodyPos: world.bPos.slice(0, 3 * world.numBodies),
    bodyQuat: world.bQuat.slice(0, 4 * world.numBodies),
    particlePos: world.pPos.slice(0, 3 * world.numParticles),
  };
  if (includeVelocities) {
    snap.bodyVel = world.bVel.slice(0, 3 * world.numBodies);
    snap.bodyOmega = world.bOmega.slice(0, 3 * world.numBodies);
    snap.particleVel = world.pVel.slice(0, 3 * world.numParticles);
  }
  return snap;
}

/**
 * Run `world` for `duration` seconds and record deterministic frames at `fps` Hz.
 * Frame 0 is captured before any steps; subsequent frames advance by integer multiples of `world.dt`.
 *
 * @param {import("./world.js").World} world
 * @param {object} opts
 * @param {number} opts.duration - simulation duration in seconds
 * @param {number} opts.fps - frame rate (frames per second)
 * @param {boolean} [opts.includeVelocities=false]
 * @returns {Recording}
 */
export function recordSimulation(world, opts) {
  const { duration, fps, includeVelocities = false } = opts;
  if (!(fps > 0) || !(duration >= 0)) {
    throw new Error("recordSimulation requires fps > 0 and duration >= 0");
  }
  const numFrames = Math.floor(duration * fps + 1e-9) + 1;
  /** @type {RecordedFrame[]} */
  const frames = [];

  const exactStepsPerFrame = 1 / (fps * world.dt);
  const rounded = Math.round(exactStepsPerFrame);
  const isIntegerRatio = Math.abs(exactStepsPerFrame - rounded) < 1e-9 && rounded >= 1;

  frames.push(captureFrame(world, 0, includeVelocities));
  let totalStepsDone = 0;

  for (let f = 1; f < numFrames; f++) {
    const targetSteps = isIntegerRatio ? f * rounded : Math.round((f / fps) / world.dt);
    const deltaSteps = targetSteps - totalStepsDone;
    if (deltaSteps > 0) {
      world.step(deltaSteps);
      totalStepsDone += deltaSteps;
    }
    frames.push(captureFrame(world, f, includeVelocities));
  }

  return {
    fps,
    dt: world.dt,
    substeps: world.substeps,
    bodyIds: world.bId.slice(0, world.numBodies),
    strandMeta: world.strands.map((s) => ({ id: s.id, offset: s.offset, count: s.count })),
    frames,
  };
}

/**
 * Compare two Float64Arrays for exact bit-level identity (using raw 64-bit IEEE-754 patterns).
 * @param {Float64Array} a
 * @param {Float64Array} b
 * @returns {boolean}
 */
export function float64BitEqual(a, b) {
  if (a.length !== b.length) return false;
  const ua = new BigUint64Array(a.buffer, a.byteOffset, a.length);
  const ub = new BigUint64Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < ua.length; i++) {
    if (ua[i] !== ub[i]) return false;
  }
  return true;
}

/**
 * Verify that two recordings are bit-identical across every frame, body pose, and particle position.
 * @param {Recording} recA
 * @param {Recording} recB
 * @returns {boolean}
 */
export function recordingsBitEqual(recA, recB) {
  if (recA.fps !== recB.fps || recA.dt !== recB.dt || recA.substeps !== recB.substeps) return false;
  if (recA.frames.length !== recB.frames.length) return false;
  for (let i = 0; i < recA.frames.length; i++) {
    const fa = recA.frames[i];
    const fb = recB.frames[i];
    if (fa.frame !== fb.frame || fa.t !== fb.t) return false;
    if (!float64BitEqual(fa.bodyPos, fb.bodyPos)) return false;
    if (!float64BitEqual(fa.bodyQuat, fb.bodyQuat)) return false;
    if (!float64BitEqual(fa.particlePos, fb.particlePos)) return false;
    if (fa.bodyVel && fb.bodyVel && !float64BitEqual(fa.bodyVel, fb.bodyVel)) return false;
    if (fa.bodyOmega && fb.bodyOmega && !float64BitEqual(fa.bodyOmega, fb.bodyOmega)) return false;
    if (fa.particleVel && fb.particleVel && !float64BitEqual(fa.particleVel, fb.particleVel)) return false;
  }
  return true;
}
