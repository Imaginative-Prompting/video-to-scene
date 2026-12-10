// @ts-check
/**
 * Public entry point for `v2s-sim`.
 * Zero dependencies, runs identically in Node and modern browsers.
 */

export { World, MaterialTable } from "./world.js";
export { loadScene, validateScene, applyParameters } from "./scene.js";
export { captureFrame, recordSimulation, float64BitEqual, recordingsBitEqual } from "./recorder.js";
export { evaluateTrack, reverseTrack, trackDuration } from "./tracks.js";
export { buildStrandPositions, solveStrandLinks, StrandBroadphase } from "./strands.js";
export { normalizeShape, shapeInertia, shapeBoundingRadius, shapeLocalSD, bodyVsCapsule } from "./shapes.js";
export { normalizeCollider, sphereVsCollider, capsuleVsCollider, bodyVsCollider } from "./colliders.js";
export {
  clamp,
  unit3,
  orthoBasis,
  quatRotate,
  quatInvRotate,
  quatMul,
  quatFromAxisAngle,
  closestSegments,
  closestPointSegment,
} from "./math.js";
