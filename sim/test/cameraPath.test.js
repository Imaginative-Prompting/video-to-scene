// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { evaluateCameraPath } from "../../viewer/cameraPath.js";

/**
 * Numerical one-sided derivative of a camera path at `t` (using step `h`).
 * @param {import("../../viewer/cameraPath.js").CameraPathSpec} path
 * @param {number} t
 * @param {number} h
 */
function velOneSided(path, t, h) {
  const a = evaluateCameraPath(path, t);
  const b = evaluateCameraPath(path, t + h);
  return {
    pos: [0, 1, 2].map((i) => (b.pos[i] - a.pos[i]) / h),
    target: [0, 1, 2].map((i) => (b.target[i] - a.target[i]) / h),
    fov: (b.fov - a.fov) / h,
  };
}

describe("Time-aware non-uniform Catmull-Rom / Hermite camera path", () => {
  it("is strictly C1-continuous across highly uneven knot spacing", () => {
    /** @type {import("../../viewer/cameraPath.js").CameraPathSpec} */
    const path = {
      interpolation: "catmullrom",
      loop: false,
      keyframes: [
        { t: 0.0, pos: [0.0, 0.2, 0.5], target: [0, 0, 0], fov: 34 },
        { t: 0.8, pos: [0.3, 0.35, 0.45], target: [0.01, 0.02, 0], fov: 36 },
        { t: 1.2, pos: [0.45, 0.50, 0.35], target: [0.02, 0.05, -0.01], fov: 34 },
        { t: 4.7, pos: [0.1, 0.65, 0.20], target: [0.0, 0.04, -0.02], fov: 32 },
        { t: 6.0, pos: [-0.25, 0.3, 0.42], target: [0, 0, 0], fov: 34 },
      ],
    };

    const h = 1e-6;
    for (let i = 1; i < path.keyframes.length - 1; i++) {
      const tk = path.keyframes[i].t;
      const vLeft = velOneSided(path, tk, -h);
      const vRight = velOneSided(path, tk, +h);
      for (let axis = 0; axis < 3; axis++) {
        assert.ok(
          Math.abs(vLeft.pos[axis] - vRight.pos[axis]) < 1e-4,
          `pos[${axis}] C1 jump at knot t=${tk}: ${vLeft.pos[axis]} vs ${vRight.pos[axis]}`
        );
        assert.ok(
          Math.abs(vLeft.target[axis] - vRight.target[axis]) < 1e-4,
          `target[${axis}] C1 jump at knot t=${tk}: ${vLeft.target[axis]} vs ${vRight.target[axis]}`
        );
      }
      assert.ok(
        Math.abs(vLeft.fov - vRight.fov) < 1e-4,
        `fov C1 jump at knot t=${tk}: ${vLeft.fov} vs ${vRight.fov}`
      );
    }
  });

  it("matches velocity cleanly across the loop seam (t=T- vs t=0+) when looping", () => {
    /** @type {import("../../viewer/cameraPath.js").CameraPathSpec} */
    const loopPath = {
      duration: 10.0,
      interpolation: "catmullrom",
      loop: true,
      keyframes: [
        { t: 0.0, pos: [-0.20, 0.22, 0.24], target: [0, 0.01, -0.01], fov: 34 },
        { t: 1.5, pos: [0.05, 0.28, 0.30], target: [0, 0.02, -0.01], fov: 34 },
        { t: 4.0, pos: [0.32, 0.44, 0.38], target: [0, 0.12, -0.01], fov: 34 },
        { t: 7.2, pos: [-0.08, 0.38, 0.22], target: [0, 0.01, -0.01], fov: 34 },
        { t: 10.0, pos: [-0.20, 0.22, 0.24], target: [0, 0.01, -0.01], fov: 34 },
      ],
    };

    const h = 1e-6;
    const p0 = evaluateCameraPath(loopPath, 0.0);
    const pT = evaluateCameraPath(loopPath, 10.0);
    for (let axis = 0; axis < 3; axis++) {
      assert.ok(Math.abs(p0.pos[axis] - pT.pos[axis]) < 1e-12);
    }

    const vStart = velOneSided(loopPath, 0.0, +h);
    const vEnd = velOneSided(loopPath, 10.0, -h);
    for (let axis = 0; axis < 3; axis++) {
      assert.ok(
        Math.abs(vStart.pos[axis] - vEnd.pos[axis]) < 1e-4,
        `loop seam pos[${axis}] velocity mismatch: ${vEnd.pos[axis]} -> ${vStart.pos[axis]}`
      );
      assert.ok(
        Math.abs(vStart.target[axis] - vEnd.target[axis]) < 1e-4,
        `loop seam target[${axis}] velocity mismatch: ${vEnd.target[axis]} -> ${vStart.target[axis]}`
      );
    }
  });

  it("reproduces exact constant-velocity motion over uneven knot spacing", () => {
    const times = [0.0, 0.5, 2.3, 3.0, 7.5];
    /** @type {import("../../viewer/cameraPath.js").CameraPathSpec} */
    const linearData = {
      interpolation: "catmullrom",
      loop: false,
      keyframes: times.map((t) => ({
        t,
        pos: [0.1 + 0.05 * t, 0.2 - 0.02 * t, 0.5 + 0.03 * t],
        target: [0, 0.01 * t, 0],
        fov: 34,
      })),
    };
    for (const t of [0.25, 1.4, 2.7, 5.1]) {
      const p = evaluateCameraPath(linearData, t);
      assert.ok(Math.abs(p.pos[0] - (0.1 + 0.05 * t)) < 1e-12);
      assert.ok(Math.abs(p.pos[1] - (0.2 - 0.02 * t)) < 1e-12);
      assert.ok(Math.abs(p.pos[2] - (0.5 + 0.03 * t)) < 1e-12);
      assert.ok(Math.abs(p.target[1] - 0.01 * t) < 1e-12);
    }
  });
});
