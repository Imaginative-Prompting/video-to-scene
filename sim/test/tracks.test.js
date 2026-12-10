// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  evaluateTrack,
  loadScene,
  recordSimulation,
  recordingsBitEqual,
  reverseTrack,
  validateScene,
} from "../src/index.js";

describe("Kinematic joint track playback (solve, reverse to locked, exploded view)", () => {
  const baseScene = () => ({
    version: 2,
    gravity: [0, 0, 0],
    step: 1 / 60,
    substeps: 2,
    bodies: [
      { id: "slider", shape: { kind: "box", halfExtents: [0.02, 0.02, 0.005] }, mass: 0, pos: [0, 0, 0] },
      { id: "latch", shape: { kind: "box", halfExtents: [0.01, 0.03, 0.005] }, mass: 0, pos: [0, 0.03, 0.01] },
    ],
    joints: [
      {
        id: "slide",
        kind: "prismatic",
        bodyA: null,
        bodyB: "slider",
        anchorA: [0, 0, 0],
        anchorB: [0, 0, 0],
        axisA: [1, 0, 0],
        kinematic: true,
      },
      {
        id: "hinge",
        kind: "revolute",
        bodyA: "slider",
        bodyB: "latch",
        anchorA: [0, 0, 0.01],
        anchorB: [0, -0.03, 0],
        axisA: [0, 0, 1],
        kinematic: true,
      },
    ],
    tracks: [
      {
        id: "solve",
        interpolation: "linear",
        keyframes: [
          { t: 0.0, joints: { slide: 0.0, hinge: 0.0 } },
          { t: 0.5, joints: { slide: 0.04, hinge: 0.0 } },
          { t: 1.0, joints: { slide: 0.04, hinge: Math.PI / 2 } },
        ],
      },
      {
        id: "explode",
        interpolation: "smoothstep",
        keyframes: [
          { t: 0.0, bodies: { slider: { pos: [0, 0, 0] }, latch: { pos: [0, 0.03, 0.01] } } },
          { t: 0.5, bodies: { slider: { pos: [0, 0, -0.05] }, latch: { pos: [0, 0.03, 0.08] } } },
        ],
      },
    ],
    activeTrack: "solve",
  });

  it("plays hierarchical prismatic + revolute track forward to exact goal pose and reverses back to locked", () => {
    const raw = baseScene();
    const check = validateScene(raw);
    assert.equal(check.ok, true, `unexpected errors: ${check.errors.join("; ")}`);

    const w = loadScene(raw);
    const sIdx = w.bodyById.get("slider");
    const lIdx = w.bodyById.get("latch");
    assert.ok(sIdx !== undefined && lIdx !== undefined);

    const lockedSlider = w.getBodyState(sIdx);
    const lockedLatch = w.getBodyState(lIdx);

    // Step 0.5 s: slider at x=0.04, latch rotated 0 -> latch at (0.04, 0.03, 0.01)
    w.step(30);
    const midS = w.getBodyState(sIdx);
    const midL = w.getBodyState(lIdx);
    assert.ok(Math.abs(midS.pos[0] - 0.04) < 1e-12);
    assert.ok(Math.abs(midL.pos[0] - 0.04) < 1e-12 && Math.abs(midL.pos[1] - 0.03) < 1e-12);

    // Step another 0.5 s (t = 1.0 s): hinge rotated +90 deg about +Z around (0.04, 0, 0.01)
    // Local anchorB = (0, -0.03, 0) rotated +90 deg -> (+0.03, 0, 0), so latch CoM = (0.04 - 0.03, 0, 0.01) = (0.01, 0, 0.01)!
    w.step(30);
    const endL = w.getBodyState(lIdx);
    assert.ok(Math.abs(endL.pos[0] - 0.01) < 1e-12, `latch x=${endL.pos[0]} expected 0.01`);
    assert.ok(Math.abs(endL.pos[1] - 0.0) < 1e-12, `latch y=${endL.pos[1]} expected 0.0`);
    assert.ok(Math.abs(endL.pos[2] - 0.01) < 1e-12, `latch z=${endL.pos[2]} expected 0.01`);

    // Reverse back to locked using playTrack(..., { reverse: true, startTime: w.time })
    w.playTrack("solve", { reverse: true, startTime: w.time });
    w.step(60); // 1.0 s back to locked
    const relockedS = w.getBodyState(sIdx);
    const relockedL = w.getBodyState(lIdx);
    for (let k = 0; k < 3; k++) {
      assert.ok(Math.abs(relockedS.pos[k] - lockedSlider.pos[k]) < 1e-12);
      assert.ok(Math.abs(relockedL.pos[k] - lockedLatch.pos[k]) < 1e-12);
    }
    for (let k = 0; k < 4; k++) {
      assert.ok(Math.abs(relockedL.quat[k] - lockedLatch.quat[k]) < 1e-12);
    }
  });

  it("plays exploded-view body track with smoothstep interpolation and reverseTrack helper", () => {
    const raw = baseScene();
    const w = loadScene(raw);
    const rev = reverseTrack(raw.tracks[0], "lock");
    const evalEnd = evaluateTrack(rev, 1.0);
    assert.equal(evalEnd.joints.slide, 0.0);
    assert.equal(evalEnd.joints.hinge, 0.0);

    w.playTrack("explode");
    w.applyTrackAt("explode", 0.25); // smoothstep(0.5) = 0.5 exact midpoint
    const sIdx = w.bodyById.get("slider");
    const lIdx = w.bodyById.get("latch");
    assert.ok(Math.abs(w.getBodyState(sIdx).pos[2] - (-0.025)) < 1e-12);
    assert.ok(Math.abs(w.getBodyState(lIdx).pos[2] - 0.045) < 1e-12);

    w.applyTrackAt("explode", 0.5);
    assert.ok(Math.abs(w.getBodyState(sIdx).pos[2] - (-0.05)) < 1e-12);
    assert.ok(Math.abs(w.getBodyState(lIdx).pos[2] - 0.08) < 1e-12);
  });

  it("produces bit-identical recordings across repeated tracked playback runs", () => {
    const raw = baseScene();
    const r1 = recordSimulation(loadScene(raw), { duration: 1.0, fps: 60, includeVelocities: true });
    const r2 = recordSimulation(loadScene(raw), { duration: 1.0, fps: 60, includeVelocities: true });
    assert.ok(recordingsBitEqual(r1, r2), "two tracked playback runs must be bit-identical");
  });

  it("validator rejects malformed tracks cleanly", () => {
    const bad = baseScene();
    bad.tracks.push({
      id: "bad_track",
      interpolation: "cubic",
      keyframes: [
        { t: 0.5, joints: { nonexistent_joint: 1 } },
        { t: 0.2, bodies: { missing_body: { pos: [1, 2] } } },
      ],
    });
    bad.activeTrack = "missing_track";
    const res = validateScene(bad);
    assert.equal(res.ok, false);
    assert.ok(res.errors.some((e) => e.includes("interpolation")));
    assert.ok(res.errors.some((e) => e.includes("non-decreasing")));
    assert.ok(res.errors.some((e) => e.includes("unknown joint id")));
    assert.ok(res.errors.some((e) => e.includes("unknown body id")));
    assert.ok(res.errors.some((e) => e.includes("activeTrack")));
  });

  it("interpolates optional body scale between two keyframes and handles one-sided scale cases", () => {
    /** @type {import("../src/tracks.js").TrackSpec} */
    const scaleTrack = {
      id: "scale_test",
      interpolation: "linear",
      keyframes: [
        {
          t: 0.0,
          bodies: {
            both: { pos: [0, 0, 0], scale: [1, 1, 1] },
            left_only: { pos: [0, 0, 0], scale: [1, 2, 3] },
            right_only: { pos: [0, 0, 0] },
          },
        },
        {
          t: 1.0,
          bodies: {
            both: { pos: [0, 0, 0.1], scale: [1, 1, 5] },
            left_only: { pos: [0, 0, 0.1] },
            right_only: { pos: [0, 0, 0.1], scale: [0, 0, 0] },
          },
        },
      ],
    };

    // Exact endpoints (clamped cloneKeyframe path, non-aliasing)
    const atStart = evaluateTrack(scaleTrack, 0.0);
    assert.deepEqual(atStart.bodies.both.scale, [1, 1, 1]);
    assert.deepEqual(atStart.bodies.left_only.scale, [1, 2, 3]);
    assert.equal(atStart.bodies.right_only.scale, undefined);
    atStart.bodies.both.scale[2] = 99;
    assert.equal(scaleTrack.keyframes[0].bodies.both.scale[2], 1);

    const atEnd = evaluateTrack(scaleTrack, 1.0);
    assert.deepEqual(atEnd.bodies.both.scale, [1, 1, 5]);
    assert.equal(atEnd.bodies.left_only.scale, undefined);
    assert.deepEqual(atEnd.bodies.right_only.scale, [0, 0, 0]);

    // Midpoint (t = 0.5): linear lerp when both present, one-sided fallback when only one keyframe defines scale
    const atMid = evaluateTrack(scaleTrack, 0.5);
    assert.deepEqual(atMid.bodies.both.scale, [1, 1, 3]);
    assert.deepEqual(atMid.bodies.left_only.scale, [1, 2, 3]);
    assert.deepEqual(atMid.bodies.right_only.scale, [0, 0, 0]);

    // Quarter-point with smoothstep (u=0.25 -> a = 3/16 - 2/64 = 0.15625)
    const smoothTrack = { ...scaleTrack, interpolation: /** @type {"smoothstep"} */ ("smoothstep") };
    const atQ = evaluateTrack(smoothTrack, 0.25);
    const aSmooth = 0.25 * 0.25 * (3 - 2 * 0.25);
    assert.ok(Math.abs(atQ.bodies.both.scale[2] - (1 + aSmooth * 4)) < 1e-12);

    // reverseTrack preserves body scale cleanly
    const rev = reverseTrack(scaleTrack, "scale_rev");
    assert.deepEqual(evaluateTrack(rev, 0.0).bodies.both.scale, [1, 1, 5]);
    assert.deepEqual(evaluateTrack(rev, 0.5).bodies.both.scale, [1, 1, 3]);
    assert.deepEqual(evaluateTrack(rev, 1.0).bodies.both.scale, [1, 1, 1]);
  });
});
