// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { evaluateTrack, trackDuration } from "../src/tracks.js";
import {
  evaluateAnnotations,
  evaluateSequence,
  projectWorldPointToScreen,
  sequenceDuration,
} from "../../viewer/sequence.js";
import * as THREE from "../../viewer/vendor/three/three.module.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MODEL_DIR = process.env.PLANAR_MAZE_MODEL_DIR
  ? path.resolve(process.env.PLANAR_MAZE_MODEL_DIR)
  : path.resolve(__dirname, "../../samples/planar-maze-synthetic/model");

/**
 * Deterministic PRNG (mulberry32) for reproducible projection fuzzing against three.js.
 * @param {number} seed
 */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Reference screen-space projection using the vendored three.js PerspectiveCamera + Vector3.project().
 * @param {[number,number,number]} point
 * @param {{ pos: [number,number,number], target: [number,number,number], fov: number }} camSpec
 * @param {{ width: number, height: number }} vp
 * @returns {[number, number]}
 */
function threeProjectToScreen(point, camSpec, vp) {
  const cam = new THREE.PerspectiveCamera(camSpec.fov, vp.width / vp.height, 0.001, 100);
  cam.position.set(camSpec.pos[0], camSpec.pos[1], camSpec.pos[2]);
  cam.lookAt(camSpec.target[0], camSpec.target[1], camSpec.target[2]);
  cam.updateMatrixWorld(true);
  const v = new THREE.Vector3(point[0], point[1], point[2]).project(cam);
  return [(v.x * 0.5 + 0.5) * vp.width, (-v.y * 0.5 + 0.5) * vp.height];
}

describe("Timed callout projection and visibility math (viewer/sequence.js)", () => {
  it("projects target center to viewport center, shifts off-axis anchors accurately, and rejects points behind camera", () => {
    const cam = { pos: [0, 0, 2], target: [0, 0, 0], fov: 60 };
    const vp = { width: 1920, height: 1080 };

    const center = projectWorldPointToScreen([0, 0, 0], cam, vp);
    assert.ok(center !== null);
    assert.ok(Math.abs(center[0] - 960) < 1e-9);
    assert.ok(Math.abs(center[1] - 540) < 1e-9);

    // At distance cz = 2 with fov = 60 deg, half-height in world units is 2 * tan(30 deg) = 2 / sqrt(3).
    // Moving +1/sqrt(3) in +Y shifts ndcY by +0.5 -> sy = 540 - 270 = 270 px.
    const upHalf = projectWorldPointToScreen([0, 1 / Math.sqrt(3), 0], cam, vp);
    assert.ok(upHalf !== null);
    assert.ok(Math.abs(upHalf[0] - 960) < 1e-9);
    assert.ok(Math.abs(upHalf[1] - 270) < 1e-9);

    // Point behind camera plane returns null
    assert.equal(projectWorldPointToScreen([0, 0, 3], cam, vp), null);
  });

  it("matches vendored three.js PerspectiveCamera + Vector3.project() within 1e-6 px across 55 seeded and edge cases", () => {
    const rng = mulberry32(20261210);
    const viewports = [
      { width: 1920, height: 1080 }, // 16:9 landscape
      { width: 1080, height: 1920 }, // 9:16 portrait
    ];

    /** @type {Array<{ label: string, point: [number,number,number], cam: { pos: [number,number,number], target: [number,number,number], fov: number }, vp: { width: number, height: number } }>} */
    const cases = [
      // Fixed off-axis 16:9 case matching the synthetic sample check_latch exploded center
      {
        label: "sample_fixed_16x9",
        point: [0.0, 0.0288, -0.01],
        cam: { pos: [0.12, 0.14, 0.24], target: [0.0, 0.03, 0.0], fov: 34 },
        vp: viewports[0],
      },
      // Same off-axis camera in 9:16 portrait
      {
        label: "sample_fixed_9x16",
        point: [-0.015, 0.04, 0.02],
        cam: { pos: [0.12, 0.14, 0.24], target: [0.0, 0.03, 0.0], fov: 34 },
        vp: viewports[1],
      },
      // Steep camera above the target (80 deg & 88 deg overhead)
      {
        label: "overhead_80deg",
        point: [0.025, 0.01, -0.018],
        cam: { pos: [0.02, 0.40, 0.07], target: [0.0, 0.01, -0.005], fov: 34 },
        vp: viewports[0],
      },
      {
        label: "overhead_88deg_9x16",
        point: [-0.03, 0.005, 0.012],
        cam: { pos: [0.005, 0.50, 0.017], target: [0.0, 0.0, 0.0], fov: 40 },
        vp: viewports[1],
      },
      // Point right near the frustum corner (ndc ~ +0.97, -0.96)
      {
        label: "near_frustum_edge",
        point: [0.97 * (1920 / 1080) * Math.tan((34 * Math.PI) / 360) * 1.5, -0.96 * Math.tan((34 * Math.PI) / 360) * 1.5, 0.0],
        cam: { pos: [0.0, 0.0, 1.5], target: [0.0, 0.0, 0.0], fov: 34 },
        vp: viewports[0],
      },
    ];

    // 50 seeded random off-axis cameras and points across both 16:9 and 9:16
    for (let i = 0; i < 50; i++) {
      const vp = viewports[i % 2];
      const fov = 24 + rng() * 46; // 24..70 deg
      const az = (rng() * 2 - 1) * Math.PI;
      const el = (rng() * 1.5 - 0.35) * (Math.PI / 2); // -31.5 deg .. +103.5 deg (clamped below 88 deg)
      const elClamped = Math.max(-1.2, Math.min(1.52, el));
      const dist = 0.25 + rng() * 2.5;
      /** @type {[number,number,number]} */
      const target = [(rng() - 0.5) * 0.4, (rng() - 0.5) * 0.4, (rng() - 0.5) * 0.4];
      /** @type {[number,number,number]} */
      const pos = [
        target[0] + dist * Math.cos(elClamped) * Math.sin(az),
        target[1] + dist * Math.sin(elClamped),
        target[2] + dist * Math.cos(elClamped) * Math.cos(az),
      ];
      // Offset point around target well inside front half-space
      const spread = dist * 0.22;
      /** @type {[number,number,number]} */
      const point = [
        target[0] + (rng() * 2 - 1) * spread,
        target[1] + (rng() * 2 - 1) * spread,
        target[2] + (rng() * 2 - 1) * spread,
      ];
      cases.push({ label: `rand_${i}`, point, cam: { pos, target, fov }, vp });
    }

    let maxErrPx = 0;
    for (const c of cases) {
      const ours = projectWorldPointToScreen(c.point, c.cam, c.vp);
      assert.ok(ours !== null, `${c.label}: expected point in front of camera`);
      const ref = threeProjectToScreen(c.point, c.cam, c.vp);
      const errX = Math.abs(ours[0] - ref[0]);
      const errY = Math.abs(ours[1] - ref[1]);
      const err = Math.max(errX, errY);
      if (err > maxErrPx) maxErrPx = err;
      assert.ok(
        err < 1e-6,
        `${c.label}: projectWorldPointToScreen [${ours[0]}, ${ours[1]}] != three.js [${ref[0]}, ${ref[1]}] (err=${err} px)`
      );
    }
    assert.ok(cases.length === 55 && maxErrPx < 1e-6);
  });
});

describe("Public synthetic 3x5 planar-maze sample sequence & callout evaluation", () => {
  it("evaluates the full 20 s sequence deterministically with exact locked, solved, released, relocked states and timed callouts", (t) => {
    const mechPath = path.join(MODEL_DIR, "mechanism.json");
    if (!fs.existsSync(mechPath)) {
      t.skip("Generated model not present; run: python samples/planar-maze-synthetic/generate.py");
      return;
    }

    const mechDoc = JSON.parse(fs.readFileSync(mechPath, "utf8"));
    const seqDoc = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "sequence.json"), "utf8"));
    const partsDoc = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "parts.json"), "utf8"));
    const searchDoc = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "search_result.json"), "utf8"));

    const tracks = new Map(mechDoc.tracks.map((tr) => [tr.id, tr]));
    const getDur = (id) => (tracks.has(id) ? trackDuration(tracks.get(id)) : 0);

    assert.equal(partsDoc.parts.length, 13);
    assert.equal(searchDoc.moves, 12);
    assert.equal(sequenceDuration(seqDoc), 20.0);

    const fps = seqDoc.fps || 30;
    const nFrames = Math.round(sequenceDuration(seqDoc) * fps);

    const sampleAll = () => {
      const out = [];
      for (let f = 0; f <= nFrames; f++) {
        const ts = f / fps;
        const ev = evaluateSequence(seqDoc, getDur, ts);
        const pose = ev.trackId && tracks.has(ev.trackId)
          ? evaluateTrack(tracks.get(ev.trackId), ev.localTime, false)
          : { joints: {}, bodies: {} };
        out.push({ t: ts, trackId: ev.trackId, joints: pose.joints, camera: ev.camera });
      }
      return out;
    };

    const runA = sampleAll();
    const runB = sampleAll();
    assert.deepEqual(runA, runB, "two sequence evaluations must be identical");

    // Beat 1 (t = 0.0 s): assembled & locked (no track active -> rest joints = 0)
    assert.equal(runA[0].trackId, null);

    // Beat 2 (t = 5.0 s): explode track active
    const midExp = evaluateSequence(seqDoc, getDur, 5.0);
    assert.equal(midExp.trackId, "explode");
    const expPose = evaluateTrack(tracks.get("explode"), midExp.localTime, false);
    assert.ok(expPose.bodies.front_frame.pos[2] > 0.05, "front_frame should lift along +Z during explode");

    // Beat 3 end (t = 13.45 s): solved state [0,0,2,2] -> relative joints (-0.02, -0.02, +0.02, +0.02, 0.0)
    const endSolve = evaluateSequence(seqDoc, getDur, 13.45);
    assert.equal(endSolve.trackId, "solve");
    const sPose = evaluateTrack(tracks.get("solve"), endSolve.localTime, false);
    assert.ok(Math.abs(sPose.joints.maze_left_y - (-0.02)) < 1e-6);
    assert.ok(Math.abs(sPose.joints.maze_right_y - (-0.02)) < 1e-6);
    assert.ok(Math.abs(sPose.joints.top_x - 0.02) < 1e-6);
    assert.ok(Math.abs(sPose.joints.bot_x - 0.02) < 1e-6);
    assert.ok(Math.abs(sPose.joints.latch_rise) < 1e-6);

    // Beat 4 hold (t = 15.5 s): released (+12 mm latch_rise)
    const midRel = evaluateSequence(seqDoc, getDur, 15.5);
    assert.equal(midRel.trackId, "release");
    const rPose = evaluateTrack(tracks.get("release"), midRel.localTime, false);
    assert.ok(Math.abs(rPose.joints.latch_rise - 0.012) < 1e-6);

    // Beat 5 end (t = 20.0 s): returned cleanly to locked start (all joints 0)
    const endSeq = runA[nFrames];
    assert.equal(endSeq.trackId, "reverse_to_locked");
    for (const k of ["maze_left_y", "maze_right_y", "top_x", "bot_x", "latch_rise"]) {
      assert.ok(Math.abs(endSeq.joints[k]) < 1e-6, `joint ${k} did not return to 0: ${endSeq.joints[k]}`);
    }

    // Loop camera endpoints match cleanly
    for (let i = 0; i < 3; i++) {
      assert.ok(Math.abs(runA[0].camera.pos[i] - runA[nFrames].camera.pos[i]) < 1e-6);
      assert.ok(Math.abs(runA[0].camera.target[i] - runA[nFrames].camera.target[i]) < 1e-6);
    }

    // --- Timed callout verification (show/hide times, anchor part, screen-space leader endpoint) ---
    assert.ok(Array.isArray(seqDoc.annotations) && seqDoc.annotations.length === 1);
    const annoSpec = seqDoc.annotations[0];
    assert.equal(annoSpec.id, "check_latch_callout");
    assert.deepEqual(annoSpec.targets, ["check_latch"]);
    assert.equal(annoSpec.start, 4.2);
    assert.equal(annoSpec.end, 5.8);

    const latchPart = partsDoc.parts.find((p) => p.id === "check_latch");
    assert.ok(latchPart && Array.isArray(latchPart.bounds_m), "check_latch anchor part must exist in parts.json");

    // Compute check_latch's exploded glTF world center at t = 5.0 s: world (+Z up) -> glTF (+Y up) = (x, z, -y)
    const [bMin, bMax] = latchPart.bounds_m;
    const baseWorld = [0.5 * (bMin[0] + bMax[0]), 0.5 * (bMin[1] + bMax[1]), 0.5 * (bMin[2] + bMax[2])];
    const dzExplode = expPose.bodies.check_latch.pos[2];
    /** @type {[number,number,number]} */
    const latchCenterGltf = [baseWorld[0], baseWorld[2] + dzExplode, -baseWorld[1]];

    const fixedCam = { pos: /** @type {[number,number,number]} */ ([0.12, 0.14, 0.24]), target: /** @type {[number,number,number]} */ ([0.0, 0.03, 0.0]), fov: 34 };
    const viewport = { width: 1920, height: 1080 };
    const partCenters = { check_latch: latchCenterGltf };

    // Hidden before start (4.2 s) and after end (5.8 s), including when assembled/reassembled
    for (const tHidden of [0.0, 2.5, 4.19, 5.81, 7.5, 13.0, 20.0]) {
      const vis = evaluateAnnotations(seqDoc, tHidden, { camera: fixedCam, viewport, partCenters });
      assert.equal(vis.length, 0, `callout must be hidden at t=${tHidden}`);
    }

    // Fade-in midpoint (4.2 + 0.125 = 4.325 s) -> smoothstep(0.5) = 0.5 exact
    const fadeIn = evaluateAnnotations(seqDoc, 4.325, { camera: fixedCam, viewport, partCenters });
    assert.equal(fadeIn.length, 1);
    assert.ok(Math.abs(fadeIn[0].alpha - 0.5) < 1e-12);

    // Full hold (t = 5.0 s) -> alpha = 1.0, exact anchor & exact screen-space leader endpoint at fixedCam
    const holdVis = evaluateAnnotations(seqDoc, 5.0, { camera: fixedCam, viewport, partCenters });
    assert.equal(holdVis.length, 1);
    const callout = holdVis[0];
    assert.equal(callout.id, "check_latch_callout");
    assert.equal(callout.text, "Check latch");
    assert.equal(callout.subtext, "hidden in the assembled view");
    assert.equal(callout.alpha, 1.0);
    assert.equal(callout.anchors.length, 1);
    assert.equal(callout.anchors[0].partId, "check_latch");

    const expectedScreen = threeProjectToScreen(latchCenterGltf, fixedCam, viewport);
    const [ax, ay] = callout.anchors[0].screen;
    assert.ok(Math.abs(ax - expectedScreen[0]) < 1e-6, `leader x mismatch vs three.js: ${ax} vs ${expectedScreen[0]}`);
    assert.ok(Math.abs(ay - expectedScreen[1]) < 1e-6, `leader y mismatch vs three.js: ${ay} vs ${expectedScreen[1]}`);
    assert.ok(ax > 0 && ax < viewport.width && ay > 0 && ay < viewport.height, `leader endpoint out of viewport: [${ax}, ${ay}]`);
    assert.ok(Math.abs(callout.labelPos[0] - 0.64 * viewport.width) < 1e-9);
    assert.ok(Math.abs(callout.labelPos[1] - 0.62 * viewport.height) < 1e-9);
    assert.equal(callout.onRight, true);

    // Fade-out midpoint (5.8 - 0.125 = 5.675 s) -> smoothstep(0.5) = 0.5 exact
    const fadeOut = evaluateAnnotations(seqDoc, 5.675, { camera: fixedCam, viewport, partCenters });
    assert.equal(fadeOut.length, 1);
    assert.ok(Math.abs(fadeOut[0].alpha - 0.5) < 1e-12);
  });
});
