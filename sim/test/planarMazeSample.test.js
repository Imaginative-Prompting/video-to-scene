// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { evaluateTrack, trackDuration } from "../src/tracks.js";
import { evaluateSequence, sequenceDuration } from "../../viewer/sequence.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MODEL_DIR = process.env.PLANAR_MAZE_MODEL_DIR
  ? path.resolve(process.env.PLANAR_MAZE_MODEL_DIR)
  : path.resolve(__dirname, "../../samples/planar-maze-synthetic/model");

describe("Public synthetic 3x5 planar-maze sample sequence & viewer evaluation", () => {
  it("evaluates the full 20 s sequence deterministically with exact locked, solved, released, and relocked states", (t) => {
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
  });
});
