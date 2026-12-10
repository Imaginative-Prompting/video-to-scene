// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { loadScene, recordSimulation, recordingsBitEqual } from "../src/index.js";

describe("Test 7: Determinism — two runs produce bit-identical recordings", () => {
  it("multi-strand + spinning disc + static colliders run is bit-identical on repeat", () => {
    const strands = [];
    for (let i = 0; i < 8; i++) {
      const ang = (i / 8) * 2 * Math.PI;
      strands.push({
        id: `s_${i}`,
        links: 14,
        pitch: 0.042,
        linkMass: 0.017,
        linkRadius: 0.01,
        spacing: 0.014,
        start: [0.22 * Math.cos(ang), 0.22 * Math.sin(ang), 1.34],
        end: [0.06 * Math.cos(ang), 0.06 * Math.sin(ang), 0.68],
        mode: "pull",
        airDamping: 0.3,
        skipEndLinks: 1,
        material: "chain",
      });
    }

    const sceneJson = {
      version: 2,
      gravity: [0, 0, -9.81],
      step: 1 / 120,
      substeps: 8,
      iterations: 2,
      materials: {
        chain: { friction: 0.3, restitution: 0.0 },
        disc: { friction: 0.2, restitution: 0.1 },
        steel: { friction: 0.25, restitution: 0.15 },
      },
      materialPairs: [
        { a: "disc", b: "chain", friction: 0.15, restitution: 0.05 },
      ],
      colliders: [
        { id: "floor", kind: "plane", normal: [0, 0, 1], offset: 0, material: "steel" },
        { id: "pole", kind: "cylinder", a: [0, 0, 0], b: [0, 0, 1.44], radius: 0.024, caps: "top", side: "outside", material: "steel" },
        { id: "tray", kind: "cylinder", a: [0, 0, 0.59], b: [0, 0, 0.82], radiusBottom: 0.30, radiusTop: 0.34, caps: "bottom", side: "inside", material: "steel" },
        { id: "rim", kind: "torus", center: [0, 0, 0.82], axis: [0, 0, 1], majorRadius: 0.34, minorRadius: 0.0045, material: "steel" },
      ],
      bodies: [
        {
          id: "putter",
          shape: { kind: "disc", radius: 0.1055, height: 0.02, rimRadius: 0.01 },
          mass: 0.173,
          pos: [-0.6, 0.03, 1.05],
          quat: [0.9961946980917455, 0.08715574274765817, 0, 0],
          vel: [5.5, -0.2, 0.2],
          omega: [0, 0, -35],
          material: "disc",
        },
      ],
      strands,
    };

    const w1 = loadScene(sceneJson);
    const rec1 = recordSimulation(w1, { duration: 1.0, fps: 60, includeVelocities: true });

    const w2 = loadScene(sceneJson);
    const rec2 = recordSimulation(w2, { duration: 1.0, fps: 60, includeVelocities: true });

    assert.equal(rec1.frames.length, 61);
    assert.ok(recordingsBitEqual(rec1, rec2), "two runs from the same scene must be bit-identical");

    // Sanity check: confirm motion actually happened (not static)
    const f0 = rec1.frames[0];
    const fEnd = rec1.frames[rec1.frames.length - 1];
    const moved = Math.hypot(
      fEnd.bodyPos[0] - f0.bodyPos[0],
      fEnd.bodyPos[1] - f0.bodyPos[1],
      fEnd.bodyPos[2] - f0.bodyPos[2]
    );
    assert.ok(moved > 0.2, `expected disc to move during run, moved=${moved}`);
    console.log(
      `  [Test 7 determinism] ${rec1.frames.length} frames bit-identical (${f0.particlePos.length / 3} particles + 1 disc, disc moved ${moved.toFixed(3)} m)`
    );
  });
});
