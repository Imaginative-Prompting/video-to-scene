// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { World } from "../src/index.js";

describe("Test 2: Pull-only strand transmits no compressive push and folds freely", () => {
  it("bringing two dynamic anchors together sends zero push to the far anchor while links fold", () => {
    const links = 12;
    const pitch = 0.05;
    const L = links * pitch; // 0.60 m

    const world = new World({
      gravity: [0, 0, 0],
      step: 1 / 120,
      substeps: 8,
      iterations: 2,
    });

    // Anchor A moves inward toward Anchor B (initially straight taut along +X)
    const bodyA = world.addBody({
      id: "anchorA",
      shape: { kind: "sphere", radius: 0.01 },
      mass: 0.5,
      pos: [0, 0, 0],
      vel: [1.0, 0, 0], // moving toward B!
    });
    const bodyB = world.addBody({
      id: "anchorB",
      shape: { kind: "sphere", radius: 0.01 },
      mass: 0.5,
      pos: [L, 0, 0],
      vel: [0, 0, 0],
    });

    // Start straight along +X at exact length L = links * pitch (zero initial stretch!)
    world.addStrand({
      id: "pull_chain",
      links,
      pitch,
      linkMass: 0.015,
      linkRadius: 0.005,
      start: { kind: "body", body: "anchorA", localPoint: [0, 0, 0] },
      end: { kind: "body", body: "anchorB", localPoint: [0, 0, 0] },
      mode: "pull",
    });

    // Advance 0.20 s: Anchor A moves ~0.20 m closer to Anchor B
    world.step(24);

    const stA = world.getBodyState(bodyA);
    const stB = world.getBodyState(bodyB);
    const dispB = Math.hypot(stB.pos[0] - L, stB.pos[1], stB.pos[2]);
    const speedB = Math.hypot(stB.vel[0], stB.vel[1], stB.vel[2]);

    // Check link lengths: no link stretched past pitch, and sum of link lengths < L (slack/folded)
    const strandPos = world.getStrandPositions(0);
    let maxLink = 0;
    let minLink = Infinity;
    for (let j = 0; j < links; j++) {
      const d = Math.hypot(
        strandPos[3 * (j + 1)] - strandPos[3 * j],
        strandPos[3 * (j + 1) + 1] - strandPos[3 * j + 1],
        strandPos[3 * (j + 1) + 2] - strandPos[3 * j + 2]
      );
      if (d > maxLink) maxLink = d;
      if (d < minLink) minLink = d;
    }

    console.log(
      `  [Test 2 push] anchorA_x=${stA.pos[0].toFixed(4)} m, anchorB_disp=${dispB.toExponential(2)} m, anchorB_speed=${speedB.toExponential(2)} m/s, link_range=[${minLink.toFixed(4)}, ${maxLink.toFixed(4)}] m`
    );

    assert.ok(stA.pos[0] > 0.15, `expected anchor A to move inward, got x=${stA.pos[0]}`);
    assert.ok(dispB < 1e-12, `far anchor B must receive zero push, moved ${dispB} m`);
    assert.ok(speedB < 1e-12, `far anchor B must have zero speed, got ${speedB} m/s`);
    assert.ok(maxLink <= pitch + 1e-5, `no link may stretch past pitch (${maxLink} > ${pitch})`);
    assert.ok(minLink < pitch * 0.5, `compressed links should fold/shorten below pitch (min=${minLink})`);
  });

  it("pulling anchors apart transmits tension immediately and holds pitch", () => {
    const links = 10;
    const pitch = 0.05;
    const L = links * pitch;

    const world = new World({
      gravity: [0, 0, 0],
      step: 1 / 120,
      substeps: 8,
      iterations: 2,
    });
    world.addBody({ id: "anchorA", shape: { kind: "sphere", radius: 0.01 }, mass: 0.5, pos: [0, 0, 0], vel: [-1.0, 0, 0] });
    const bodyB = world.addBody({ id: "anchorB", shape: { kind: "sphere", radius: 0.01 }, mass: 0.5, pos: [L, 0, 0], vel: [0, 0, 0] });
    world.addStrand({
      id: "pull_chain",
      links,
      pitch,
      linkMass: 0.015,
      linkRadius: 0.005,
      start: { kind: "body", body: "anchorA", localPoint: [0, 0, 0] },
      end: { kind: "body", body: "anchorB", localPoint: [0, 0, 0] },
      mode: "pull",
    });

    world.step(12); // 0.1 s
    const stB = world.getBodyState(bodyB);
    assert.ok(stB.vel[0] < -0.2, `pulling anchor A away must pull anchor B in -X, got vx=${stB.vel[0]}`);

    const strandPos = world.getStrandPositions(0);
    let maxStretch = 0;
    for (let j = 0; j < links; j++) {
      const d = Math.hypot(
        strandPos[3 * (j + 1)] - strandPos[3 * j],
        strandPos[3 * (j + 1) + 1] - strandPos[3 * j + 1],
        strandPos[3 * (j + 1) + 2] - strandPos[3 * j + 2]
      );
      maxStretch = Math.max(maxStretch, d - pitch);
    }
    assert.ok(maxStretch < 1e-4, `links must not stretch past pitch (maxStretch=${maxStretch})`);
  });

  it("under gravity, bringing world anchors closer folds the strand into a catenary below the anchors", () => {
    const links = 14;
    const pitch = 0.05;
    const L = links * pitch; // 0.70 m

    const world = new World({
      gravity: [0, 0, -9.81],
      step: 1 / 120,
      substeps: 8,
      iterations: 2,
    });
    world.addStrand({
      id: "draped",
      links,
      pitch,
      linkMass: 0.02,
      linkRadius: 0.008,
      start: [0, 0, 1.0],
      end: [L, 0, 1.0],
      mode: "pull",
      airDamping: 2.0,
    });

    // Move the two world-pinned anchors inward from x=0..0.70 to x=0.20..0.50 over 0.25 s
    const endIdx = links;
    for (let s = 0; s < 30; s++) {
      const frac = (s + 1) / 30;
      world.pPos[0] = 0.20 * frac;
      world.pPos[3 * endIdx] = L - 0.20 * frac;
      world.step(1);
    }
    // Let it drape under gravity
    world.step(60);

    const pos = world.getStrandPositions(0);
    let minZ = Infinity;
    let maxLink = 0;
    for (let j = 0; j <= links; j++) {
      if (pos[3 * j + 2] < minZ) minZ = pos[3 * j + 2];
      if (j < links) {
        const d = Math.hypot(
          pos[3 * (j + 1)] - pos[3 * j],
          pos[3 * (j + 1) + 1] - pos[3 * j + 1],
          pos[3 * (j + 1) + 2] - pos[3 * j + 2]
        );
        if (d > maxLink) maxLink = d;
      }
    }
    assert.ok(minZ < 0.78, `strand should fold down well below anchors (z=1.0), minZ=${minZ.toFixed(4)}`);
    assert.ok(maxLink <= pitch + 1e-4, `no link stretched past pitch (maxLink=${maxLink})`);
  });
});
