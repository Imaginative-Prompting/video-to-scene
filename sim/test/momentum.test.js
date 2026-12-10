// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { World } from "../src/index.js";

describe("Test 5: Zero-g disc hitting a strand conserves total linear momentum within 1e-6 relative", () => {
  it("free-floating vertical strand hit by a spinning disc with friction and restitution", () => {
    const links = 14;
    const pitch = 0.042;
    const linkMass = 0.017;

    const world = new World({
      gravity: [0, 0, 0],
      step: 1 / 120,
      substeps: 8,
      iterations: 2,
      materials: {
        disc: { friction: 0.2, restitution: 0.3 },
        chain: { friction: 0.3, restitution: 0.1 },
      },
      materialPairs: [
        { a: "disc", b: "chain", friction: 0.22, restitution: 0.25 },
      ],
    });

    // Vertical strand positioned along z in [-0.3, +0.3], both ends free (unpinned)
    /** @type {Array<[number, number, number]>} */
    const positions = [];
    for (let j = 0; j <= links; j++) {
      positions.push([0, 0.02, 0.5 * links * pitch - j * pitch]);
    }
    world.addStrand({
      id: "strand",
      links,
      pitch,
      linkMass,
      linkRadius: 0.01,
      start: { kind: "free", point: positions[0] },
      end: { kind: "free", point: positions[links] },
      mode: "pull",
      airDamping: 0,
      material: "chain",
      positions,
    });

    const discIdx = world.addBody({
      id: "putter",
      shape: { kind: "disc", radius: 0.1055, height: 0.02, rimRadius: 0.01 },
      mass: 0.173,
      pos: [-0.25, 0, 0],
      quat: [1, 0, 0, 0],
      vel: [6.0, 0.3, -0.2],
      omega: [2.0, -1.5, -40.0],
      linearDamping: 0,
      angularDamping: 0,
      material: "disc",
    });

    const p0 = world.totalLinearMomentum();
    const p0Mag = Math.hypot(p0[0], p0[1], p0[2]);

    let maxRelErr = 0;
    let maxStrandMomentum = 0;

    // Run 0.25 s (30 steps): disc strikes strand at ~0.025 s and carries/scatters links
    for (let s = 0; s < 30; s++) {
      world.step(1);
      const p = world.totalLinearMomentum();
      const err = Math.hypot(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]) / p0Mag;
      if (err > maxRelErr) maxRelErr = err;

      // Measure strand-only momentum to confirm real interaction occurred
      let spx = 0, spy = 0, spz = 0;
      for (let i = 0; i < world.numParticles; i++) {
        const m = 1 / world.pInvMass[i];
        spx += m * world.pVel[3 * i];
        spy += m * world.pVel[3 * i + 1];
        spz += m * world.pVel[3 * i + 2];
      }
      const spMag = Math.hypot(spx, spy, spz);
      if (spMag > maxStrandMomentum) maxStrandMomentum = spMag;
    }

    const discAfter = world.getBodyState(discIdx);
    console.log(
      `  [Test 5 free] |P0|=${p0Mag.toFixed(4)} kg*m/s, peakStrandP=${maxStrandMomentum.toFixed(4)} kg*m/s, discVx=${discAfter.vel[0].toFixed(3)} m/s, maxRelErr=${maxRelErr.toExponential(3)}`
    );

    assert.ok(maxStrandMomentum > 0.1 * p0Mag, `disc must actually transfer momentum to strand (got ${maxStrandMomentum} vs ${p0Mag})`);
    assert.ok(maxRelErr < 1e-6, `relative momentum error ${maxRelErr.toExponential(3)} exceeds 1e-6 bar`);
  });

  it("pinned-top hanging strand conserves total linear momentum before tension reaches the fixed anchor", () => {
    // A long slack hanging strand in zero-g: top anchor is fixed at z=+0.5, bottom is free at z=-0.5.
    // Links start slightly slack (0.95 * pitch) so when the disc hits the middle, tension doesn't reach
    // the pinned top anchor immediately; during that window, momentum of disc + dynamic links is conserved < 1e-6!
    const links = 24;
    const pitch = 0.042;
    const linkMass = 0.017;

    const world = new World({
      gravity: [0, 0, 0],
      step: 1 / 240,
      substeps: 4,
      iterations: 2,
      materialPairs: [{ a: "disc", b: "chain", friction: 0.15, restitution: 0.0 }],
    });

    /** @type {Array<[number, number, number]>} */
    const positions = [];
    for (let j = 0; j <= links; j++) {
      positions.push([0, 0, 0.5 - j * (0.92 * pitch)]);
    }
    world.addStrand({
      id: "hanging",
      links,
      pitch,
      linkMass,
      linkRadius: 0.01,
      start: [0, 0, 0.5],
      end: null,
      mode: "pull",
      airDamping: 0,
      material: "chain",
      positions,
    });

    world.addBody({
      id: "putter",
      shape: { kind: "disc", radius: 0.1055, height: 0.02, rimRadius: 0.01 },
      mass: 0.173,
      pos: [-0.14, 0, 0.0],
      vel: [5.0, 0, 0],
      material: "disc",
    });

    const p0 = world.totalLinearMomentum();
    const p0Mag = Math.hypot(p0[0], p0[1], p0[2]);

    let maxRelErr = 0;
    let peakStrandP = 0;
    // Step until right before the link attached to the fixed anchor (link 0) goes taut
    for (let s = 0; s < 12; s++) {
      world.step(1);
      // Verify link 0 (connected to pinned anchor) has not gone taut yet
      const d0 = Math.hypot(
        world.pPos[3] - world.pPos[0],
        world.pPos[4] - world.pPos[1],
        world.pPos[5] - world.pPos[2]
      );
      if (d0 >= pitch - 1e-5) break;

      const p = world.totalLinearMomentum();
      const err = Math.hypot(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]) / p0Mag;
      if (err > maxRelErr) maxRelErr = err;

      let spx = 0;
      for (let i = 1; i < world.numParticles; i++) {
        spx += (1 / world.pInvMass[i]) * world.pVel[3 * i];
      }
      if (Math.abs(spx) > peakStrandP) peakStrandP = Math.abs(spx);
    }

    console.log(
      `  [Test 5 pinned-slack] |P0|=${p0Mag.toFixed(4)}, peakStrandPx=${peakStrandP.toFixed(4)}, maxRelErr=${maxRelErr.toExponential(3)}`
    );
    assert.ok(peakStrandP > 0.05 * p0Mag, `expected significant momentum transfer before anchor tension (got ${peakStrandP})`);
    assert.ok(maxRelErr < 1e-6, `relative momentum error ${maxRelErr.toExponential(3)} exceeds 1e-6 bar`);
  });
});
