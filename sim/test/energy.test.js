// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { World } from "../src/index.js";

describe("Test 6: Undamped swinging strand preserves >= 98% of mechanical energy over 5 s", () => {
  it("15-link 42 mm strand swinging freely at basket timestep (dt=1/120, substeps=8) keeps >= 98% energy", () => {
    const links = 15;
    const pitch = 0.042;
    const linkMass = 0.017;
    const g = 9.81;

    // Basket timestep configuration: dt = 1/120 s, substeps = 8 (h = 1/960 s ~ 1.04 ms)
    const dt = 1 / 120;
    const substeps = 8;

    // Release straight from 30 degrees off vertical
    const angle = (30 * Math.PI) / 180;
    const sinA = Math.sin(angle);
    const cosA = Math.cos(angle);
    /** @type {Array<[number, number, number]>} */
    const positions = [];
    for (let j = 0; j <= links; j++) {
      positions.push([j * pitch * sinA, 0, -j * pitch * cosA]);
    }

    const world = new World({
      gravity: [0, 0, -g],
      step: dt,
      substeps,
      iterations: 2,
    });
    world.addStrand({
      id: "swing",
      links,
      pitch,
      linkMass,
      linkRadius: 0.01,
      start: [0, 0, 0],
      end: null,
      mode: "pull",
      airDamping: 0,
      positions,
    });

    // Compute exact lowest potential energy U_min (hanging straight down from z=0) as zero datum,
    // so the energy retention ratio is measured strictly on swing energy (never inflated by datum offset!).
    let uMin = 0;
    for (let j = 1; j <= links; j++) {
      const m = 1 / world.pInvMass[j];
      uMin += m * g * (-j * pitch);
    }

    const e0 = world.totalEnergy().total - uMin;
    assert.ok(e0 > 0, "initial swing energy must be positive");

    const totalSteps = Math.round(5.0 / dt); // 600 steps = 5.0 s
    let minRatio = 1;
    let maxRatio = 1;
    for (let s = 1; s <= totalSteps; s++) {
      world.step(1);
      const e = world.totalEnergy().total - uMin;
      const ratio = e / e0;
      if (ratio < minRatio) minRatio = ratio;
      if (ratio > maxRatio) maxRatio = ratio;
    }

    const eEnd = world.totalEnergy().total - uMin;
    const finalRatio = eEnd / e0;

    console.log(
      `  [Test 6 energy] E0=${e0.toFixed(6)} J, E(5s)=${eEnd.toFixed(6)} J, kept=${(finalRatio * 100).toFixed(3)}%, range=[${(minRatio * 100).toFixed(2)}%, ${(maxRatio * 100).toFixed(2)}%]`
    );

    assert.ok(
      finalRatio >= 0.98,
      `Energy retained after 5 s is ${(finalRatio * 100).toFixed(3)}%, below 98% bar`
    );
    assert.ok(
      maxRatio <= 1.02,
      `Energy grew unphysically to ${(maxRatio * 100).toFixed(3)}%`
    );
  });
});
