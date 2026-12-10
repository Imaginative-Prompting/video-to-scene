// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { loadScene } from "../src/index.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const basketPath = path.join(__dirname, "..", "examples", "basket-demo.json");

describe("Test 8: Full 28-strand disc golf basket timing (>= 2x real time) and putt catch", () => {
  it("28 strands (~448 links) + putter disc + band/tray/pole/rim colliders runs >= 2x real time on one core", () => {
    const raw = JSON.parse(fs.readFileSync(basketPath, "utf8"));
    const world = loadScene(raw);

    assert.equal(world.strands.length, 28, "expected 28 strands");
    const totalLinks = world.strands.reduce((a, s) => a + s.links, 0);
    assert.ok(totalLinks >= 420, `expected >= 420 links, got ${totalLinks}`);

    // Warm up JIT with a short throwaway copy (50 ms) so benchmark reflects steady-state performance
    {
      const warm = loadScene(raw);
      warm.step(10);
    }

    const simSeconds = 2.0;
    const steps = Math.round(simSeconds / world.dt);
    const t0 = performance.now();
    world.step(steps);
    const elapsedMs = performance.now() - t0;

    const realTimeRatio = (simSeconds * 1000) / elapsedMs;
    const msPerSimSec = elapsedMs / simSeconds;

    // Verify numerical health: no NaNs, max link stretch bounded, disc caught or slowed by chains
    let maxStretch = 0;
    for (const st of world.strands) {
      for (let j = 0; j < st.links; j++) {
        const a = st.offset + j;
        const b = a + 1;
        const dx = world.pPos[3 * b] - world.pPos[3 * a];
        const dy = world.pPos[3 * b + 1] - world.pPos[3 * a + 1];
        const dz = world.pPos[3 * b + 2] - world.pPos[3 * a + 2];
        const d = Math.hypot(dx, dy, dz);
        assert.ok(Number.isFinite(d), "link length must be finite");
        if (d - st.pitch > maxStretch) maxStretch = d - st.pitch;
      }
    }

    const discIdx = world.bodyById.get("putter");
    assert.ok(discIdx !== undefined);
    const disc = world.getBodyState(discIdx);
    const discR = Math.hypot(disc.pos[0], disc.pos[1]);
    const inTray = discR < 0.345 && disc.pos[2] >= 0.58 && disc.pos[2] <= 0.86;

    console.log(
      `  [Test 8 basket] 28 strands (${totalLinks} links, ${world.numParticles} joints) + disc + ${world.colliders.length} colliders, dt=${(world.dt * 1000).toFixed(2)}ms x${world.substeps}: ${msPerSimSec.toFixed(1)} ms/sim-s (${realTimeRatio.toFixed(2)}x real time), maxStretch=${(maxStretch * 1000).toFixed(3)} mm, disc=(${disc.pos.map((v) => v.toFixed(3)).join(", ")}) inTray=${inTray}`
    );

    assert.ok(
      realTimeRatio >= 2.0,
      `Basket ran at ${realTimeRatio.toFixed(2)}x real time (${msPerSimSec.toFixed(1)} ms/sim-s), below 2.0x bar`
    );
    assert.ok(maxStretch < 0.002, `Max link stretch ${(maxStretch * 1000).toFixed(3)} mm exceeds 2 mm`);
    assert.ok(inTray, `Demo center putt should drop into basket tray; disc ended at r=${discR.toFixed(3)}, z=${disc.pos[2].toFixed(3)}`);
  });
});
