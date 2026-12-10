// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { applyParameters, loadScene, validateScene } from "../src/index.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const basketPath = path.join(__dirname, "..", "examples", "basket-demo.json");

describe("mechanism.json v2 schema validation and named parameters", () => {
  it("validates basket-demo.json cleanly", () => {
    const raw = JSON.parse(fs.readFileSync(basketPath, "utf8"));
    const res = validateScene(raw);
    assert.equal(res.ok, true, `unexpected errors: ${res.errors.join("; ")}`);
  });

  it("reports clear field-path errors on invalid scenes", () => {
    const bad = {
      version: 1,
      step: -0.01,
      substeps: 0,
      bodies: [
        { id: "b1", shape: { kind: "disc", radius: -1, height: 0 }, mass: -5 },
        { id: "b1", shape: { kind: "unknown" } },
      ],
      strands: [
        { id: "s1", links: 0, pitch: -0.1, linkMass: 0, start: { kind: "body", body: "missing" } },
      ],
      joints: [
        { kind: "hinge", bodyB: "missing", limits: [2, 1] },
      ],
    };
    const res = validateScene(bad);
    assert.equal(res.ok, false);
    assert.ok(res.errors.some((e) => e.startsWith("version:")));
    assert.ok(res.errors.some((e) => e.startsWith("step:")));
    assert.ok(res.errors.some((e) => e.startsWith("substeps:")));
    assert.ok(res.errors.some((e) => e.includes("duplicate body id")));
    assert.ok(res.errors.some((e) => e.includes("strands[0].start.body")));
    assert.ok(res.errors.some((e) => e.includes("joints[0].limits")));
    assert.throws(() => loadScene(bad), /Invalid mechanism\.json v2/);
  });

  it("applies named parameter overrides to strands and material pairs and enforces bounds", () => {
    const raw = JSON.parse(fs.readFileSync(basketPath, "utf8"));
    const modified = applyParameters(raw, {
      chainAirDamping: 1.25,
      discChainFriction: 0.42,
      discChainRestitution: 0.35,
    });
    assert.equal(modified.strands[0].airDamping, 1.25);
    assert.equal(modified.strands[27].airDamping, 1.25);

    const world = loadScene(raw, {
      chainAirDamping: 1.25,
      discChainFriction: 0.42,
      discChainRestitution: 0.35,
    });
    assert.equal(world.strands[0].airDamping, 1.25);
    const pair = world.materials.get("disc", "chain");
    assert.equal(pair.friction, 0.42);
    assert.equal(pair.restitution, 0.35);

    // Out-of-bounds and unknown parameter overrides throw clear errors
    assert.throws(() => applyParameters(raw, { chainAirDamping: 99 }), /above max/);
    assert.throws(() => applyParameters(raw, { nope: 1 }), /Unknown scene parameter/);
  });
});
