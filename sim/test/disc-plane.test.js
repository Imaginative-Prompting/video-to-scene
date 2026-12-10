// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { World } from "../src/index.js";

describe("Test 4: Disc sliding flat with Coulomb friction and dropped flat settling", () => {
  for (const mu of [0.35, 0.60]) {
    it(`disc sliding flat with mu=${mu} stops in v^2/(2*mu*g) within 2%`, () => {
      const g = 9.81;
      const v0 = 4.0;
      const distExact = (v0 * v0) / (2 * mu * g);
      const dt = 1 / 120;

      const world = new World({
        gravity: [0, 0, -g],
        step: dt,
        substeps: 8,
        iterations: 3,
        materials: {
          disc: { friction: mu, restitution: 0 },
          floor: { friction: mu, restitution: 0 },
        },
        materialPairs: [{ a: "disc", b: "floor", friction: mu, restitution: 0 }],
      });
      world.addCollider({ id: "floor", kind: "plane", normal: [0, 0, 1], offset: 0, material: "floor" });
      const bi = world.addBody({
        id: "putter",
        shape: { kind: "disc", radius: 0.1055, height: 0.02, rimRadius: 0.01 },
        mass: 0.173,
        pos: [0, 0, 0.01], // flat on z = 0 plane (halfHeight = 0.01)
        quat: [1, 0, 0, 0],
        vel: [v0, 0, 0],
        omega: [0, 0, 0],
        linearDamping: 0,
        angularDamping: 0,
        material: "disc",
      });

      const maxTime = (v0 / (mu * g)) + 0.5;
      world.step(Math.ceil(maxTime / dt));

      const st = world.getBodyState(bi);
      const distSim = st.pos[0];
      const speedEnd = Math.hypot(st.vel[0], st.vel[1], st.vel[2]);
      const relErr = Math.abs(distSim - distExact) / distExact;

      console.log(
        `  [Test 4 slide mu=${mu}] exact=${distExact.toFixed(4)} m, sim=${distSim.toFixed(4)} m, err=${(relErr * 100).toFixed(3)}%, vEnd=${speedEnd.toExponential(2)} m/s`
      );
      assert.ok(speedEnd < 1e-3, `disc should come to rest, speed=${speedEnd}`);
      assert.ok(relErr < 0.02, `Stopping distance error ${(relErr * 100).toFixed(3)}% exceeds 2% bar`);
    });
  }

  it("disc dropped flat from 0.5 m with restitution 0.25 comes cleanly to rest on the plane", () => {
    const g = 9.81;
    const dt = 1 / 120;
    const world = new World({
      gravity: [0, 0, -g],
      step: dt,
      substeps: 8,
      iterations: 3,
      materialPairs: [{ a: "disc", b: "floor", friction: 0.4, restitution: 0.25 }],
    });
    world.addCollider({ id: "floor", kind: "plane", normal: [0, 0, 1], offset: 0, material: "floor" });
    const bi = world.addBody({
      id: "putter",
      shape: { kind: "disc", radius: 0.1055, height: 0.02, rimRadius: 0.01 },
      mass: 0.173,
      pos: [0, 0, 0.50],
      quat: [1, 0, 0, 0],
      vel: [0, 0, 0],
      omega: [0, 0, 0],
      material: "disc",
    });

    world.step(Math.round(2.0 / dt));
    const st = world.getBodyState(bi);
    const speed = Math.hypot(st.vel[0], st.vel[1], st.vel[2]);
    const omega = Math.hypot(st.omega[0], st.omega[1], st.omega[2]);

    console.log(
      `  [Test 4 drop] z=${st.pos[2].toFixed(5)} m (expected 0.01000), |v|=${speed.toExponential(2)} m/s, |w|=${omega.toExponential(2)} rad/s`
    );
    assert.ok(Math.abs(st.pos[2] - 0.01) < 1e-3, `disc resting height z=${st.pos[2]} should be ~0.01 m`);
    assert.ok(speed < 1e-3, `disc should be at rest, |v|=${speed}`);
    assert.ok(omega < 1e-2, `disc should not wobble, |omega|=${omega}`);
  });
});
