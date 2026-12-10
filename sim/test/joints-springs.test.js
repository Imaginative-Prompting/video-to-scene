// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { World, quatFromAxisAngle } from "../src/index.js";

describe("Test 3: Rigid pendulum on revolute joint and mass on compliant spring", () => {
  it("rigid pendulum on a revolute joint matches 2*pi*sqrt(I/(m*g*d)) within 1%", () => {
    const g = 9.81;
    const mass = 1.5;
    const halfExtents = /** @type {[number,number,number]} */ ([0.04, 0.04, 0.30]); // uniform rod, length 0.60 m
    const d = 0.30; // pivot at top end of rod
    // Analytical principal inertia about Y (hinge axis) at center of mass:
    const Icm = (mass * (halfExtents[0] ** 2 + halfExtents[2] ** 2)) / 3;
    const Ipivot = Icm + mass * d * d;
    const periodExact = 2 * Math.PI * Math.sqrt(Ipivot / (mass * g * d));

    // Small initial swing angle (5 deg) so small-angle formula holds to < 0.05%
    const theta0 = (5 * Math.PI) / 180;
    const dt = 1 / 240;
    const world = new World({
      gravity: [0, 0, -g],
      step: dt,
      substeps: 8,
      iterations: 3,
    });

    // Place rod rotated by theta0 around +Y from hanging straight down (-Z):
    // Pivot at world [0, 0, 0], body local anchor [0, 0, +d]
    const quat = quatFromAxisAngle([0, 1, 0], -theta0);
    // CoM is at (d * sin(theta0), 0, -d * cos(theta0))
    const bi = world.addBody({
      id: "pendulum",
      shape: { kind: "box", halfExtents },
      mass,
      pos: [d * Math.sin(theta0), 0, -d * Math.cos(theta0)],
      quat,
      linearDamping: 0,
      angularDamping: 0,
    });
    world.addJoint({
      id: "hinge",
      kind: "revolute",
      bodyA: null,
      bodyB: bi,
      anchorA: [0, 0, 0],
      anchorB: [0, 0, d],
      axisA: [0, 1, 0],
      axisB: [0, 1, 0],
    });

    const duration = 5 * periodExact;
    const totalSteps = Math.ceil(duration / dt);
    /** @type {number[]} */
    const crossings = [];
    let prevX = world.bPos[0];
    let prevT = 0;

    for (let s = 1; s <= totalSteps; s++) {
      world.step(1);
      const x = world.bPos[0];
      const t = world.time;
      if ((prevX > 0 && x <= 0) || (prevX < 0 && x >= 0)) {
        const frac = Math.abs(prevX) / (Math.abs(prevX) + Math.abs(x));
        crossings.push(prevT + frac * (t - prevT));
      }
      prevX = x;
      prevT = t;
    }

    assert.ok(crossings.length >= 8, `expected >= 8 zero crossings, got ${crossings.length}`);
    const periodSim = (2 * (crossings[crossings.length - 1] - crossings[0])) / (crossings.length - 1);
    const relErr = Math.abs(periodSim - periodExact) / periodExact;

    console.log(
      `  [Test 3 pendulum] exact=${periodExact.toFixed(5)} s, sim=${periodSim.toFixed(5)} s, err=${(relErr * 100).toFixed(3)}%`
    );
    assert.ok(relErr < 0.01, `Pendulum period error ${(relErr * 100).toFixed(3)}% exceeds 1% bar`);
  });

  it("mass on a compliant spring matches 2*pi*sqrt(m/k) within 1% (particle and rigid body)", () => {
    const m = 0.5;
    const k = 40.0; // omega = sqrt(80) ~ 8.944 rad/s, T ~ 0.70248 s
    const periodExact = 2 * Math.PI * Math.sqrt(m / k);
    const dt = 1 / 240;

    // 1. Particle on spring (zero-g horizontal oscillation)
    const w1 = new World({ gravity: [0, 0, 0], step: dt, substeps: 8, iterations: 2 });
    const pi = w1.addParticle({ id: "mass", pos: [1.1, 0, 0], mass: m });
    w1.addSpring({
      id: "sp",
      a: { kind: "world", point: [0, 0, 0] },
      b: { kind: "particle", index: pi },
      restLength: 1.0,
      stiffness: k,
      damping: 0,
    });

    const totalSteps = Math.ceil((5 * periodExact) / dt);
    /** @type {number[]} */
    const crossings = [];
    let prevExt = w1.pPos[0] - 1.0;
    let prevT = 0;
    for (let s = 1; s <= totalSteps; s++) {
      w1.step(1);
      const ext = w1.pPos[0] - 1.0;
      const t = w1.time;
      if ((prevExt > 0 && ext <= 0) || (prevExt < 0 && ext >= 0)) {
        const frac = Math.abs(prevExt) / (Math.abs(prevExt) + Math.abs(ext));
        crossings.push(prevT + frac * (t - prevT));
      }
      prevExt = ext;
      prevT = t;
    }

    assert.ok(crossings.length >= 8, `expected >= 8 zero crossings, got ${crossings.length}`);
    const periodSim = (2 * (crossings[crossings.length - 1] - crossings[0])) / (crossings.length - 1);
    const relErr = Math.abs(periodSim - periodExact) / periodExact;

    console.log(
      `  [Test 3 spring] exact=${periodExact.toFixed(5)} s, sim=${periodSim.toFixed(5)} s, err=${(relErr * 100).toFixed(3)}%`
    );
    assert.ok(relErr < 0.01, `Spring period error ${(relErr * 100).toFixed(3)}% exceeds 1% bar`);

    // 2. Damped spring decays smoothly toward rest length
    const w2 = new World({ gravity: [0, 0, 0], step: dt, substeps: 8, iterations: 2 });
    const p2 = w2.addParticle({ id: "damped", pos: [1.2, 0, 0], mass: m });
    w2.addSpring({
      id: "sp_damp",
      a: { kind: "world", point: [0, 0, 0] },
      b: { kind: "particle", index: p2 },
      restLength: 1.0,
      stiffness: k,
      damping: 4.0, // zeta ~ 0.45
    });
    w2.step(Math.round(2.0 / dt));
    assert.ok(Math.abs(w2.pPos[0] - 1.0) < 0.005, `damped spring should settle near rest length, got ${w2.pPos[0]}`);
  });

  it("revolute drive maintains set rpm and prismatic joint respects axis and limits", () => {
    const dt = 1 / 120;
    const world = new World({ gravity: [0, 0, 0], step: dt, substeps: 4, iterations: 2 });

    // Driven rotor at 60 rpm = 2*pi rad/s about +Z
    const rotor = world.addBody({
      id: "rotor",
      shape: { kind: "disc", radius: 0.2, height: 0.02 },
      mass: 1.0,
      pos: [0, 0, 0],
    });
    world.addJoint({
      id: "motor",
      kind: "revolute",
      bodyA: null,
      bodyB: rotor,
      anchorA: [0, 0, 0],
      anchorB: [0, 0, 0],
      axisA: [0, 0, 1],
      axisB: [0, 0, 1],
      drive: { rpm: 60 },
    });

    // Prismatic slider along +X with limits [-0.2, 0.2], pushed with velocity 2 m/s
    const slider = world.addBody({
      id: "slider",
      shape: { kind: "box", halfExtents: [0.05, 0.05, 0.05] },
      mass: 1.0,
      pos: [0, 1, 0],
      vel: [2.0, 1.5, -1.0], // transverse y, z components should be eliminated by prismatic joint
    });
    world.addJoint({
      id: "rail",
      kind: "prismatic",
      bodyA: null,
      bodyB: slider,
      anchorA: [0, 1, 0],
      anchorB: [0, 0, 0],
      axisA: [1, 0, 0],
      axisB: [1, 0, 0],
      limits: [-0.2, 0.2],
    });

    world.step(60); // 0.5 s
    const stRotor = world.getBodyState(rotor);
    const stSlider = world.getBodyState(slider);
    assert.ok(Math.abs(stRotor.omega[2] - 2 * Math.PI) < 0.05, `rotor omega_z=${stRotor.omega[2]} expected ~${2 * Math.PI}`);
    assert.ok(stSlider.pos[0] <= 0.2 + 1e-3, `slider exceeded +0.2 limit: x=${stSlider.pos[0]}`);
    assert.ok(Math.abs(stSlider.pos[1] - 1.0) < 1e-4 && Math.abs(stSlider.pos[2]) < 1e-4, `slider drifted off rail: ${stSlider.pos}`);
  });
});
