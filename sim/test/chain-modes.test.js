// @ts-check
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { World } from "../src/index.js";

/**
 * Bessel function of the first kind J_0(x) via power series (converges to machine precision for x <= 12).
 * @param {number} x
 * @returns {number}
 */
function besselJ0(x) {
  let sum = 1;
  let term = 1;
  const x2Over4 = 0.25 * x * x;
  for (let k = 1; k <= 30; k++) {
    term *= -x2Over4 / (k * k);
    sum += term;
    if (Math.abs(term) < 1e-16) break;
  }
  return sum;
}

// First three positive zeros of J_0(x)
const J0_ZEROS = [2.4048255576957728, 5.5200781102863106, 8.6537279129110122];

describe("Test 1: Hanging chain swing modes vs Bessel J0", () => {
  const N = 36;
  const pitch = 0.03; // L = 1.08 m
  const L = N * pitch;
  const g = 9.81;
  const linkMass = 0.02;
  const dt = 1 / 240;
  const substeps = 4; // h = 1/960 s

  for (let modeIdx = 0; modeIdx < 3; modeIdx++) {
    const modeNum = modeIdx + 1;
    const j0n = J0_ZEROS[modeIdx];
    const omegaExact = (j0n / 2) * Math.sqrt(g / L);
    const periodExact = (2 * Math.PI) / omegaExact;

    it(`mode ${modeNum} angular frequency matches (j0,${modeNum}/2)*sqrt(g/L) within 2%`, () => {
      // Build exact small-amplitude eigenmode initial positions with exact link lengths
      const amp = 0.012 * L;
      /** @type {Array<[number, number, number]>} */
      const positions = [[0, 0, 0]];
      const phi = new Float64Array(N + 1);
      for (let j = 1; j <= N; j++) {
        // Distance up from free bottom tip: s_tip = L - j * pitch
        const fracFromTip = (N - j) / N;
        phi[j] = besselJ0(j0n * Math.sqrt(fracFromTip));
        const x = amp * phi[j];
        const dx = x - positions[j - 1][0];
        const dz = Math.sqrt(Math.max(0, pitch * pitch - dx * dx));
        positions.push([x, 0, positions[j - 1][2] - dz]);
      }

      const world = new World({
        gravity: [0, 0, -g],
        step: dt,
        substeps,
        iterations: 2,
      });
      world.addStrand({
        id: "chain",
        links: N,
        pitch,
        linkMass,
        linkRadius: 0.005,
        start: [0, 0, 0],
        end: null,
        mode: "pull",
        airDamping: 0,
        positions,
      });

      // Simulate ~5 full periods and track modal coordinate q_n(t) = sum(m_j * x_j * phi_j)
      const duration = Math.max(4.5 * periodExact, 2.5);
      const totalSteps = Math.ceil(duration / dt);
      /** @type {number[]} */
      const crossings = [];
      let prevQ = 0;
      let prevT = 0;

      const evalModalQ = () => {
        let q = 0;
        for (let j = 1; j <= N; j++) {
          const w = world.pInvMass[j];
          const m = w > 0 ? 1 / w : 0;
          q += m * world.pPos[3 * j] * phi[j];
        }
        return q;
      };

      prevQ = evalModalQ();
      for (let step = 1; step <= totalSteps; step++) {
        world.step(1);
        const q = evalModalQ();
        const t = world.time;
        if ((prevQ > 0 && q <= 0) || (prevQ < 0 && q >= 0)) {
          // Linear interpolation of zero crossing time
          const frac = Math.abs(prevQ) / (Math.abs(prevQ) + Math.abs(q));
          crossings.push(prevT + frac * (t - prevT));
        }
        prevQ = q;
        prevT = t;
      }

      assert.ok(crossings.length >= 6, `expected >= 6 zero crossings, got ${crossings.length}`);
      // Average half-period from first to last crossing
      const halfPeriods = crossings.length - 1;
      const avgHalfT = (crossings[crossings.length - 1] - crossings[0]) / halfPeriods;
      const omegaSim = Math.PI / avgHalfT;
      const relErr = Math.abs(omegaSim - omegaExact) / omegaExact;

      console.log(
        `  [Test 1 mode ${modeNum}] exact=${omegaExact.toFixed(4)} rad/s, sim=${omegaSim.toFixed(4)} rad/s, err=${(relErr * 100).toFixed(3)}%`
      );
      assert.ok(
        relErr < 0.02,
        `Mode ${modeNum} frequency error ${(relErr * 100).toFixed(3)}% exceeds 2% bar (sim=${omegaSim.toFixed(4)}, exact=${omegaExact.toFixed(4)})`
      );
    });
  }
});
