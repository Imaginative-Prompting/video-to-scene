// @ts-check
/**
 * Loader, validator, and named-parameter binder for `mechanism.json` version 2.
 */

import { World } from "./world.js";

/** @param {any} v */
function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

/** @param {any} v */
function isVec3(v) {
  return Array.isArray(v) && v.length === 3 && isNum(v[0]) && isNum(v[1]) && isNum(v[2]);
}

/** @param {any} v */
function isQuat(v) {
  return Array.isArray(v) && v.length === 4 && isNum(v[0]) && isNum(v[1]) && isNum(v[2]) && isNum(v[3]);
}

/**
 * Validate a `mechanism.json` version 2 object.
 * Returns `{ ok: boolean, errors: string[] }` with clear path-based messages.
 *
 * @param {any} raw
 * @returns {{ ok: boolean, errors: string[] }}
 */
export function validateScene(raw) {
  /** @type {string[]} */
  const errors = [];
  const err = (path, msg) => errors.push(`${path}: ${msg}`);

  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { ok: false, errors: ["root: scene must be a JSON object"] };
  }
  if (raw.version !== 2) {
    err("version", `expected 2, got ${JSON.stringify(raw.version)}`);
  }
  if (raw.gravity !== undefined && !isVec3(raw.gravity)) {
    err("gravity", "must be a 3-number array [gx, gy, gz]");
  }
  if (raw.step !== undefined && (!isNum(raw.step) || raw.step <= 0)) {
    err("step", "must be a positive finite number (seconds)");
  }
  if (raw.substeps !== undefined && (!Number.isInteger(raw.substeps) || raw.substeps < 1)) {
    err("substeps", "must be an integer >= 1");
  }
  if (raw.iterations !== undefined && (!Number.isInteger(raw.iterations) || raw.iterations < 1)) {
    err("iterations", "must be an integer >= 1");
  }

  // Materials
  if (raw.materials !== undefined) {
    if (typeof raw.materials !== "object" || Array.isArray(raw.materials) || raw.materials === null) {
      err("materials", "must be an object mapping material name to { friction, restitution }");
    } else {
      for (const [name, m] of Object.entries(raw.materials)) {
        if (!m || typeof m !== "object") {
          err(`materials.${name}`, "must be an object");
          continue;
        }
        if (m.friction !== undefined && (!isNum(m.friction) || m.friction < 0)) {
          err(`materials.${name}.friction`, "must be a number >= 0");
        }
        if (m.restitution !== undefined && (!isNum(m.restitution) || m.restitution < 0 || m.restitution > 1)) {
          err(`materials.${name}.restitution`, "must be a number in [0, 1]");
        }
      }
    }
  }

  if (raw.materialPairs !== undefined) {
    if (!Array.isArray(raw.materialPairs)) {
      err("materialPairs", "must be an array");
    } else {
      raw.materialPairs.forEach((p, i) => {
        const base = `materialPairs[${i}]`;
        if (!p || typeof p !== "object") { err(base, "must be an object"); return; }
        if (typeof p.a !== "string" || !p.a) err(`${base}.a`, "must be a non-empty material name");
        if (typeof p.b !== "string" || !p.b) err(`${base}.b`, "must be a non-empty material name");
        if (p.friction !== undefined && (!isNum(p.friction) || p.friction < 0)) err(`${base}.friction`, "must be >= 0");
        if (p.restitution !== undefined && (!isNum(p.restitution) || p.restitution < 0 || p.restitution > 1)) err(`${base}.restitution`, "must be in [0, 1]");
      });
    }
  }

  // Collect IDs for cross-reference validation
  const particleIds = new Set();
  const bodyIds = new Set();

  if (raw.particles !== undefined) {
    if (!Array.isArray(raw.particles)) {
      err("particles", "must be an array");
    } else {
      raw.particles.forEach((p, i) => {
        const base = `particles[${i}]`;
        if (!p || typeof p !== "object") { err(base, "must be an object"); return; }
        if (p.id !== undefined) {
          if (typeof p.id !== "string" || !p.id) err(`${base}.id`, "must be a non-empty string");
          else if (particleIds.has(p.id)) err(`${base}.id`, `duplicate particle id "${p.id}"`);
          else particleIds.add(p.id);
        }
        if (!isVec3(p.pos)) err(`${base}.pos`, "must be a 3-number array");
        if (p.vel !== undefined && !isVec3(p.vel)) err(`${base}.vel`, "must be a 3-number array");
        if (p.mass !== undefined && (!isNum(p.mass) || p.mass < 0)) err(`${base}.mass`, "must be a number >= 0 (0 = pinned)");
        if (p.radius !== undefined && (!isNum(p.radius) || p.radius < 0)) err(`${base}.radius`, "must be >= 0");
        if (p.damping !== undefined && (!isNum(p.damping) || p.damping < 0)) err(`${base}.damping`, "must be >= 0");
      });
    }
  }

  if (raw.bodies !== undefined) {
    if (!Array.isArray(raw.bodies)) {
      err("bodies", "must be an array");
    } else {
      raw.bodies.forEach((b, i) => {
        const base = `bodies[${i}]`;
        if (!b || typeof b !== "object") { err(base, "must be an object"); return; }
        if (typeof b.id !== "string" || !b.id) err(`${base}.id`, "must be a non-empty string");
        else if (bodyIds.has(b.id)) err(`${base}.id`, `duplicate body id "${b.id}"`);
        else bodyIds.add(b.id);

        if (!b.shape || typeof b.shape !== "object") {
          err(`${base}.shape`, "required shape object");
        } else {
          const s = b.shape;
          if (s.kind === "sphere") {
            if (!isNum(s.radius) || s.radius <= 0) err(`${base}.shape.radius`, "must be > 0");
          } else if (s.kind === "capsule") {
            if (!isNum(s.radius) || s.radius <= 0) err(`${base}.shape.radius`, "must be > 0");
            const hl = s.halfLength !== undefined ? s.halfLength : (s.length !== undefined ? 0.5 * s.length : undefined);
            if (!isNum(hl) || hl < 0) err(`${base}.shape.halfLength`, "must be >= 0");
          } else if (s.kind === "box") {
            const ok = (isVec3(s.halfExtents) && s.halfExtents.every((x) => x > 0)) ||
              (isVec3(s.size) && s.size.every((x) => x > 0));
            if (!ok) err(`${base}.shape`, "box requires positive halfExtents or size [x, y, z]");
          } else if (s.kind === "disc") {
            if (!isNum(s.radius) || s.radius <= 0) err(`${base}.shape.radius`, "must be > 0");
            if (!isNum(s.height) || s.height <= 0) err(`${base}.shape.height`, "must be > 0");
            if (s.rimRadius !== undefined && (!isNum(s.rimRadius) || s.rimRadius <= 0)) err(`${base}.shape.rimRadius`, "must be > 0");
          } else {
            err(`${base}.shape.kind`, `expected sphere | capsule | box | disc, got ${JSON.stringify(s.kind)}`);
          }
        }
        if (b.mass !== undefined && (!isNum(b.mass) || b.mass < 0)) err(`${base}.mass`, "must be >= 0");
        if (b.inertia !== undefined && (!isVec3(b.inertia) || b.inertia.some((x) => x < 0))) err(`${base}.inertia`, "must be 3 non-negative numbers [Ix, Iy, Iz]");
        if (b.pos !== undefined && !isVec3(b.pos)) err(`${base}.pos`, "must be a 3-number array");
        if (b.quat !== undefined && !isQuat(b.quat)) err(`${base}.quat`, "must be a 4-number array [w, x, y, z]");
        if (b.vel !== undefined && !isVec3(b.vel)) err(`${base}.vel`, "must be a 3-number array");
        if (b.omega !== undefined && !isVec3(b.omega)) err(`${base}.omega`, "must be a 3-number array");
        if (b.linearDamping !== undefined && (!isNum(b.linearDamping) || b.linearDamping < 0)) err(`${base}.linearDamping`, "must be >= 0");
        if (b.angularDamping !== undefined && (!isNum(b.angularDamping) || b.angularDamping < 0)) err(`${base}.angularDamping`, "must be >= 0");
      });
    }
  }

  const validateAnchor = (anc, path, allowNull) => {
    if (anc === null || anc === undefined) {
      if (!allowNull) err(path, "required anchor");
      return;
    }
    if (isVec3(anc)) return;
    if (typeof anc !== "object") { err(path, "must be [x,y,z] or anchor object"); return; }
    if (anc.kind === "world") {
      if (!isVec3(anc.point)) err(`${path}.point`, "must be a 3-number array");
    } else if (anc.kind === "free") {
      if (anc.point !== undefined && anc.point !== null && !isVec3(anc.point)) err(`${path}.point`, "must be a 3-number array");
    } else if (anc.kind === "body") {
      if (typeof anc.body !== "string" || !bodyIds.has(anc.body)) err(`${path}.body`, `unknown body id ${JSON.stringify(anc.body)}`);
      if (anc.localPoint !== undefined && !isVec3(anc.localPoint)) err(`${path}.localPoint`, "must be a 3-number array");
    } else {
      err(`${path}.kind`, `expected world | body | free, got ${JSON.stringify(anc.kind)}`);
    }
  };

  const strandIds = new Set();
  if (raw.strands !== undefined) {
    if (!Array.isArray(raw.strands)) {
      err("strands", "must be an array");
    } else {
      raw.strands.forEach((st, i) => {
        const base = `strands[${i}]`;
        if (!st || typeof st !== "object") { err(base, "must be an object"); return; }
        if (st.id !== undefined) {
          if (typeof st.id !== "string" || !st.id) err(`${base}.id`, "must be a non-empty string");
          else if (strandIds.has(st.id)) err(`${base}.id`, `duplicate strand id "${st.id}"`);
          else strandIds.add(st.id);
        }
        if (!Number.isInteger(st.links) || st.links < 1) err(`${base}.links`, "must be an integer >= 1");
        if (!isNum(st.pitch) || st.pitch <= 0) err(`${base}.pitch`, "must be > 0");
        if (!isNum(st.linkMass) || st.linkMass <= 0) err(`${base}.linkMass`, "must be > 0");
        if (st.linkRadius !== undefined && (!isNum(st.linkRadius) || st.linkRadius < 0)) err(`${base}.linkRadius`, "must be >= 0");
        if (st.spacing !== undefined && (!isNum(st.spacing) || st.spacing < 0)) err(`${base}.spacing`, "must be >= 0");
        if (st.mode !== undefined && st.mode !== "pull" && st.mode !== "bilateral") err(`${base}.mode`, 'must be "pull" or "bilateral"');
        if (st.airDamping !== undefined && (!isNum(st.airDamping) || st.airDamping < 0)) err(`${base}.airDamping`, "must be >= 0");
        validateAnchor(st.start, `${base}.start`, false);
        validateAnchor(st.end, `${base}.end`, true);
        if (st.positions !== undefined) {
          if (!Array.isArray(st.positions) || st.positions.length !== st.links + 1 || !st.positions.every(isVec3)) {
            err(`${base}.positions`, `must be an array of ${st.links + 1} 3-number arrays`);
          }
        }
      });
    }
  }

  const validateEndpoint = (ep, path) => {
    if (!ep || typeof ep !== "object") { err(path, "must be an endpoint object"); return; }
    if (ep.kind === "world") {
      if (!isVec3(ep.point)) err(`${path}.point`, "must be a 3-number array");
    } else if (ep.kind === "particle") {
      if (typeof ep.particle !== "string" || !particleIds.has(ep.particle)) {
        err(`${path}.particle`, `unknown particle id ${JSON.stringify(ep.particle)}`);
      }
    } else if (ep.kind === "body") {
      if (typeof ep.body !== "string" || !bodyIds.has(ep.body)) {
        err(`${path}.body`, `unknown body id ${JSON.stringify(ep.body)}`);
      }
      if (ep.localPoint !== undefined && !isVec3(ep.localPoint)) err(`${path}.localPoint`, "must be a 3-number array");
    } else {
      err(`${path}.kind`, `expected world | particle | body, got ${JSON.stringify(ep.kind)}`);
    }
  };

  if (raw.springs !== undefined) {
    if (!Array.isArray(raw.springs)) {
      err("springs", "must be an array");
    } else {
      raw.springs.forEach((sp, i) => {
        const base = `springs[${i}]`;
        if (!sp || typeof sp !== "object") { err(base, "must be an object"); return; }
        validateEndpoint(sp.a, `${base}.a`);
        validateEndpoint(sp.b, `${base}.b`);
        if (!isNum(sp.restLength) || sp.restLength < 0) err(`${base}.restLength`, "must be >= 0");
        if (!isNum(sp.stiffness) || sp.stiffness <= 0) err(`${base}.stiffness`, "must be > 0");
        if (sp.damping !== undefined && (!isNum(sp.damping) || sp.damping < 0)) err(`${base}.damping`, "must be >= 0");
      });
    }
  }

  if (raw.attachments !== undefined) {
    if (!Array.isArray(raw.attachments)) {
      err("attachments", "must be an array");
    } else {
      raw.attachments.forEach((att, i) => {
        const base = `attachments[${i}]`;
        if (!att || typeof att !== "object") { err(base, "must be an object"); return; }
        if (typeof att.particle !== "string" || !particleIds.has(att.particle)) {
          err(`${base}.particle`, `unknown particle id ${JSON.stringify(att.particle)}`);
        }
        validateEndpoint(att.target, `${base}.target`);
      });
    }
  }

  const jointIds = new Set();
  if (raw.joints !== undefined) {
    if (!Array.isArray(raw.joints)) {
      err("joints", "must be an array");
    } else {
      raw.joints.forEach((j, i) => {
        const base = `joints[${i}]`;
        if (!j || typeof j !== "object") { err(base, "must be an object"); return; }
        if (j.id !== undefined) {
          if (typeof j.id !== "string" || !j.id) err(`${base}.id`, "must be a non-empty string");
          else if (jointIds.has(j.id)) err(`${base}.id`, `duplicate joint id "${j.id}"`);
          else jointIds.add(j.id);
        }
        if (j.kind !== "revolute" && j.kind !== "prismatic") {
          err(`${base}.kind`, `expected revolute | prismatic, got ${JSON.stringify(j.kind)}`);
        }
        if (j.bodyA !== null && j.bodyA !== undefined) {
          if (typeof j.bodyA !== "string" || !bodyIds.has(j.bodyA)) err(`${base}.bodyA`, `unknown body id ${JSON.stringify(j.bodyA)}`);
        }
        if (typeof j.bodyB !== "string" || !bodyIds.has(j.bodyB)) {
          err(`${base}.bodyB`, `unknown body id ${JSON.stringify(j.bodyB)}`);
        }
        if (j.anchorA !== undefined && !isVec3(j.anchorA)) err(`${base}.anchorA`, "must be a 3-number array");
        if (j.anchorB !== undefined && !isVec3(j.anchorB)) err(`${base}.anchorB`, "must be a 3-number array");
        if (j.axisA !== undefined && !isVec3(j.axisA)) err(`${base}.axisA`, "must be a 3-number array");
        if (j.axisB !== undefined && !isVec3(j.axisB)) err(`${base}.axisB`, "must be a 3-number array");
        if (j.kinematic !== undefined && typeof j.kinematic !== "boolean") err(`${base}.kinematic`, "must be a boolean");
        if (j.limits !== undefined && j.limits !== null) {
          if (!Array.isArray(j.limits) || j.limits.length !== 2 || !isNum(j.limits[0]) || !isNum(j.limits[1]) || j.limits[0] > j.limits[1]) {
            err(`${base}.limits`, "must be [min, max] with min <= max");
          }
        }
      });
    }
  }

  const trackIds = new Set();
  if (raw.tracks !== undefined) {
    if (!Array.isArray(raw.tracks)) {
      err("tracks", "must be an array");
    } else {
      raw.tracks.forEach((tr, i) => {
        const base = `tracks[${i}]`;
        if (!tr || typeof tr !== "object") { err(base, "must be an object"); return; }
        if (typeof tr.id !== "string" || !tr.id) err(`${base}.id`, "must be a non-empty string");
        else if (trackIds.has(tr.id)) err(`${base}.id`, `duplicate track id "${tr.id}"`);
        else trackIds.add(tr.id);
        if (tr.interpolation !== undefined && tr.interpolation !== "linear" && tr.interpolation !== "smoothstep") {
          err(`${base}.interpolation`, 'must be "linear" or "smoothstep"');
        }
        if (tr.duration !== undefined && (!isNum(tr.duration) || tr.duration < 0)) {
          err(`${base}.duration`, "must be a number >= 0");
        }
        if (!Array.isArray(tr.keyframes) || tr.keyframes.length === 0) {
          err(`${base}.keyframes`, "must be a non-empty array");
        } else {
          let prevT = -Infinity;
          tr.keyframes.forEach((kf, ki) => {
            const kBase = `${base}.keyframes[${ki}]`;
            if (!kf || typeof kf !== "object") { err(kBase, "must be an object"); return; }
            if (!isNum(kf.t) || kf.t < 0) err(`${kBase}.t`, "must be a number >= 0");
            else if (kf.t < prevT - 1e-12) err(`${kBase}.t`, `must be non-decreasing (${kf.t} < ${prevT})`);
            else prevT = kf.t;
            if (kf.joints !== undefined) {
              if (typeof kf.joints !== "object" || Array.isArray(kf.joints) || kf.joints === null) {
                err(`${kBase}.joints`, "must be an object mapping joint id to number");
              } else {
                for (const [jid, val] of Object.entries(kf.joints)) {
                  if (!isNum(val)) err(`${kBase}.joints.${jid}`, "must be a finite number");
                  if (jointIds.size > 0 && !jointIds.has(jid)) err(`${kBase}.joints.${jid}`, `unknown joint id "${jid}"`);
                }
              }
            }
            if (kf.bodies !== undefined) {
              if (typeof kf.bodies !== "object" || Array.isArray(kf.bodies) || kf.bodies === null) {
                err(`${kBase}.bodies`, "must be an object mapping body id to { pos?, quat? }");
              } else {
                for (const [bid, pose] of Object.entries(kf.bodies)) {
                  if (bodyIds.size > 0 && !bodyIds.has(bid)) err(`${kBase}.bodies.${bid}`, `unknown body id "${bid}"`);
                  if (!pose || typeof pose !== "object") { err(`${kBase}.bodies.${bid}`, "must be an object"); continue; }
                  if (pose.pos !== undefined && !isVec3(pose.pos)) err(`${kBase}.bodies.${bid}.pos`, "must be a 3-number array");
                  if (pose.quat !== undefined && !isQuat(pose.quat)) err(`${kBase}.bodies.${bid}.quat`, "must be a 4-number array");
                }
              }
            }
          });
        }
      });
    }
  }
  if (raw.activeTrack !== undefined && raw.activeTrack !== null) {
    if (typeof raw.activeTrack !== "string" || !trackIds.has(raw.activeTrack)) {
      err("activeTrack", `unknown track id ${JSON.stringify(raw.activeTrack)}`);
    }
  }

  if (raw.colliders !== undefined) {
    if (!Array.isArray(raw.colliders)) {
      err("colliders", "must be an array");
    } else {
      raw.colliders.forEach((c, i) => {
        const base = `colliders[${i}]`;
        if (!c || typeof c !== "object") { err(base, "must be an object"); return; }
        if (c.kind === "plane") {
          if (!isVec3(c.normal)) err(`${base}.normal`, "must be a 3-number array");
          if (c.offset !== undefined && !isNum(c.offset)) err(`${base}.offset`, "must be a number");
          if (c.point !== undefined && !isVec3(c.point)) err(`${base}.point`, "must be a 3-number array");
        } else if (c.kind === "capsule") {
          if (!isVec3(c.a)) err(`${base}.a`, "must be a 3-number array");
          if (!isVec3(c.b)) err(`${base}.b`, "must be a 3-number array");
          if (!isNum(c.radius) || c.radius <= 0) err(`${base}.radius`, "must be > 0");
        } else if (c.kind === "cylinder") {
          const byEnds = isVec3(c.a) && isVec3(c.b);
          const byCenter = isVec3(c.center) && isVec3(c.axis) && isNum(c.height) && c.height > 0;
          if (!byEnds && !byCenter) err(base, "cylinder requires (a, b) or (center, axis, height > 0)");
          const hasR = (isNum(c.radius) && c.radius > 0) || (isNum(c.radiusBottom) && c.radiusBottom > 0 && isNum(c.radiusTop) && c.radiusTop > 0);
          if (!hasR) err(base, "cylinder requires positive radius or (radiusBottom, radiusTop)");
          if (c.caps !== undefined && !["none", "bottom", "top", "both"].includes(c.caps)) err(`${base}.caps`, 'must be none | bottom | top | both');
          if (c.side !== undefined && !["outside", "inside", "both"].includes(c.side)) err(`${base}.side`, 'must be outside | inside | both');
        } else if (c.kind === "torus" || c.kind === "ring") {
          if (!isVec3(c.center)) err(`${base}.center`, "must be a 3-number array");
          if (!isVec3(c.axis)) err(`${base}.axis`, "must be a 3-number array");
          if (!isNum(c.majorRadius) || c.majorRadius <= 0) err(`${base}.majorRadius`, "must be > 0");
          if (!isNum(c.minorRadius) || c.minorRadius <= 0) err(`${base}.minorRadius`, "must be > 0");
        } else {
          err(`${base}.kind`, `expected plane | capsule | cylinder | torus, got ${JSON.stringify(c.kind)}`);
        }
      });
    }
  }

  if (raw.parameters !== undefined) {
    if (typeof raw.parameters !== "object" || Array.isArray(raw.parameters) || raw.parameters === null) {
      err("parameters", "must be an object mapping parameter name to { value, targets, ... }");
    } else {
      for (const [name, p] of Object.entries(raw.parameters)) {
        const base = `parameters.${name}`;
        if (!p || typeof p !== "object") { err(base, "must be an object"); continue; }
        if (!isNum(p.value)) err(`${base}.value`, "must be a finite number");
        if (p.min !== undefined && !isNum(p.min)) err(`${base}.min`, "must be a finite number");
        if (p.max !== undefined && !isNum(p.max)) err(`${base}.max`, "must be a finite number");
        if (isNum(p.min) && isNum(p.max) && p.min > p.max) err(base, "min must be <= max");
        const targets = p.targets ?? (p.target ? [p.target] : null);
        if (!Array.isArray(targets) || targets.length === 0 || !targets.every((t) => typeof t === "string" && t.length > 0)) {
          err(`${base}.targets`, "must be a non-empty array of target path strings");
        }
      }
    }
  }

  return { ok: errors.length === 0, errors };
}

/**
 * Set a single target path inside a cloned scene JSON object.
 * Supported forms:
 *   - "strands.*.airDamping"
 *   - "strands[outer_0].airDamping"
 *   - "bodies[disc].linearDamping"
 *   - "materials.chain.friction"
 *   - "materialPairs[disc:chain].restitution"
 *   - "step", "substeps", "iterations"
 * @param {any} scene
 * @param {string} target
 * @param {number} value
 */
function applyTarget(scene, target, value) {
  // Material pair shorthand: materialPairs[a:b].prop
  const mpMatch = /^materialPairs\[([^:\]]+):([^\]]+)\]\.([A-Za-z0-9_]+)$/.exec(target);
  if (mpMatch) {
    const [, a, b, prop] = mpMatch;
    if (!Array.isArray(scene.materialPairs)) scene.materialPairs = [];
    let pair = scene.materialPairs.find((p) => (p.a === a && p.b === b) || (p.a === b && p.b === a));
    if (!pair) {
      pair = { a, b };
      scene.materialPairs.push(pair);
    }
    pair[prop] = value;
    return;
  }

  // Split by '.' while keeping bracket selectors intact
  const parts = target.split(".");
  /** @param {any} node @param {number} idx */
  const walk = (node, idx) => {
    if (node === null || node === undefined) return;
    const part = parts[idx];
    const isLast = idx === parts.length - 1;
    if (part === "*" && Array.isArray(node)) {
      for (const item of node) walk(item, idx + 1);
      return;
    }
    const br = /^([A-Za-z0-9_]+)\[([^\]]+)\]$/.exec(part);
    if (br) {
      const [, arrName, selector] = br;
      const arr = node[arrName];
      if (!Array.isArray(arr)) return;
      if (selector === "*") {
        for (const item of arr) walk(item, idx + 1);
      } else {
        const found = arr.find((x) => x && x.id === selector);
        if (found) walk(found, idx + 1);
      }
      return;
    }
    if (isLast) {
      node[part] = value;
    } else {
      walk(node[part], idx + 1);
    }
  };
  walk(scene, 0);
}

/**
 * Return a deep-cloned scene JSON with declared `parameters` applied (and optional fit overrides).
 * @param {any} raw
 * @param {Record<string, number>} [overrides]
 * @returns {any}
 */
export function applyParameters(raw, overrides = {}) {
  const scene = structuredClone(raw);
  const declared = scene.parameters ?? {};

  // Check for unknown override names
  for (const name of Object.keys(overrides)) {
    if (!(name in declared)) {
      throw new Error(`Unknown scene parameter override "${name}"`);
    }
  }

  for (const [name, def] of Object.entries(declared)) {
    const val = overrides[name] !== undefined ? overrides[name] : def.value;
    if (!isNum(val)) throw new Error(`Parameter "${name}" value must be a finite number`);
    if (def.min !== undefined && val < def.min) {
      throw new Error(`Parameter "${name}" value ${val} is below min ${def.min}`);
    }
    if (def.max !== undefined && val > def.max) {
      throw new Error(`Parameter "${name}" value ${val} is above max ${def.max}`);
    }
    const targets = def.targets ?? (def.target ? [def.target] : []);
    for (const t of targets) applyTarget(scene, t, val);
  }
  return scene;
}

/**
 * Validate, apply named parameter overrides, and construct a ready-to-run `World` from `mechanism.json` v2.
 *
 * @param {any} raw
 * @param {Record<string, number>} [paramOverrides]
 * @returns {World}
 */
export function loadScene(raw, paramOverrides) {
  const check = validateScene(raw);
  if (!check.ok) {
    throw new Error(`Invalid mechanism.json v2:\n  - ${check.errors.join("\n  - ")}`);
  }
  const scene = paramOverrides && Object.keys(paramOverrides).length > 0
    ? applyParameters(raw, paramOverrides)
    : raw.parameters ? applyParameters(raw, {}) : raw;

  const world = new World({
    gravity: scene.gravity,
    step: scene.step,
    substeps: scene.substeps,
    iterations: scene.iterations,
    bounceThreshold: scene.bounceThreshold,
    materials: scene.materials,
    materialPairs: scene.materialPairs,
  });

  if (scene.colliders) {
    for (const c of scene.colliders) world.addCollider(c);
  }
  if (scene.particles) {
    for (const p of scene.particles) world.addParticle(p);
  }
  if (scene.bodies) {
    for (const b of scene.bodies) world.addBody(b);
  }
  if (scene.strands) {
    for (const st of scene.strands) world.addStrand(st);
  }

  const resolveEndpoint = (ep) => {
    if (ep.kind === "world") return { kind: "world", point: [...ep.point] };
    if (ep.kind === "particle") {
      const idx = world.particleById.get(ep.particle);
      if (idx === undefined) throw new Error(`Unknown particle "${ep.particle}"`);
      return { kind: "particle", index: idx };
    }
    const bi = world.bodyById.get(ep.body);
    if (bi === undefined) throw new Error(`Unknown body "${ep.body}"`);
    return { kind: "body", index: bi, localPoint: ep.localPoint ? [...ep.localPoint] : [0, 0, 0] };
  };

  if (scene.springs) {
    for (const sp of scene.springs) {
      world.addSpring({
        ...sp,
        a: resolveEndpoint(sp.a),
        b: resolveEndpoint(sp.b),
      });
    }
  }
  if (scene.attachments) {
    for (const att of scene.attachments) {
      const pi = world.particleById.get(att.particle);
      if (pi === undefined) throw new Error(`Unknown particle "${att.particle}"`);
      world.addAttachment({
        ...att,
        particle: pi,
        target: resolveEndpoint(att.target),
      });
    }
  }
  if (scene.joints) {
    for (const j of scene.joints) world.addJoint(j);
  }
  if (scene.tracks) {
    for (const tr of scene.tracks) world.addTrack(tr);
  }
  if (scene.activeTrack) {
    world.playTrack(scene.activeTrack);
  }

  return world;
}
