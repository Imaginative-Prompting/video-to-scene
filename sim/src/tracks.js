// @ts-check
/**
 * Deterministic keyframed track evaluation and manipulation for kinematic joints and body poses
 * (found puzzle solves, reverse-to-locked playback, and exploded views).
 */

import { clamp } from "./math.js";

/**
 * @typedef {{
 *   t: number,
 *   joints?: Record<string, number>,
 *   bodies?: Record<string, { pos?: [number, number, number], quat?: [number, number, number, number], scale?: [number, number, number] }>
 * }} TrackKeyframe
 *
 * @typedef {{
 *   id: string,
 *   interpolation?: "linear" | "smoothstep",
 *   duration?: number,
 *   keyframes: TrackKeyframe[]
 * }} TrackSpec
 *
 * @typedef {{
 *   reverse?: boolean,
 *   speed?: number,
 *   loop?: boolean,
 *   startTime?: number
 * }} TrackPlayOptions
 */

/**
 * Shortest-arc normalized linear interpolation (nlerp) between two unit quaternions [w,x,y,z].
 * Exact at endpoints (a=0, a=1) and smooth for intermediate angles.
 * @param {[number,number,number,number]} qa
 * @param {[number,number,number,number]} qb
 * @param {number} a
 * @returns {[number,number,number,number]}
 */
function quatInterp(qa, qb, a) {
  let dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
  const sg = dot < 0 ? -1 : 1;
  const w = qa[0] + a * (sg * qb[0] - qa[0]);
  const x = qa[1] + a * (sg * qb[1] - qa[1]);
  const y = qa[2] + a * (sg * qb[2] - qa[2]);
  const z = qa[3] + a * (sg * qb[3] - qa[3]);
  const l = Math.hypot(w, x, y, z) || 1;
  return [w / l, x / l, y / l, z / l];
}

/**
 * Total duration of a track in seconds.
 * @param {TrackSpec} track
 * @returns {number}
 */
export function trackDuration(track) {
  if (!track.keyframes || track.keyframes.length === 0) return 0;
  return track.duration !== undefined ? track.duration : track.keyframes[track.keyframes.length - 1].t;
}

/**
 * Pure deterministic evaluation of a keyframed track at wall time `t`.
 * Supports forward, reverse (`reverse: true`), speed scaling, and looping.
 *
 * @param {TrackSpec} track
 * @param {number} t
 * @param {TrackPlayOptions} [opts]
 * @returns {{ t: number, joints: Record<string, number>, bodies: Record<string, { pos?: [number,number,number], quat?: [number,number,number,number], scale?: [number,number,number] }> }}
 */
export function evaluateTrack(track, t, opts = {}) {
  const kfs = track.keyframes;
  if (!kfs || kfs.length === 0) {
    return { t: 0, joints: {}, bodies: {} };
  }
  const dur = trackDuration(track);
  const speed = opts.speed ?? 1;
  const startTime = opts.startTime ?? 0;
  const loop = opts.loop ?? false;
  const reverse = opts.reverse ?? false;

  let u = (t - startTime) * speed;
  if (dur > 0) {
    if (loop) {
      u = ((u % dur) + dur) % dur;
    } else {
      u = clamp(u, 0, dur);
    }
    if (reverse) u = dur - u;
  } else {
    u = 0;
  }

  // Clamp to first / last keyframe
  if (kfs.length === 1 || u <= kfs[0].t) {
    return cloneKeyframe(kfs[0], u);
  }
  const last = kfs[kfs.length - 1];
  if (u >= last.t) {
    return cloneKeyframe(last, u);
  }

  // Binary search for bracketing segment kfs[lo].t <= u <= kfs[lo + 1].t
  let lo = 0;
  let hi = kfs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (kfs[mid].t <= u) lo = mid;
    else hi = mid;
  }
  const k0 = kfs[lo];
  const k1 = kfs[hi];
  const span = k1.t - k0.t;
  let a = span > 1e-15 ? clamp((u - k0.t) / span, 0, 1) : 1;
  if (track.interpolation === "smoothstep") {
    a = a * a * (3 - 2 * a);
  }

  /** @type {Record<string, number>} */
  const joints = {};
  if (k0.joints || k1.joints) {
    const j0 = k0.joints ?? {};
    const j1 = k1.joints ?? {};
    for (const id of Object.keys(j0)) {
      const v0 = j0[id];
      const v1 = j1[id] !== undefined ? j1[id] : v0;
      joints[id] = v0 + a * (v1 - v0);
    }
    for (const id of Object.keys(j1)) {
      if (!(id in joints)) joints[id] = j1[id];
    }
  }

  /** @type {Record<string, { pos?: [number,number,number], quat?: [number,number,number,number], scale?: [number,number,number] }>} */
  const bodies = {};
  if (k0.bodies || k1.bodies) {
    const b0 = k0.bodies ?? {};
    const b1 = k1.bodies ?? {};
    const allIds = new Set([...Object.keys(b0), ...Object.keys(b1)]);
    for (const id of allIds) {
      const p0 = b0[id];
      const p1 = b1[id];
      /** @type {{ pos?: [number,number,number], quat?: [number,number,number,number], scale?: [number,number,number] }} */
      const entry = {};
      if (p0?.pos && p1?.pos) {
        entry.pos = [
          p0.pos[0] + a * (p1.pos[0] - p0.pos[0]),
          p0.pos[1] + a * (p1.pos[1] - p0.pos[1]),
          p0.pos[2] + a * (p1.pos[2] - p0.pos[2]),
        ];
      } else if (p0?.pos) {
        entry.pos = [p0.pos[0], p0.pos[1], p0.pos[2]];
      } else if (p1?.pos) {
        entry.pos = [p1.pos[0], p1.pos[1], p1.pos[2]];
      }
      if (p0?.quat && p1?.quat) {
        entry.quat = quatInterp(p0.quat, p1.quat, a);
      } else if (p0?.quat) {
        entry.quat = [p0.quat[0], p0.quat[1], p0.quat[2], p0.quat[3]];
      } else if (p1?.quat) {
        entry.quat = [p1.quat[0], p1.quat[1], p1.quat[2], p1.quat[3]];
      }
      if (p0?.scale && p1?.scale) {
        entry.scale = [
          p0.scale[0] + a * (p1.scale[0] - p0.scale[0]),
          p0.scale[1] + a * (p1.scale[1] - p0.scale[1]),
          p0.scale[2] + a * (p1.scale[2] - p0.scale[2]),
        ];
      } else if (p0?.scale) {
        entry.scale = [p0.scale[0], p0.scale[1], p0.scale[2]];
      } else if (p1?.scale) {
        entry.scale = [p1.scale[0], p1.scale[1], p1.scale[2]];
      }
      bodies[id] = entry;
    }
  }

  return { t: u, joints, bodies };
}

/**
 * @param {TrackKeyframe} kf
 * @param {number} u
 */
function cloneKeyframe(kf, u) {
  /** @type {Record<string, number>} */
  const joints = {};
  if (kf.joints) {
    for (const [k, v] of Object.entries(kf.joints)) joints[k] = v;
  }
  /** @type {Record<string, { pos?: [number,number,number], quat?: [number,number,number,number], scale?: [number,number,number] }>} */
  const bodies = {};
  if (kf.bodies) {
    for (const [k, v] of Object.entries(kf.bodies)) {
      bodies[k] = {
        ...(v.pos ? { pos: [v.pos[0], v.pos[1], v.pos[2]] } : {}),
        ...(v.quat ? { quat: [v.quat[0], v.quat[1], v.quat[2], v.quat[3]] } : {}),
        ...(v.scale ? { scale: [v.scale[0], v.scale[1], v.scale[2]] } : {}),
      };
    }
  }
  return { t: u, joints, bodies };
}

/**
 * Create an exact time-reversed copy of a track (e.g. solved -> locked).
 * @param {TrackSpec} track
 * @param {string} [newId]
 * @returns {TrackSpec}
 */
export function reverseTrack(track, newId) {
  const dur = trackDuration(track);
  const kfs = [...track.keyframes].reverse().map((kf) => {
    const c = cloneKeyframe(kf, dur - kf.t);
    /** @type {TrackKeyframe} */
    const out = { t: dur - kf.t };
    if (Object.keys(c.joints).length > 0) out.joints = c.joints;
    if (Object.keys(c.bodies).length > 0) out.bodies = c.bodies;
    return out;
  });
  return {
    id: newId ?? `${track.id}_reverse`,
    interpolation: track.interpolation ?? "linear",
    duration: dur,
    keyframes: kfs,
  };
}
