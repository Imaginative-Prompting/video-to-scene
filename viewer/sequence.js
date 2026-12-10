// @ts-check
/**
 * General named-sequence timeline evaluator for the v2s stage 8 viewer.
 *
 * A sequence is a JSON timeline combining named mechanism tracks across ordered
 * time segments with a single continuous camera path:
 *
 *   {
 *     "id": "oneshot",
 *     "name": "One-Shot Sequence",
 *     "duration": 24.0,
 *     "fps": 30,
 *     "segments": [
 *       { "start": 0.0, "end": 3.0, "track": null, "label": "Assembled & locked" },
 *       { "start": 3.0, "end": 9.0, "track": "explode", "label": "Exploded view" },
 *       { "start": 9.0, "end": 17.0, "track": "solve", "ease": "smoothstep", "label": "Solve" },
 *       { "start": 17.0, "end": 20.0, "track": "release", "ease": "smoothstep", "label": "Release" },
 *       { "start": 20.0, "end": 24.0, "track": "solve_and_release", "reverse": true, "ease": "smoothstep", "label": "Reverse to locked" }
 *     ],
 *     "camera": {
 *       "interpolation": "catmullrom",
 *       "keyframes": [ { "t": 0, "pos": [...], "target": [...], "fov": 34 }, ... ]
 *     }
 *   }
 */

import { evaluateCameraPath } from "./cameraPath.js";

/** @param {number} x @param {number} lo @param {number} hi */
function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

/** @param {number} u @param {string | undefined} mode */
function applyEase(u, mode) {
  const c = clamp(u, 0, 1);
  if (mode === "smoothstep") return c * c * (3 - 2 * c);
  if (mode === "smootherstep") return c * c * c * (c * (c * 6 - 15) + 10);
  return c;
}

/**
 * Total duration (seconds) of a sequence spec.
 * @param {any} seq
 */
export function sequenceDuration(seq) {
  if (!seq) return 0;
  if (typeof seq.duration === "number" && seq.duration > 0) return seq.duration;
  let maxT = 0;
  for (const seg of seq.segments || []) {
    if (typeof seg.end === "number" && seg.end > maxT) maxT = seg.end;
  }
  const camKfs = seq.camera?.keyframes;
  if (Array.isArray(camKfs) && camKfs.length > 0) {
    const lastT = Number(camKfs[camKfs.length - 1].t) || 0;
    if (lastT > maxT) maxT = lastT;
  }
  return maxT;
}

/**
 * Evaluate a named sequence at global time `t` (seconds).
 *
 * @param {any} seq
 * @param {(trackId: string) => number} getTrackDuration
 * @param {number} t
 * @returns {{
 *   t: number,
 *   segment: any | null,
 *   segmentIndex: number,
 *   trackId: string | null,
 *   localTime: number,
 *   camera: { pos: [number,number,number], target: [number,number,number], fov: number } | null
 * }}
 */
export function evaluateSequence(seq, getTrackDuration, t) {
  const dur = Math.max(sequenceDuration(seq), 1e-6);
  const tc = clamp(Number(t) || 0, 0, dur);
  const segs = Array.isArray(seq?.segments) ? seq.segments : [];

  let activeSeg = null;
  let activeIdx = -1;
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    const s0 = Number(s.start) || 0;
    const s1 = Number(s.end) || s0;
    const isLast = i === segs.length - 1;
    if ((tc >= s0 && tc < s1) || (isLast && tc >= s0)) {
      activeSeg = s;
      activeIdx = i;
      break;
    }
  }
  if (!activeSeg && segs.length > 0) {
    activeSeg = tc <= (Number(segs[0].start) || 0) ? segs[0] : segs[segs.length - 1];
    activeIdx = tc <= (Number(segs[0].start) || 0) ? 0 : segs.length - 1;
  }

  let trackId = null;
  let localTime = 0;
  if (activeSeg && activeSeg.track) {
    trackId = String(activeSeg.track);
    const s0 = Number(activeSeg.start) || 0;
    const s1 = Number(activeSeg.end) || s0;
    const span = s1 - s0;
    const rawU = span > 1e-9 ? clamp((tc - s0) / span, 0, 1) : 1;
    const u = applyEase(rawU, activeSeg.ease);
    const trDur = Math.max(Number(getTrackDuration(trackId)) || 0, 0);
    const fromT = typeof activeSeg.from === "number" ? activeSeg.from : 0;
    const toT = typeof activeSeg.to === "number" ? activeSeg.to : trDur;
    const rev = Boolean(activeSeg.reverse);
    const uEff = rev ? 1 - u : u;
    localTime = fromT + uEff * (toT - fromT);
  }

  const camera = seq?.camera?.keyframes?.length ? evaluateCameraPath(seq.camera, tc) : null;
  return {
    t: tc,
    segment: activeSeg,
    segmentIndex: activeIdx,
    trackId,
    localTime,
    camera,
  };
}
