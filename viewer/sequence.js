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

/**
 * Evaluate the smoothstep visibility alpha in [0, 1] of one timed callout annotation at `tEff`.
 * Returns 0 outside `[start, end]` or below the visibility threshold (0.01).
 *
 * @param {{ start?: number, end?: number, fade?: number }} anno
 * @param {number} tEff
 * @param {number} duration
 * @returns {number}
 */
export function annotationAlpha(anno, tEff, duration) {
  const t0 = Number(anno?.start ?? 0);
  const t1 = Number(anno?.end ?? duration);
  const fade = Math.max(0.01, Number(anno?.fade ?? 0.35));
  if (tEff < t0 || tEff > t1) return 0;
  let alpha = 1.0;
  if (tEff - t0 < fade) alpha = (tEff - t0) / fade;
  else if (t1 - tEff < fade) alpha = (t1 - tEff) / fade;
  alpha = alpha * alpha * (3 - 2 * alpha);
  return alpha <= 0.01 ? 0 : alpha;
}

/**
 * Pure pinhole projection of a 3D world point (glTF Y-up) to 2D viewport pixel coordinates,
 * matching a three.js `PerspectiveCamera` with up = [0, 1, 0] looking at `camera.target`.
 * Returns `null` if the point lies on or behind the camera plane.
 *
 * @param {[number,number,number]} point
 * @param {{ pos: [number,number,number], target: [number,number,number], fov?: number }} camera
 * @param {{ width: number, height: number }} viewport
 * @returns {[number, number] | null}
 */
export function projectWorldPointToScreen(point, camera, viewport) {
  const w = Number(viewport.width);
  const h = Number(viewport.height);
  if (!(w > 0 && h > 0)) return null;

  let fx = camera.target[0] - camera.pos[0];
  let fy = camera.target[1] - camera.pos[1];
  let fz = camera.target[2] - camera.pos[2];
  const fLen = Math.hypot(fx, fy, fz);
  if (fLen < 1e-12) return null;
  fx /= fLen; fy /= fLen; fz /= fLen;

  // r = normalize(f x up) where up = (0, 1, 0) -> (-fz, 0, fx)
  let rx = -fz;
  let ry = 0;
  let rz = fx;
  const rLen = Math.hypot(rx, ry, rz);
  if (rLen < 1e-9) {
    rx = 1; ry = 0; rz = 0;
  } else {
    rx /= rLen; rz /= rLen;
  }

  // u = r x f
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;

  const dx = point[0] - camera.pos[0];
  const dy = point[1] - camera.pos[1];
  const dz = point[2] - camera.pos[2];

  const cx = dx * rx + dy * ry + dz * rz;
  const cy = dx * ux + dy * uy + dz * uz;
  const cz = dx * fx + dy * fy + dz * fz;
  if (cz <= 1e-6) return null;

  const fovDeg = Number(camera.fov ?? 34);
  const tanHalfY = Math.tan((fovDeg * Math.PI) / 360);
  const tanHalfX = tanHalfY * (w / h);
  const ndcX = cx / (cz * tanHalfX);
  const ndcY = cy / (cz * tanHalfY);
  return [(ndcX * 0.5 + 0.5) * w, (-ndcY * 0.5 + 0.5) * h];
}

/**
 * Pure deterministic evaluation of a sequence's timed callout annotations at wall time `t`,
 * computing each visible callout's alpha, anchor screen-space leader endpoints, and label pill coordinates.
 *
 * @param {any} seq
 * @param {number} t
 * @param {{
 *   camera: { pos: [number,number,number], target: [number,number,number], fov?: number },
 *   viewport: { width: number, height: number },
 *   partCenters: Record<string, [number,number,number]>,
 *   reverse?: boolean
 * }} opts
 * @returns {Array<{
 *   id: string,
 *   text: string,
 *   subtext: string | null,
 *   alpha: number,
 *   anchors: Array<{ partId: string, world: [number,number,number], screen: [number,number] }>,
 *   labelPos: [number,number],
 *   onRight: boolean,
 *   kneeX: number
 * }>}
 */
export function evaluateAnnotations(seq, t, opts) {
  const annos = seq && Array.isArray(seq.annotations) ? seq.annotations : null;
  if (!annos || annos.length === 0 || !opts?.camera || !opts?.viewport) return [];

  const dur = Math.max(sequenceDuration(seq), 1e-6);
  const tEff = opts.reverse ? dur - clamp(Number(t) || 0, 0, dur) : Number(t) || 0;
  const w = Number(opts.viewport.width);
  const h = Number(opts.viewport.height);
  const uiScale = Math.max(1, h / 1080);
  const centers = opts.partCenters || {};
  const visible = [];

  for (const a of annos) {
    const alpha = annotationAlpha(a, tEff, dur);
    if (alpha <= 0) continue;

    const targets = Array.isArray(a.targets) ? a.targets : (a.target ? [a.target] : []);
    const anchors = [];
    for (const pid of targets) {
      const base = centers[pid];
      if (!base) continue;
      /** @type {[number,number,number]} */
      const world = [
        base[0] + Number(a.anchorOffset?.[0] || 0),
        base[1] + Number(a.anchorOffset?.[1] || 0),
        base[2] + Number(a.anchorOffset?.[2] || 0),
      ];
      const screen = projectWorldPointToScreen(world, opts.camera, opts.viewport);
      if (!screen) continue;
      anchors.push({ partId: String(pid), world, screen });
    }
    if (anchors.length === 0) continue;

    const mx = anchors.reduce((s, p) => s + p.screen[0], 0) / anchors.length;
    const my = anchors.reduce((s, p) => s + p.screen[1], 0) / anchors.length;
    const lx = Array.isArray(a.screenPos) ? Number(a.screenPos[0]) * w : mx + Number(a.offsetPx?.[0] ?? 180) * uiScale;
    const ly = Array.isArray(a.screenPos) ? Number(a.screenPos[1]) * h : my + Number(a.offsetPx?.[1] ?? 0) * uiScale;
    const onRight = lx >= mx;
    const kneeX = onRight ? lx - 18 * uiScale : lx + 18 * uiScale;

    visible.push({
      id: String(a.id || ""),
      text: String(a.text || ""),
      subtext: a.subtext ? String(a.subtext) : null,
      alpha,
      anchors,
      labelPos: /** @type {[number,number]} */ ([lx, ly]),
      onRight,
      kneeX,
    });
  }
  return visible;
}
