"""Chain motion-energy curve, settle time, basket-part ROI projection, and putt outcome detection.

Chain motion energy is measured inside the chains' image region from temporally strided frame differences after:
  1. Per-frame global brightness offset removal (immune to mild flicker / auto-exposure drift),
  2. Dilated exclusion of the disc's own outline mask at both frames of each difference pair (so the flying disc
     itself never pollutes the chain energy curve),
  3. Mild spatial smoothing + subtraction of the static-pixel noise floor before clamping (so the settled tail goes
     cleanly to zero rather than stalling above 5% of peak on sensor noise).

Settle time is the exact moment after the peak when the smoothed energy stays below 5% of its peak through the end
of the clip (verified to hold for at least `min_hold_s`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np


@dataclass
class ChainEnergy:
    times: np.ndarray
    raw_energy: np.ndarray
    energy: np.ndarray             # noise-floor subtracted, smoothed
    normalized: np.ndarray         # energy / peak_energy
    noise_floor: float
    peak_energy: float
    peak_time_s: float
    onset_time_s: float | None     # first time energy rises above 5% of peak before peak
    settled: bool
    settle_time_s: float | None    # absolute time when energy stays below threshold_share * peak
    settle_duration_s: float | None  # settle_time_s - peak_time_s
    threshold_share: float = 0.05
    stride_frames: int = 1
    why: str = ""

    def to_dict(self) -> dict:
        def _r(v, nd=5):
            return None if v is None or not np.isfinite(v) else round(float(v), nd)

        return dict(
            settled=self.settled,
            why=self.why,
            threshold_share=self.threshold_share,
            stride_frames=self.stride_frames,
            noise_floor=_r(self.noise_floor, 4),
            peak_energy=_r(self.peak_energy, 4),
            peak_time_s=_r(self.peak_time_s, 5),
            onset_time_s=_r(self.onset_time_s, 5),
            settle_time_s=_r(self.settle_time_s, 5),
            settle_duration_s=_r(self.settle_duration_s, 5),
            n_samples=len(self.times),
            times=[round(float(t), 5) for t in self.times],
            energy=[round(float(e), 4) for e in self.energy],
            normalized=[round(float(n), 5) for n in self.normalized],
        )


@dataclass
class PuttOutcome:
    outcome: str                   # "in_tray" | "on_floor" | "elsewhere" | "unknown"
    confidence: float
    rest_time_s: float | None
    rest_xy: list[float] | None
    rest_world_m: list[float] | None
    evidence: dict = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict:
        return dict(
            outcome=self.outcome,
            confidence=round(float(self.confidence), 3),
            rest_time_s=None if self.rest_time_s is None else round(float(self.rest_time_s), 5),
            rest_xy=None if self.rest_xy is None else [round(float(v), 2) for v in self.rest_xy],
            rest_world_m=None if self.rest_world_m is None else [round(float(v), 5) for v in self.rest_world_m],
            evidence=self.evidence,
            reason=self.reason,
        )


# ---------------------------------------------------------------- 3D basket model -> 2D image ROIs

def project_box_roi(bbox_min: Sequence[float], bbox_max: Sequence[float], camera, cam_from_world,
                    pad_px: int = 12) -> list[int] | None:
    """Project a 3D axis-aligned bounding box into a clamped image ROI [x0, y0, x1, y1]."""
    lo = np.asarray(bbox_min, dtype=float)
    hi = np.asarray(bbox_max, dtype=float)
    corners = np.array([
        [x, y, z]
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
    ], dtype=float)
    Pc = cam_from_world * corners
    front = Pc[:, 2] > 1e-3
    if not np.any(front):
        return None
    px = camera.img_from_cam(Pc[front]) - 0.5
    x0 = max(0, int(np.floor(px[:, 0].min())) - pad_px)
    y0 = max(0, int(np.floor(px[:, 1].min())) - pad_px)
    x1 = min(int(camera.width), int(np.ceil(px[:, 0].max())) + pad_px)
    y1 = min(int(camera.height), int(np.ceil(px[:, 1].max())) + pad_px)
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def rois_from_parts(parts_doc: dict, camera, cam_from_world, pad_px: int = 16) -> dict[str, list[int]]:
    """Derive 2D image ROIs ('chains', 'tray', 'band', 'basket') from a stage-4 parts.json document."""
    out: dict[str, list[int]] = {}
    parts = parts_doc.get("parts", []) if isinstance(parts_doc, dict) else []
    by_group: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for p in parts:
        pid = str(p.get("id", "")).lower()
        name = str(p.get("name", "")).lower()
        bb = p.get("bbox_world") or p.get("bbox_m")
        if not (isinstance(bb, list) and len(bb) == 2):
            continue
        lo, hi = np.asarray(bb[0], float), np.asarray(bb[1], float)
        by_group.setdefault("basket", []).append((lo, hi))
        for key in ("chain", "tray", "band", "pole"):
            if key in pid or key in name:
                g = "chains" if key == "chain" else key
                by_group.setdefault(g, []).append((lo, hi))
    for g, boxes in by_group.items():
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        roi = project_box_roi(lo, hi, camera, cam_from_world, pad_px=pad_px)
        if roi is not None:
            out[g] = roi
    return out


# ---------------------------------------------------------------- chain motion energy & settle time

def _disc_mask_in_roi(shape: tuple[int, int], roi_origin: tuple[int, int], ellipse, dilate_px: int = 12) -> np.ndarray:
    """Boolean mask inside the cropped ROI covering the disc ellipse expanded by `dilate_px`."""
    m = np.zeros(shape, dtype=np.uint8)
    if ellipse is None:
        return m > 0
    ox, oy = roi_origin
    if hasattr(ellipse, "cx"):
        cx, cy, a, b, ang = ellipse.cx - ox, ellipse.cy - oy, ellipse.a + dilate_px, ellipse.b + dilate_px, ellipse.angle_deg
    else:
        cx, cy, a, b, ang = (ellipse[0] - ox, ellipse[1] - oy, ellipse[2] + dilate_px,
                             ellipse[3] + dilate_px, ellipse[4])
    cv2.ellipse(m, (int(round(cx)), int(round(cy))), (max(1, int(round(a))), max(1, int(round(b)))),
                float(ang), 0, 360, 255, -1)
    return m > 0


def _moving_average(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(x) < 2:
        return x.copy()
    win = min(win, len(x))
    if win % 2 == 0:
        win = max(1, win - 1)
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(win, dtype=float) / float(win)
    return np.convolve(xp, kernel, mode="valid")


def compute_chain_motion_energy(
    frames: Iterable[tuple[int, float, np.ndarray]],
    chains_roi: Sequence[int] | None = None,
    chains_mask: np.ndarray | None = None,
    disc_ellipses: Mapping[int, object] | None = None,
    disc_dilate_px: int = 14,
    stride_frames: int = 1,
    smooth_s: float = 0.08,
    threshold_share: float = 0.05,
    min_hold_s: float = 0.25,
    quiet_start_frames: int = 8,
) -> ChainEnergy:
    """Compute a noise-robust and disc-robust motion energy curve inside the chains' image region.

    `frames` yields `(ordinal, time_s, bgr)`. Either `chains_roi = [x0, y0, x1, y1]` or a full-frame boolean
    `chains_mask` specifies the chains' region (defaults to whole frame if neither is provided).
    `disc_ellipses` maps frame ordinal -> Ellipse2D (or `(cx, cy, a, b, angle_deg)`) so pixels covered by the
    disc in either frame of a difference pair are cleanly excluded.
    """
    ords: list[int] = []
    times: list[float] = []
    crops: list[np.ndarray] = []
    roi_origin = (0, 0)
    mask_crop: np.ndarray | None = None

    for ordinal, t, bgr in frames:
        h, w = bgr.shape[:2]
        if not crops:
            if chains_roi is not None:
                x0, y0, x1, y1 = [int(v) for v in chains_roi]
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(w, x1), min(h, y1)
            elif chains_mask is not None:
                ys, xs = np.where(chains_mask > 0)
                if len(xs):
                    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                else:
                    x0, y0, x1, y1 = 0, 0, w, h
            else:
                x0, y0, x1, y1 = 0, 0, w, h
            roi_origin = (x0, y0)
            if chains_mask is not None:
                mask_crop = chains_mask[y0:y1, x0:x1] > 0
            else:
                mask_crop = np.ones((y1 - y0, x1 - x0), dtype=bool)
        x0, y0 = roi_origin
        ch, cw = mask_crop.shape
        g = cv2.cvtColor(bgr[y0:y0 + ch, x0:x0 + cw], cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Mild Gaussian blur cuts independent sensor noise variance by ~5x while preserving chain edges.
        g = cv2.GaussianBlur(g, (3, 3), 0.85)
        ords.append(int(ordinal))
        times.append(float(t))
        crops.append(g)

    n = len(crops)
    if n < 3 or mask_crop is None or not np.any(mask_crop):
        return ChainEnergy(
            times=np.zeros(0), raw_energy=np.zeros(0), energy=np.zeros(0), normalized=np.zeros(0),
            noise_floor=0.0, peak_energy=0.0, peak_time_s=0.0, onset_time_s=None,
            settled=False, settle_time_s=None, settle_duration_s=None, threshold_share=threshold_share,
            stride_frames=1, why="fewer than 3 frames or empty chains region",
        )

    t_arr = np.asarray(times, dtype=float)
    dt_med = float(np.median(np.diff(t_arr)))
    stride = max(1, min(int(stride_frames), max(1, n // 6)))

    pair_t = np.empty(n - stride, dtype=float)
    raw = np.empty(n - stride, dtype=float)
    mad_sigmas = np.empty(n - stride, dtype=float)
    ell_map = disc_ellipses or {}

    for i in range(n - stride):
        j = i + stride
        pair_t[i] = 0.5 * (t_arr[i] + t_arr[j])
        diff = crops[j] - crops[i]
        valid = mask_crop
        e_i = ell_map.get(ords[i])
        e_j = ell_map.get(ords[j])
        if e_i is not None or e_j is not None:
            disc_m = np.zeros_like(mask_crop)
            if e_i is not None:
                disc_m |= _disc_mask_in_roi(mask_crop.shape, roi_origin, e_i, dilate_px=disc_dilate_px)
            if e_j is not None:
                disc_m |= _disc_mask_in_roi(mask_crop.shape, roi_origin, e_j, dilate_px=disc_dilate_px)
            v2 = mask_crop & ~disc_m
            if v2.sum() >= 30:
                valid = v2
        vals = diff[valid]
        # Remove global luma shift between frames i and j (cancels mild flicker / exposure drift).
        med = float(np.median(vals))
        vals0 = vals - med
        raw[i] = float(np.mean(vals0 * vals0))
        # Static-pixel noise sigma from MAD of vals0 (robust as long as moving chains occupy < 50% of ROI).
        mad_sigmas[i] = 1.4826 * float(np.median(np.abs(vals0)))

    # Smooth raw energy BEFORE subtracting noise floor so zero-mean noise cancels symmetrically at the tail.
    win = max(1, int(round(smooth_s / max(dt_med, 1e-6))))
    raw_smooth = _moving_average(raw, win)

    # Estimate static noise floor: use quiet start frames when still, else MAD-derived static-pixel variance.
    mad_var = float(np.median(mad_sigmas) ** 2)
    q_end = min(max(quiet_start_frames, 3), max(3, len(raw) // 5))
    start_med = float(np.median(raw[:q_end]))
    p05 = float(np.percentile(raw_smooth, 5))
    if start_med <= 1.25 * max(mad_var, 1e-3):
        noise_floor = start_med
    elif p05 <= 1.25 * max(mad_var, 1e-3):
        noise_floor = p05
    else:
        noise_floor = mad_var
    noise_floor = max(0.0, noise_floor)

    energy = np.maximum(0.0, raw_smooth - noise_floor)
    peak_idx = int(np.argmax(energy))
    peak_energy = float(energy[peak_idx])
    peak_time = float(pair_t[peak_idx])

    if peak_energy <= max(1e-3, 0.5 * noise_floor):
        return ChainEnergy(
            times=pair_t, raw_energy=raw, energy=energy, normalized=np.zeros_like(energy),
            noise_floor=noise_floor, peak_energy=peak_energy, peak_time_s=peak_time, onset_time_s=None,
            settled=False, settle_time_s=None, settle_duration_s=None, threshold_share=threshold_share,
            stride_frames=stride, why="no clear chain motion above sensor noise floor",
        )

    norm = energy / peak_energy
    # Onset: first time before peak that normalized energy crosses threshold_share.
    above_pre = np.where(norm[:peak_idx + 1] >= threshold_share)[0]
    onset_time = float(pair_t[above_pre[0]]) if len(above_pre) else peak_time

    # Settle time: last time >= peak_idx where normalized energy >= threshold_share (so it STAYS below thereafter).
    post = norm[peak_idx:]
    above_post = np.where(post >= threshold_share)[0]
    last_above = peak_idx + int(above_post[-1]) if len(above_post) else peak_idx

    if last_above >= len(norm) - 1:
        return ChainEnergy(
            times=pair_t, raw_energy=raw, energy=energy, normalized=norm,
            noise_floor=noise_floor, peak_energy=peak_energy, peak_time_s=peak_time, onset_time_s=onset_time,
            settled=False, settle_time_s=None, settle_duration_s=None, threshold_share=threshold_share,
            stride_frames=stride,
            why=f"energy still at {norm[-1] * 100:.1f}% of peak at clip end (threshold {threshold_share * 100:.0f}%)",
        )

    # Sub-frame linear interpolation of the exact crossing between last_above and last_above + 1.
    y0, y1 = float(norm[last_above]), float(norm[last_above + 1])
    t0, t1 = float(pair_t[last_above]), float(pair_t[last_above + 1])
    frac = (y0 - threshold_share) / max(y0 - y1, 1e-9)
    settle_t = t0 + float(np.clip(frac, 0.0, 1.0)) * (t1 - t0)
    remaining_s = float(pair_t[-1] - settle_t)
    if remaining_s < min_hold_s:
        return ChainEnergy(
            times=pair_t, raw_energy=raw, energy=energy, normalized=norm,
            noise_floor=noise_floor, peak_energy=peak_energy, peak_time_s=peak_time, onset_time_s=onset_time,
            settled=False, settle_time_s=None, settle_duration_s=None, threshold_share=threshold_share,
            stride_frames=stride,
            why=f"energy fell below {threshold_share * 100:.0f}% only {remaining_s:.2f} s before clip end "
                f"(need ≥ {min_hold_s:.2f} s hold to confirm settled)",
        )

    return ChainEnergy(
        times=pair_t, raw_energy=raw, energy=energy, normalized=norm,
        noise_floor=noise_floor, peak_energy=peak_energy, peak_time_s=peak_time, onset_time_s=onset_time,
        settled=True, settle_time_s=settle_t, settle_duration_s=settle_t - peak_time,
        threshold_share=threshold_share, stride_frames=stride, why="",
    )


# ---------------------------------------------------------------- outcome detection

def _point_in_roi(xy: tuple[float, float], roi: Sequence[int] | None) -> bool:
    if roi is None:
        return False
    x, y = xy
    return roi[0] <= x <= roi[2] and roi[1] <= y <= roi[3]


def _point_in_3d_box(p: np.ndarray, bbox: tuple[Sequence[float], Sequence[float]] | None) -> bool:
    if bbox is None:
        return False
    lo, hi = np.asarray(bbox[0], float), np.asarray(bbox[1], float)
    return bool(np.all(p >= lo) and np.all(p <= hi))


def determine_outcome(
    frames: Sequence[tuple[int, float, np.ndarray]],
    bg_pre: np.ndarray,
    disc_track=None,
    tray_roi: Sequence[int] | None = None,
    floor_roi: Sequence[int] | None = None,
    tray_bbox_world: tuple[Sequence[float], Sequence[float]] | None = None,
    floor_z_m: float | None = None,
    disc_bgr: np.ndarray | None = None,
    rest_speed_px_s: float = 25.0,
    rest_hold_s: float = 0.25,
    diff_thresh: float = 28.0,
) -> PuttOutcome:
    """Determine where the disc ends ('in_tray', 'on_floor', or 'elsewhere') and when it comes to rest.

    Combines:
      1. Persistent foreground difference between the settled tail frames and the pre-putt static background `bg_pre`
         (works even when the disc sits inside a wire basket tray that partially hides its ellipse), and
      2. The tracked 2D/3D disc positions when visible through to rest.
    """
    if not frames:
        return PuttOutcome("unknown", 0.0, None, None, None, reason="no frames")

    times = np.array([f[1] for f in frames], dtype=float)
    n = len(frames)
    tail_n = max(3, min(15, n // 8))
    tail_imgs = np.stack([f[2].astype(np.float32) for f in frames[-tail_n:]], axis=0)
    end_med = np.median(tail_imgs, axis=0)
    bg_f = bg_pre.astype(np.float32)

    # Persistent foreground blob in the settled end frame compared to empty pre-putt background.
    diff = np.linalg.norm(end_med - bg_f, axis=2)
    fg = diff >= diff_thresh
    if disc_bgr is not None:
        fg &= np.linalg.norm(end_med - np.asarray(disc_bgr, np.float32)[None, None, :], axis=2) < 120.0
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k5)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k5)

    def _roi_blob(roi: Sequence[int] | None) -> tuple[float, tuple[float, float] | None]:
        if roi is None:
            return 0.0, None
        h, w = fg_u8.shape
        x0, y0 = max(0, int(roi[0])), max(0, int(roi[1]))
        x1, y1 = min(w, int(roi[2])), min(h, int(roi[3]))
        sub = fg_u8[y0:y1, x0:x1]
        if sub.size == 0:
            return 0.0, None
        n_l, labels, stats, cents = cv2.connectedComponentsWithStats(sub, connectivity=8)
        if n_l <= 1:
            return 0.0, None
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_i = 1 + int(np.argmax(areas))
        area = float(stats[best_i, cv2.CC_STAT_AREA])
        cx, cy = float(cents[best_i][0] + x0), float(cents[best_i][1] + y0)
        return area, (cx, cy)

    tray_area, tray_xy = _roi_blob(tray_roi)
    floor_area, floor_xy = _roi_blob(floor_roi)
    full_area, full_xy = _roi_blob([0, 0, fg_u8.shape[1], fg_u8.shape[0]])

    # Also check the disc track's final valid positions (if tracked near the end of the clip).
    track_xy = None
    track_world = None
    track_rest_t = None
    if disc_track is not None and getattr(disc_track, "frames", None):
        valid_d = [df for df in disc_track.frames if df.valid and df.ellipse is not None]
        if valid_d:
            last_df = valid_d[-1]
            # Use track endpoint if the disc was still visible near the end of the clip (or stayed at one spot).
            if times[-1] - last_df.time_s <= 0.5:
                track_xy = (float(last_df.ellipse.cx), float(last_df.ellipse.cy))
                if last_df.pose is not None:
                    track_world = last_df.pose.center_world.copy()
            # Estimate rest time from disc track speed dropping below rest_speed_px_s.
            if len(valid_d) >= 4:
                dt_arr = np.diff([d.time_s for d in valid_d])
                xy_arr = np.array([[d.ellipse.cx, d.ellipse.cy] for d in valid_d], dtype=float)
                spd = np.linalg.norm(np.diff(xy_arr, axis=0), axis=1) / np.maximum(dt_arr, 1e-4)
                moving = np.where(spd > rest_speed_px_s)[0]
                if len(moving):
                    idx_stop = int(moving[-1]) + 1
                    if idx_stop < len(valid_d) and (valid_d[-1].time_s - valid_d[idx_stop].time_s) >= rest_hold_s:
                        track_rest_t = float(valid_d[idx_stop].time_s)
                else:
                    track_rest_t = float(valid_d[0].time_s)

    # Classify outcome: prefer 3D check if available, then persistent foreground in tray vs floor vs elsewhere.
    min_disc_area = 150.0
    outcome = "elsewhere"
    confidence = 0.5
    rest_xy: list[float] | None = None
    rest_world: list[float] | None = track_world.tolist() if track_world is not None else None
    reason = ""

    if track_world is not None and tray_bbox_world is not None and _point_in_3d_box(track_world, tray_bbox_world):
        outcome = "in_tray"
        confidence = 0.95
        rest_xy = list(track_xy) if track_xy is not None else None
        reason = "disc 3D rest centre lies inside basket tray bounds"
    elif track_world is not None and floor_z_m is not None and abs(track_world[2] - floor_z_m) <= 0.08:
        outcome = "on_floor"
        confidence = 0.95
        rest_xy = list(track_xy) if track_xy is not None else None
        reason = f"disc 3D rest centre sits on floor plane (z={track_world[2]:.3f} m)"
    elif tray_area >= min_disc_area and tray_area >= 1.2 * floor_area:
        outcome = "in_tray"
        confidence = float(np.clip(min(1.0, tray_area / 600.0), 0.6, 0.95))
        rest_xy = list(tray_xy) if tray_xy is not None else None
        reason = f"persistent disc silhouette ({tray_area:.0f} px²) resting in tray region"
    elif floor_area >= min_disc_area and floor_area > tray_area:
        outcome = "on_floor"
        confidence = float(np.clip(min(1.0, floor_area / 600.0), 0.6, 0.95))
        rest_xy = list(floor_xy) if floor_xy is not None else None
        reason = f"persistent disc silhouette ({floor_area:.0f} px²) resting in floor region"
    elif track_xy is not None and _point_in_roi(track_xy, tray_roi):
        outcome = "in_tray"
        confidence = 0.85
        rest_xy = list(track_xy)
        reason = "tracked disc ends inside tray ROI"
    elif track_xy is not None and _point_in_roi(track_xy, floor_roi):
        outcome = "on_floor"
        confidence = 0.85
        rest_xy = list(track_xy)
        reason = "tracked disc ends inside floor ROI"
    elif full_area >= min_disc_area and full_xy is not None:
        outcome = "elsewhere"
        confidence = 0.75
        rest_xy = list(full_xy)
        reason = f"persistent disc silhouette ({full_area:.0f} px²) outside tray and floor ROIs"
    else:
        outcome = "elsewhere"
        confidence = 0.65
        reason = "no persistent disc silhouette found in tray or floor regions (left frame)"

    # Estimate rest time directly around the resting blob if track_rest_t wasn't available.
    rest_time_s = track_rest_t
    if rest_time_s is None and rest_xy is not None and n >= 6:
        rx, ry = int(round(rest_xy[0])), int(round(rest_xy[1]))
        h, w = fg_u8.shape
        r_box = 70
        x0, x1 = max(0, rx - r_box), min(w, rx + r_box)
        y0, y1 = max(0, ry - r_box), min(h, ry + r_box)
        end_patch = end_med[y0:y1, x0:x1]
        # Measure how close each frame's patch is to the final settled patch (when it arrives & stops changing).
        d_to_end = np.array([
            float(np.mean(np.linalg.norm(f[2][y0:y1, x0:x1].astype(np.float32) - end_patch, axis=2)))
            for f in frames
        ], dtype=float)
        tail_noise = float(np.median(d_to_end[-tail_n:]))
        thresh = max(tail_noise * 2.0 + 3.0, 8.0)
        not_settled = np.where(d_to_end > thresh)[0]
        if len(not_settled) and not_settled[-1] + 1 < n:
            cand_t = float(times[int(not_settled[-1]) + 1])
            if times[-1] - cand_t >= rest_hold_s:
                rest_time_s = cand_t

    return PuttOutcome(
        outcome=outcome,
        confidence=confidence,
        rest_time_s=rest_time_s,
        rest_xy=rest_xy,
        rest_world_m=rest_world,
        evidence=dict(
            tray_blob_area_px=round(tray_area, 1),
            floor_blob_area_px=round(floor_area, 1),
            full_blob_area_px=round(full_area, 1),
        ),
        reason=reason,
    )
