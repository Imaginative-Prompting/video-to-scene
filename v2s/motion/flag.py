"""Sub-pixel tape flag tracking and damped-pendulum swing analysis for Slo-mo clips.

The tape flag is a bright high-chroma strip wrapped around one chain link. Tracking works in two steps:
  1. Seed a colour model (BGR + CIE Lab + reference integrated alpha weight) either from one explicit pixel pick
     (e.g. tools/picks.py) or from a colour prior ("orange", "lime", "yellow", "pink", "green", "blue", "cyan", "red",
     or "auto").
  2. Per frame, compute a linear colour-unmixing alpha matte against the local surround, gated by perpendicular colour
     residual so unrelated hues (a coloured disc, bright background) are rejected while sub-pixel edges and
     motion-blurred streaks remain strictly linear. Because the integral of alpha is conserved under motion blur and
     drops sharply under occlusion, occlusions (the disc or other chains passing in front) are reported as explicit
     gaps and never filled silently.

After the disc stops interacting with the chains, `fit_damped_swing` fits a damped sinusoid to the valid (unoccluded)
samples using a Lomb-Scargle frequency initialization followed by nonlinear least squares, returning period, decay
time to one third (ln(3)/gamma), and 1-sigma uncertainties from the Jacobian.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lombscargle

# OpenCV HSV ranges: H in [0, 180), S in [0, 255], V in [0, 255]. Each colour is a list of (h_lo, h_hi, s_min, v_min).
COLOUR_PRIORS: dict[str, list[tuple[int, int, int, int]]] = {
    "orange": [(4, 24, 110, 80)],
    "yellow": [(20, 40, 110, 100)],
    "lime": [(30, 62, 100, 80)],
    "green": [(38, 86, 85, 60)],
    "cyan": [(82, 108, 95, 80)],
    "blue": [(98, 134, 95, 60)],
    "pink": [(140, 174, 85, 80)],
    "magenta": [(136, 172, 90, 70)],
    "red": [(0, 10, 110, 70), (168, 180, 110, 70)],
}


@dataclass
class FlagModel:
    """Colour and size model of the tape flag, learned from the seed frame."""
    flag_bgr: np.ndarray          # float32 (3,)
    flag_lab: np.ndarray          # float32 (3,) in OpenCV Lab [0..255]
    bg_bgr: np.ndarray            # float32 (3,) initial local surround
    lab_sigma: np.ndarray         # float32 (3,) per-channel tolerance (L relaxed, a/b tight)
    ref_weight: float             # integrated linear alpha of the unoccluded flag
    ref_area: float               # pixel area of the unoccluded core mask
    ref_radius: float             # sqrt(ref_area / pi)
    seed_xy: tuple[float, float]
    seed_frame: int = 0
    color_name: str = "pick"


@dataclass
class FlagFrame:
    ordinal: int
    time_s: float
    valid: bool
    x: float | None
    y: float | None
    confidence: float
    visibility: float
    area_px: float
    reason: str = ""


@dataclass
class FlagTrack:
    frames: list[FlagFrame]
    gaps: list[dict]
    model: FlagModel | None
    fps_hz: float | None = None

    @property
    def times(self) -> np.ndarray:
        return np.array([f.time_s for f in self.frames], dtype=float)

    @property
    def xy(self) -> np.ndarray:
        out = np.full((len(self.frames), 2), np.nan, dtype=float)
        for i, f in enumerate(self.frames):
            if f.valid and f.x is not None and f.y is not None:
                out[i, 0] = f.x
                out[i, 1] = f.y
        return out

    @property
    def valid(self) -> np.ndarray:
        return np.array([f.valid for f in self.frames], dtype=bool)

    @property
    def confidence(self) -> np.ndarray:
        return np.array([f.confidence for f in self.frames], dtype=float)

    def to_dict(self) -> dict:
        n_valid = int(sum(f.valid for f in self.frames))
        return dict(
            n_frames=len(self.frames),
            n_valid=n_valid,
            valid_share=round(n_valid / max(len(self.frames), 1), 4),
            n_gaps=len(self.gaps),
            gaps=self.gaps,
            seed=None if self.model is None else dict(
                frame=self.model.seed_frame,
                xy=[round(float(self.model.seed_xy[0]), 2), round(float(self.model.seed_xy[1]), 2)],
                color_name=self.model.color_name,
                flag_bgr=[round(float(v), 1) for v in self.model.flag_bgr],
                ref_area_px=round(float(self.model.ref_area), 1),
                ref_weight=round(float(self.model.ref_weight), 1),
            ),
            frames=[
                dict(
                    ordinal=f.ordinal,
                    time_s=round(float(f.time_s), 6),
                    valid=f.valid,
                    x=None if f.x is None else round(float(f.x), 3),
                    y=None if f.y is None else round(float(f.y), 3),
                    confidence=round(float(f.confidence), 3),
                    visibility=round(float(f.visibility), 3),
                    area_px=round(float(f.area_px), 1),
                    reason=f.reason,
                )
                for f in self.frames
            ],
        )


@dataclass
class SwingFit:
    ok: bool
    t_start_s: float
    t_end_s: float
    n_samples: int
    n_cycles: float
    period_s: float | None
    period_sigma_s: float | None
    frequency_hz: float | None
    decay_third_s: float | None        # time for envelope to fall to 1/3: ln(3) / gamma
    decay_third_sigma_s: float | None
    gamma_per_s: float | None
    amplitude_px: float | None
    phase_rad: float | None
    offset_px: float | None
    axis_unit: list[float]
    fit_rms_px: float | None
    r_squared: float | None
    why: str = ""
    fit_times: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    fit_values: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    observed_values: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    def to_dict(self) -> dict:
        def _r(v, nd=5):
            return None if v is None or not np.isfinite(v) else round(float(v), nd)

        return dict(
            ok=self.ok,
            why=self.why,
            t_start_s=_r(self.t_start_s, 5),
            t_end_s=_r(self.t_end_s, 5),
            n_samples=self.n_samples,
            n_cycles=_r(self.n_cycles, 3),
            period_s=_r(self.period_s, 5),
            period_sigma_s=_r(self.period_sigma_s, 5),
            frequency_hz=_r(self.frequency_hz, 5),
            decay_third_s=_r(self.decay_third_s, 5),
            decay_third_sigma_s=_r(self.decay_third_sigma_s, 5),
            gamma_per_s=_r(self.gamma_per_s, 5),
            amplitude_px=_r(self.amplitude_px, 3),
            phase_rad=_r(self.phase_rad, 4),
            offset_px=_r(self.offset_px, 3),
            axis_unit=[round(float(v), 5) for v in self.axis_unit],
            fit_rms_px=_r(self.fit_rms_px, 4),
            r_squared=_r(self.r_squared, 5),
        )


# ---------------------------------------------------------------- colour seeding & detection

def _colour_mask(bgr: np.ndarray, color: str) -> np.ndarray:
    """Binary uint8 mask (0/255) for a named tape colour or 'auto' (any bright high-chroma tape)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    key = color.lower().strip()
    if key == "auto":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
        mask = (hsv[..., 1] >= 120) & (hsv[..., 2] >= 80) & (chroma >= 32.0)
        return (mask.astype(np.uint8) * 255)
    if key not in COLOUR_PRIORS:
        raise ValueError(f"unknown flag colour {color!r}; choose from {sorted(COLOUR_PRIORS)} or 'auto'")
    out = np.zeros(bgr.shape[:2], dtype=np.uint8)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    for h_lo, h_hi, s_min, v_min in COLOUR_PRIORS[key]:
        m = (h >= h_lo) & (h <= h_hi) & (s >= s_min) & (v >= v_min)
        out[m] = 255
    return out


def _annulus_background(bgr_f: np.ndarray, cx: float, cy: float, r_in: float, r_out: float,
                        exclude: np.ndarray | None = None) -> np.ndarray:
    """Median BGR colour in the ring [r_in, r_out] around (cx, cy), excluding flag pixels."""
    h, w = bgr_f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - cx, yy - cy)
    ring = (d >= r_in) & (d <= r_out)
    if exclude is not None:
        ring &= ~exclude
    if ring.sum() < 12:
        ring = np.ones((h, w), dtype=bool)
        if exclude is not None and (~exclude).sum() >= 12:
            ring &= ~exclude
    return np.median(bgr_f[ring], axis=0).astype(np.float32)


def _linear_alpha_centroid(bgr_f: np.ndarray, flag_bgr: np.ndarray, bg_bgr: np.ndarray,
                           mask: np.ndarray, perp_ratio: float = 0.35,
                           alpha_floor: float = 0.10) -> tuple[float, float, float, float, float]:
    """Sub-pixel centroid via linear colour unmixing inside `mask`.

    Returns (cx, cy, total_alpha, mean_perp_ratio, peak_alpha).
    For anti-aliased edges and linear motion blur I = alpha * flag_bgr + (1 - alpha) * bg_bgr,
    alpha is strictly linear in pixel coverage, so the alpha-weighted centroid is unbiased and
    total_alpha is conserved under motion blur while dropping linearly under occlusion.
    """
    d_vec = (flag_bgr - bg_bgr).astype(np.float32)
    d_norm2 = float(d_vec @ d_vec)
    d_norm = float(np.sqrt(max(d_norm2, 1e-6)))
    if d_norm < 12.0:
        return np.nan, np.nan, 0.0, 1.0, 0.0

    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.nan, np.nan, 0.0, 1.0, 0.0

    diff = bgr_f[ys, xs] - bg_bgr[None, :]
    alpha = (diff @ d_vec) / d_norm2
    alpha_c = np.clip(alpha, 0.0, 1.25)
    proj = np.clip(alpha, 0.0, 1.0)[:, None] * d_vec[None, :]
    perp = np.linalg.norm(diff - proj, axis=1)
    perp_max = max(32.0, perp_ratio * d_norm)
    ok = (alpha > 0.03) & (perp <= perp_max)
    if not np.any(ok):
        return np.nan, np.nan, 0.0, 1.0, 0.0

    a_ok = alpha_c[ok]
    peak_a = float(np.percentile(a_ok, 95)) if len(a_ok) >= 4 else float(a_ok.max())
    # If motion blur spreads the flag so peak alpha < 0.5, scale floor proportionally to preserve symmetry.
    floor = min(alpha_floor, 0.15 * max(peak_a, 0.05))
    w = np.clip((a_ok - floor) / max(1.0 - floor, 1e-3), 0.0, 1.25)
    wsum = float(w.sum())
    if wsum <= 1e-6:
        return np.nan, np.nan, 0.0, 1.0, peak_a

    xs_ok = xs[ok].astype(np.float64)
    ys_ok = ys[ok].astype(np.float64)
    cx = float((w * xs_ok).sum() / wsum)
    cy = float((w * ys_ok).sum() / wsum)
    # Total integrated alpha (above a tiny noise floor so background pixels in the dilation ring don't add bias).
    total_alpha = float(np.clip(alpha[ok] - 0.04, 0.0, 1.15).sum())
    mean_perp = float((w * (perp[ok] / d_norm)).sum() / wsum)
    return cx, cy, total_alpha, mean_perp, peak_a


def detect_flag_in_frame(bgr: np.ndarray, color: str = "auto", roi: Sequence[int] | None = None,
                         min_area_px: int = 12, max_area_px: int = 8000) -> dict:
    """Find the most tape-flag-like bright compact blob in one BGR frame.

    Returns dict with found (bool), xy, area_px, score, flag_bgr, bg_bgr, contrast.
    """
    h, w = bgr.shape[:2]
    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return dict(found=False, reason="empty ROI")

    mask = _colour_mask(crop, color)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels <= 1:
        return dict(found=False, reason=f"no pixels matched colour {color!r}")

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    crop_f = crop.astype(np.float32)
    ch, cw = crop.shape[:2]

    best = None
    for idx in range(1, n_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px or area > max_area_px:
            continue
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        if aspect > 6.0:
            continue
        fill = area / max(bw * bh, 1)
        if fill < 0.25:
            continue
        comp = labels == idx
        cx_l, cy_l = float(centroids[idx][0]), float(centroids[idx][1])
        r_est = float(np.sqrt(area / np.pi))
        pad = int(max(12, round(4.0 * r_est)))
        xa, xb = max(0, int(cx_l) - pad), min(cw, int(cx_l) + pad + 1)
        ya, yb = max(0, int(cy_l) - pad), min(ch, int(cy_l) + pad + 1)
        patch = crop_f[ya:yb, xa:xb]
        comp_p = comp[ya:yb, xa:xb]
        flag_bgr = np.median(patch[comp_p], axis=0).astype(np.float32)
        bg_bgr = _annulus_background(patch, cx_l - xa, cy_l - ya, max(r_est * 1.8, 3.0), max(r_est * 3.8, 10.0),
                                     exclude=comp_p)
        contrast = float(np.linalg.norm(flag_bgr - bg_bgr))
        if contrast < 35.0:
            continue
        mean_chroma = float(np.median(chroma[comp]))
        # Prefer compact, high-chroma, high-contrast blobs in the tape-flag size range (~20..1500 px^2).
        size_factor = min(1.0, area / 40.0) * (1.0 / (1.0 + max(0.0, area - 1500.0) / 1500.0))
        compact = min(1.0, fill / 0.6) * min(1.0, 2.5 / max(aspect, 1.0))
        score = contrast * mean_chroma * size_factor * compact
        if best is None or score > best[0]:
            best = (score, idx, area, cx_l, cy_l, flag_bgr, bg_bgr, contrast, mean_chroma, r_est)

    if best is None:
        return dict(found=False, reason=f"no compact bright blob matched colour {color!r}")

    score, idx, area, cx_l, cy_l, flag_bgr, bg_bgr, contrast, mean_chroma, r_est = best
    # Sub-pixel refinement on a dilated local mask around the winning component.
    pad = int(max(14, round(3.5 * r_est)))
    xa, xb = max(0, int(cx_l) - pad), min(cw, int(cx_l) + pad + 1)
    ya, yb = max(0, int(cy_l) - pad), min(ch, int(cy_l) + pad + 1)
    comp_p = (labels[ya:yb, xa:xb] == idx).astype(np.uint8)
    dil = cv2.dilate(comp_p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    rx, ry, total_alpha, _, _ = _linear_alpha_centroid(crop_f[ya:yb, xa:xb], flag_bgr, bg_bgr, dil)
    if np.isfinite(rx) and np.isfinite(ry):
        fx, fy = x0 + xa + rx, y0 + ya + ry
    else:
        fx, fy = x0 + cx_l, y0 + cy_l
        total_alpha = float(area)
    return dict(
        found=True,
        xy=(float(fx), float(fy)),
        area_px=float(area),
        total_alpha=float(total_alpha),
        score=float(score),
        contrast=float(contrast),
        chroma=float(mean_chroma),
        flag_bgr=flag_bgr,
        bg_bgr=bg_bgr,
    )


def seed_flag_from_pick(bgr: np.ndarray, x: float, y: float, seed_frame: int = 0,
                        radius: int = 35, color_name: str = "pick") -> FlagModel:
    """Build a FlagModel from a user/agent pixel pick (x, y) on `bgr`."""
    h, w = bgr.shape[:2]
    r = int(max(15, radius))
    xa, xb = max(0, int(round(x)) - r), min(w, int(round(x)) + r + 1)
    ya, yb = max(0, int(round(y)) - r), min(h, int(round(y)) + r + 1)
    patch = bgr[ya:yb, xa:xb]
    patch_f = patch.astype(np.float32)
    patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    px, py = x - xa, y - ya

    # Sample core colour in a small 5x5 patch around the pick, and background in outer ring.
    yy, xx = np.mgrid[0:patch.shape[0], 0:patch.shape[1]]
    dist = np.hypot(xx - px, yy - py)
    core = dist <= 3.0
    if not np.any(core):
        core[int(np.clip(round(py), 0, patch.shape[0] - 1)), int(np.clip(round(px), 0, patch.shape[1] - 1))] = True
    seed_bgr = np.median(patch_f[core], axis=0).astype(np.float32)
    seed_lab = np.median(patch_lab[core], axis=0).astype(np.float32)

    # Segment pixels in the patch that share the seed's chromaticity (or RGB proximity) and contain the pick.
    d_ab = np.hypot(patch_lab[..., 1] - seed_lab[1], patch_lab[..., 2] - seed_lab[2])
    d_bgr = np.linalg.norm(patch_f - seed_bgr[None, None, :], axis=2)
    seg = ((d_ab < 22.0) & (d_bgr < 75.0)) | (d_bgr < 40.0)
    n_labels, labels = cv2.connectedComponents(seg.astype(np.uint8))
    iy = int(np.clip(round(py), 0, patch.shape[0] - 1))
    ix = int(np.clip(round(px), 0, patch.shape[1] - 1))
    lbl = int(labels[iy, ix])
    if lbl > 0:
        comp = labels == lbl
    else:
        comp = dist <= 4.0

    # Refine flag colour from the interior of the component (eroded if large enough to avoid mixed boundary pixels).
    if comp.sum() > 25:
        eroded = cv2.erode(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        core_mask = eroded if eroded.sum() >= 6 else comp
    else:
        core_mask = comp

    flag_bgr = np.median(patch_f[core_mask], axis=0).astype(np.float32)
    flag_lab = np.median(patch_lab[core_mask], axis=0).astype(np.float32)
    lab_std = np.std(patch_lab[core_mask], axis=0).astype(np.float32)
    lab_sigma = np.maximum(lab_std * 2.5, np.array([28.0, 14.0, 14.0], dtype=np.float32))

    area = float(comp.sum())
    r_est = float(max(2.0, np.sqrt(area / np.pi)))
    bg_bgr = _annulus_background(patch_f, px, py, max(r_est * 1.8, 4.0), max(r_est * 3.8, r - 1), exclude=comp)
    dil = cv2.dilate(comp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    rx, ry, total_alpha, _, _ = _linear_alpha_centroid(patch_f, flag_bgr, bg_bgr, dil)
    if not (np.isfinite(rx) and np.isfinite(ry)) or total_alpha < 3.0:
        rx, ry = px, py
        total_alpha = max(area, 4.0)

    return FlagModel(
        flag_bgr=flag_bgr,
        flag_lab=flag_lab,
        bg_bgr=bg_bgr,
        lab_sigma=lab_sigma,
        ref_weight=float(total_alpha),
        ref_area=float(area),
        ref_radius=r_est,
        seed_xy=(float(xa + rx), float(ya + ry)),
        seed_frame=int(seed_frame),
        color_name=color_name,
    )


def seed_flag_from_color(bgr: np.ndarray, color: str = "auto", roi: Sequence[int] | None = None,
                         seed_frame: int = 0) -> FlagModel | None:
    """Detect the flag by colour on one frame and build a locked FlagModel from it."""
    det = detect_flag_in_frame(bgr, color=color, roi=roi)
    if not det.get("found"):
        return None
    x, y = det["xy"]
    rad = int(max(25, round(4.0 * np.sqrt(det["area_px"] / np.pi))))
    return seed_flag_from_pick(bgr, x, y, seed_frame=seed_frame, radius=rad, color_name=color)


# ---------------------------------------------------------------- per-frame tracking

def locate_flag(bgr: np.ndarray, model: FlagModel, predict_xy: tuple[float, float] | None = None,
                search_radius: float = 60.0, roi: Sequence[int] | None = None,
                min_visibility: float = 0.55, max_visibility: float = 2.4) -> dict:
    """Locate the flag sub-pixel in one BGR frame using `model`.

    Returns dict(valid, x, y, confidence, visibility, area_px, reason).
    Never invents a position on occlusion: returns valid=False with reason="occluded" or "not_found".
    """
    h, w = bgr.shape[:2]
    if predict_xy is not None:
        px, py = float(predict_xy[0]), float(predict_xy[1])
        sr = int(max(20, round(search_radius)))
        xa, xb = max(0, int(round(px)) - sr), min(w, int(round(px)) + sr + 1)
        ya, yb = max(0, int(round(py)) - sr), min(h, int(round(py)) + sr + 1)
    elif roi is not None:
        xa, ya, xb, yb = [int(v) for v in roi]
        xa, ya = max(0, xa), max(0, ya)
        xb, yb = min(w, xb), min(h, yb)
        px, py = 0.5 * (xa + xb), 0.5 * (ya + yb)
    else:
        xa, ya, xb, yb = 0, 0, w, h
        px, py = 0.5 * w, 0.5 * h

    patch = bgr[ya:yb, xa:xb]
    if patch.size == 0:
        return dict(valid=False, x=None, y=None, confidence=0.0, visibility=0.0, area_px=0.0, reason="out_of_frame")

    patch_f = patch.astype(np.float32)
    patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Candidate mask: union of (a) Lab colour match (illumination-tolerant) and (b) linear-unmixing match
    # (catches fast motion-blurred frames where peak colour is diluted toward the background).
    sig = model.lab_sigma
    d_lab = np.sqrt(
        ((patch_lab[..., 0] - model.flag_lab[0]) / (2.5 * sig[0])) ** 2
        + ((patch_lab[..., 1] - model.flag_lab[1]) / (1.4 * sig[1])) ** 2
        + ((patch_lab[..., 2] - model.flag_lab[2]) / (1.4 * sig[2])) ** 2
    )
    lab_match = d_lab < 2.2

    # Estimate patch background as median of non-Lab-matching pixels.
    non_flag = ~lab_match
    bg_est = np.median(patch_f[non_flag], axis=0).astype(np.float32) if non_flag.sum() >= 20 else model.bg_bgr
    d_vec = model.flag_bgr - bg_est
    d_norm2 = float(d_vec @ d_vec)
    d_norm = float(np.sqrt(max(d_norm2, 1e-6)))
    if d_norm < 15.0:
        d_vec = model.flag_bgr - model.bg_bgr
        d_norm2 = float(d_vec @ d_vec)
        d_norm = float(np.sqrt(max(d_norm2, 1e-6)))
        bg_est = model.bg_bgr

    diff = patch_f - bg_est[None, None, :]
    alpha_map = (diff @ d_vec) / max(d_norm2, 1e-6)
    proj = np.clip(alpha_map, 0.0, 1.0)[..., None] * d_vec[None, None, :]
    perp_map = np.linalg.norm(diff - proj, axis=2)
    blur_match = (alpha_map >= 0.22) & (alpha_map <= 1.35) & (perp_map <= max(28.0, 0.30 * d_norm))

    cand_mask = (lab_match | blur_match).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
    if n_labels <= 1:
        return dict(valid=False, x=None, y=None, confidence=0.0, visibility=0.0, area_px=0.0, reason="occluded")

    # Score candidate connected components by proximity to prediction and integrated alpha similarity to ref_weight.
    best_comp = None
    plx, ply = px - xa, py - ya
    for idx in range(1, n_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        comp = labels == idx
        w_sum = float(np.clip(alpha_map[comp], 0.0, 1.2).sum())
        if w_sum < 2.0:
            continue
        cx_l, cy_l = float(centroids[idx][0]), float(centroids[idx][1])
        dist = float(np.hypot(cx_l - plx, cy_l - ply)) if predict_xy is not None else 0.0
        vis = w_sum / max(model.ref_weight, 1e-6)
        # Prefer blobs with integrated alpha near ref_weight and close to prediction.
        vis_pen = abs(np.log(max(vis, 1e-3)))
        prox = np.exp(-0.5 * (dist / max(search_radius * 0.45, 10.0)) ** 2) if predict_xy is not None else 1.0
        score = prox * np.exp(-0.8 * vis_pen) * min(1.0, vis / 0.5)
        if best_comp is None or score > best_comp[0]:
            best_comp = (score, idx, area, cx_l, cy_l)

    if best_comp is None:
        return dict(valid=False, x=None, y=None, confidence=0.0, visibility=0.0, area_px=0.0, reason="occluded")

    _, idx, area, cx_l, cy_l = best_comp
    comp = labels == idx

    # Local annulus background right around this candidate component for unbiased unmixing.
    bw = int(stats[idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
    r_local = max(model.ref_radius, 0.5 * max(bw, bh))
    dil = cv2.dilate(comp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    bg_local = _annulus_background(patch_f, cx_l, cy_l, max(r_local * 1.4, 4.0), max(r_local * 3.0, 14.0),
                                   exclude=dil)
    if np.linalg.norm(model.flag_bgr - bg_local) < 20.0:
        bg_local = bg_est

    rx, ry, total_alpha, mean_perp, peak_a = _linear_alpha_centroid(patch_f, model.flag_bgr, bg_local, dil)
    visibility = total_alpha / max(model.ref_weight, 1e-6)

    if not (np.isfinite(rx) and np.isfinite(ry)):
        return dict(valid=False, x=None, y=None, confidence=0.0, visibility=float(visibility),
                    area_px=float(area), reason="occluded")
    if visibility < min_visibility:
        return dict(valid=False, x=None, y=None, confidence=0.0, visibility=float(visibility),
                    area_px=float(area), reason="occluded")
    if visibility > max_visibility:
        return dict(valid=False, x=None, y=None, confidence=0.0, visibility=float(visibility),
                    area_px=float(area), reason="merged")

    purity = float(np.clip(1.0 - mean_perp, 0.0, 1.0))
    vis_conf = float(np.clip(min(visibility / 0.85, 1.8 / max(visibility, 1e-3)), 0.0, 1.0))
    conf = float(np.clip(purity * vis_conf, 0.0, 1.0))
    return dict(
        valid=True,
        x=float(xa + rx),
        y=float(ya + ry),
        confidence=conf,
        visibility=float(visibility),
        area_px=float(area),
        reason="",
    )


def _summarize_gaps(frames: list[FlagFrame]) -> list[dict]:
    gaps = []
    start = None
    reasons: set[str] = set()
    for i, f in enumerate(frames):
        if not f.valid:
            if start is None:
                start = i
                reasons = {f.reason or "missing"}
            else:
                reasons.add(f.reason or "missing")
        elif start is not None:
            t0 = frames[start].time_s
            t1 = frames[i - 1].time_s
            gaps.append(dict(
                start_ordinal=frames[start].ordinal,
                end_ordinal=frames[i - 1].ordinal,
                n_frames=i - start,
                start_time_s=round(float(t0), 6),
                end_time_s=round(float(t1), 6),
                duration_s=round(float(max(0.0, frames[i].time_s - t0)), 6),
                reasons=sorted(reasons),
            ))
            start = None
    if start is not None:
        t0 = frames[start].time_s
        t1 = frames[-1].time_s
        gaps.append(dict(
            start_ordinal=frames[start].ordinal,
            end_ordinal=frames[-1].ordinal,
            n_frames=len(frames) - start,
            start_time_s=round(float(t0), 6),
            end_time_s=round(float(t1), 6),
            duration_s=round(float(max(0.0, t1 - t0)), 6),
            reasons=sorted(reasons),
        ))
    return gaps


def _parse_pick(pick) -> tuple[int, float, float] | None:
    """Accept {'frame': i, 'xy': [x, y]} OR tools/picks.py format {'0': [[x, y]]}."""
    if pick is None:
        return None
    if isinstance(pick, dict) and "xy" in pick:
        return int(pick.get("frame", 0)), float(pick["xy"][0]), float(pick["xy"][1])
    if isinstance(pick, dict):
        # tools/picks.py writes {ordinal_str: [[x, y]]} or {name: {ordinal_str: [[x, y]]}}
        first_k = next(iter(pick))
        val = pick[first_k]
        if isinstance(val, dict):
            first_k = next(iter(val))
            val = val[first_k]
        if isinstance(val, list) and val and isinstance(val[0], (list, tuple)):
            return int(first_k), float(val[0][0]), float(val[0][1])
    raise ValueError(f"unrecognised flag pick format: {pick!r}")


def track_flag(frames: Iterable[tuple[int, float, np.ndarray]], color: str = "auto",
               pick=None, roi: Sequence[int] | None = None,
               base_search_radius: float = 50.0, max_search_radius: float = 220.0,
               min_visibility: float = 0.60, max_step_px: float = 80.0) -> FlagTrack:
    """Track the bright tape flag across frames `(ordinal, time_s, bgr)`.

    If `pick` is given (either `{'frame': n, 'xy': [x, y]}` or `tools/picks.py` format), seeds the colour model on
    that frame; if `pick` refers to a frame > 0, frames before the seed are tracked backwards from the seed.
    Otherwise, seeds automatically by colour on the first frame where the flag is clearly found.
    Occlusions are recorded as invalid frames and summarized in `track.gaps` (never interpolated).
    """
    parsed_pick = _parse_pick(pick)
    model: FlagModel | None = None
    buffered_before: list[tuple[int, float, np.ndarray]] = []
    results: list[FlagFrame] = []

    last_xy: tuple[float, float] | None = None
    last_v: tuple[float, float] = (0.0, 0.0)
    last_t: float | None = None
    missed = 0
    times_seen: list[float] = []

    def _step(ordinal: int, t: float, bgr: np.ndarray) -> FlagFrame:
        nonlocal last_xy, last_v, last_t, missed
        assert model is not None
        if last_xy is not None and last_t is not None:
            dt = max(abs(t - last_t), 1e-4)
            # Damped constant-velocity prediction (velocity decays across multi-frame gaps).
            damp = 0.85 ** missed
            pred = (last_xy[0] + last_v[0] * dt * damp, last_xy[1] + last_v[1] * dt * damp)
            sr = min(max_search_radius, base_search_radius + 14.0 * missed)
            res = locate_flag(bgr, model, predict_xy=pred, search_radius=sr, roi=roi, min_visibility=min_visibility)
            if not res["valid"] and missed >= 4:
                # Re-acquire across the wider ROI (or full frame) after a long occlusion.
                reacq = locate_flag(bgr, model, predict_xy=None, roi=roi, min_visibility=min_visibility)
                if reacq["valid"]:
                    res = reacq
        else:
            res = locate_flag(bgr, model, predict_xy=model.seed_xy, search_radius=base_search_radius,
                              roi=roi, min_visibility=min_visibility)

        # Reject impossible single-frame teleportation jumps while tracking continuously.
        if res["valid"] and last_xy is not None and missed == 0:
            jump = float(np.hypot(res["x"] - last_xy[0], res["y"] - last_xy[1]))
            if jump > max_step_px:
                res = dict(valid=False, x=None, y=None, confidence=0.0,
                           visibility=res["visibility"], area_px=res["area_px"], reason="jump_rejected")

        if res["valid"]:
            nx, ny = float(res["x"]), float(res["y"])
            if last_xy is not None and last_t is not None and missed <= 2:
                dt = t - last_t
                if abs(dt) > 1e-6:
                    vx, vy = (nx - last_xy[0]) / dt, (ny - last_xy[1]) / dt
                    # Exponentially smoothed velocity for prediction only (never alters measured position).
                    last_v = (0.5 * last_v[0] + 0.5 * vx, 0.5 * last_v[1] + 0.5 * vy)
            else:
                last_v = (0.0, 0.0)
            last_xy = (nx, ny)
            last_t = t
            missed = 0
        else:
            missed += 1

        return FlagFrame(
            ordinal=int(ordinal),
            time_s=float(t),
            valid=bool(res["valid"]),
            x=res["x"],
            y=res["y"],
            confidence=float(res["confidence"]),
            visibility=float(res["visibility"]),
            area_px=float(res["area_px"]),
            reason=str(res["reason"]),
        )

    for ordinal, t, bgr in frames:
        times_seen.append(float(t))
        if model is None:
            if parsed_pick is not None:
                seed_ord, sx, sy = parsed_pick
                if ordinal < seed_ord:
                    buffered_before.append((int(ordinal), float(t), bgr.copy()))
                    continue
                if ordinal == seed_ord:
                    model = seed_flag_from_pick(bgr, sx, sy, seed_frame=seed_ord)
                    last_xy, last_t = model.seed_xy, float(t)
                    # Back-track buffered frames before the seed frame.
                    back_res = []
                    for bo, bt, bbgr in reversed(buffered_before):
                        back_res.append(_step(bo, bt, bbgr))
                    results.extend(reversed(back_res))
                    buffered_before.clear()
                    # Reset state to seed frame for forward tracking.
                    last_xy, last_v, last_t, missed = model.seed_xy, (0.0, 0.0), float(t), 0
                    results.append(_step(ordinal, t, bgr))
                    continue
            else:
                model = seed_flag_from_color(bgr, color=color, roi=roi, seed_frame=int(ordinal))
                if model is None:
                    results.append(FlagFrame(int(ordinal), float(t), False, None, None, 0.0, 0.0, 0.0, "not_found"))
                    continue
                last_xy, last_v, last_t, missed = model.seed_xy, (0.0, 0.0), float(t), 0
                results.append(_step(ordinal, t, bgr))
                continue
        results.append(_step(ordinal, t, bgr))

    # If the pick frame was never reached, report all buffered frames as missing.
    if buffered_before:
        for bo, bt, _ in buffered_before:
            results.append(FlagFrame(bo, bt, False, None, None, 0.0, 0.0, 0.0, "seed_frame_missing"))

    # Guard against partial occlusion right on the 1-frame boundary of a gap: if visibility dipped below 0.72
    # immediately adjacent to an occluded gap, mark it occluded so half-covered frames don't bias the track.
    n = len(results)
    to_mask = []
    for i, f in enumerate(results):
        if f.valid and f.visibility < 0.72:
            left_gap = i > 0 and not results[i - 1].valid
            right_gap = i + 1 < n and not results[i + 1].valid
            if left_gap or right_gap:
                to_mask.append(i)
    for i in to_mask:
        f = results[i]
        results[i] = FlagFrame(f.ordinal, f.time_s, False, None, None, 0.0, f.visibility, f.area_px, "partial_occlusion")

    fps_hz = None
    if len(times_seen) >= 2:
        dt_med = float(np.median(np.diff(times_seen)))
        if dt_med > 0:
            fps_hz = 1.0 / dt_med

    return FlagTrack(frames=results, gaps=_summarize_gaps(results), model=model, fps_hz=fps_hz)


# ---------------------------------------------------------------- damped-sinusoid swing fit

def _principal_swing_signal(xy: np.ndarray, axis: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Project 2D positions (N, 2) onto the dominant swing axis (or explicit unit axis)."""
    if axis is not None:
        u = np.asarray(axis, dtype=float)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        return xy @ u, u
    centered = xy - np.median(xy, axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    u = vt[0]
    if u[0] < 0:
        u = -u
    return xy @ u, u


def _auto_swing_start(t: np.ndarray, s: np.ndarray) -> float:
    """Heuristic start of clean free swing when caller doesn't pass t_start_s: after the largest peak."""
    s0 = s - np.median(s)
    idx_peak = int(np.argmax(np.abs(s0)))
    # Step slightly past the peak if there is still plenty of data after it.
    if idx_peak < int(0.6 * len(t)):
        return float(t[idx_peak])
    return float(t[0])


def fit_damped_swing(times: np.ndarray, positions: np.ndarray, valid: np.ndarray | None = None,
                     t_start_s: float | None = None, t_end_s: float | None = None,
                     freq_range_hz: tuple[float, float] = (0.25, 6.0),
                     axis: Sequence[float] | None = None,
                     min_amplitude_px: float = 2.0, min_cycles: float = 1.2) -> SwingFit:
    """Fit s(t) = c0 + A * exp(-gamma * (t - t0)) * cos(omega * (t - t0) + phi) to valid flag samples.

    `positions` may be 1D (N,) or 2D (N, 2). Works natively with occlusion gaps (non-uniform valid timestamps).
    Returns SwingFit with period_s, decay_third_s = ln(3)/gamma, and 1-sigma uncertainties.
    """
    times = np.asarray(times, dtype=float)
    pos = np.asarray(positions, dtype=float)
    if pos.ndim == 2:
        ok = np.all(np.isfinite(pos), axis=1) & np.isfinite(times)
    else:
        ok = np.isfinite(pos) & np.isfinite(times)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)

    if t_end_s is not None:
        ok &= times <= t_end_s

    if ok.sum() < 15:
        return SwingFit(False, float(t_start_s or 0.0), float(t_end_s or 0.0), int(ok.sum()), 0.0,
                        None, None, None, None, None, None, None, None, None, [1.0, 0.0], None, None,
                        why=f"too few valid samples ({int(ok.sum())})")

    if t_start_s is None:
        if pos.ndim == 2:
            sig_all, _ = _principal_swing_signal(pos[ok], axis=axis)
        else:
            sig_all = pos[ok]
        t_start_s = _auto_swing_start(times[ok], sig_all)

    ok &= times >= t_start_s
    t = times[ok]
    if len(t) < 15:
        return SwingFit(False, float(t_start_s), float(t_end_s or times[-1]), len(t), 0.0,
                        None, None, None, None, None, None, None, None, None, [1.0, 0.0], None, None,
                        why=f"too few valid samples after t_start={t_start_s:.3f} s ({len(t)})")

    if pos.ndim == 2:
        s, u = _principal_swing_signal(pos[ok], axis=axis)
        axis_unit = [float(u[0]), float(u[1])]
    else:
        s = pos[ok].astype(float)
        axis_unit = [1.0, 0.0]

    t0 = float(t[0])
    tau = t - t0
    span = float(tau[-1])
    if span <= 0.15:
        return SwingFit(False, t0, float(t[-1]), len(t), 0.0,
                        None, None, None, None, None, None, None, None, None, axis_unit, None, None,
                        why=f"window too short ({span:.3f} s)")

    # Baseline estimate from tail where swing has decayed most (or overall median).
    tail = s[tau >= 0.7 * span]
    c0_init = float(np.median(tail)) if len(tail) >= 5 else float(np.median(s))
    s_det = s - c0_init
    if float(np.ptp(s_det)) < 2.0 * min_amplitude_px:
        return SwingFit(False, t0, float(t[-1]), len(t), 0.0,
                        None, None, None, None, None, None, None, None, None, axis_unit, None, None,
                        why=f"swing amplitude too small ({np.ptp(s_det) / 2:.2f} px < {min_amplitude_px} px)")

    # 1. Lomb-Scargle frequency initialization (handles arbitrary occlusion gaps cleanly).
    f_lo, f_hi = freq_range_hz
    f_lo = max(f_lo, 0.5 / span)
    n_grid = max(400, int(round((f_hi - f_lo) * span * 20)))
    freqs = np.linspace(f_lo, f_hi, n_grid)
    omegas = 2.0 * np.pi * freqs
    pgram = lombscargle(tau, s_det - s_det.mean(), omegas, normalize=True)

    # Pick up to 3 distinct local maxima in the periodogram to avoid local-minimum traps.
    cand_omegas = []
    order = np.argsort(pgram)[::-1]
    min_sep = 2.0 * np.pi * max(0.08, 0.4 / span)
    for idx in order:
        w = float(omegas[idx])
        if all(abs(w - prev) >= min_sep for prev in cand_omegas):
            cand_omegas.append(w)
            if len(cand_omegas) >= 3:
                break
    if not cand_omegas:
        cand_omegas = [float(omegas[int(np.argmax(pgram))])]

    # Estimate initial damping rate from windowed RMS envelope.
    n_bins = min(8, max(3, int(span * 2.5)))
    edges = np.linspace(0.0, span, n_bins + 1)
    bt, brms = [], []
    for i in range(n_bins):
        m = (tau >= edges[i]) & (tau <= edges[i + 1])
        if m.sum() >= 3:
            r = float(np.sqrt(np.mean(s_det[m] ** 2)))
            if r > 0.25:
                bt.append(0.5 * (edges[i] + edges[i + 1]))
                brms.append(np.log(r))
    if len(bt) >= 2:
        slope = float(np.polyfit(bt, brms, 1)[0])
        gamma_init = float(np.clip(-slope, 0.05, 5.0))
    else:
        gamma_init = 0.5

    def _linear_coeffs(omega: float, gamma: float) -> tuple[float, float, float]:
        env = np.exp(-gamma * tau)
        X = np.column_stack([np.ones_like(tau), env * np.cos(omega * tau), env * np.sin(omega * tau)])
        coef, *_ = np.linalg.lstsq(X, s, rcond=None)
        return float(coef[0]), float(coef[1]), float(coef[2])

    def _model(p: np.ndarray) -> np.ndarray:
        c0, ac, as_, omega, gamma = p
        env = np.exp(-gamma * tau)
        return c0 + env * (ac * np.cos(omega * tau) + as_ * np.sin(omega * tau))

    def _residuals(p: np.ndarray) -> np.ndarray:
        return _model(p) - s

    bounds_lo = [-np.inf, -np.inf, -np.inf, 2.0 * np.pi * f_lo, 1e-4]
    bounds_hi = [np.inf, np.inf, np.inf, 2.0 * np.pi * f_hi, 30.0]

    best_sol = None
    for w0 in cand_omegas:
        for g0 in (gamma_init, 0.2, 1.0):
            c0, ac, as_ = _linear_coeffs(w0, g0)
            p0 = np.array([c0, ac, as_, w0, g0], dtype=float)
            try:
                sol = least_squares(_residuals, p0, bounds=(bounds_lo, bounds_hi), loss="soft_l1", f_scale=1.5)
            except Exception:
                continue
            if best_sol is None or sol.cost < best_sol.cost:
                best_sol = sol

    if best_sol is None:
        return SwingFit(False, t0, float(t[-1]), len(t), 0.0,
                        None, None, None, None, None, None, None, None, None, axis_unit, None, None,
                        why="nonlinear damped-sinusoid fit did not converge")

    # Refine with exact L2 least squares on inliers so parameter covariance is unbiased.
    res0 = best_sol.fun
    mad = float(np.median(np.abs(res0 - np.median(res0)))) * 1.4826
    inliers = np.abs(res0) <= max(3.5 * mad, 2.0)
    if inliers.sum() >= 15:
        sol = least_squares(lambda p: (_model(p) - s)[inliers], best_sol.x,
                            bounds=(bounds_lo, bounds_hi), loss="linear")
        res_fit = sol.fun
        n_fit = int(inliers.sum())
    else:
        sol = best_sol
        res_fit = res0
        n_fit = len(t)

    c0, ac, as_, omega, gamma = [float(v) for v in sol.x]
    amp = float(np.hypot(ac, as_))
    phase = float(np.arctan2(-as_, ac))
    period = float(2.0 * np.pi / omega)
    freq = float(omega / (2.0 * np.pi))
    decay_third = float(np.log(3.0) / gamma)
    n_cycles = float(span / period)

    pred = _model(sol.x)
    all_res = pred - s
    rms = float(np.sqrt(np.mean(all_res ** 2)))
    ss_tot = float(np.sum((s - np.mean(s)) ** 2))
    r2 = float(1.0 - np.sum(all_res ** 2) / max(ss_tot, 1e-12))

    # 1-sigma parameter uncertainties from Gauss-Newton covariance.
    dof = max(1, n_fit - 5)
    J = sol.jac
    try:
        cov = np.linalg.inv(J.T @ J) * float(res_fit @ res_fit) / dof
        sigma_omega = float(np.sqrt(max(cov[3, 3], 0.0)))
        sigma_gamma = float(np.sqrt(max(cov[4, 4], 0.0)))
        period_sigma = float((2.0 * np.pi / (omega ** 2)) * sigma_omega)
        decay_sigma = float((np.log(3.0) / (gamma ** 2)) * sigma_gamma)
    except np.linalg.LinAlgError:
        period_sigma = float("nan")
        decay_sigma = float("nan")

    reasons = []
    if amp < min_amplitude_px:
        reasons.append(f"amplitude {amp:.2f} px < {min_amplitude_px} px")
    if n_cycles < min_cycles:
        reasons.append(f"only {n_cycles:.2f} cycles observed (need ≥ {min_cycles})")
    if r2 < 0.65:
        reasons.append(f"poor damped-sinusoid fit (R² = {r2:.2f} < 0.65)")

    return SwingFit(
        ok=not reasons,
        t_start_s=t0,
        t_end_s=float(t[-1]),
        n_samples=len(t),
        n_cycles=n_cycles,
        period_s=period,
        period_sigma_s=period_sigma,
        frequency_hz=freq,
        decay_third_s=decay_third,
        decay_third_sigma_s=decay_sigma,
        gamma_per_s=gamma,
        amplitude_px=amp,
        phase_rad=phase,
        offset_px=c0,
        axis_unit=axis_unit,
        fit_rms_px=rms,
        r_squared=r2,
        why="; ".join(reasons),
        fit_times=t,
        fit_values=pred,
        observed_values=s,
    )
