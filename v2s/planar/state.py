"""Per-frame mechanism state tracking in a rectified canonical planar frame.

Tracks:
  1. Circular pins sliding along 1D linear slots (invariant to specular reflections on metallic pin caps via
     radial-gradient ring + rigid-frame occlusion contrast), with sub-pixel precision and 1-sigma uncertainty.
  2. Linkage verification for pairs of pins (testing whether two pins maintain a constant offset across all frames).
  3. 1D sliding layered sheets (e.g. sliding maze halves) via two-pass drift-free masked normalized cross-correlation
     against an incrementally built mosaic, then globally refined against the complete mosaic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from v2s.planar.frame import CanonicalFrame


@dataclass
class SlotSpec:
    """Definition of one 1D sliding pin slot in canonical mm."""
    id: str
    axis: str                         # "x" (horizontal slot) or "y" (vertical slot)
    fixed_coord_mm: float             # y_mm if axis == "x", else x_mm
    range_mm: tuple[float, float]     # (min_coord_mm, max_coord_mm) of pin centre along axis
    pin_radius_mm: float = 4.5        # approximate cap radius in mm
    depth_mm: float = 0.0             # depth relative to front frame (negative if cap sits proud)


@dataclass
class PinObservation:
    ok: bool
    coord_mm: float | None
    perp_mm: float | None
    sigma_mm: float | None
    radius_mm: float | None
    score: float
    why: str = ""

    def to_dict(self) -> dict:
        def _r(v, nd=3):
            return None if v is None or not np.isfinite(v) else round(float(v), nd)

        return dict(
            ok=self.ok,
            coord_mm=_r(self.coord_mm, 3),
            perp_mm=_r(self.perp_mm, 3),
            sigma_mm=_r(self.sigma_mm, 3),
            radius_mm=_r(self.radius_mm, 3),
            score=round(float(self.score), 4),
            why=self.why,
        )


@dataclass
class SlideSpec:
    """Definition of one 1D sliding layer region in canonical mm."""
    id: str
    axis: str                         # "y" (vertical slide) or "x" (horizontal slide)
    x_range_mm: tuple[float, float]   # visible window bounds in canonical frame
    y_range_mm: tuple[float, float]
    travel_range_mm: tuple[float, float] = (-40.0, 40.0)
    depth_mm: float = 0.0


@dataclass
class SlideObservation:
    ordinal: int
    time_s: float
    ok: bool
    shift_mm: float | None
    sigma_mm: float | None
    ncc: float
    overlap_px: int
    why: str = ""

    def to_dict(self) -> dict:
        def _r(v, nd=3):
            return None if v is None or not np.isfinite(v) else round(float(v), nd)

        return dict(
            ordinal=self.ordinal,
            time_s=round(float(self.time_s), 5),
            ok=self.ok,
            shift_mm=_r(self.shift_mm, 3),
            sigma_mm=_r(self.sigma_mm, 3),
            ncc=round(float(self.ncc), 4),
            overlap_px=self.overlap_px,
            why=self.why,
        )


# ---------------------------------------------------------------- 1. Pin tracking in slots

def _ring_kernel(radius_px: float, band_px: float = 2.2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radial-gradient ring templates (cos, sin) and interior disc mask for reflection-invariant circle detection."""
    r_pad = int(np.ceil(radius_px + band_px * 1.6 + 2))
    yy, xx = np.mgrid[-r_pad:r_pad + 1, -r_pad:r_pad + 1].astype(np.float32)
    rr = np.hypot(xx, yy)
    ring = np.exp(-0.5 * ((rr - radius_px) / max(band_px * 0.65, 0.9)) ** 2)
    ring[rr < max(1.0, radius_px - 2.2 * band_px)] = 0.0
    ring[rr > radius_px + 2.2 * band_px] = 0.0
    norm = float(ring.sum()) or 1.0
    ux = np.where(rr > 1e-6, xx / np.maximum(rr, 1e-6), 0.0)
    uy = np.where(rr > 1e-6, yy / np.maximum(rr, 1e-6), 0.0)
    kx = (ring * ux / norm).astype(np.float32)
    ky = (ring * uy / norm).astype(np.float32)
    disc = (rr <= radius_px * 0.85).astype(np.float32)
    disc /= max(float(disc.sum()), 1.0)
    return kx, ky, disc


def track_slot_pin(
    warped_bgr: np.ndarray,
    canonical: CanonicalFrame,
    slot: SlotSpec,
    rigid_bgr: np.ndarray | None = None,
    perp_tol_mm: float = 1.8,
    min_score: float = 0.25,
    measure_radius: bool = False,
) -> PinObservation:
    """Locate a circular pin sub-pixel along `slot` in a canonical-rectified frame.

    Uses radial-gradient ring response (peaks cleanly on circular pin rims regardless of dark/bright specular
    reflections inside the metallic cap), combined with non-rigid-frame contrast when `rigid_bgr` is given.
    """
    h, w = warped_bgr.shape[:2]
    mm_px = canonical.mm_per_px
    r_px = slot.pin_radius_mm / mm_px
    pad_mm = slot.pin_radius_mm + perp_tol_mm + 2.5

    if slot.axis == "x":
        c_lo, c_hi = slot.range_mm
        p0 = canonical.mm_to_px(np.array([c_lo - pad_mm, slot.fixed_coord_mm + pad_mm]))
        p1 = canonical.mm_to_px(np.array([c_hi + pad_mm, slot.fixed_coord_mm - pad_mm]))
    else:
        c_lo, c_hi = slot.range_mm
        p0 = canonical.mm_to_px(np.array([slot.fixed_coord_mm - pad_mm, c_hi + pad_mm]))
        p1 = canonical.mm_to_px(np.array([slot.fixed_coord_mm + pad_mm, c_lo - pad_mm]))

    x0 = max(0, int(np.floor(min(p0[0], p1[0]))))
    x1 = min(w, int(np.ceil(max(p0[0], p1[0]))))
    y0 = max(0, int(np.floor(min(p0[1], p1[1]))))
    y1 = min(h, int(np.ceil(max(p0[1], p1[1]))))
    if x1 - x0 < int(2 * r_px + 4) or y1 - y0 < int(2 * r_px + 4):
        return PinObservation(False, None, None, None, None, 0.0, why="slot crop out of frame")

    crop = warped_bgr[y0:y1, x0:x1]
    crop_f = cv2.GaussianBlur(crop.astype(np.float32), (3, 3), 0.6)
    # 3-channel colour gradient (catches neutral-silver pin vs warm-cream wood even when luminance matches!),
    # soft-saturated so high-contrast arcs (pin vs dark slot) cannot outweigh moderate-contrast arcs (pin vs cream).
    gx_c = cv2.Sobel(crop_f, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy_c = cv2.Sobel(crop_f, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    gmag_raw = np.sqrt(np.sum(gx_c * gx_c + gy_c * gy_c, axis=2))
    gmag = gmag_raw / (gmag_raw + 18.0)

    gray = cv2.cvtColor(crop_f, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    g_n = np.hypot(gx, gy) + 18.0
    gx_s, gy_s = gx / g_n, gy / g_n

    kx, ky, disc = _ring_kernel(r_px)
    ring_w = np.hypot(kx, ky)
    ring_w /= max(float(ring_w.sum()), 1e-6)
    rad_signed = cv2.filter2D(gx_s, cv2.CV_32F, kx) + cv2.filter2D(gy_s, cv2.CV_32F, ky)
    rad_mag = cv2.filter2D(gmag, cv2.CV_32F, ring_w)
    edge_resp = 0.85 * rad_mag + 0.15 * np.abs(rad_signed)

    score_map = edge_resp / max(float(np.percentile(gmag, 95)), 0.15)

    # Optional non-rigid-frame chromaticity boost: a metallic pin is neutral grey, whereas a coloured rigid frame
    # around the slot has strong chroma/colour difference from the pin.
    if rigid_bgr is not None:
        ref = np.asarray(rigid_bgr, dtype=np.float32)
        d_rigid = np.linalg.norm(crop.astype(np.float32) - ref[None, None, :], axis=2)
        non_rigid = np.clip((d_rigid - 25.0) / 45.0, 0.0, 1.0).astype(np.float32)
        disc_non_rigid = cv2.filter2D(non_rigid, cv2.CV_32F, disc)
        # Also penalize bright white background shining through an empty open slot (white paper behind slot has
        # uniform high V and low interior gradient, whereas pin cap has a sharp circular rim).
        score_map = score_map * (0.4 + 0.6 * disc_non_rigid)

    # Restrict search strictly to the valid slot centre corridor.
    valid = np.zeros_like(score_map, dtype=bool)
    if slot.axis == "x":
        pa = canonical.mm_to_px(np.array([c_lo, slot.fixed_coord_mm + perp_tol_mm]))
        pb = canonical.mm_to_px(np.array([c_hi, slot.fixed_coord_mm - perp_tol_mm]))
    else:
        pa = canonical.mm_to_px(np.array([slot.fixed_coord_mm - perp_tol_mm, c_hi]))
        pb = canonical.mm_to_px(np.array([slot.fixed_coord_mm + perp_tol_mm, c_lo]))
    sx0 = max(1, int(np.floor(min(pa[0], pb[0]) - x0)))
    sx1 = min(score_map.shape[1] - 1, int(np.ceil(max(pa[0], pb[0]) - x0)))
    sy0 = max(1, int(np.floor(min(pa[1], pb[1]) - y0)))
    sy1 = min(score_map.shape[0] - 1, int(np.ceil(max(pa[1], pb[1]) - y0)))
    if sx1 <= sx0 or sy1 <= sy0:
        return PinObservation(False, None, None, None, None, 0.0, why="empty search corridor")
    valid[sy0:sy1, sx0:sx1] = True

    masked = np.where(valid, score_map, -1.0)
    iy, ix = np.unravel_index(int(np.argmax(masked)), masked.shape)
    peak = float(masked[iy, ix])
    if peak < min_score:
        return PinObservation(False, None, None, None, None, peak, why=f"weak pin ring response ({peak:.3f} < {min_score})")

    # Refine peak locally on the UNBIASED symmetric circular-rim magnitude `rad_mag` (immune to dark-vs-bright
    # cap bevels and asymmetric slot-end contrast), within ±3 px of the coarse peak!
    r_ref = 3
    y_ra, y_rb = max(1, iy - r_ref), min(rad_mag.shape[0] - 1, iy + r_ref + 1)
    x_ra, x_rb = max(1, ix - r_ref), min(rad_mag.shape[1] - 1, ix + r_ref + 1)
    loc_sub = rad_mag[y_ra:y_rb, x_ra:x_rb]
    dy_l, dx_l = np.unravel_index(int(np.argmax(loc_sub)), loc_sub.shape)
    iy, ix = y_ra + int(dy_l), x_ra + int(dx_l)
    ep = float(rad_mag[iy, ix])

    # Sub-pixel parabolic refinement in x and y + curvature-based uncertainty on unbiased rad_mag.
    def _quad_sub(a: float, b: float, c: float) -> tuple[float, float]:
        den = a - 2.0 * b + c
        if den >= -1e-9:
            return 0.0, float("nan")
        delta = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        sig_px = float(np.clip(0.25 * np.sqrt(max(b, 1e-4) / (-den)), 0.05, 3.0))
        return delta, sig_px

    dx, sig_x = _quad_sub(float(rad_mag[iy, ix - 1]), ep, float(rad_mag[iy, ix + 1]))
    dy, sig_y = _quad_sub(float(rad_mag[iy - 1, ix]), ep, float(rad_mag[iy + 1, ix]))
    px_glob = x0 + ix + dx
    py_glob = y0 + iy + dy
    xy_mm = canonical.px_to_mm(np.array([px_glob, py_glob]))

    est_radius = slot.pin_radius_mm
    if measure_radius:
        # Sweep radius over ±35% around nominal to measure exact physical pin cap radius from radial gradient ring.
        r_grid = np.linspace(max(2.0, 0.65 * r_px), 1.35 * r_px, 29)
        best_r, best_val = r_px, -1.0
        yy_l, xx_l = np.mgrid[0:gmag.shape[0], 0:gmag.shape[1]].astype(np.float32)
        rr = np.hypot(xx_l - (ix + dx), yy_l - (iy + dy))
        for rg in r_grid:
            w_r = np.exp(-0.5 * ((rr - rg) / 0.7) ** 2)
            val = float((gmag * w_r).sum() / max(w_r.sum(), 1e-6))
            if val > best_val:
                best_val, best_r = val, float(rg)
        est_radius = best_r * mm_px

    if slot.axis == "x":
        coord_mm, perp_mm, sig_mm = float(xy_mm[0]), float(xy_mm[1]), float(sig_x * mm_px)
    else:
        coord_mm, perp_mm, sig_mm = float(xy_mm[1]), float(xy_mm[0]), float(sig_y * mm_px)

    return PinObservation(True, coord_mm, perp_mm, sig_mm, float(est_radius), peak)


def check_linked_pairs(pin_series: dict[str, list[PinObservation]], pairs: Sequence[tuple[str, str]],
                       max_std_mm: float = 0.6) -> dict[str, dict]:
    """Test whether declared linked pin pairs `(id_a, id_b)` move rigidly together across all frames."""
    out: dict[str, dict] = {}
    for a, b in pairs:
        sa, sb = pin_series.get(a, []), pin_series.get(b, [])
        xa, xb = [], []
        for oa, ob in zip(sa, sb):
            if oa.ok and ob.ok and oa.coord_mm is not None and ob.coord_mm is not None:
                xa.append(oa.coord_mm)
                xb.append(ob.coord_mm)
        key = f"{a}__{b}"
        if len(xa) < 5:
            out[key] = dict(linked=None, n_both_valid=len(xa), reason="too few frames with both pins visible")
            continue
        xa_arr, xb_arr = np.asarray(xa, float), np.asarray(xb, float)
        diff = xb_arr - xa_arr
        med_offset = float(np.median(diff))
        res = diff - med_offset
        std_mm = float(np.std(res))
        mad_mm = 1.4826 * float(np.median(np.abs(res)))
        max_dev = float(np.max(np.abs(res)))
        # Robust Pearson correlation (only meaningful if pins actually moved >= 2.5 mm, well above sub-mm noise).
        span_a, span_b = float(np.ptp(xa_arr)), float(np.ptp(xb_arr))
        corr = float(np.corrcoef(xa_arr, xb_arr)[0, 1]) if (span_a >= 2.5 and span_b >= 2.5) else float("nan")
        # Linked if separation stays constant within tolerance AND (when pins moved significantly) strongly correlated.
        linked = (mad_mm <= max_std_mm) and (np.isnan(corr) or corr >= 0.92)
        out[key] = dict(
            linked=bool(linked),
            n_both_valid=len(xa),
            mean_offset_mm=round(med_offset, 3),
            std_mm=round(std_mm, 3),
            mad_mm=round(mad_mm, 3),
            max_deviation_mm=round(max_dev, 3),
            travel_a_mm=round(span_a, 2),
            travel_b_mm=round(span_b, 2),
            correlation=None if not np.isfinite(corr) else round(corr, 4),
        )
    return out


# ---------------------------------------------------------------- 2. 1D sliding layer tracking (2-pass drift-free)

def _masked_1d_ncc(
    img: np.ndarray,
    mask: np.ndarray,
    mos: np.ndarray,
    mos_valid: np.ndarray,
    axis: str,
    shifts_px: np.ndarray,
    min_overlap: int = 120,
) -> tuple[float, float, float, int]:
    """Find the sub-pixel 1D shift (in pixels, positive = image shifted +row or +col relative to mosaic)
    maximizing masked normalized cross-correlation between `(img, mask)` and `(mos, mos_valid)`.

    Wait: convention here: if the physical layer moved by `+delta_px` in image coordinates, then pixel `p` of the
    mosaic appears at `p + delta_px` in `img` (so `img[p + delta]` matches `mos[p]`)!
    Returns (best_shift_px, best_ncc, sigma_px, overlap_px).
    """
    h, w = img.shape
    mh, mw = mos.shape
    scores = np.full(len(shifts_px), -2.0, dtype=np.float64)
    overlaps = np.zeros(len(shifts_px), dtype=int)

    for k, sh in enumerate(shifts_px):
        s = int(sh)
        if axis == "y":
            # img[y_img] corresponds to mos[y_mos = y_img - s] (with mosaic offset handled by caller).
            y_i0 = max(0, s)
            y_i1 = min(h, mh + s)
            y_m0 = y_i0 - s
            y_m1 = y_i1 - s
            if y_i1 <= y_i0:
                continue
            ov = mask[y_i0:y_i1, :] & mos_valid[y_m0:y_m1, :]
            n_ov = int(ov.sum())
            if n_ov < min_overlap:
                continue
            a = img[y_i0:y_i1, :][ov]
            b = mos[y_m0:y_m1, :][ov]
        else:
            x_i0 = max(0, s)
            x_i1 = min(w, mw + s)
            x_m0 = x_i0 - s
            x_m1 = x_i1 - s
            if x_i1 <= x_i0:
                continue
            ov = mask[:, x_i0:x_i1] & mos_valid[:, x_m0:x_m1]
            n_ov = int(ov.sum())
            if n_ov < min_overlap:
                continue
            a = img[:, x_i0:x_i1][ov]
            b = mos[:, x_m0:x_m1][ov]

        a0 = a - a.mean()
        b0 = b - b.mean()
        den = float(np.linalg.norm(a0) * np.linalg.norm(b0))
        if den > 1e-6:
            scores[k] = float((a0 @ b0) / den)
            overlaps[k] = n_ov

    best_k = int(np.argmax(scores))
    best_ncc = float(scores[best_k])
    best_ov = int(overlaps[best_k])
    if best_ncc <= -1.5:
        return 0.0, 0.0, float("nan"), 0

    best_sh = float(shifts_px[best_k])
    sigma_px = float("nan")
    if 0 < best_k < len(shifts_px) - 1 and shifts_px[best_k + 1] - shifts_px[best_k - 1] == 2:
        a_s, b_s, c_s = float(scores[best_k - 1]), best_ncc, float(scores[best_k + 1])
        den = a_s - 2.0 * b_s + c_s
        if den < -1e-9:
            delta = float(np.clip(0.5 * (a_s - c_s) / den, -0.5, 0.5))
            best_sh += delta
            # Curvature-based 1-sigma estimate: drop of 0.002 in NCC (~noise level).
            sigma_px = float(np.clip(np.sqrt(2.0 * 0.002 / (-den)), 0.03, 2.0))
    return best_sh, best_ncc, sigma_px, best_ov


def _slide_feature(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Feature for 1D sliding layer alignment, invariant to changing stationary backgrounds behind cut-out channels.

    Combines locally-normalized bright-surface response (mapping both black and recessed-shadowed cut-out channels
    toward 0 while keeping flush top-surface walls near 1) with Sobel gradient magnitude of the cut edges.
    """
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0.7)
    # Smooth local upper envelope (radius ~18 px at 0.2 mm/px ~ 3.6 mm -> captures local flush-surface brightness).
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
    g_m = g.copy()
    if mask is not None:
        g_m[~mask] = 0.0
    env = cv2.GaussianBlur(cv2.dilate(g_m, ker), (0, 0), 12.0)
    # Clamp below 0.78*env so black (0.2) and recessed shadowed (0.75) channel floors both map to 0, while flush
    # top walls (0.92..1.0) map cleanly to 0.7..1.0 — invariant to whatever layer sits behind the cut-outs!
    rel = np.clip((g / np.maximum(env, 20.0) - 0.76) / 0.22, 0.0, 1.0)
    gx = cv2.Sobel(rel, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(rel, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    return (0.75 * rel + 0.25 * np.hypot(gx, gy)).astype(np.float32)


def track_sliding_layer(
    frames: Sequence[tuple[int, float, np.ndarray, np.ndarray]],
    canonical: CanonicalFrame,
    spec: SlideSpec,
    step_window_mm: float = 8.0,
    min_ncc_fuse: float = 0.72,
    min_ncc_ok: float = 0.50,
    ref_frame_idx: int = 0,
) -> list[SlideObservation]:
    """Two-pass drift-free 1D tracking of a sliding layer across rectified frames.

    `frames` is a sequence of `(ordinal, time_s, warped_bgr, visible_mask)` all at `canonical`'s resolution.
    Pass 1 tracks incrementally while expanding a mosaic across the full travel range; Pass 2 re-aligns every
    frame globally against the complete mosaic so cumulative drift is zero.
    Shift sign matches canonical mm coordinates: for `axis == 'y'`, positive `shift_mm` = moved UP (+y_mm).
    """
    if not frames:
        return []

    mm_px = canonical.mm_per_px
    h_c, w_c = canonical.shape
    # Crop the canonical window to `spec.x_range_mm` x `spec.y_range_mm`.
    p_tl = canonical.mm_to_px(np.array([spec.x_range_mm[0], spec.y_range_mm[1]]))
    p_br = canonical.mm_to_px(np.array([spec.x_range_mm[1], spec.y_range_mm[0]]))
    x0 = max(0, int(np.floor(p_tl[0])))
    x1 = min(w_c, int(np.ceil(p_br[0])))
    y0 = max(0, int(np.floor(p_tl[1])))
    y1 = min(h_c, int(np.ceil(p_br[1])))
    cw, ch = x1 - x0, y1 - y0
    if cw < 10 or ch < 10:
        return [SlideObservation(o, t, False, None, None, 0.0, 0, "empty window") for o, t, _, _ in frames]

    # Travel bounds in image pixel shifts:
    # Note: for axis=='y', canonical +y is UP = -row! So moving the layer by +dy_mm shifts pixels by -dy_mm/mm_px rows!
    t_lo_mm, t_hi_mm = spec.travel_range_mm
    max_travel_px = int(np.ceil(max(abs(t_lo_mm), abs(t_hi_mm)) / mm_px)) + 8
    pad_px = max_travel_px

    # Mosaic canvas padded along the sliding axis so any shifted window fits inside [0, mh) or [0, mw).
    if spec.axis == "y":
        mh, mw = ch + 2 * pad_px, cw
    else:
        mh, mw = ch, cw + 2 * pad_px

    mos_sum = np.zeros((mh, mw), dtype=np.float64)
    mos_wt = np.zeros((mh, mw), dtype=np.float64)

    masks = [np.asarray(m[y0:y1, x0:x1], dtype=bool) for _, _, _, m in frames]
    feats = [_slide_feature(bgr[y0:y1, x0:x1], masks[i]) for i, (_, _, bgr, _) in enumerate(frames)]

    def _fuse(feat: np.ndarray, mask: np.ndarray, shift_px: float, weight: float = 1.0) -> None:
        # Sub-pixel shift of `feat` onto the mosaic coordinate `p_mos = p_img - shift_px + pad_px`.
        if spec.axis == "y":
            M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, pad_px - shift_px]], dtype=np.float32)
        else:
            M = np.array([[1.0, 0.0, pad_px - shift_px], [0.0, 1.0, 0.0]], dtype=np.float32)
        wf = cv2.warpAffine(feat, M, (mw, mh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        wm = cv2.warpAffine(mask.astype(np.float32), M, (mw, mh), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.5
        mos_sum[wm] += weight * wf[wm]
        mos_wt[wm] += weight

    # Seed mosaic on ref_frame_idx (or first frame with enough visible pixels).
    seed_i = ref_frame_idx if (0 <= ref_frame_idx < len(frames) and masks[ref_frame_idx].sum() >= 150) else next(
        (i for i, m in enumerate(masks) if m.sum() >= 150), 0
    )
    _fuse(feats[seed_i], masks[seed_i], 0.0, weight=2.0)

    # Pixel shift bounds corresponding to travel_range_mm.
    if spec.axis == "y":
        s_min_px = int(np.floor(-t_hi_mm / mm_px))
        s_max_px = int(np.ceil(-t_lo_mm / mm_px))
    else:
        s_min_px = int(np.floor(t_lo_mm / mm_px))
        s_max_px = int(np.ceil(t_hi_mm / mm_px))
    step_px = max(4, int(np.ceil(step_window_mm / mm_px)))

    # ---- Pass 1: incremental tracking + mosaic growth (forward from seed_i, and backward if seed_i > 0).
    p1_shifts = np.zeros(len(frames), dtype=float)
    p1_ok = np.zeros(len(frames), dtype=bool)
    p1_ok[seed_i] = True

    def _run_pass1(indices: Sequence[int]) -> None:
        prev_s = 0.0
        for idx in indices:
            if masks[idx].sum() < 120:
                continue
            mos_val = mos_sum / np.maximum(mos_wt, 1e-6)
            mos_v = mos_wt > 0.5
            # Local search around prev_s (in mosaic-padded coords: img[y] matches mos[y - s + pad]).
            # Recall _masked_1d_ncc matches img[y] to mos[y - s_ncc], so s_ncc = shift_px - pad_px!
            lo = max(s_min_px, int(round(prev_s)) - step_px)
            hi = min(s_max_px, int(round(prev_s)) + step_px)
            sh_grid = np.arange(lo - pad_px, hi - pad_px + 1, dtype=int)
            s_ncc, ncc, _, _ = _masked_1d_ncc(feats[idx], masks[idx], mos_val, mos_v, spec.axis, sh_grid)
            if ncc < min_ncc_ok:
                # Full-range coarse search (step 2 px), then fine search around best!
                coarse = np.arange(s_min_px - pad_px, s_max_px - pad_px + 1, 2, dtype=int)
                sc, nc, _, _ = _masked_1d_ncc(feats[idx], masks[idx], mos_val, mos_v, spec.axis, coarse)
                if nc > ncc:
                    fine = np.arange(int(round(sc)) - 3, int(round(sc)) + 4, dtype=int)
                    s_ncc, ncc, _, _ = _masked_1d_ncc(feats[idx], masks[idx], mos_val, mos_v, spec.axis, fine)
            shift_px = s_ncc + pad_px
            if ncc >= min_ncc_ok:
                p1_shifts[idx] = shift_px
                p1_ok[idx] = True
                prev_s = shift_px
                if ncc >= min_ncc_fuse:
                    _fuse(feats[idx], masks[idx], shift_px, weight=float(ncc))

    _run_pass1(range(seed_i + 1, len(frames)))
    if seed_i > 0:
        _run_pass1(range(seed_i - 1, -1, -1))

    # ---- Pass 2: global zero-drift refinement of every frame against the complete mosaic.
    mos_val = mos_sum / np.maximum(mos_wt, 1e-6)
    mos_v = mos_wt > 0.5
    raw_shifts_px = np.full(len(frames), np.nan, dtype=float)
    out: list[SlideObservation] = []

    for i, (ordinal, t, _, _) in enumerate(frames):
        if masks[i].sum() < 120:
            out.append(SlideObservation(ordinal, t, False, None, None, 0.0, int(masks[i].sum()), "insufficient visible area"))
            continue
        if p1_ok[i]:
            lo = max(s_min_px, int(round(p1_shifts[i])) - 6)
            hi = min(s_max_px, int(round(p1_shifts[i])) + 6)
            grid = np.arange(lo - pad_px, hi - pad_px + 1, dtype=int)
        else:
            coarse = np.arange(s_min_px - pad_px, s_max_px - pad_px + 1, 2, dtype=int)
            sc, _, _, _ = _masked_1d_ncc(feats[i], masks[i], mos_val, mos_v, spec.axis, coarse)
            grid = np.arange(int(round(sc)) - 4, int(round(sc)) + 5, dtype=int)
        s_ncc, ncc, sig_px, ov = _masked_1d_ncc(feats[i], masks[i], mos_val, mos_v, spec.axis, grid)
        shift_px = s_ncc + pad_px
        ok = ncc >= min_ncc_ok
        if ok:
            raw_shifts_px[i] = shift_px
        shift_mm = ((-shift_px) if spec.axis == "y" else shift_px) * mm_px if ok else None
        sig_mm = (sig_px * mm_px) if (ok and np.isfinite(sig_px)) else None
        out.append(SlideObservation(ordinal, t, ok, shift_mm, sig_mm, ncc, ov,
                                    "" if ok else f"low NCC ({ncc:.3f} < {min_ncc_ok})"))

    # Anchor reference frame to shift_mm = 0.0 cleanly.
    if 0 <= ref_frame_idx < len(out) and out[ref_frame_idx].ok and out[ref_frame_idx].shift_mm is not None:
        ref_val = out[ref_frame_idx].shift_mm
        for o in out:
            if o.ok and o.shift_mm is not None:
                o.shift_mm -= ref_val
    return out
