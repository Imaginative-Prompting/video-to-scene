"""Orthogonal laser-cut grid fitting and top-surface / parallax / drop-shadow classification.

For a planar layer cut on an orthogonal grid (e.g. laser-cut or CNC mazes and slotted plates), appearance alone
often fails when a recessed floor beneath the channels shares the same colour as the raised top surface.
This module separates raised top-surface walls from recessed channels using three physical cues:

  1. Signed step-edge comb fitting: every wall-to-recess boundary creates a sharp negative gradient entering the
     recess (drop shadow / ambient occlusion) and a sharp positive gradient exiting back onto the raised wall.
     Fitting a periodic signed comb recovers (theta, pitch_x, pitch_y, origin, channel_width_x, channel_width_y)
     and the exact edge-position fit residual (mm RMS) purely from appearance.
  2. Coplanar pillar-referenced top-surface illumination + rim-shadow continuity: grid corner pillars and outer
     borders form a smooth coplanar top-surface illumination field. A solid wall bridge between two pillars is
     coplanar and continuous with them (no step-down rim shadow, brightness matching local pillars), whereas a
     recessed channel is severed from its flanking pillars by two step-down/step-up cut rims and sits dimmer.
  3. Two-depth parallax consistency: comparing temporal/angular variance stitched at the top-surface depth
     `d_top` vs one ply deeper `d_recess` distinguishes static flush top walls (sharp & low-variance at `d_top`)
     from recessed channels (parallax-shifting floor, oblique side-walls, and moving background).

Outputs both the structured grid graph (cells, horizontal edges, vertical edges, each labelled channel/wall/unseen
with evidence count and per-cue scores) and a crisp metric label raster at `stitched_top.mm_per_px`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from v2s.planar.stitch import CHANNEL, UNSEEN, WALL, ClassifiedLayer, StitchedLayer


@dataclass
class GridGeometry:
    """Fitted orthogonal laser-cut grid parameters in the layer's metric frame (mm)."""
    theta_deg: float
    pitch_x_mm: float
    pitch_y_mm: float
    origin_x_mm: float          # x center of column c = 0
    origin_y_mm: float          # y center of row r = 0 (topmost row; rows go downward: y_r = origin_y - r * pitch_y)
    channel_width_x_mm: float
    channel_width_y_mm: float
    wall_width_x_mm: float
    wall_width_y_mm: float
    n_cols: int
    n_rows: int
    edge_fit_rms_x_mm: float
    edge_fit_rms_y_mm: float
    edge_fit_rms_mm: float
    n_edges_x: int
    n_edges_y: int

    def cell_center_mm(self, r: int, c: int) -> tuple[float, float]:
        return (self.origin_x_mm + c * self.pitch_x_mm, self.origin_y_mm - r * self.pitch_y_mm)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            theta_deg=round(float(self.theta_deg), 3),
            pitch_x_mm=round(float(self.pitch_x_mm), 3),
            pitch_y_mm=round(float(self.pitch_y_mm), 3),
            origin_x_mm=round(float(self.origin_x_mm), 3),
            origin_y_mm=round(float(self.origin_y_mm), 3),
            channel_width_x_mm=round(float(self.channel_width_x_mm), 3),
            channel_width_y_mm=round(float(self.channel_width_y_mm), 3),
            wall_width_x_mm=round(float(self.wall_width_x_mm), 3),
            wall_width_y_mm=round(float(self.wall_width_y_mm), 3),
            n_cols=int(self.n_cols),
            n_rows=int(self.n_rows),
            edge_fit_rms_x_mm=round(float(self.edge_fit_rms_x_mm), 3),
            edge_fit_rms_y_mm=round(float(self.edge_fit_rms_y_mm), 3),
            edge_fit_rms_mm=round(float(self.edge_fit_rms_mm), 3),
            n_edges_x=int(self.n_edges_x),
            n_edges_y=int(self.n_edges_y),
        )


@dataclass
class GridElement:
    kind: str                   # "cell", "h_edge", "v_edge", "pillar"
    index: tuple[int, int]      # (r, c)
    center_mm: tuple[float, float]
    state: str                  # "channel", "wall", "unseen"
    seen_frac: float
    evidence_frames: int
    luma_ratio: float | None = None
    luma_drop: float | None = None
    rim_step_across: float | None = None
    rim_step_along: float | None = None
    std_top: float | None = None
    std_recess: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = dict(
            r=int(self.index[0]),
            c=int(self.index[1]),
            center_mm=[round(float(self.center_mm[0]), 2), round(float(self.center_mm[1]), 2)],
            state=self.state,
            seen_frac=round(float(self.seen_frac), 3),
            evidence_frames=int(self.evidence_frames),
        )
        if self.kind == "h_edge":
            d["from"] = [int(self.index[0]), int(self.index[1])]
            d["to"] = [int(self.index[0]), int(self.index[1] + 1)]
        elif self.kind == "v_edge":
            d["from"] = [int(self.index[0]), int(self.index[1])]
            d["to"] = [int(self.index[0] + 1), int(self.index[1])]
        if self.luma_ratio is not None:
            d["luma_ratio"] = round(float(self.luma_ratio), 3)
        if self.luma_drop is not None:
            d["luma_drop"] = round(float(self.luma_drop), 1)
        if self.rim_step_across is not None:
            d["rim_step_across"] = round(float(self.rim_step_across), 1)
        if self.rim_step_along is not None:
            d["rim_step_along"] = round(float(self.rim_step_along), 1)
        if self.std_top is not None:
            d["std_top"] = round(float(self.std_top), 2)
        if self.std_recess is not None:
            d["std_recess"] = round(float(self.std_recess), 2)
        return d


@dataclass
class GridClassification:
    id: str
    geometry: GridGeometry
    cells: list[GridElement]
    h_edges: list[GridElement]
    v_edges: list[GridElement]
    pillars: list[GridElement]
    classified_layer: ClassifiedLayer
    top_surface_field: np.ndarray = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        n_c = len(self.cells)
        c_seen = sum(1 for e in self.cells if e.state != "unseen")
        c_ch = sum(1 for e in self.cells if e.state == "channel")
        e_all = self.h_edges + self.v_edges
        e_seen = sum(1 for e in e_all if e.state != "unseen")
        e_open = sum(1 for e in e_all if e.state == "channel")
        return dict(
            id=self.id,
            geometry=self.geometry.to_dict(),
            counts=dict(
                cells_total=n_c,
                cells_seen=c_seen,
                cells_unseen=n_c - c_seen,
                cells_channel=c_ch,
                edges_total=len(e_all),
                edges_seen=e_seen,
                edges_unseen=len(e_all) - e_seen,
                edges_open=e_open,
            ),
            cells=[e.to_dict() for e in self.cells],
            h_edges=[e.to_dict() for e in self.h_edges],
            v_edges=[e.to_dict() for e in self.v_edges],
            unseen_cells=[[e.index[0], e.index[1]] for e in self.cells if e.state == "unseen"],
            unseen_edges=[e.to_dict() for e in e_all if e.state == "unseen"],
        )


def _fit_1d_signed_comb(
    coords_mm: np.ndarray,
    neg_prof: np.ndarray,
    pos_prof: np.ndarray,
    pitch_range_mm: tuple[float, float],
    cw_frac_range: tuple[float, float],
    step_mm: float,
) -> tuple[float, float, float, int, float, int]:
    """Fit a periodic signed wall-edge comb to 1D directional gradient profiles.

    For channel `k` centered at `c0 + k * pitch` with width `cw`:
      - Leading edge (`c0 + k * pitch - cw / 2` in increasing coord index) has peak in `neg_prof` (wall -> recess).
      - Trailing edge (`c0 + k * pitch + cw / 2` in increasing coord index) has peak in `pos_prof` (recess -> wall).
    Returns `(pitch_mm, origin_coord_mm, cw_mm, n_slots, fit_rms_mm, n_edges_matched)`.
    """
    n = len(coords_mm)
    # Mild 1D smoothing (~0.25 mm sigma) for clean peak localization without blurring distinct edges.
    sig_px = max(1.0, 0.22 / step_mm)
    ksize = max(3, int(round(sig_px * 4.0)) | 1)
    neg_s = cv2.GaussianBlur(neg_prof.reshape(1, -1).astype(np.float32), (ksize, 1), sig_px).ravel()
    pos_s = cv2.GaussianBlur(pos_prof.reshape(1, -1).astype(np.float32), (ksize, 1), sig_px).ravel()

    # Step 1: Detect prominent local peaks of neg_s and pos_s (actual physical cut wall edges!).
    min_dist = max(4, int(round(0.32 * pitch_range_mm[0] / step_mm)))

    def _find_peaks_1d(arr: np.ndarray) -> np.ndarray:
        hi = float(np.percentile(arr, 98))
        if hi < 1e-3:
            return np.array([], dtype=np.float64)
        thr = max(0.18 * hi, float(np.median(arr)) + 0.12 * hi)
        pks: list[tuple[float, float]] = []
        for i in range(1, len(arr) - 1):
            if arr[i] >= thr and arr[i] >= arr[i - 1] and arr[i] >= arr[i + 1]:
                # Parabolic sub-pixel refinement
                denom = float(arr[i - 1] - 2.0 * arr[i] + arr[i + 1])
                delta = 0.5 * (arr[i - 1] - arr[i + 1]) / denom if abs(denom) > 1e-6 else 0.0
                delta = float(np.clip(delta, -0.5, 0.5))
                pks.append((float(arr[i]), float(i) + delta))
        # Non-maximum suppression within min_dist
        pks.sort(reverse=True)
        kept: list[float] = []
        for _val, idx_f in pks:
            if all(abs(idx_f - k) >= min_dist for k in kept):
                kept.append(idx_f)
        kept.sort()
        return np.array(kept, dtype=np.float64)

    neg_idx = _find_peaks_1d(neg_s)
    pos_idx = _find_peaks_1d(pos_s)

    # Step 2: Coarse search over (pitch, phase, cw) using continuous comb correlation on neg_s & pos_s!
    p_lo, p_hi = pitch_range_mm
    pitches = np.arange(p_lo, p_hi + 1e-6, 0.2)
    best_score = -1.0
    best_params = (0.5 * (p_lo + p_hi), 0.5 * n, 0.55 * 0.5 * (p_lo + p_hi))

    idx_arr = np.arange(n, dtype=np.float64)
    for p_mm in pitches:
        p_px = p_mm / step_mm
        # Fold neg_s and pos_s modulo p_px onto a phase histogram (0.1 mm resolution = 1 px bin)!
        nb = max(10, int(round(p_px)))
        phase = np.floor((idx_arr % p_px) * (nb / p_px)).astype(np.int32)
        phase = np.clip(phase, 0, nb - 1)
        cnt = np.bincount(phase, minlength=nb).astype(np.float64)
        neg_fold = np.bincount(phase, weights=neg_s, minlength=nb) / np.maximum(cnt, 1.0)
        pos_fold = np.bincount(phase, weights=pos_s, minlength=nb) / np.maximum(cnt, 1.0)
        # Circularly smooth folded profiles slightly (1 bin)
        neg_f = 0.25 * np.roll(neg_fold, -1) + 0.5 * neg_fold + 0.25 * np.roll(neg_fold, 1)
        pos_f = 0.25 * np.roll(pos_fold, -1) + 0.5 * pos_fold + 0.25 * np.roll(pos_fold, 1)

        cw_lo_b = max(2, int(round(cw_frac_range[0] * nb)))
        cw_hi_b = min(nb - 2, int(round(cw_frac_range[1] * nb)))
        for cw_b in range(cw_lo_b, cw_hi_b + 1):
            # Score of channel phase starting at bin `b` (neg at b, pos at (b + cw_b) % nb).
            # Multiply geometric-mean-like term + sum so BOTH edges must be present (prevents locking onto one side!).
            pos_shifted = np.roll(pos_f, -cw_b)
            comb = neg_f + pos_f_s if False else (neg_f + pos_shifted + 2.0 * np.sqrt(np.maximum(neg_f * pos_shifted, 0.0)))
            b_best = int(np.argmax(comb))
            sc = float(comb[b_best])
            if sc > best_score:
                best_score = sc
                c_phase_px = ((b_best + 0.5 * cw_b) % nb) * (p_px / nb)
                best_params = (float(p_mm), float(c_phase_px), float(cw_b * p_mm / nb))

    p_mm, c_phase_px, cw_mm = best_params
    p_px = p_mm / step_mm
    cw_px = cw_mm / step_mm

    # Step 3: Fine least-squares refinement against ALL detected physical edge peaks within +/- 0.22 * pitch!
    # Edge model in index coordinates:
    #   neg_edge(k) = c0_px + k * p_px - 0.5 * cw_px
    #   pos_edge(k) = c0_px + k * p_px + 0.5 * cw_px
    # Find valid slot indices k covered by the coordinate span.
    k_all_lo = int(np.floor((0.5 * cw_px - c_phase_px) / p_px)) - 1
    k_all_hi = int(np.ceil((n - 1 - 0.5 * cw_px - c_phase_px) / p_px)) + 1

    # Iterative least-squares refinement (3 iterations)
    c0_px = c_phase_px
    tol_px = 0.22 * p_px
    matched_res_px: list[float] = []
    matched_ks: list[int] = []

    for _it in range(3):
        A_rows, b_vals, ks_here = [], [], []
        for idx_f in neg_idx:
            k_near = int(round((idx_f + 0.5 * cw_px - c0_px) / p_px))
            pred = c0_px + k_near * p_px - 0.5 * cw_px
            if abs(idx_f - pred) <= tol_px:
                A_rows.append([1.0, float(k_near), -0.5])
                b_vals.append(idx_f)
                ks_here.append(k_near)
        for idx_f in pos_idx:
            k_near = int(round((idx_f - 0.5 * cw_px - c0_px) / p_px))
            pred = c0_px + k_near * p_px + 0.5 * cw_px
            if abs(idx_f - pred) <= tol_px:
                A_rows.append([1.0, float(k_near), +0.5])
                b_vals.append(idx_f)
                ks_here.append(k_near)
        if len(A_rows) >= 4 and len(set(ks_here)) >= 2:
            A = np.asarray(A_rows, dtype=np.float64)
            bv = np.asarray(b_vals, dtype=np.float64)
            sol, _, _, _ = np.linalg.lstsq(A, bv, rcond=None)
            c0_new, p_new, cw_new = float(sol[0]), float(sol[1]), float(sol[2])
            if (p_lo / step_mm <= p_new <= p_hi / step_mm
                    and cw_frac_range[0] * p_new <= cw_new <= cw_frac_range[1] * p_new):
                c0_px, p_px, cw_px = c0_new, p_new, cw_new
            matched_res_px = list(np.abs(A @ np.array([c0_px, p_px, cw_px]) - bv))
            matched_ks = ks_here

    # Determine the active contiguous slot range [k_min .. k_max] that actually has channel-edge evidence!
    active_ks = []
    edge_strength_thr = 0.20 * max(float(np.percentile(neg_s, 97)), float(np.percentile(pos_s, 97)), 1.0)
    for k in range(k_all_lo, k_all_hi + 1):
        i_l = int(round(c0_px + k * p_px - 0.5 * cw_px))
        i_r = int(round(c0_px + k * p_px + 0.5 * cw_px))
        i_c = int(round(c0_px + k * p_px))
        if i_c < 0 or i_c >= n:
            continue
        # Check strong neg peak near i_l OR strong pos peak near i_r
        rad = max(2, int(round(0.9 / step_mm)))
        s_l = float(neg_s[max(0, i_l - rad):min(n, i_l + rad + 1)].max()) if 0 <= i_l < n else 0.0
        s_r = float(pos_s[max(0, i_r - rad):min(n, i_r + rad + 1)].max()) if 0 <= i_r < n else 0.0
        if s_l >= edge_strength_thr and s_r >= edge_strength_thr:
            active_ks.append(k)
        elif k in matched_ks and max(s_l, s_r) >= 0.8 * edge_strength_thr:
            active_ks.append(k)

    if active_ks:
        k_min, k_max = min(active_ks), max(active_ks)
    else:
        # Fallback: slots strictly inside the ROI
        k_min = int(np.ceil((0.5 * cw_px - c0_px) / p_px))
        k_max = int(np.floor((n - 1 - 0.5 * cw_px - c0_px) / p_px))

    n_slots = max(1, k_max - k_min + 1)
    # In Python slice indexing [c0:c1], the symmetric edge transition of a step sits at (c0 - 0.5) and (c1 - 0.5),
    # so the continuous slice midpoint (c0 + c1)/2 is +0.5 px beyond the Sobel edge midpoint!
    first_center_idx = c0_px + k_min * p_px + 0.5
    # Linear interpolation of physical coordinate at first_center_idx
    sign_dir = 1.0 if coords_mm[-1] >= coords_mm[0] else -1.0
    origin_coord = float(coords_mm[0] + sign_dir * first_center_idx * step_mm)
    rms_mm = float(np.sqrt(np.mean(np.square(matched_res_px))) * step_mm) if matched_res_px else float("nan")
    return float(p_px * step_mm), origin_coord, float(cw_px * step_mm), n_slots, rms_mm, len(matched_res_px)


def fit_orthogonal_grid(
    stitched_top: StitchedLayer,
    roi_bounds_mm: tuple[float, float, float, float] | None = None,
    pitch_range_mm: tuple[float, float] = (5.5, 13.0),
    cw_frac_range: tuple[float, float] = (0.38, 0.72),
    max_theta_deg: float = 2.5,
) -> GridGeometry:
    """Fit an orthogonal laser-cut grid (theta, pitch, origin, channel width, wall width) from appearance alone.

    `roi_bounds_mm` is optional `(x_min, x_max, y_min, y_max)` restricting the fit to the maze interior
    (excluding outer frame silhouettes or handles).
    """
    m = stitched_top.mm_per_px
    h, w = stitched_top.shape
    x0, y1 = stitched_top.origin_mm
    xs_full = x0 + np.arange(w, dtype=np.float64) * m
    ys_full = y1 - np.arange(h, dtype=np.float64) * m

    if roi_bounds_mm is not None:
        rx0, rx1, ry0, ry1 = roi_bounds_mm
        c0 = max(0, int(np.floor((rx0 - x0) / m)))
        c1 = min(w, int(np.ceil((rx1 - x0) / m)))
        r0 = max(0, int(np.floor((y1 - ry1) / m)))
        r1 = min(h, int(np.ceil((y1 - ry0) / m)))
    else:
        c0, c1, r0, r1 = 0, w, 0, h

    gray = cv2.cvtColor(stitched_top.bgr[r0:r1, c0:c1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    seen = stitched_top.seen_mask[r0:r1, c0:c1]
    xs = xs_full[c0:c1]
    ys = ys_full[r0:r1]

    # Erode `seen` slightly so artificial seen/unseen borders never masquerade as physical laser-cut edges!
    k_er = max(3, int(round(0.6 / m)) | 1)
    seen_in = cv2.erode(seen.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er))) > 0
    if seen_in.sum() < 100:
        seen_in = seen

    g_blur = cv2.GaussianBlur(gray, (3, 3), 0.7)
    gx0 = cv2.Sobel(g_blur, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy0 = cv2.Sobel(g_blur, cv2.CV_32F, 0, 1, ksize=3) * 0.25

    # Estimate small grid orientation angle theta_deg by maximizing orthogonal gradient alignment.
    best_th, best_align = 0.0, -1.0
    if max_theta_deg > 0.0:
        gxv = gx0[seen_in]
        gyv = gy0[seen_in]
        mag = np.hypot(gxv, gyv)
        strong = mag > float(np.percentile(mag, 75)) if len(mag) > 50 else np.ones_like(mag, dtype=bool)
        gxs, gys = gxv[strong], gyv[strong]
        for th in np.linspace(-max_theta_deg, max_theta_deg, 51):
            rad = np.deg2rad(th)
            ct, st = np.cos(rad), np.sin(rad)
            u = ct * gxs + st * gys
            v = -st * gxs + ct * gys
            # Maximize alignment along u or v (cos(4*alpha) = (u^4 + v^4 - 6 u^2 v^2) / (u^2 + v^2)^2)
            score = float(np.mean(np.abs(u) ** 2 - 2.0 * np.abs(u * v) + np.abs(v) ** 2))
            if score > best_align:
                best_align = score
                best_th = float(th)

    # Rotate gradient images by -best_th if non-trivial so comb projection is strictly axis-aligned.
    if abs(best_th) > 0.15:
        rh, rw = gray.shape
        M = cv2.getRotationMatrix2D((rw * 0.5, rh * 0.5), -best_th, 1.0)
        g_rot = cv2.warpAffine(g_blur, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        s_rot = cv2.warpAffine(seen_in.astype(np.uint8), M, (rw, rh), flags=cv2.INTER_NEAREST) > 0
        gx = cv2.Sobel(g_rot, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(g_rot, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        mask = s_rot
    else:
        gx, gy, mask = gx0, gy0, seen_in

    # Project signed gradients onto x and y (normalized by seen pixel count per col/row).
    col_den = np.maximum(mask.sum(axis=0), 1).astype(np.float64)
    row_den = np.maximum(mask.sum(axis=1), 1).astype(np.float64)
    neg_x = np.where(mask, np.maximum(0.0, -gx), 0.0).sum(axis=0) / col_den
    pos_x = np.where(mask, np.maximum(0.0, +gx), 0.0).sum(axis=0) / col_den
    neg_y = np.where(mask, np.maximum(0.0, -gy), 0.0).sum(axis=1) / row_den
    pos_y = np.where(mask, np.maximum(0.0, +gy), 0.0).sum(axis=1) / row_den

    px, x_orig, cwx, n_cols, rms_x, n_ex = _fit_1d_signed_comb(xs, neg_x, pos_x, pitch_range_mm, cw_frac_range, m)
    py, y_orig, cwy, n_rows, rms_y, n_ey = _fit_1d_signed_comb(ys, neg_y, pos_y, pitch_range_mm, cw_frac_range, m)

    all_rms = [v for v in (rms_x, rms_y) if np.isfinite(v)]
    rms_tot = float(np.sqrt(np.mean(np.square(all_rms)))) if all_rms else float("nan")
    return GridGeometry(
        theta_deg=best_th,
        pitch_x_mm=px,
        pitch_y_mm=py,
        origin_x_mm=x_orig,
        origin_y_mm=y_orig,
        channel_width_x_mm=cwx,
        channel_width_y_mm=cwy,
        wall_width_x_mm=px - cwx,
        wall_width_y_mm=py - cwy,
        n_cols=n_cols,
        n_rows=n_rows,
        edge_fit_rms_x_mm=rms_x if np.isfinite(rms_x) else 0.0,
        edge_fit_rms_y_mm=rms_y if np.isfinite(rms_y) else 0.0,
        edge_fit_rms_mm=rms_tot if np.isfinite(rms_tot) else 0.0,
        n_edges_x=n_ex,
        n_edges_y=n_ey,
    )


def _rect_slices(
    x_a: float, x_b: float, y_lo: float, y_hi: float,
    origin_mm: tuple[float, float], m: float, shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Convert metric box [x_a, x_b] x [y_lo, y_hi] to clipped pixel slices (r0, r1, c0, c1)."""
    h, w = shape
    x0, y1 = origin_mm
    c0 = max(0, int(round((x_a - x0) / m)))
    c1 = min(w, int(round((x_b - x0) / m)))
    r0 = max(0, int(round((y1 - y_hi) / m)))
    r1 = min(h, int(round((y1 - y_lo) / m)))
    return r0, r1, c0, c1


def _fit_top_surface_field(
    gray: np.ndarray,
    seen: np.ndarray,
    geom: GridGeometry,
    origin_mm: tuple[float, float],
    m: float,
) -> np.ndarray:
    """Fit a smooth 2D coplanar top-surface brightness field from grid corner pillars and outer border walls.

    Corner pillars (and outer walls framing the grid) sit at the raised top surface z = d_top. Sampling their
    median brightness and fitting a smooth low-order quadratic surface gives the exact local top-wall brightness
    at every (x, y), immune to lighting gradients and unaffected even if a recessed cream floor lies inside channels.
    """
    h, w = gray.shape
    pts_x, pts_y, pts_l = [], [], []
    # Sample interior + border corner pillars at (r + 0.5, c + 0.5) for r in [-1..n_rows-1], c in [-1..n_cols-1].
    hwx = max(0.5, 0.32 * geom.wall_width_x_mm)
    hwy = max(0.5, 0.32 * geom.wall_width_y_mm)
    for r in range(-1, geom.n_rows):
        yc = geom.origin_y_mm - (r + 0.5) * geom.pitch_y_mm
        for c in range(-1, geom.n_cols):
            xc = geom.origin_x_mm + (c + 0.5) * geom.pitch_x_mm
            r0, r1, c0, c1 = _rect_slices(xc - hwx, xc + hwx, yc - hwy, yc + hwy, origin_mm, m, (h, w))
            if r1 <= r0 or c1 <= c0:
                continue
            sm = seen[r0:r1, c0:c1]
            if sm.mean() < 0.45:
                continue
            pts_x.append(xc)
            pts_y.append(yc)
            pts_l.append(float(np.median(gray[r0:r1, c0:c1][sm])))

    yy, xx = np.mgrid[0:h, 0:w]
    x_grid = origin_mm[0] + xx * m
    y_grid = origin_mm[1] - yy * m

    if len(pts_l) < 6:
        # Fallback to high percentile of seen pixels.
        val = float(np.percentile(gray[seen], 88)) if np.any(seen) else 150.0
        return np.full((h, w), val, dtype=np.float32)

    px = np.asarray(pts_x, dtype=np.float64)
    py = np.asarray(pts_y, dtype=np.float64)
    pl = np.asarray(pts_l, dtype=np.float64)

    # Fit a robust planar illumination field (a + b*x + c*y) via IRLS so extrapolation to outer borders stays stable
    # and any cut-out dark pillars (e.g. 2x2 rooms) are rejected.
    xm, ym = float(px.mean()), float(py.mean())
    xs = max(float(px.std()), 10.0)
    ys = max(float(py.std()), 10.0)
    xn, yn = (px - xm) / xs, (py - ym) / ys
    A = np.column_stack([np.ones_like(xn), xn, yn])
    keep = pl >= float(np.percentile(pl, 25))
    coef = np.zeros(3, dtype=np.float64)
    for _ in range(3):
        if keep.sum() < 4:
            keep = np.ones_like(pl, dtype=bool)
        coef, _, _, _ = np.linalg.lstsq(A[keep], pl[keep], rcond=None)
        pred = A @ coef
        res = pl - pred
        keep = res >= -8.0

    xgn = (x_grid - xm) / xs
    ygn = (y_grid - ym) / ys
    field_2d = coef[0] + coef[1] * xgn + coef[2] * ygn
    return np.clip(field_2d, 20.0, 255.0).astype(np.float32)


def classify_orthogonal_grid(
    stitched_top: StitchedLayer,
    geom: GridGeometry,
    stitched_recess: StitchedLayer | None = None,
    min_seen_frac: float = 0.68,
    min_seen_count: int = 2,
    luma_ratio_wall: float = 0.90,
    luma_drop_wall: float = 14.0,
    std_dynamic_thresh: float = 22.0,
) -> GridClassification:
    """Classify every cell, edge, and pillar of `geom` using top-surface illumination, rim shadows, and parallax.

    All classification cues come strictly from appearance and multi-view geometry (never pin tracks).
    Unseen cells and edges (`seen_frac < min_seen_frac` or `evidence_frames < min_seen_count`) stay `UNSEEN`.
    """
    m = stitched_top.mm_per_px
    h, w = stitched_top.shape
    origin = stitched_top.origin_mm
    seen = stitched_top.seen_mask
    gray = cv2.cvtColor(stitched_top.bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    g_blur = cv2.GaussianBlur(gray, (3, 3), 0.7)
    gx = cv2.Sobel(g_blur, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(g_blur, cv2.CV_32F, 0, 1, ksize=3) * 0.25

    top_field = _fit_top_surface_field(gray, seen, geom, origin, m)

    # Optional two-depth parallax std comparison (resample stitched_recess onto stitched_top's exact pixel grid if needed).
    std_rec_map: np.ndarray | None = None
    if stitched_recess is not None:
        if (stitched_recess.shape == stitched_top.shape
                and stitched_recess.origin_mm == stitched_top.origin_mm
                and abs(stitched_recess.mm_per_px - m) < 1e-6):
            std_rec_map = stitched_recess.gray_std
        else:
            # Map stitched_top pixels -> mm -> stitched_recess pixels
            M_rec = stitched_recess.T_px_from_mm @ stitched_top.T_mm_from_px
            std_rec_map = cv2.warpAffine(stitched_recess.gray_std, M_rec[:2], (w, h),
                                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _sample_box(xa: float, xb: float, ya: float, yb: float, inset_mm: float = 0.55):
        r0, r1, c0, c1 = _rect_slices(xa, xb, ya, yb, origin, m, (h, w))
        if r1 <= r0 or c1 <= c0:
            return 0.0, 0, None, None, None, None
        sm_full = seen[r0:r1, c0:c1]
        seen_frac = float(sm_full.mean())
        ev_frames = int(np.median(stitched_top.seen_count[r0:r1, c0:c1][sm_full])) if np.any(sm_full) else 0
        # Core box inset from edges to measure interior surface cleanly away from rim shadows.
        in_x = min(inset_mm, 0.25 * (xb - xa))
        in_y = min(inset_mm, 0.25 * (yb - ya))
        cr0, cr1, cc0, cc1 = _rect_slices(xa + in_x, xb - in_x, ya + in_y, yb - in_y, origin, m, (h, w))
        if cr1 <= cr0 or cc1 <= cc0 or not np.any(seen[cr0:cr1, cc0:cc1]):
            cr0, cr1, cc0, cc1 = r0, r1, c0, c1
        sm = seen[cr0:cr1, cc0:cc1]
        if not np.any(sm):
            return seen_frac, ev_frames, None, None, None, None
        g_med = float(np.median(gray[cr0:cr1, cc0:cc1][sm]))
        t_med = float(np.median(top_field[cr0:cr1, cc0:cc1][sm]))
        s_top = float(np.median(stitched_top.gray_std[cr0:cr1, cc0:cc1][sm]))
        s_rec = float(np.median(std_rec_map[cr0:cr1, cc0:cc1][sm])) if std_rec_map is not None else None
        return seen_frac, ev_frames, g_med / max(t_med, 1.0), t_med - g_med, s_top, s_rec

    def _rim_edge_mean(arr: np.ndarray, xa: float, xb: float, ya: float, yb: float) -> float:
        r0, r1, c0, c1 = _rect_slices(xa, xb, ya, yb, origin, m, (h, w))
        if r1 <= r0 or c1 <= c0:
            return 0.0
        sm = seen[r0:r1, c0:c1]
        if sm.sum() < 4:
            return 0.0
        return float(np.mean(np.maximum(0.0, arr[r0:r1, c0:c1][sm])))

    def _decide_state(
        kind: str,
        seen_frac: float,
        ev_frames: int,
        l_ratio: float | None,
        l_drop: float | None,
        s_top: float | None,
        s_rec: float | None,
        rim_across: float | None,
        rim_along: float | None,
    ) -> str:
        if seen_frac < min_seen_frac or ev_frames < min_seen_count or l_ratio is None or l_drop is None:
            return "unseen"

        # 1. Very dark cut-through cavity (e.g. black back behind channel) -> CHANNEL immediately.
        if l_ratio < 0.55:
            return "channel"

        # 2. For edge bridges (H/V passages between two cells), test laser-cut rim continuity with flanking pillars!
        #    This physical cue is independent of floor colour (works identically on cream-over-cream AND black cutouts):
        #    - A cut-through passage has strong step-down/step-up drop-shadow gradients across its rims facing the two
        #      flanking pillars (`rim_across` large) and weak gradients along the channel axis (`rim_along` near 0).
        #    - A solid wall bridge is continuous coplanar wood with its flanking pillars (`rim_across` near 0), and
        #      has strong step edges facing the open cells on its sides (`rim_along` large).
        if kind in ("h_edge", "v_edge") and rim_across is not None and rim_along is not None:
            if (rim_along - rim_across) >= 1.2 and rim_across <= 2.2 and l_ratio >= 0.62:
                return "wall"
            if (rim_across - rim_along) >= 2.0 and rim_across >= 3.2:
                return "channel"

        # 3. Clearly shadowed recessed surface (well below coplanar top pillars) -> CHANNEL.
        if l_ratio < 0.85 or l_drop > 20.0:
            return "channel"

        # 4. High dynamic/parallax variance at top depth -> CHANNEL (moving background or recessed parallax!).
        if s_top is not None and s_top >= std_dynamic_thresh:
            if s_rec is None or s_rec <= s_top + 2.0:
                return "channel"

        # 5. Two-depth parallax tie-breaker for marginal cream-on-cream patches:
        #    If the patch is noticeably sharper/more consistent at d_recess than at d_top, it sits on the recess!
        if s_top is not None and s_rec is not None and (s_top - s_rec) >= 2.5 and l_ratio < 0.945:
            return "channel"

        # 6. Top-surface brightness match to coplanar pillars!
        if l_ratio >= luma_ratio_wall and l_drop <= luma_drop_wall:
            return "wall"
        return "channel"

    cwx, cwy = geom.channel_width_x_mm, geom.channel_width_y_mm
    wwx, wwy = geom.wall_width_x_mm, geom.wall_width_y_mm
    rim_half = 0.65  # mm strip centered on each grid boundary line to measure step-edge gradient

    # 1. Classify cells (r, c)
    cells: list[GridElement] = []
    for r in range(geom.n_rows):
        for c in range(geom.n_cols):
            xc, yc = geom.cell_center_mm(r, c)
            sf, ev, lr, ld, st, sr = _sample_box(xc - 0.5 * cwx, xc + 0.5 * cwx, yc - 0.5 * cwy, yc + 0.5 * cwy)
            state = _decide_state("cell", sf, ev, lr, ld, st, sr, None, None)
            cells.append(GridElement("cell", (r, c), (xc, yc), state, sf, ev, lr, ld, None, None, st, sr))

    # 2. Classify horizontal passages H(r, c) connecting cell (r, c) <-> (r, c+1)
    h_edges: list[GridElement] = []
    for r in range(geom.n_rows):
        for c in range(geom.n_cols - 1):
            xc = geom.origin_x_mm + (c + 0.5) * geom.pitch_x_mm
            yc = geom.origin_y_mm - r * geom.pitch_y_mm
            xa, xb = xc - 0.5 * wwx, xc + 0.5 * wwx
            ya, yb = yc - 0.5 * cwy, yc + 0.5 * cwy
            sf, ev, lr, ld, st, sr = _sample_box(xa, xb, ya, yb)
            # Rim ACROSS (top & bottom edges separating this horizontal channel from upper/lower pillars):
            # Entering channel downward across y=yb -> gy < 0 (-gy); exiting across y=ya -> gy > 0 (+gy).
            rim_top = _rim_edge_mean(-gy, xa + 0.4, xb - 0.4, yb - rim_half, yb + rim_half)
            rim_bot = _rim_edge_mean(+gy, xa + 0.4, xb - 0.4, ya - rim_half, ya + rim_half)
            rim_across = 0.5 * (rim_top + rim_bot)
            # Rim ALONG (left & right edges if this is a solid vertical wall facing open cells left/right):
            # Entering wall from left cell across x=xa -> gx > 0 (+gx); exiting wall to right cell across x=xb -> gx < 0 (-gx).
            rim_l = _rim_edge_mean(+gx, xa - rim_half, xa + rim_half, ya + 0.4, yb - 0.4)
            rim_r = _rim_edge_mean(-gx, xb - rim_half, xb + rim_half, ya + 0.4, yb - 0.4)
            rim_along = 0.5 * (rim_l + rim_r)
            state = _decide_state("h_edge", sf, ev, lr, ld, st, sr, rim_across, rim_along)
            h_edges.append(GridElement("h_edge", (r, c), (xc, yc), state, sf, ev, lr, ld, rim_across, rim_along, st, sr))

    # 3. Classify vertical passages V(r, c) connecting cell (r, c) <-> (r+1, c)
    v_edges: list[GridElement] = []
    for r in range(geom.n_rows - 1):
        for c in range(geom.n_cols):
            xc = geom.origin_x_mm + c * geom.pitch_x_mm
            yc = geom.origin_y_mm - (r + 0.5) * geom.pitch_y_mm
            xa, xb = xc - 0.5 * cwx, xc + 0.5 * cwx
            ya, yb = yc - 0.5 * wwy, yc + 0.5 * wwy
            sf, ev, lr, ld, st, sr = _sample_box(xa, xb, ya, yb)
            # Rim ACROSS (left & right edges separating this vertical channel from left/right pillars):
            # Entering channel rightward across x=xa -> gx < 0 (-gx); exiting across x=xb -> gx > 0 (+gx).
            rim_l = _rim_edge_mean(-gx, xa - rim_half, xa + rim_half, ya + 0.4, yb - 0.4)
            rim_r = _rim_edge_mean(+gx, xb - rim_half, xb + rim_half, ya + 0.4, yb - 0.4)
            rim_across = 0.5 * (rim_l + rim_r)
            # Rim ALONG (top & bottom edges if this is a solid horizontal wall facing open cells above/below):
            # Entering wall downward across y=yb -> gy > 0 (+gy); exiting wall downward across y=ya -> gy < 0 (-gy).
            rim_t = _rim_edge_mean(+gy, xa + 0.4, xb - 0.4, yb - rim_half, yb + rim_half)
            rim_b = _rim_edge_mean(-gy, xa + 0.4, xb - 0.4, ya - rim_half, ya + rim_half)
            rim_along = 0.5 * (rim_t + rim_b)
            state = _decide_state("v_edge", sf, ev, lr, ld, st, sr, rim_across, rim_along)
            v_edges.append(GridElement("v_edge", (r, c), (xc, yc), state, sf, ev, lr, ld, rim_across, rim_along, st, sr))

    # 4. Classify interior corner pillars P(r, c) at (r+0.5, c+0.5)
    h_map = {e.index: e.state for e in h_edges}
    v_map = {e.index: e.state for e in v_edges}
    pillars: list[GridElement] = []
    for r in range(geom.n_rows - 1):
        for c in range(geom.n_cols - 1):
            xc = geom.origin_x_mm + (c + 0.5) * geom.pitch_x_mm
            yc = geom.origin_y_mm - (r + 0.5) * geom.pitch_y_mm
            xa, xb = xc - 0.5 * wwx, xc + 0.5 * wwx
            ya, yb = yc - 0.5 * wwy, yc + 0.5 * wwy
            sf, ev, lr, ld, st, sr = _sample_box(xa, xb, ya, yb, inset_mm=0.45)
            adj_states = (h_map.get((r, c)), h_map.get((r + 1, c)), v_map.get((r, c)), v_map.get((r, c + 1)))
            # Corner pillars are solid wood unless ALL 4 surrounding passages are open (a 2x2 room) AND deeply recessed.
            if sf < min_seen_frac or ev < min_seen_count or lr is None or ld is None:
                state = "wall" if "wall" in adj_states else "unseen"
            elif all(s == "channel" for s in adj_states) and (lr < 0.80 or ld > 25.0):
                state = "channel"
            else:
                state = "wall"
            pillars.append(GridElement("pillar", (r, c), (xc, yc), state, sf, ev, lr, ld, None, None, st, sr))

    # 5. Render the crisp metric raster at stitched_top.mm_per_px!
    #    - Outside the fitted maze grid bounding box (outer frame walls & tab): top-surface ratio classification.
    #    - Inside the fitted maze grid bounding box: exact straight orthogonal laser-cut geometry from the grid!
    labels = np.full((h, w), UNSEEN, dtype=np.uint8)
    rel_all = gray / np.maximum(top_field, 1.0)
    is_wall_bg = seen & (rel_all >= 0.87) & ((top_field - gray) <= 18.0) & (gray >= 0.50 * float(np.percentile(top_field[seen], 50)))
    labels[seen] = CHANNEL
    labels[is_wall_bg] = WALL

    # Paint exact grid bounding box [gx0, gx1] x [gy0, gy1] from classified cells, edges, and pillars!
    gx0 = geom.origin_x_mm - 0.5 * cwx
    gx1 = geom.origin_x_mm + (geom.n_cols - 1) * geom.pitch_x_mm + 0.5 * cwx
    gy1 = geom.origin_y_mm + 0.5 * cwy
    gy0 = geom.origin_y_mm - (geom.n_rows - 1) * geom.pitch_y_mm - 0.5 * cwy
    gr0, gr1, gc0, gc1 = _rect_slices(gx0, gx1, gy0, gy1, origin, m, (h, w))
    # Initialize grid interior to UNSEEN so nothing inside the grid is ever silently filled without evidence!
    labels[gr0:gr1, gc0:gc1] = UNSEEN

    state_code = {"unseen": UNSEEN, "wall": WALL, "channel": CHANNEL}

    def _paint(xa: float, xb: float, ya: float, yb: float, st_str: str) -> None:
        r0, r1, c0, c1 = _rect_slices(xa, xb, ya, yb, origin, m, (h, w))
        if r1 > r0 and c1 > c0:
            labels[r0:r1, c0:c1] = state_code[st_str]

    for e in pillars:
        xc, yc = e.center_mm
        _paint(xc - 0.5 * wwx, xc + 0.5 * wwx, yc - 0.5 * wwy, yc + 0.5 * wwy, e.state)
    for e in h_edges:
        xc, yc = e.center_mm
        _paint(xc - 0.5 * wwx, xc + 0.5 * wwx, yc - 0.5 * cwy, yc + 0.5 * cwy, e.state)
    for e in v_edges:
        xc, yc = e.center_mm
        _paint(xc - 0.5 * cwx, xc + 0.5 * cwx, yc - 0.5 * wwy, yc + 0.5 * wwy, e.state)
    for e in cells:
        xc, yc = e.center_mm
        _paint(xc - 0.5 * cwx, xc + 0.5 * cwx, yc - 0.5 * cwy, yc + 0.5 * cwy, e.state)

    # Also enforce: any pixel outside the grid box that was not seen stays UNSEEN.
    seen_grid_mask = labels != UNSEEN
    seen_n = int(seen_grid_mask.sum())
    wall_n = int((labels == WALL).sum())
    chan_n = int((labels == CHANNEL).sum())
    cl = ClassifiedLayer(
        id=stitched_top.id,
        stitched=stitched_top,
        labels=labels,
        wall_threshold=float(luma_ratio_wall),
        seen_share=seen_n / max(h * w, 1),
        wall_share_of_seen=wall_n / max(seen_n, 1),
        channel_share_of_seen=chan_n / max(seen_n, 1),
        pin_in_channel_share=None,
    )
    return GridClassification(
        id=stitched_top.id,
        geometry=geom,
        cells=cells,
        h_edges=h_edges,
        v_edges=v_edges,
        pillars=pillars,
        classified_layer=cl,
        top_surface_field=top_field,
    )


def render_grid_overlay(gc: GridClassification) -> np.ndarray:
    """Draw the fitted grid lines, cell states, and unseen badges onto a copy of stitched_top.bgr for visual QA."""
    vis = gc.classified_layer.stitched.bgr.copy()
    m = gc.classified_layer.stitched.mm_per_px
    x0, y1 = gc.classified_layer.stitched.origin_mm
    g = gc.geometry
    h, w = vis.shape[:2]

    def _to_px(xm: float, ym: float) -> tuple[int, int]:
        return int(round((xm - x0) / m)), int(round((y1 - ym) / m))

    # Draw fitted channel boundaries (thin cyan lines)
    gy_top = g.origin_y_mm + 0.5 * g.channel_width_y_mm
    gy_bot = g.origin_y_mm - (g.n_rows - 1) * g.pitch_y_mm - 0.5 * g.channel_width_y_mm
    gx_left = g.origin_x_mm - 0.5 * g.channel_width_x_mm
    gx_right = g.origin_x_mm + (g.n_cols - 1) * g.pitch_x_mm + 0.5 * g.channel_width_x_mm

    for c in range(g.n_cols):
        xc = g.origin_x_mm + c * g.pitch_x_mm
        for xe in (xc - 0.5 * g.channel_width_x_mm, xc + 0.5 * g.channel_width_x_mm):
            p0, p1 = _to_px(xe, gy_top), _to_px(xe, gy_bot)
            cv2.line(vis, p0, p1, (220, 220, 40), 1, cv2.LINE_AA)
    for r in range(g.n_rows):
        yc = g.origin_y_mm - r * g.pitch_y_mm
        for ye in (yc - 0.5 * g.channel_width_y_mm, yc + 0.5 * g.channel_width_y_mm):
            p0, p1 = _to_px(gx_left, ye), _to_px(gx_right, ye)
            cv2.line(vis, p0, p1, (220, 220, 40), 1, cv2.LINE_AA)

    # Mark open graph edges in green, walls in red dot, unseen in magenta X!
    for e in gc.cells:
        px, py = _to_px(*e.center_mm)
        if 0 <= px < w and 0 <= py < h:
            if e.state == "channel":
                cv2.circle(vis, (px, py), 4, (80, 235, 80), -1, cv2.LINE_AA)
            elif e.state == "wall":
                cv2.circle(vis, (px, py), 4, (60, 60, 235), -1, cv2.LINE_AA)
            else:
                cv2.drawMarker(vis, (px, py), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
    for e in gc.h_edges + gc.v_edges:
        px, py = _to_px(*e.center_mm)
        if 0 <= px < w and 0 <= py < h:
            if e.state == "channel":
                cv2.circle(vis, (px, py), 3, (80, 235, 80), -1, cv2.LINE_AA)
            elif e.state == "unseen":
                cv2.drawMarker(vis, (px, py), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 9, 2)
    return vis
