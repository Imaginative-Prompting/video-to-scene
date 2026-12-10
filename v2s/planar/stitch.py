"""Depth-corrected 0.1 mm/px metric raster stitching for sliding layers and recessed check layers.

Each frame is warped in ONE single projective pass directly from its source image into the target layer's own
metric coordinate frame using `H_layer = homography_at_depth(H_frame, K, depth_mm)` composed with the layer's
measured 1D translation `-shift_mm`. Occluders (rigid frame, pins, hands, borders) are masked out per frame,
and pixels are weighted by viewing obliquity (`cos(theta)^2`) and sharpness so crisp face-on views dominate
while oblique views fill newly revealed regions without parallax smear.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import cv2
import numpy as np

from v2s.planar.depth import homography_at_depth, view_cos_angle
from v2s.planar.frame import CanonicalFrame, FrameRegistration

UNSEEN = 0
WALL = 1
CHANNEL = 2


@dataclass
class StitchedLayer:
    id: str
    mm_per_px: float
    origin_mm: tuple[float, float]       # (x_min_mm, y_max_mm) in the layer's own coordinate frame
    depth_mm: float
    bgr: np.ndarray                      # (H, W, 3) uint8 stitched colour image
    gray_std: np.ndarray                 # (H, W) float32 weighted temporal std of brightness (highlights moving background!)
    seen_count: np.ndarray               # (H, W) int32 number of frames that saw each pixel
    weight_sum: np.ndarray               # (H, W) float32 total observation weight
    n_frames_used: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.bgr.shape[0]), int(self.bgr.shape[1])

    @property
    def seen_mask(self) -> np.ndarray:
        return self.seen_count > 0

    @property
    def T_mm_from_px(self) -> np.ndarray:
        x0, y1 = self.origin_mm
        m = self.mm_per_px
        return np.array([[m, 0.0, x0], [0.0, -m, y1], [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def T_px_from_mm(self) -> np.ndarray:
        s = 1.0 / self.mm_per_px
        x0, y1 = self.origin_mm
        return np.array([[s, 0.0, -x0 * s], [0.0, -s, y1 * s], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass
class ClassifiedLayer:
    id: str
    stitched: StitchedLayer
    labels: np.ndarray                   # (H, W) uint8: 0=UNSEEN, 1=WALL, 2=CHANNEL
    wall_threshold: float
    seen_share: float
    wall_share_of_seen: float
    channel_share_of_seen: float
    pin_in_channel_share: float | None = None

    def to_meta(self) -> dict:
        h, w = self.labels.shape
        return dict(
            id=self.id,
            mm_per_px=self.stitched.mm_per_px,
            size_px=[w, h],
            origin_mm=[round(float(self.stitched.origin_mm[0]), 3), round(float(self.stitched.origin_mm[1]), 3)],
            bounds_mm=dict(
                x_min=round(float(self.stitched.origin_mm[0]), 3),
                x_max=round(float(self.stitched.origin_mm[0] + w * self.stitched.mm_per_px), 3),
                y_min=round(float(self.stitched.origin_mm[1] - h * self.stitched.mm_per_px), 3),
                y_max=round(float(self.stitched.origin_mm[1]), 3),
            ),
            depth_mm=round(float(self.stitched.depth_mm), 3),
            n_frames_used=self.stitched.n_frames_used,
            label_codes=dict(unseen=UNSEEN, wall=WALL, channel=CHANNEL),
            seen_share=round(float(self.seen_share), 4),
            wall_share_of_seen=round(float(self.wall_share_of_seen), 4),
            channel_share_of_seen=round(float(self.channel_share_of_seen), 4),
            pin_in_channel_share=None if self.pin_in_channel_share is None else round(float(self.pin_in_channel_share), 4),
        )


def _translation_mm(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)


def stitch_layer_raster(
    id: str,
    frames: Sequence[tuple[int, np.ndarray]],
    registrations: Sequence[FrameRegistration],
    shifts_mm: Sequence[tuple[float, float] | None],
    K: np.ndarray | Sequence[np.ndarray],
    depth_mm: float,
    x_bounds_mm: tuple[float, float],
    y_bounds_mm: tuple[float, float],
    mm_per_px: float = 0.1,
    valid_mask_in_canonical: Callable[[int, np.ndarray, FrameRegistration], np.ndarray] | None = None,
    canonical: CanonicalFrame | None = None,
    min_view_cos: float = 0.65,
    obliquity_power: float = 8.0,
    lip_taper_mm: float = 0.0,
) -> StitchedLayer:
    """Stitch a metric raster at `mm_per_px` in the layer's own coordinate frame with exact depth parallax correction.

    `shifts_mm[i]` is `(dx_mm, dy_mm)` of the layer in canonical mm coordinates on frame `i` (or None to skip).
    `valid_mask_in_canonical(i, bgr, reg)` (optional) returns a boolean mask in `canonical`'s pixel grid indicating
    which canonical pixels are unobstructed (not covered by the rigid front frame, pins, or hands).
    """
    x0, x1 = float(x_bounds_mm[0]), float(x_bounds_mm[1])
    y0, y1 = float(y_bounds_mm[0]), float(y_bounds_mm[1])
    w = max(2, int(round((x1 - x0) / mm_per_px)))
    h = max(2, int(round((y1 - y0) / mm_per_px)))
    origin_mm = (x0, y1)

    T_mm_from_out = np.array([[mm_per_px, 0.0, x0], [0.0, -mm_per_px, y1], [0.0, 0.0, 1.0]], dtype=np.float64)

    bgr_sum = np.zeros((h, w, 3), dtype=np.float64)
    g_sum = np.zeros((h, w), dtype=np.float64)
    g2_sum = np.zeros((h, w), dtype=np.float64)
    wt_sum = np.zeros((h, w), dtype=np.float64)
    seen = np.zeros((h, w), dtype=np.int32)
    n_used = 0

    is_K_single = isinstance(K, np.ndarray) and K.ndim == 2
    for i, ((_ord, bgr), reg, sh) in enumerate(zip(frames, registrations, shifts_mm)):
        if not reg.ok or reg.H_img_from_mm is None or sh is None:
            continue
        K_i = K if is_K_single else K[i]
        vcos = view_cos_angle(reg.H_img_from_mm, K_i)
        if vcos < min_view_cos:
            continue

        dx, dy = float(sh[0]), float(sh[1])
        # Exact homography at layer depth: canonical_layer_mm -> image_px.
        H_d = homography_at_depth(reg.H_img_from_mm, K_i, depth_mm)
        # Layer local coord (xl, yl) sits at canonical coord (xl + dx, yl + dy).
        H_img_from_out = H_d @ _translation_mm(dx, dy) @ T_mm_from_out

        # Warp BGR directly from native/proxy source image in a single projective pass!
        warped = cv2.warpPerspective(bgr, H_img_from_out, (w, h),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        # Exact inside-source-frame mask (avoid black border bleed).
        src_ones = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        in_src = cv2.warpPerspective(src_ones, H_img_from_out, (w, h),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127

        vis = in_src
        border_wt = None
        if valid_mask_in_canonical is not None and canonical is not None:
            cmask = valid_mask_in_canonical(i, bgr, reg)
            # Project each layer pixel (xl, yl) at depth `depth_mm` through the camera onto the FRONT plane (z=0)
            # where the rigid frame and pins live! That handles parallax of the occluding front frame lip exactly!
            # x_front_px = T_px_from_mm * inv(H_frame) * H_d * [xl+dx, yl+dy, 1]
            H_front_from_out = canonical.T_px_from_mm @ reg.H_mm_from_img @ H_img_from_out
            vis_front_u8 = cv2.warpPerspective(cmask.astype(np.uint8) * 255, H_front_from_out, (w, h),
                                               flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            vis_front = vis_front_u8 > 127
            vis &= vis_front
            # Optionally down-weight pixels grazing within `lip_taper_mm` of an occluding front-frame lip so cast rim
            # shadows on grazing frames never drown out frames where the same pixel sits cleanly in an opening.
            if lip_taper_mm > 0.0 and np.any(vis):
                d_lip_mm = cv2.distanceTransform(vis.astype(np.uint8), cv2.DIST_L2, 3) * mm_per_px
                border_wt = np.clip(d_lip_mm / lip_taper_mm, 0.05, 1.0) ** 2

        if not np.any(vis):
            continue

        # Weight strongly by face-on viewing obliquity so oblique channel side-walls never smear face-on edges!
        base_wt = float((vcos ** obliquity_power) * max(reg.ecc_cc, 0.2))
        wf = warped.astype(np.float64)
        gf = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float64)

        if border_wt is not None:
            w_pix = base_wt * border_wt[vis].astype(np.float64)
            bgr_sum[vis] += w_pix[:, None] * wf[vis]
            g_sum[vis] += w_pix * gf[vis]
            g2_sum[vis] += w_pix * (gf[vis] ** 2)
            wt_sum[vis] += w_pix
        else:
            bgr_sum[vis] += base_wt * wf[vis]
            g_sum[vis] += base_wt * gf[vis]
            g2_sum[vis] += base_wt * (gf[vis] ** 2)
            wt_sum[vis] += base_wt
        seen[vis] += 1
        n_used += 1

    valid = wt_sum > 1e-9
    bgr_out = np.zeros((h, w, 3), dtype=np.uint8)
    bgr_out[valid] = np.clip(np.round(bgr_sum[valid] / wt_sum[valid, None]), 0, 255).astype(np.uint8)
    mean_g = np.zeros((h, w), dtype=np.float64)
    mean_g[valid] = g_sum[valid] / wt_sum[valid]
    var_g = np.zeros((h, w), dtype=np.float64)
    var_g[valid] = np.maximum(0.0, g2_sum[valid] / wt_sum[valid] - mean_g[valid] ** 2)
    std_g = np.sqrt(var_g).astype(np.float32)

    return StitchedLayer(
        id=id, mm_per_px=mm_per_px, origin_mm=origin_mm, depth_mm=depth_mm,
        bgr=bgr_out, gray_std=std_g, seen_count=seen, weight_sum=wt_sum.astype(np.float32),
        n_frames_used=n_used,
    )


def _local_wall_envelope(gray: np.ndarray, seen: np.ndarray, radius_px: int) -> np.ndarray:
    """Smooth upper-envelope (bright flush wall illumination field) across `seen` pixels."""
    # Downsample by 4x for fast large-radius morphological max + Gaussian smoothing.
    h, w = gray.shape
    ds = 4 if min(h, w) >= 120 else 1
    sh, sw = max(8, h // ds), max(8, w // ds)
    g_s = cv2.resize(np.where(seen, gray, 0.0).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(seen.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.3
    r = max(3, int(round(radius_px / ds)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    # Dilate slightly eroded brightness (avoid single bright glare pixel) -> local wall peak.
    g_clean = cv2.GaussianBlur(g_s, (3, 3), 0.8)
    g_clean[~m_s] = 0.0
    upper = cv2.dilate(g_clean, ker)
    # Normalized Gaussian smoothing of upper envelope over valid regions.
    sig = max(2.0, r * 0.7)
    num = cv2.GaussianBlur(upper * m_s.astype(np.float32), (0, 0), sig)
    den = cv2.GaussianBlur(m_s.astype(np.float32), (0, 0), sig)
    env_s = num / np.maximum(den, 1e-4)
    return cv2.resize(env_s, (w, h), interpolation=cv2.INTER_LINEAR)


def classify_layer_wall_channel(
    stitched: StitchedLayer,
    wall_bgr: np.ndarray | None = None,
    pin_points_layer_mm: Sequence[tuple[float, float]] | None = None,
    std_channel_thresh: float = 18.0,
    wall_luma_thresh: float | None = None,
    local_illum_mm: float = 0.0,
    rel_wall_thresh: float = 0.90,
    morph_close_mm: float = 0.25,
) -> ClassifiedLayer:
    """Classify a stitched metric layer raster into UNSEEN (0), WALL (1), and CHANNEL (2).

    When `local_illum_mm > 0`, normalizes brightness by the smooth local upper-wall illumination envelope (radius
    `local_illum_mm`) so ambient lighting gradients don't confuse recessed shadowed channels (e.g. a cream check
    layer visible 3 mm behind a cream maze) with flush top walls. Also uses temporal brightness std when a sliding
    layer moves over a patterned stationary background.
    """
    seen = stitched.seen_mask
    h, w = stitched.shape
    labels = np.full((h, w), UNSEEN, dtype=np.uint8)
    if not np.any(seen):
        return ClassifiedLayer(stitched.id, stitched, labels, 0.0, 0.0, 0.0, 0.0, None)

    gray = cv2.cvtColor(stitched.bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    if local_illum_mm > 0.0:
        env = _local_wall_envelope(gray, seen, max(5, int(round(local_illum_mm / stitched.mm_per_px))))
        rel = gray / np.maximum(env, 1.0)
        is_wall = seen & (rel >= rel_wall_thresh)
        # Also reject obviously dark pixels even if an isolated unseen/dark region has low local envelope.
        p85 = float(np.percentile(gray[seen], 85))
        is_wall &= gray >= 0.55 * p85
        thresh = float(rel_wall_thresh)
    elif wall_bgr is not None:
        ref = np.asarray(wall_bgr, dtype=np.float32)
        d_wall = np.linalg.norm(stitched.bgr.astype(np.float32) - ref[None, None, :], axis=2)
        if wall_luma_thresh is not None:
            is_wall = seen & (gray >= wall_luma_thresh) & (d_wall < 55.0)
            thresh = float(wall_luma_thresh)
        else:
            sim = np.clip(255.0 - d_wall * 1.5, 0, 255).astype(np.uint8)
            otsu_t, _ = cv2.threshold(sim[seen].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            is_wall = seen & (sim >= otsu_t)
            thresh = float(otsu_t)
    else:
        if wall_luma_thresh is None:
            otsu_t, _ = cv2.threshold(gray[seen].astype(np.uint8).reshape(-1, 1), 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = float(otsu_t)
        else:
            thresh = float(wall_luma_thresh)
        is_wall = seen & (gray >= thresh)

    # High temporal brightness std inside a moving layer indicates a cut-through channel revealing a stationary
    # patterned layer behind it (only when observed by >= 4 frames so single-frame noise doesn't trigger).
    if std_channel_thresh > 0:
        dynamic_bg = (stitched.seen_count >= 4) & (stitched.gray_std >= std_channel_thresh)
        is_wall &= ~dynamic_bg

    # Mild morphological cleanup (0.25 mm = 2-3 px at 0.1 mm/px) to close single-pixel speckle without eroding walls.
    k = max(1, int(round(morph_close_mm / stitched.mm_per_px)) | 1)
    if k >= 3:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        wall_u8 = cv2.morphologyEx(is_wall.astype(np.uint8), cv2.MORPH_OPEN, ker)
        wall_u8 = cv2.morphologyEx(wall_u8, cv2.MORPH_CLOSE, ker)
        is_wall = (wall_u8 > 0) & seen

    # Snap wall/channel boundary pixels to the exact local 50% midpoint 0.5*(L_wall + L_chan), eliminating edge
    # shrinkage/expansion bias when channels have varying floor brightness (e.g. black vs recessed cream check layer).
    is_chan = seen & (~is_wall)
    r_b = max(2, int(round(0.5 / stitched.mm_per_px)))
    ker_b = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_b + 1, 2 * r_b + 1))
    wall_core = (cv2.erode(is_wall.astype(np.uint8), ker_b) > 0)
    chan_core = (cv2.erode(is_chan.astype(np.uint8), ker_b) > 0)
    band = seen & (~wall_core) & (~chan_core)
    if np.any(band) and np.any(wall_core) and np.any(chan_core):
        sig_loc = max(3.0, 1.4 / stitched.mm_per_px)
        w_num = cv2.GaussianBlur(np.where(wall_core, gray, 0.0), (0, 0), sig_loc)
        w_den = cv2.GaussianBlur(wall_core.astype(np.float32), (0, 0), sig_loc)
        c_num = cv2.GaussianBlur(np.where(chan_core, gray, 0.0), (0, 0), sig_loc)
        c_den = cv2.GaussianBlur(chan_core.astype(np.float32), (0, 0), sig_loc)
        both_ok = band & (w_den > 1e-3) & (c_den > 1e-3)
        mid_val = 0.5 * (w_num / np.maximum(w_den, 1e-4) + c_num / np.maximum(c_den, 1e-4))
        is_wall[both_ok] = gray[both_ok] >= mid_val[both_ok]

    labels[seen] = CHANNEL
    labels[is_wall] = WALL

    seen_n = int(seen.sum())
    wall_n = int((labels == WALL).sum())
    chan_n = int((labels == CHANNEL).sum())

    pin_share = None
    if pin_points_layer_mm:
        T = stitched.T_px_from_mm
        in_ch, tot = 0, 0
        for x_m, y_m in pin_points_layer_mm:
            col = int(round(T[0, 0] * x_m + T[0, 2]))
            row = int(round(T[1, 1] * y_m + T[1, 2]))
            if 0 <= row < h and 0 <= col < w and labels[row, col] != UNSEEN:
                tot += 1
                if labels[row, col] == CHANNEL:
                    in_ch += 1
        if tot > 0:
            pin_share = in_ch / tot

    return ClassifiedLayer(
        id=stitched.id,
        stitched=stitched,
        labels=labels,
        wall_threshold=thresh,
        seen_share=seen_n / max(h * w, 1),
        wall_share_of_seen=wall_n / max(seen_n, 1),
        channel_share_of_seen=chan_n / max(seen_n, 1),
        pin_in_channel_share=pin_share,
    )


def stitch_through_apertures(
    id: str,
    frames: Sequence[tuple[int, np.ndarray]],
    registrations: Sequence[FrameRegistration],
    aperture_masks_in_layer: Sequence[tuple[ClassifiedLayer, Sequence[tuple[float, float] | None]]],
    K: np.ndarray,
    depth_mm: float,
    x_bounds_mm: tuple[float, float],
    y_bounds_mm: tuple[float, float],
    mm_per_px: float = 0.1,
    valid_mask_in_canonical: Callable[[int, np.ndarray, FrameRegistration], np.ndarray] | None = None,
    canonical: CanonicalFrame | None = None,
    aperture_erode_mm: float = 0.7,
    min_view_cos: float = 0.70,
    obliquity_power: float = 8.0,
) -> StitchedLayer:
    """Stitch a stationary recessed layer (e.g. a check layer) visible only through moving foreground apertures.

    `aperture_masks_in_layer` lists `(classified_fg_layer, shifts_mm)` for each sliding foreground layer sitting in
    front of this recessed layer. On each frame `i`, a pixel `(x, y)` on the recessed layer is visible if its ray
    to the camera passes through an unobstructed front window AND through a `CHANNEL` (or outside the solid `WALL`)
    of every foreground sliding layer (eroded by `aperture_erode_mm` to avoid cast shadows from foreground wall rims).
    """
    x0, x1 = float(x_bounds_mm[0]), float(x_bounds_mm[1])
    y0, y1 = float(y_bounds_mm[0]), float(y_bounds_mm[1])
    w = max(2, int(round((x1 - x0) / mm_per_px)))
    h = max(2, int(round((y1 - y0) / mm_per_px)))
    origin_mm = (x0, y1)
    T_mm_from_out = np.array([[mm_per_px, 0.0, x0], [0.0, -mm_per_px, y1], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Precompute eroded-aperture (i.e. dilated-wall) occlusion mask for each foreground sliding layer!
    fg_wall_masks = []
    for cl, shifts in aperture_masks_in_layer:
        # Solid wall = WALL; dilate walls by aperture_erode_mm so rays grazing a foreground wall lip are excluded.
        k = max(1, int(round(2.0 * aperture_erode_mm / cl.stitched.mm_per_px)) | 1)
        wall_u8 = (cl.labels == WALL).astype(np.uint8)
        if k >= 3:
            wall_u8 = cv2.dilate(wall_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        # Also exclude UNSEEN foreground pixels conservatively (we don't know if they are wall or channel).
        occ_u8 = ((wall_u8 > 0) | (cl.labels == UNSEEN)).astype(np.uint8) * 255
        fg_wall_masks.append((cl, shifts, occ_u8))

    bgr_sum = np.zeros((h, w, 3), dtype=np.float64)
    g_sum = np.zeros((h, w), dtype=np.float64)
    g2_sum = np.zeros((h, w), dtype=np.float64)
    wt_sum = np.zeros((h, w), dtype=np.float64)
    seen = np.zeros((h, w), dtype=np.int32)
    n_used = 0

    for i, ((_ord, bgr), reg) in enumerate(zip(frames, registrations)):
        if not reg.ok or reg.H_img_from_mm is None:
            continue
        vcos = view_cos_angle(reg.H_img_from_mm, K)
        if vcos < min_view_cos:
            continue

        H_d = homography_at_depth(reg.H_img_from_mm, K, depth_mm)
        H_img_from_out = H_d @ T_mm_from_out
        warped = cv2.warpPerspective(bgr, H_img_from_out, (w, h),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        src_ones = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        vis = cv2.warpPerspective(src_ones, H_img_from_out, (w, h),
                                  flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127

        if valid_mask_in_canonical is not None and canonical is not None:
            cmask = valid_mask_in_canonical(i, bgr, reg)
            H_front_from_out = canonical.T_px_from_mm @ reg.H_mm_from_img @ H_img_from_out
            vis &= cv2.warpPerspective(cmask.astype(np.uint8) * 255, H_front_from_out, (w, h),
                                       flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127

        # Project each recessed-layer ray through each foreground sliding layer's exact depth plane!
        skip_frame = False
        for cl, shifts, occ_u8 in fg_wall_masks:
            sh = shifts[i]
            if sh is None:
                skip_frame = True
                break
            dx, dy = float(sh[0]), float(sh[1])
            H_fg = homography_at_depth(reg.H_img_from_mm, K, cl.stitched.depth_mm)
            # Ray from recessed pixel -> image px -> foreground depth plane -> foreground local layer px!
            H_fg_px_from_out = cl.stitched.T_px_from_mm @ _translation_mm(-dx, -dy) @ np.linalg.inv(H_fg) @ H_img_from_out
            # Pixels outside the foreground layer's bounding box are NOT occluded by it (borderValue=0).
            fg_occ = cv2.warpPerspective(occ_u8, H_fg_px_from_out, (w, h),
                                         flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127
            vis &= ~fg_occ

        if skip_frame or not np.any(vis):
            continue

        wt = float((vcos ** obliquity_power) * max(reg.ecc_cc, 0.2))
        wf = warped.astype(np.float64)
        gf = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float64)
        bgr_sum[vis] += wt * wf[vis]
        g_sum[vis] += wt * gf[vis]
        g2_sum[vis] += wt * (gf[vis] ** 2)
        wt_sum[vis] += wt
        seen[vis] += 1
        n_used += 1

    valid = wt_sum > 1e-9
    bgr_out = np.zeros((h, w, 3), dtype=np.uint8)
    bgr_out[valid] = np.clip(np.round(bgr_sum[valid] / wt_sum[valid, None]), 0, 255).astype(np.uint8)
    mean_g = np.zeros((h, w), dtype=np.float64)
    mean_g[valid] = g_sum[valid] / wt_sum[valid]
    var_g = np.zeros((h, w), dtype=np.float64)
    var_g[valid] = np.maximum(0.0, g2_sum[valid] / wt_sum[valid] - mean_g[valid] ** 2)
    return StitchedLayer(
        id=id, mm_per_px=mm_per_px, origin_mm=origin_mm, depth_mm=depth_mm,
        bgr=bgr_out, gray_std=np.sqrt(var_g).astype(np.float32),
        seen_count=seen, weight_sum=wt_sum.astype(np.float32), n_frames_used=n_used,
    )


def colorize_classified_map(classified: ClassifiedLayer) -> np.ndarray:
    """Visual check picture of a classified layer map: cream=WALL, charcoal=CHANNEL, slate-blue=UNSEEN."""
    h, w = classified.labels.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[classified.labels == UNSEEN] = (145, 115, 95)     # BGR slate blue-grey
    vis[classified.labels == WALL] = (210, 232, 240)      # BGR warm cream
    vis[classified.labels == CHANNEL] = (32, 32, 36)      # BGR dark charcoal
    return vis
