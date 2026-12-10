"""Canonical planar reference frame and sub-pixel homography registration for rigid-framed flat objects.

Coordinate convention:
  - Canonical metric coordinates `(x_mm, y_mm)`: `+x` right, `+y` UP, origin `(0, 0)` at the rigid frame's centre.
  - Raster coordinates `(col, row)` at resolution `mm_per_px`:
      x_mm = origin_mm[0] + col * mm_per_px
      y_mm = origin_mm[1] - row * mm_per_px
    so the raster displays upright with top-right at `(max x_mm, max y_mm)`.
  - Scale is held as one single swappable parameter `ref_width_mm` (calling `rescale(new_width_mm)` updates all
    coordinates, mm_per_px, landmarks, and homographies cleanly).

Registration uses SIFT + RANSAC masked strictly to the rigid frame (excluding moving windows/parts and hands)
for global acquisition, followed by direct sub-pixel ECC homography refinement on the rigid-frame mask alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass
class CanonicalFrame:
    """Metric planar coordinate system and template of a rigid flat frame."""
    template_bgr: np.ndarray              # (H, W, 3) uint8 upright canonical image
    rigid_mask: np.ndarray                # (H, W) bool: pixels belonging to the rigid frame ONLY
    mm_per_px: float                      # metric scale of template_bgr (e.g. 0.1 or 0.2 mm/px)
    origin_mm: tuple[float, float]        # (x_min_mm, y_max_mm) at pixel (0, 0)
    ref_width_mm: float                   # single swappable reference width in mm
    landmarks_mm: dict[str, list[float]] = field(default_factory=dict)
    scalar_template: np.ndarray | None = field(default=None, repr=False)  # float32 image used for ECC alignment

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.template_bgr.shape[0]), int(self.template_bgr.shape[1])

    @property
    def width_mm(self) -> float:
        return self.template_bgr.shape[1] * self.mm_per_px

    @property
    def height_mm(self) -> float:
        return self.template_bgr.shape[0] * self.mm_per_px

    @property
    def T_px_from_mm(self) -> np.ndarray:
        """3x3 affine matrix mapping canonical (x_mm, y_mm, 1) -> template pixel (col, row, 1)."""
        s = 1.0 / self.mm_per_px
        x0, y1 = self.origin_mm
        return np.array([
            [s, 0.0, -x0 * s],
            [0.0, -s, y1 * s],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    @property
    def T_mm_from_px(self) -> np.ndarray:
        """3x3 affine matrix mapping template pixel (col, row, 1) -> canonical (x_mm, y_mm, 1)."""
        x0, y1 = self.origin_mm
        m = self.mm_per_px
        return np.array([
            [m, 0.0, x0],
            [0.0, -m, y1],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def mm_to_px(self, xy_mm: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy_mm, dtype=np.float64)
        col = (xy[..., 0] - self.origin_mm[0]) / self.mm_per_px
        row = (self.origin_mm[1] - xy[..., 1]) / self.mm_per_px
        return np.stack([col, row], axis=-1)

    def px_to_mm(self, xy_px: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy_px, dtype=np.float64)
        x = self.origin_mm[0] + xy[..., 0] * self.mm_per_px
        y = self.origin_mm[1] - xy[..., 1] * self.mm_per_px
        return np.stack([x, y], axis=-1)

    def rescale(self, new_ref_width_mm: float) -> "CanonicalFrame":
        """Return a copy scaled cleanly by `new_ref_width_mm / self.ref_width_mm`."""
        k = float(new_ref_width_mm) / float(self.ref_width_mm)
        return CanonicalFrame(
            template_bgr=self.template_bgr,
            rigid_mask=self.rigid_mask,
            mm_per_px=self.mm_per_px * k,
            origin_mm=(self.origin_mm[0] * k, self.origin_mm[1] * k),
            ref_width_mm=float(new_ref_width_mm),
            landmarks_mm={name: [v * k for v in xy] for name, xy in self.landmarks_mm.items()},
            scalar_template=self.scalar_template,
        )


@dataclass
class FrameRegistration:
    ordinal: int
    time_s: float
    ok: bool
    H_img_from_mm: np.ndarray | None = None    # (3, 3): canonical mm -> image px
    H_mm_from_img: np.ndarray | None = None    # (3, 3): image px -> canonical mm
    H_img_from_tpl: np.ndarray | None = None   # (3, 3): template px -> image px
    ecc_cc: float = 0.0
    edge_rms_px: float = float("nan")
    inliers: int = 0
    method: str = ""
    why: str = ""

    def to_dict(self) -> dict:
        return dict(
            ordinal=self.ordinal,
            time_s=round(float(self.time_s), 5),
            ok=self.ok,
            ecc_cc=round(float(self.ecc_cc), 4),
            edge_rms_px=None if not np.isfinite(self.edge_rms_px) else round(float(self.edge_rms_px), 3),
            inliers=self.inliers,
            method=self.method,
            why=self.why,
            H_img_from_mm=None if self.H_img_from_mm is None else [[round(float(v), 7) for v in row] for row in self.H_img_from_mm],
        )


def rigid_edge_signal(bgr: np.ndarray, rigid_bgr: np.ndarray | None = None) -> np.ndarray:
    """Scalar float32 image that highlights the rigid frame strongly and suppresses lighting drift.

    If `rigid_bgr` is given, returns a smooth colour-similarity score to the rigid frame; otherwise returns
    normalized grayscale. ECC homography locks onto the sharp frame boundary edges with sub-pixel accuracy.
    """
    if rigid_bgr is None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_u8 = np.clip(np.asarray(rigid_bgr, dtype=np.float32), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    ref_lab = cv2.cvtColor(ref_u8, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(3)
    # Chromaticity + mild luminance distance to rigid frame colour (robust to exposure & lighting angle changes).
    d = np.sqrt(
        0.20 * ((lab[..., 0] - ref_lab[0]) / 40.0) ** 2
        + ((lab[..., 1] - ref_lab[1]) / 18.0) ** 2
        + ((lab[..., 2] - ref_lab[2]) / 18.0) ** 2
    )
    score = np.exp(-0.5 * d * d).astype(np.float32)
    return cv2.GaussianBlur(score, (3, 3), 0.7)


def _skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Rough hand/finger mask in YCrCb so fingers holding the rigid frame don't pull ECC registration."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]
    y = ycrcb[..., 0]
    # Note: keep this conservative so dark red wood (low Y, high Cr) is NOT confused with light skin (higher Y).
    return (y > 95) & (cr >= 138) & (cr <= 178) & (cb >= 85) & (cb <= 130)


def _edge_residual_px(tpl_scalar: np.ndarray, warped_scalar: np.ndarray, rigid_mask: np.ndarray) -> float:
    """Estimate sub-pixel alignment residual (in template pixels) along the rigid frame's boundary edges."""
    gx = cv2.Sobel(tpl_scalar, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(tpl_scalar, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    gmag = np.hypot(gx, gy)
    # Evaluate optical-flow-style normal displacement |I_warped - I_tpl| / |grad I_tpl| on strong edges inside mask.
    edge_band = rigid_mask & (gmag > float(np.percentile(gmag[rigid_mask], 80)))
    if edge_band.sum() < 50:
        return float("nan")
    # Linear brightness normalization between warped and template on the rigid mask.
    a = tpl_scalar[rigid_mask]
    b = warped_scalar[rigid_mask]
    sa, sb = float(a.std()), float(b.std())
    if sb < 1e-6 or sa < 1e-6:
        return float("nan")
    w_norm = (warped_scalar - b.mean()) * (sa / sb) + a.mean()
    disp = np.abs(w_norm[edge_band] - tpl_scalar[edge_band]) / np.maximum(gmag[edge_band], 1e-3)
    # Trim top 10% (e.g. partial occlusion or specular highlight) for a clean geometric RMS estimate.
    cut = float(np.percentile(disp, 90))
    keep = disp <= cut
    return float(np.sqrt(np.mean(disp[keep] ** 2)))


class PlanarRegistrar:
    """Registers arbitrary camera frames into a CanonicalFrame via SIFT+RANSAC + masked ECC homography."""

    def __init__(self, canonical: CanonicalFrame, rigid_bgr: np.ndarray | None = None,
                 ecc_scale: float = 0.5, min_ecc_cc: float = 0.72, max_edge_rms_px: float = 2.0,
                 exclude_skin: bool = False):
        self.canonical = canonical
        self.rigid_bgr = rigid_bgr
        self.ecc_scale = float(ecc_scale)
        self.min_ecc_cc = float(min_ecc_cc)
        self.max_edge_rms_px = float(max_edge_rms_px)
        self.exclude_skin = bool(exclude_skin)

        # Build scalar template and a dilated boundary band around rigid_mask so ECC sees both sides of frame edges.
        if canonical.scalar_template is not None:
            self.tpl_full = canonical.scalar_template.astype(np.float32)
        else:
            self.tpl_full = rigid_edge_signal(canonical.template_bgr, rigid_bgr)

        # Dilate rigid_mask slightly outward (2-3 mm) so ECC includes the sharp edge transition of the rigid frame,
        # while staying clear of deep moving interiors.
        k_px = max(3, int(round(2.5 / canonical.mm_per_px)) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_px, k_px))
        self.ecc_mask_full = (cv2.dilate(canonical.rigid_mask.astype(np.uint8), ker) > 0)

        # Downscaled version for fast ECC refinement.
        th, tw = self.tpl_full.shape
        ew = max(64, int(round(tw * self.ecc_scale)))
        eh = max(64, int(round(th * self.ecc_scale)))
        self.sx = ew / float(tw)
        self.sy = eh / float(th)
        self.tpl_ecc = cv2.resize(self.tpl_full, (ew, eh), interpolation=cv2.INTER_AREA)
        self.mask_ecc = (cv2.resize(self.ecc_mask_full.astype(np.uint8), (ew, eh),
                                    interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255

        # Precompute SIFT keypoints on the template restricted strictly to rigid_mask (+ small border).
        self.sift = cv2.SIFT_create(nfeatures=2500)
        tpl_gray = cv2.cvtColor(canonical.template_bgr, cv2.COLOR_BGR2GRAY)
        sift_mask = self.ecc_mask_full.astype(np.uint8) * 255
        self.tpl_kps, self.tpl_des = self.sift.detectAndCompute(tpl_gray, sift_mask)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def _sift_homography(self, bgr: np.ndarray) -> tuple[np.ndarray | None, int]:
        """Global coarse homography H_img_from_tpl (template px -> image px) using SIFT + MAGSAC on the rigid frame."""
        if self.tpl_des is None or len(self.tpl_kps) < 12:
            return None, 0
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        kps, des = self.sift.detectAndCompute(gray, None)
        if des is None or len(kps) < 12:
            return None, 0
        raw_matches = self.bf.knnMatch(self.tpl_des, des, k=2)
        good = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.85 * n.distance]
        if len(good) < 10:
            return None, len(good)
        src = np.float32([self.tpl_kps[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kps[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        H, inl = cv2.findHomography(src, dst, method, 5.0, maxIters=4000)
        if H is None or inl is None:
            return None, 0
        n_inl = int(inl.sum())
        if n_inl < 10:
            return None, n_inl
        return H.astype(np.float64), n_inl

    def _blob_init_candidates(self, img_sig: np.ndarray) -> list[np.ndarray]:
        """Coarse similarity initializations H_img_from_tpl from the largest rigid-colour component's PCA pose."""
        bw = (img_sig > 0.68).astype(np.uint8)
        if int(bw.sum()) < 400:
            bw = (img_sig > 0.48).astype(np.uint8)
        n_l, lbl, st, _ = cv2.connectedComponentsWithStats(bw)
        if n_l <= 1:
            return []
        best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        area = int(st[best, cv2.CC_STAT_AREA])
        if area < 400:
            return []
        ys_i, xs_i = np.where(lbl == best)
        ys_t, xs_t = np.where(self.canonical.rigid_mask)
        if len(xs_t) < 50:
            return []

        ix_c, iy_c = float(xs_i.mean()), float(ys_i.mean())
        tx_c, ty_c = float(xs_t.mean()), float(ys_t.mean())

        # Principal axes of template rigid mask and observed rigid blob (handles arbitrary in-plane rotation!).
        cov_t = np.cov(np.vstack([xs_t - tx_c, ys_t - ty_c]))
        wt, vt = np.linalg.eigh(cov_t)
        maj_t = vt[:, 1]
        ang_t = float(np.arctan2(maj_t[1], maj_t[0]))
        rad_t = float(np.sqrt(max(wt[0] + wt[1], 1.0)))

        cov_i = np.cov(np.vstack([xs_i - ix_c, ys_i - iy_c]))
        wi, vi = np.linalg.eigh(cov_i)
        maj_i = vi[:, 1]
        ang_i = float(np.arctan2(maj_i[1], maj_i[0]))
        rad_i = float(np.sqrt(max(wi[0] + wi[1], 1.0)))

        # Width-based scale helps when top/bottom is cropped by frame edge (close-up views).
        sc_pca = rad_i / rad_t
        sc_w = float(xs_i.max() - xs_i.min()) / max(float(xs_t.max() - xs_t.min()), 1.0)

        # Refine (tx, ty) for each (angle, scale) via tiny-scale masked template matching so cropped views
        # (where blob centroid shifts away from template centroid) still land right in ECC's capture basin!
        cands: list[np.ndarray] = []
        d_ang = ang_i - ang_t
        ih, iw = img_sig.shape
        th, tw = self.tpl_full.shape
        base_combos = [(d_ang, sc_pca), (d_ang + np.pi, sc_pca), (0.0, sc_w), (d_ang, sc_w)]
        # Downscale factor so image is ~240 px wide for millisecond global translation search.
        ds = min(1.0, 240.0 / max(iw, 1))
        img_ds = cv2.resize(img_sig, (max(32, int(round(iw * ds))), max(32, int(round(ih * ds)))),
                            interpolation=cv2.INTER_AREA)

        for ang, sc in base_combos:
            if not (0.12 <= sc <= 4.0):
                continue
            ca, sa = np.cos(ang) * sc, np.sin(ang) * sc
            H0 = np.array([
                [ca, -sa, ix_c - (ca * tx_c - sa * ty_c)],
                [sa,  ca, iy_c - (sa * tx_c + ca * ty_c)],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            cands.append(H0)

            # Rotate & scale the template rigid signal into an unclipped rotated bounding box, then run padded
            # matchTemplate (handles arbitrary in-plane rotations AND close-ups cropped at frame borders!).
            ca_a, sa_a = abs(np.cos(ang)), abs(np.sin(ang))
            rw = max(16, int(round((tw * ca_a + th * sa_a) * sc * ds)))
            rh = max(16, int(round((tw * sa_a + th * ca_a) * sc * ds)))
            if rw <= 2 * img_ds.shape[1] and rh <= 2 * img_ds.shape[0]:
                M_rot = cv2.getRotationMatrix2D((tw * 0.5, th * 0.5), float(-np.rad2deg(ang)), sc * ds)
                M_rot[0, 2] += (rw * 0.5 - tw * 0.5)
                M_rot[1, 2] += (rh * 0.5 - th * 0.5)
                tpl_r = cv2.warpAffine(self.tpl_full, M_rot, (rw, rh), flags=cv2.INTER_LINEAR)
                msk_r = cv2.warpAffine(self.ecc_mask_full.astype(np.float32), M_rot, (rw, rh), flags=cv2.INTER_NEAREST)
                if msk_r.sum() > 20:
                    pad_x, pad_y = rw // 2, rh // 2
                    img_pad = cv2.copyMakeBorder(img_ds, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
                    res = cv2.matchTemplate(img_pad, tpl_r, cv2.TM_CCOEFF_NORMED, mask=msk_r)
                    res[~np.isfinite(res)] = -1.0
                    _, max_v, _, max_loc = cv2.minMaxLoc(res)
                    if np.isfinite(max_v) and max_v > 0.25:
                        cx_m = (max_loc[0] - pad_x + rw * 0.5) / ds
                        cy_m = (max_loc[1] - pad_y + rh * 0.5) / ds
                        H1 = np.array([
                            [ca, -sa, cx_m - (ca * tw * 0.5 - sa * th * 0.5)],
                            [sa,  ca, cy_m - (sa * tw * 0.5 + ca * th * 0.5)],
                            [0.0, 0.0, 1.0],
                        ], dtype=np.float64)
                        cands.append(H1)
        return cands

    def _rotation_sweep_candidates(self, img_sig: np.ndarray) -> list[np.ndarray]:
        """Fallback coarse multi-angle/multi-scale template search when SIFT & PCA fail (e.g. heavily rotated or
        hand-occluded handheld views). Returns top-4 similarity homographies."""
        # Suppress low-similarity background so non-rigid edges never outscore the rigid foreground silhouette.
        sig_fg = np.clip((img_sig - 0.62) / 0.38, 0.0, 1.0).astype(np.float32)
        tpl_fg = np.clip((self.tpl_full - 0.62) / 0.38, 0.0, 1.0).astype(np.float32)
        if float(sig_fg.max()) < 0.25:
            return []
        ih, iw = img_sig.shape
        th, tw = self.tpl_full.shape
        ds = min(1.0, 160.0 / max(iw, 1))
        img_ds = cv2.resize(sig_fg, (max(32, int(round(iw * ds))), max(32, int(round(ih * ds)))),
                            interpolation=cv2.INTER_AREA)

        scored: list[tuple[float, float, float, np.ndarray]] = []
        for sc in (0.55, 0.75, 0.95, 1.20, 1.50):
            for deg in range(-180, 180, 15):
                ang = float(np.deg2rad(deg))
                ca_a, sa_a = abs(np.cos(ang)), abs(np.sin(ang))
                rw = max(14, int(round((tw * ca_a + th * sa_a) * sc * ds)))
                rh = max(14, int(round((tw * sa_a + th * ca_a) * sc * ds)))
                if rw > 2 * img_ds.shape[1] or rh > 2 * img_ds.shape[0]:
                    continue
                M_rot = cv2.getRotationMatrix2D((tw * 0.5, th * 0.5), float(-deg), sc * ds)
                M_rot[0, 2] += (rw * 0.5 - tw * 0.5)
                M_rot[1, 2] += (rh * 0.5 - th * 0.5)
                tpl_r = cv2.warpAffine(tpl_fg, M_rot, (rw, rh), flags=cv2.INTER_LINEAR)
                pad_x, pad_y = rw // 2, rh // 2
                img_pad = cv2.copyMakeBorder(img_ds, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
                res = cv2.matchTemplate(img_pad, tpl_r, cv2.TM_CCOEFF_NORMED)
                res[~np.isfinite(res)] = -1.0
                _, max_v, _, max_loc = cv2.minMaxLoc(res)
                if max_v > 0.35:
                    cx_m = (max_loc[0] - pad_x + rw * 0.5) / ds
                    cy_m = (max_loc[1] - pad_y + rh * 0.5) / ds
                    ca, sa = np.cos(ang) * sc, np.sin(ang) * sc
                    H1 = np.array([
                        [ca, -sa, cx_m - (ca * tw * 0.5 - sa * th * 0.5)],
                        [sa,  ca, cy_m - (sa * tw * 0.5 + ca * th * 0.5)],
                        [0.0, 0.0, 1.0],
                    ], dtype=np.float64)
                    scored.append((float(max_v), sc, float(deg), H1))
        scored.sort(key=lambda x: x[0], reverse=True)
        # Keep top-4 distinct (angle, scale) peaks so one false small-scale match doesn't crowd out the true pose!
        out: list[np.ndarray] = []
        used: list[tuple[float, float]] = []
        for _mv, sc, deg, H in scored:
            if all(abs(deg - d0) > 25 or abs(sc - s0) > 0.25 for s0, d0 in used):
                out.append(H)
                used.append((sc, deg))
                if len(out) >= 4:
                    break
        return out

    def _refine_ecc_stage(self, img_sig: np.ndarray, valid_img: np.ndarray, H_img_from_tpl: np.ndarray,
                          scale: float, motion_type: int, max_iters: int, eps: float) -> tuple[np.ndarray | None, float]:
        """Single-scale delta-ECC refinement: warps img_sig to template space first so template, input, and mask
        share exact shape and the delta warp starts at identity."""
        th, tw = self.tpl_full.shape
        ew = max(64, int(round(tw * scale)))
        eh = max(64, int(round(th * scale)))
        sx, sy = ew / float(tw), eh / float(th)
        # OpenCV cv2.resize pixel-center convention: (x_ecc + 0.5) = sx * (x_full + 0.5).
        S = np.array([
            [sx, 0.0, 0.5 * (sx - 1.0)],
            [0.0, sy, 0.5 * (sy - 1.0)],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        S_inv = np.array([
            [1.0 / sx, 0.0, 0.5 * (1.0 / sx - 1.0)],
            [0.0, 1.0 / sy, 0.5 * (1.0 / sy - 1.0)],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        H_e = (H_img_from_tpl @ S_inv).astype(np.float64)
        if abs(H_e[2, 2]) < 1e-12:
            return None, 0.0
        H_e /= H_e[2, 2]

        tpl_e = cv2.resize(self.tpl_full, (ew, eh), interpolation=cv2.INTER_AREA)
        mask_base = cv2.resize(self.ecc_mask_full.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST) > 0
        w_sig = cv2.warpPerspective(img_sig, H_e, (ew, eh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        w_vis = cv2.warpPerspective(valid_img, H_e, (ew, eh), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        eff_mask = mask_base & (w_vis > 127)
        if eff_mask.sum() < 0.25 * max(int(mask_base.sum()), 1):
            return None, 0.0

        warp = np.eye(2, 3, dtype=np.float32) if motion_type == cv2.MOTION_AFFINE else np.eye(3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, eps)
        try:
            cc, warp = cv2.findTransformECC(
                tpl_e, w_sig, warp, motion_type, crit,
                inputMask=eff_mask.astype(np.uint8) * 255, gaussFiltSize=3,
            )
        except cv2.error:
            return None, 0.0

        dH = np.vstack([warp.astype(np.float64), [0.0, 0.0, 1.0]]) if motion_type == cv2.MOTION_AFFINE else warp.astype(np.float64)
        H_ref = H_e @ dH @ S
        if abs(H_ref[2, 2]) < 1e-12:
            return None, 0.0
        H_ref /= H_ref[2, 2]
        return H_ref, float(cc)

    def _refine_ecc(self, bgr: np.ndarray, H_img_from_tpl: np.ndarray,
                    pyramid: bool = False, max_iters: int = 60, eps: float = 1e-5) -> tuple[np.ndarray | None, float]:
        """Refine H_img_from_tpl via delta-ECC homography (single-stage for temporal tracking, pyramid for coarse init)."""
        img_sig = rigid_edge_signal(bgr, self.rigid_bgr)
        valid_img = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        if self.exclude_skin:
            valid_img[_skin_mask(bgr)] = 0

        if pyramid:
            H = H_img_from_tpl
            stages = [
                (min(0.25, self.ecc_scale), cv2.MOTION_AFFINE, max_iters),
                (min(0.25, self.ecc_scale), cv2.MOTION_HOMOGRAPHY, max_iters),
                (self.ecc_scale, cv2.MOTION_HOMOGRAPHY, max_iters),
            ]
            cc = 0.0
            for sc, mt, it in stages:
                H, cc = self._refine_ecc_stage(img_sig, valid_img, H, sc, mt, it, eps)
                if H is None:
                    return None, 0.0
            return H, cc

        return self._refine_ecc_stage(img_sig, valid_img, H_img_from_tpl, self.ecc_scale,
                                      cv2.MOTION_HOMOGRAPHY, max_iters, eps)

    def register(self, bgr: np.ndarray, ordinal: int = 0, time_s: float = 0.0,
                 init_H_img_from_tpl: np.ndarray | None = None) -> FrameRegistration:
        """Register one BGR frame to the CanonicalFrame."""
        def _finalize(H_ref: np.ndarray, cc: float, inliers: int, method: str) -> FrameRegistration:
            H_img_from_mm = H_ref @ self.canonical.T_px_from_mm
            H_img_from_mm /= H_img_from_mm[2, 2]
            H_mm_from_img = np.linalg.inv(H_img_from_mm)
            th, tw = self.tpl_full.shape
            img_sig = rigid_edge_signal(bgr, self.rigid_bgr)
            warped = cv2.warpPerspective(img_sig, H_ref, (tw, th), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            # Only score edge residual inside the visible in-frame region (exclude cropped-off portions!).
            ones = np.full(bgr.shape[:2], 255, dtype=np.uint8)
            vis_full = cv2.warpPerspective(ones, H_ref, (tw, th), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 127
            erms = _edge_residual_px(self.tpl_full, warped, self.ecc_mask_full & vis_full)
            ok = (cc >= self.min_ecc_cc) and ((not np.isfinite(erms)) or (erms <= self.max_edge_rms_px))
            why = "" if ok else (
                f"ECC correlation {cc:.3f} < {self.min_ecc_cc}" if cc < self.min_ecc_cc
                else f"edge residual {erms:.2f} px > {self.max_edge_rms_px}"
            )
            return FrameRegistration(
                ordinal=ordinal, time_s=time_s, ok=ok,
                H_img_from_mm=H_img_from_mm, H_mm_from_img=H_mm_from_img, H_img_from_tpl=H_ref,
                ecc_cc=cc, edge_rms_px=erms, inliers=inliers, method=method, why=why,
            )

        # 1. Fast temporal propagation + single-stage ECC when previous frame homography is available.
        if init_H_img_from_tpl is not None:
            H_ref, cc = self._refine_ecc(bgr, init_H_img_from_tpl, pyramid=False)
            if H_ref is not None and cc >= self.min_ecc_cc:
                res = _finalize(H_ref, cc, 0, "temporal+ecc")
                if res.ok:
                    return res

        # 2. Global SIFT + MAGSAC acquisition, refined with pyramid ECC.
        best_H, best_cc, best_inl, best_method = None, 0.0, 0, "sift"
        H_sift, inliers = self._sift_homography(bgr)
        if H_sift is not None:
            H_ref, cc = self._refine_ecc(bgr, H_sift, pyramid=True)
            if H_ref is not None and cc > best_cc:
                best_H, best_cc, best_inl, best_method = H_ref, cc, inliers, "sift+ecc"

        # 3. Rigid-colour blob PCA initialization + pyramid ECC fallback (handles untextured/cropped close-ups!).
        if best_cc < self.min_ecc_cc and self.rigid_bgr is not None:
            img_sig = rigid_edge_signal(bgr, self.rigid_bgr)
            for H0 in self._blob_init_candidates(img_sig):
                H_ref, cc = self._refine_ecc(bgr, H0, pyramid=True)
                if H_ref is not None and cc > best_cc:
                    best_H, best_cc, best_inl, best_method = H_ref, cc, 0, "blob+ecc"
                if best_cc >= 0.90:
                    break
            if best_cc < self.min_ecc_cc:
                for H0 in self._rotation_sweep_candidates(img_sig):
                    H_ref, cc = self._refine_ecc(bgr, H0, pyramid=True)
                    if H_ref is not None and cc > best_cc:
                        best_H, best_cc, best_inl, best_method = H_ref, cc, 0, "rotsweep+ecc"
                    if best_cc >= 0.90:
                        break

        if best_H is None:
            return FrameRegistration(ordinal=ordinal, time_s=time_s, ok=False, inliers=inliers,
                                     method=best_method, why="coarse alignment failed")
        return _finalize(best_H, best_cc, best_inl, best_method)

    def register_clip(self, frames: Iterable[tuple[int, float, np.ndarray]], max_gap: int = 15,
                      backfill: bool = True) -> list[FrameRegistration]:
        """Register a sequence of frames using temporal homography propagation across brief occlusions/blips."""
        frame_list = list(frames)
        out: list[FrameRegistration] = []
        last_good_H: np.ndarray | None = None
        missed = 0
        for ordinal, t, bgr in frame_list:
            init_H = last_good_H if missed <= max_gap else None
            reg = self.register(bgr, ordinal=int(ordinal), time_s=float(t), init_H_img_from_tpl=init_H)
            if reg.ok and reg.H_img_from_tpl is not None:
                last_good_H = reg.H_img_from_tpl
                missed = 0
            else:
                missed += 1
            out.append(reg)

        # Backward propagation pass: fills leading frames before the first lock-on and recovers right edges of gaps.
        if backfill and len(out) >= 2:
            next_good_H: np.ndarray | None = None
            missed = 0
            for i in range(len(out) - 1, -1, -1):
                if out[i].ok and out[i].H_img_from_tpl is not None:
                    next_good_H = out[i].H_img_from_tpl
                    missed = 0
                elif next_good_H is not None and missed < max_gap:
                    ordinal, t, bgr = frame_list[i]
                    reg = self.register(bgr, ordinal=int(ordinal), time_s=float(t), init_H_img_from_tpl=next_good_H)
                    if reg.ok and reg.H_img_from_tpl is not None:
                        out[i] = reg
                        next_good_H = reg.H_img_from_tpl
                        missed = 0
                    else:
                        missed += 1
        return out
