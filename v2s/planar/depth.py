"""Layer depth estimation from multi-view parallax and exact depth-corrected planar homographies.

Given a pinhole camera K and a homography H_frame mapping a reference plane (z = 0, in mm) into image pixels:
    s * [u, v, 1]^T = H_frame * [X, Y, 1]^T = K * [r1, r2, t] * [X, Y, 1]^T
a parallel layer sitting at depth `d` mm BEHIND the reference plane (along r3 pointing away from camera) has exact
homography:
    H(d) = H_frame + d * (K @ r3) @ [0, 0, 1].

Across two or more views from different angles seeing the same static layer state, optimizing the scalar depth `d`
to align the warped layer images recovers the layer's physical depth behind the front frame (sub-millimetre accuracy)
and eliminates oblique-view parallax smearing when stitching layered rasters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class DepthEstimate:
    ok: bool
    depth_mm: float
    sigma_mm: float
    n_views: int
    n_pairs: int
    score_at_zero: float
    score_at_best: float
    why: str = ""

    def to_dict(self) -> dict:
        return dict(
            ok=self.ok,
            depth_mm=round(float(self.depth_mm), 3),
            sigma_mm=round(float(self.sigma_mm), 3) if np.isfinite(self.sigma_mm) else None,
            n_views=self.n_views,
            n_pairs=self.n_pairs,
            score_at_zero=round(float(self.score_at_zero), 5),
            score_at_best=round(float(self.score_at_best), 5),
            why=self.why,
        )


def pinhole_K(focal_px: float, width: int, height: int, cx: float | None = None, cy: float | None = None) -> np.ndarray:
    cx = 0.5 * width if cx is None else float(cx)
    cy = 0.5 * height if cy is None else float(cy)
    return np.array([
        [float(focal_px), 0.0, cx],
        [0.0, float(focal_px), cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def estimate_focal_from_homographies(H_list: Sequence[np.ndarray], width: int, height: int,
                                     default_focal_px: float | None = None) -> float:
    """Estimate focal length f (px) from >=2 tilted homographies using Zhang's planar calibration constraints.

    Assumes zero skew, square pixels, and principal point at image centre (width/2, height/2).
    """
    cx, cy = 0.5 * width, 0.5 * height
    T = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Each homography gives two linear equations in u = 1 / f^2:
    #   (1) (h1x*h2x + h1y*h2y) * u + h1z*h2z = 0
    #   (2) (h1x^2 + h1y^2 - h2x^2 - h2y^2) * u + (h1z^2 - h2z^2) = 0
    ests = []
    for H in H_list:
        Hc = T @ np.asarray(H, dtype=np.float64)
        h1, h2 = Hc[:, 0], Hc[:, 1]
        a1, b1 = h1[0] * h2[0] + h1[1] * h2[1], h1[2] * h2[2]
        if abs(a1) > 1e-9 and (-b1 / a1) > 0:
            f1 = float(np.sqrt(-a1 / b1))
            if 0.3 * width <= f1 <= 4.0 * width:
                ests.append(f1)
        a2, b2 = (h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2), (h1[2] ** 2 - h2[2] ** 2)
        if abs(a2) > 1e-9 and (-b2 / a2) > 0:
            f2 = float(np.sqrt(-a2 / b2))
            if 0.3 * width <= f2 <= 4.0 * width:
                ests.append(f2)
    if ests:
        return float(np.median(ests))
    return float(default_focal_px if default_focal_px is not None else 0.74 * max(width, height))


def decompose_homography(H_img_from_mm: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Decompose H_img_from_mm (canonical mm -> image px) into (R_cw, t_mm, scale).

    Ensures t_z > 0 (plane in front of camera) and r3 points AWAY from camera (so z = +d is behind the reference
    plane). Note: canonical coordinates have +x right, +y UP, so +z = r1 x r2 points TOWARD the camera for a
    front-facing view; we return r_into = -r3_rh (or whichever sign satisfies r_into . t > 0) in `homography_at_depth`.
    """
    Kinv = np.linalg.inv(K)
    M = Kinv @ np.asarray(H_img_from_mm, dtype=np.float64)
    # Orient sign so t_z > 0 (object is in front of camera).
    if M[2, 2] < 0:
        M = -M
    n1 = float(np.linalg.norm(M[:, 0]))
    n2 = float(np.linalg.norm(M[:, 1]))
    lam = 2.0 / max(n1 + n2, 1e-12)
    r1 = lam * M[:, 0]
    r2 = lam * M[:, 1]
    t = lam * M[:, 2]
    r3 = np.cross(r1, r2)
    # Project [r1, r2, r3] to the nearest orthonormal rotation matrix via SVD.
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, r3]))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R[:, 2] = -R[:, 2]
    return R, t, lam


def view_cos_angle(H_img_from_mm: np.ndarray, K: np.ndarray) -> float:
    """Cosine of the angle between the camera viewing ray to the frame centre and the frame plane normal (1 = face-on)."""
    R, t, _ = decompose_homography(H_img_from_mm, K)
    ray = t / max(float(np.linalg.norm(t)), 1e-12)
    return float(abs(R[:, 2] @ ray))


def homography_at_depth(H_img_from_mm: np.ndarray, K: np.ndarray, depth_mm: float) -> np.ndarray:
    """Exact homography mapping (X_mm, Y_mm, 1) on a plane `depth_mm` BEHIND the front frame to image pixels.

    Positive `depth_mm` moves farther from the camera along the plane normal (into the layered stack);
    negative `depth_mm` moves in front of the reference plane (e.g. proud rivet/pin caps).
    Preserves the exact first two columns of `H_img_from_mm` so `homography_at_depth(H, K, 0.0) == H`
    to machine precision even if the reference homography has slight metric aspect noise.
    """
    Kinv = np.linalg.inv(K)
    M = Kinv @ np.asarray(H_img_from_mm, dtype=np.float64)
    if M[2, 2] < 0:
        M = -M
    R, t, lam = decompose_homography(H_img_from_mm, K)
    # Choose normal direction pointing AWAY from the camera (into the object: r_into . t > 0).
    r_into = R[:, 2] if float(R[:, 2] @ t) > 0 else -R[:, 2]
    t_d = t + float(depth_mm) * r_into
    H_d = K @ np.column_stack([lam * M[:, 0], lam * M[:, 1], t_d])
    if abs(H_d[2, 2]) > 1e-12:
        H_d /= H_d[2, 2]
    return H_d


def project_point_between_depths(
    xy_mm: tuple[float, float] | np.ndarray,
    H_img_from_mm: np.ndarray,
    K: np.ndarray,
    from_depth_mm: float = 0.0,
    to_depth_mm: float = 0.0,
) -> np.ndarray:
    """Intersect the viewing ray through canonical `(x, y)` on plane `from_depth_mm` with plane `to_depth_mm`.

    For a vertical pin whose raised cap sits at `z_cap < 0` (in front of `z = 0`) and whose image position was
    measured on the `z = 0` canonical warp, `project_point_between_depths(xy_z0, H, K, 0.0, z_cap)` recovers
    the true perpendicular pin axis `(x_axis, y_axis)` on every parallel plane (including recessed maze plies).
    """
    H_from = homography_at_depth(H_img_from_mm, K, from_depth_mm)
    H_to = homography_at_depth(H_img_from_mm, K, to_depth_mm)
    p = np.array([float(xy_mm[0]), float(xy_mm[1]), 1.0], dtype=np.float64)
    uv = H_from @ p
    q = np.linalg.solve(H_to, uv)
    return np.array([float(q[0] / q[2]), float(q[1] / q[2])], dtype=np.float64)


def _grad_mag(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.7)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def estimate_layer_depth(
    views: Sequence[tuple[np.ndarray, np.ndarray]],
    K: np.ndarray,
    T_mm_from_px: np.ndarray,
    out_shape: tuple[int, int],
    layer_mask: np.ndarray,
    depth_range_mm: tuple[float, float] = (-2.0, 20.0),
) -> DepthEstimate:
    """Estimate a parallel layer's physical depth `d` (mm behind the front plane) from multi-view parallax.

    `views` is a sequence of `(bgr, H_img_from_mm)` all showing the SAME static state of the recessed layer from
    distinct viewpoints (at least 2 views; ideally including oblique angles for strong parallax baseline).
    Minimizes mean pairwise normalized-cross-correlation loss of gradient magnitude inside `layer_mask`.
    """
    n_views = len(views)
    if n_views < 2:
        return DepthEstimate(False, 0.0, float("nan"), n_views, 0, 0.0, 0.0, why="need at least 2 views")

    mask = np.asarray(layer_mask, dtype=bool)
    if mask.sum() < 100:
        return DepthEstimate(False, 0.0, float("nan"), n_views, 0, 0.0, 0.0, why="layer_mask too small")

    h_out, w_out = int(out_shape[0]), int(out_shape[1])
    # Precompute gradient magnitude images in source view space (avoids recomputing Sobel per depth step).
    grads = [_grad_mag(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) for bgr, _ in views]
    # Precompute R, t, r_into once per view for fast depth sweeps.
    poses = []
    for _, H in views:
        R, t, _ = decompose_homography(H, K)
        r_into = R[:, 2] if float(R[:, 2] @ t) > 0 else -R[:, 2]
        poses.append((R[:, 0], R[:, 1], t, r_into))

    def _loss(d: float) -> float:
        warped = []
        vis = []
        for g_img, (r1, r2, t, r_into) in zip(grads, poses):
            H_d_mm = K @ np.column_stack([r1, r2, t + d * r_into])
            # Map output raster px -> canonical mm -> image px.
            H_img_from_px = H_d_mm @ T_mm_from_px
            w_g = cv2.warpPerspective(g_img, H_img_from_px, (w_out, h_out),
                                      flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
            warped.append(w_g)
            vis.append((w_g >= 0.0) & mask)

        total, n_p = 0.0, 0
        for i in range(n_views):
            for j in range(i + 1, n_views):
                m = vis[i] & vis[j]
                if m.sum() < 80:
                    continue
                a = warped[i][m]
                b = warped[j][m]
                a = a - a.mean()
                b = b - b.mean()
                den = float(np.linalg.norm(a) * np.linalg.norm(b))
                if den > 1e-6:
                    ncc = float((a @ b) / den)
                    total += (1.0 - ncc)
                    n_p += 1
        return total / max(n_p, 1) if n_p > 0 else 1.0

    # Coarse grid search (every 0.5 mm) to avoid any local minimum, followed by bounded Brent refinement.
    d_lo, d_hi = float(depth_range_mm[0]), float(depth_range_mm[1])
    grid = np.linspace(d_lo, d_hi, max(25, int(round((d_hi - d_lo) * 2)) + 1))
    vals = [_loss(float(d)) for d in grid]
    best_i = int(np.argmin(vals))
    b_lo = float(grid[max(0, best_i - 2)])
    b_hi = float(grid[min(len(grid) - 1, best_i + 2)])
    res = minimize_scalar(_loss, bounds=(b_lo, b_hi), method="bounded", options={"xatol": 1e-3})
    d_best = float(res.x)
    loss_best = float(res.fun)
    loss_zero = _loss(0.0)

    # Estimate uncertainty from curvature of the loss parabola around d_best.
    step = 0.25
    l_m = _loss(d_best - step)
    l_p = _loss(d_best + step)
    curv = (l_m - 2.0 * loss_best + l_p) / (step * step)
    # Approximate 1-sigma where loss rises by a small fraction (2% of loss_best or 0.002).
    delta_l = max(0.002, 0.05 * loss_best)
    sigma = float(np.sqrt(2.0 * delta_l / curv)) if curv > 1e-6 else float("nan")

    n_pairs = n_views * (n_views - 1) // 2
    ok = (loss_best < 0.45) and (d_lo + 0.05 < d_best < d_hi - 0.05)
    why = "" if ok else f"weak alignment (loss {loss_best:.3f}) or hit depth bound ({d_best:.2f} mm)"
    return DepthEstimate(
        ok=ok,
        depth_mm=d_best,
        sigma_mm=sigma,
        n_views=n_views,
        n_pairs=n_pairs,
        score_at_zero=1.0 - loss_zero,
        score_at_best=1.0 - loss_best,
        why=why,
    )
