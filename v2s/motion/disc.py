"""Disc ellipse detection, exact perspective 3D circle pose, trajectory disambiguation, and entry velocity fit.

For a rigid circular disc of known diameter D (default 0.211 m for a standard disc golf putter) viewed by a calibrated
camera:
  1. Per frame, the disc is segmented against the static braced-camera background and its sub-pixel 50% alpha
     iso-contour is extracted. Along any motion-blur direction, the 50% level set of a boxcar-blurred indicator
     coincides with the exact unblurred boundary at exposure midpoint, avoiding motion-blur dilation bias.
  2. The undistorted contour points in normalized camera coordinates define an oblique elliptical cone Q. Exact
     eigendecomposition of Q yields the two analytical 3D circle solutions (centre C and plane normal n) per frame
     (Safaee-Rad et al. 1992 / Chen, Wu & Wada 2004), optionally refined directly against pixel contour distance.
  3. Across pre-contact frames, the two continuous pose branches are constructed via dynamic programming and scored
     against spin-axis steadiness (constant plane normal in free flight) and ballistic gravity (C(t) = C0 + v0*t +
     0.5*g*t^2). When continuity and gravity do not clearly separate the two branches (e.g. straight face-on putt),
     both branches are returned and `ambiguous=True` is explicitly reported.
  4. A linear ballistic fit over pre-contact frames yields entry velocity, spin axis (mean plane normal), and 1-sigma
     uncertainties.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

GRAVITY_MPS2 = 9.80665
DEFAULT_DISC_DIAMETER_M = 0.211


@dataclass
class Ellipse2D:
    cx: float
    cy: float
    a: float                   # semi-major axis in pixels
    b: float                   # semi-minor axis in pixels
    angle_deg: float           # orientation of major axis from +x (OpenCV convention)
    contour_px: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 2)))
    fit_rms_px: float = 0.0
    contrast: float = 0.0

    @property
    def aspect_ratio(self) -> float:
        return float(self.b / max(self.a, 1e-9))

    def to_dict(self) -> dict:
        return dict(
            cx=round(float(self.cx), 3),
            cy=round(float(self.cy), 3),
            a_px=round(float(self.a), 3),
            b_px=round(float(self.b), 3),
            angle_deg=round(float(self.angle_deg), 2),
            aspect_ratio=round(self.aspect_ratio, 4),
            fit_rms_px=round(float(self.fit_rms_px), 3),
            n_contour=int(len(self.contour_px)),
        )


@dataclass
class CirclePose:
    center_world: np.ndarray   # (3,) metres
    normal_world: np.ndarray   # (3,) unit vector
    center_cam: np.ndarray     # (3,) metres in camera frame
    normal_cam: np.ndarray     # (3,) unit vector in camera frame
    reproj_rms_px: float = 0.0

    def to_dict(self) -> dict:
        return dict(
            center_m=[round(float(v), 5) for v in self.center_world],
            normal=[round(float(v), 5) for v in self.normal_world],
            reproj_rms_px=round(float(self.reproj_rms_px), 3),
        )


@dataclass
class DiscFrame:
    ordinal: int
    time_s: float
    valid: bool
    ellipse: Ellipse2D | None = None
    solutions: list[CirclePose] = field(default_factory=list)
    chosen_idx: int | None = None
    normal_separation_deg: float | None = None
    edge_on: bool = False
    reason: str = ""

    @property
    def pose(self) -> CirclePose | None:
        if self.chosen_idx is not None and 0 <= self.chosen_idx < len(self.solutions):
            return self.solutions[self.chosen_idx]
        return None


@dataclass
class DiscTrack:
    frames: list[DiscFrame]
    diameter_m: float
    ambiguous: bool = False
    disambiguation: str = ""
    why_ambiguous: str = ""
    branch_scores: list[dict] = field(default_factory=list)
    entry_fit: dict | None = None

    def to_dict(self) -> dict:
        n_valid = int(sum(f.valid for f in self.frames))
        return dict(
            diameter_m=self.diameter_m,
            n_frames=len(self.frames),
            n_valid=n_valid,
            ambiguous=self.ambiguous,
            disambiguation=self.disambiguation,
            why_ambiguous=self.why_ambiguous,
            branch_scores=self.branch_scores,
            entry=self.entry_fit,
            frames=[
                dict(
                    ordinal=f.ordinal,
                    time_s=round(float(f.time_s), 6),
                    valid=f.valid,
                    edge_on=f.edge_on,
                    normal_separation_deg=(
                        None if f.normal_separation_deg is None else round(float(f.normal_separation_deg), 2)
                    ),
                    ellipse=None if f.ellipse is None else f.ellipse.to_dict(),
                    chosen_idx=f.chosen_idx,
                    pose=None if f.pose is None else f.pose.to_dict(),
                    solutions=[s.to_dict() for s in f.solutions],
                    reason=f.reason,
                )
                for f in self.frames
            ],
        )


# ---------------------------------------------------------------- exact circle-to-3D pose from ellipse

def _fit_conic_normalized(xy: np.ndarray) -> np.ndarray | None:
    """Direct algebraic ellipse fit (Halir & Flusser 1998) on normalized camera coords `xy` (N, 2).

    Returns a symmetric 3x3 conic matrix Q with signature (+, +, -) such that [x, y, 1] Q [x, y, 1]^T = 0,
    or None if the points do not form a valid ellipse.
    """
    if len(xy) < 6:
        return None
    mean = xy.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((xy - mean) ** 2, axis=1))))
    if scale < 1e-9:
        return None
    xn = (xy[:, 0] - mean[0]) / scale
    yn = (xy[:, 1] - mean[1]) / scale

    # Direct least-squares ellipse fit enforcing 4*a*c - b^2 = 1.
    D1 = np.column_stack([xn * xn, xn * yn, yn * yn])
    D2 = np.column_stack([xn, yn, np.ones_like(xn)])
    S1 = D1.T @ D1
    S2 = D1.T @ D2
    S3 = D2.T @ D2
    try:
        T = -np.linalg.solve(S3, S2.T)
    except np.linalg.LinAlgError:
        return None
    M = S1 + S2 @ T
    # Constraint matrix C1^-1 * M where C1 = [[0, 0, 2], [0, -1, 0], [2, 0, 0]].
    M_c = np.array([
        [0.5 * M[2, 0], 0.5 * M[2, 1], 0.5 * M[2, 2]],
        [-M[1, 0], -M[1, 1], -M[1, 2]],
        [0.5 * M[0, 0], 0.5 * M[0, 1], 0.5 * M[0, 2]],
    ], dtype=float)
    eigvals, eigvecs = np.linalg.eig(M_c)
    eigvals = eigvals.real
    eigvecs = eigvecs.real
    cond = 4.0 * eigvecs[0] * eigvecs[2] - eigvecs[1] ** 2
    pos = np.where(cond > 1e-12)[0]
    if len(pos) == 0:
        return None
    # Pick the eigenvector with smallest non-negative eigenvalue (smallest algebraic residual).
    idx = pos[int(np.argmin(np.abs(eigvals[pos])))]
    a1 = eigvecs[:, idx]
    a2 = T @ a1
    A, B, C = float(a1[0]), float(a1[1]), float(a1[2])
    D, E, F = float(a2[0]), float(a2[1]), float(a2[2])

    Qn = np.array([[A, 0.5 * B, 0.5 * D], [0.5 * B, C, 0.5 * E], [0.5 * D, 0.5 * E, F]], dtype=float)
    # Undo coordinate normalization: p_n = H * p where H = [[1/s, 0, -mx/s], [0, 1/s, -my/s], [0, 0, 1]].
    H = np.array([
        [1.0 / scale, 0.0, -mean[0] / scale],
        [0.0, 1.0 / scale, -mean[1] / scale],
        [0.0, 0.0, 1.0],
    ], dtype=float)
    Q = H.T @ Qn @ H
    Q = 0.5 * (Q + Q.T)
    w = np.linalg.eigvalsh(Q)
    # Require signature (+, +, -): if (-, -, +), negate Q.
    n_pos = int((w > 0).sum())
    if n_pos == 1:
        Q = -Q
        w = -w[::-1]
    elif n_pos != 2:
        return None
    if w[0] >= -1e-15 or w[1] <= 1e-15:
        return None
    return Q


def _circle_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _project_circle_cam(camera, center_cam: np.ndarray, normal_cam: np.ndarray, radius_m: float,
                        k: int = 180) -> np.ndarray:
    """Project a 3D circle in camera coordinates into OpenCV pixel coordinates (k, 2)."""
    u, v = _circle_basis(normal_cam)
    th = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    pts = center_cam[None, :] + radius_m * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    px = camera.img_from_cam(pts) - 0.5
    return px


def _points_to_closed_poly_dist(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Signed/unsigned Euclidean distance from each point (M, 2) to closed polyline (K, 2)."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(axis=-1), 1e-12)
    t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(axis=-1) / ab2[None], 0.0, 1.0)
    q = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(pts[:, None, :] - q, axis=-1).min(axis=1)


def _refine_circle_pose_cam(camera, contour_px: np.ndarray, center0: np.ndarray, normal0: np.ndarray,
                            radius_m: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Refine one circle pose (center_cam, normal_cam) directly against pixel contour distance."""
    # Subsample contour if dense for fast optimization (~64 evenly spaced points around rim).
    if len(contour_px) > 64:
        step = len(contour_px) / 64.0
        pts = contour_px[np.floor(np.arange(64) * step).astype(int)]
    else:
        pts = contour_px
    u0, v0 = _circle_basis(normal0)

    def unpack(x):
        c = center0 + x[:3]
        n = normal0 + x[3] * u0 + x[4] * v0
        n = n / np.linalg.norm(n)
        return c, n

    def res(x):
        c, n = unpack(x)
        if c[2] <= 0.05:
            return np.full(len(pts), 1e3)
        poly = _project_circle_cam(camera, c, n, radius_m, k=144)
        return _points_to_closed_poly_dist(pts, poly)

    sol = least_squares(res, np.zeros(5), loss="soft_l1", f_scale=1.5, max_nfev=40)
    c, n = unpack(sol.x)
    if n @ c > 0:
        n = -n
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    return c, n, rms


def solve_circle_pose(camera, cam_from_world, ellipse: Ellipse2D, diameter_m: float = DEFAULT_DISC_DIAMETER_M,
                      refine: bool = True) -> list[CirclePose]:
    """Solve the exact perspective 3D circle pose from a 2D ellipse: returns the two candidate CirclePoses.

    Uses exact eigendecomposition of the normalized-camera cone Q (two exact closed-form solutions), followed by
    optional pixel-space refinement against `ellipse.contour_px` with full camera lens distortion.
    """
    radius_m = 0.5 * float(diameter_m)
    # Sample contour points: prefer the measured sub-pixel contour; fall back to sampling the fitted ellipse.
    if len(ellipse.contour_px) >= 12:
        pts_px = np.asarray(ellipse.contour_px, dtype=float)
    else:
        th = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        ang = np.deg2rad(ellipse.angle_deg)
        ca, sa = np.cos(ang), np.sin(ang)
        ex = ellipse.a * np.cos(th)
        ey = ellipse.b * np.sin(th)
        pts_px = np.column_stack([
            ellipse.cx + ex * ca - ey * sa,
            ellipse.cy + ex * sa + ey * ca,
        ])

    # Convert OpenCV pixel coordinates to COLMAP pixel centers (+0.5) and undistort to normalized camera plane.
    xy_norm = camera.cam_from_img(pts_px + 0.5)
    Q = _fit_conic_normalized(xy_norm)
    if Q is None:
        return []

    # Eigendecomposition Q = V diag(lam1, lam2, lam3) V^T with lam1 >= lam2 > 0 > lam3, det(V) = +1, v3_z > 0.
    w, V = np.linalg.eigh(Q)
    # eigh returns ascending: w[0] < 0 < w[1] <= w[2]. Reorder to [lam1, lam2, lam3] = [w[2], w[1], w[0]].
    lam1, lam2, lam3 = float(w[2]), float(w[1]), float(w[0])
    V = np.column_stack([V[:, 2], V[:, 1], V[:, 0]])
    if V[2, 2] < 0:
        V[:, 2] = -V[:, 2]
        V[:, 0] = -V[:, 0]
    if np.linalg.det(V) < 0:
        V[:, 1] = -V[:, 1]

    if lam2 <= 1e-12 or lam3 >= -1e-12 or lam1 - lam3 <= 1e-12:
        return []

    g = float(np.sqrt(max(lam1 - lam2, 0.0) / (lam1 - lam3)))
    h = float(np.sqrt(max(lam2 - lam3, 0.0) / (lam1 - lam3)))
    s_ratio = float(np.sqrt((-lam3) / lam1))

    R_cw = cam_from_world.rotation.matrix()
    t_cw = np.asarray(cam_from_world.translation, dtype=float)

    out: list[CirclePose] = []
    for sign in (+1.0, -1.0):
        n_eig = np.array([sign * g, 0.0, -h], dtype=float)
        c_eig = np.array([sign * radius_m * g * s_ratio, 0.0, radius_m * h / max(s_ratio, 1e-12)], dtype=float)
        n_cam = V @ n_eig
        n_cam /= np.linalg.norm(n_cam)
        c_cam = V @ c_eig
        if c_cam[2] <= 0.05:
            continue
        if n_cam @ c_cam > 0:
            n_cam = -n_cam

        if refine and len(pts_px) >= 10:
            c_cam, n_cam, rms = _refine_circle_pose_cam(camera, pts_px, c_cam, n_cam, radius_m)
        else:
            poly = _project_circle_cam(camera, c_cam, n_cam, radius_m, k=144)
            rms = float(np.sqrt(np.mean(_points_to_closed_poly_dist(pts_px, poly) ** 2)))

        c_w = R_cw.T @ (c_cam - t_cw)
        n_w = R_cw.T @ n_cam
        n_w /= np.linalg.norm(n_w)
        out.append(CirclePose(center_world=c_w, normal_world=n_w, center_cam=c_cam, normal_cam=n_cam,
                              reproj_rms_px=rms))
    return out


# ---------------------------------------------------------------- sub-pixel disc ellipse detection

def _iso_contour_half(alpha: np.ndarray, level: float = 0.5) -> np.ndarray:
    """Extract sub-pixel 50% iso-contour points (M, 2) in local (x, y) coordinates via edge linear interpolation."""
    pts = []
    # Horizontal edges between (y, x) and (y, x+1).
    a0 = alpha[:, :-1]
    a1 = alpha[:, 1:]
    cross_h = ((a0 < level) & (a1 >= level)) | ((a0 >= level) & (a1 < level))
    yh, xh = np.where(cross_h)
    if len(xh):
        frac = (level - a0[yh, xh]) / np.where(np.abs(a1[yh, xh] - a0[yh, xh]) > 1e-9, a1[yh, xh] - a0[yh, xh], 1.0)
        pts.append(np.column_stack([xh.astype(float) + frac, yh.astype(float)]))
    # Vertical edges between (y, x) and (y+1, x).
    b0 = alpha[:-1, :]
    b1 = alpha[1:, :]
    cross_v = ((b0 < level) & (b1 >= level)) | ((b0 >= level) & (b1 < level))
    yv, xv = np.where(cross_v)
    if len(xv):
        frac = (level - b0[yv, xv]) / np.where(np.abs(b1[yv, xv] - b0[yv, xv]) > 1e-9, b1[yv, xv] - b0[yv, xv], 1.0)
        pts.append(np.column_stack([xv.astype(float), yv.astype(float) + frac]))
    if not pts:
        return np.zeros((0, 2), dtype=float)
    return np.vstack(pts)


def _ellipse_params_from_contour(pts: np.ndarray) -> tuple[float, float, float, float, float, float] | None:
    """Fit ellipse to sub-pixel contour points (N, 2) with one outlier-trimming pass; returns (cx, cy, a, b, angle_deg, rms)."""
    if len(pts) < 10:
        return None
    pts32 = pts.astype(np.float32).reshape(-1, 1, 2)
    (cx, cy), (w_e, h_e), ang = cv2.fitEllipse(pts32)
    if not (np.isfinite(cx) and np.isfinite(cy) and w_e > 2.0 and h_e > 2.0):
        return None
    # Ensure a >= b and angle_deg is the orientation of the major axis.
    if w_e >= h_e:
        a, b = 0.5 * w_e, 0.5 * h_e
        angle_deg = float(ang)
    else:
        a, b = 0.5 * h_e, 0.5 * w_e
        angle_deg = float((ang + 90.0) % 180.0)

    def _sampson_dist(p, cx_, cy_, a_, b_, ang_deg_):
        rad = np.deg2rad(ang_deg_)
        ca, sa = np.cos(rad), np.sin(rad)
        dx = p[:, 0] - cx_
        dy = p[:, 1] - cy_
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        # First-order geometric distance (Sampson approximation) to ellipse (u/a)^2 + (v/b)^2 = 1.
        f = (u / a_) ** 2 + (v / b_) ** 2 - 1.0
        g = 2.0 * np.hypot(u / (a_ * a_), v / (b_ * b_))
        return np.abs(f) / np.maximum(g, 1e-9)

    d = _sampson_dist(pts, cx, cy, a, b, angle_deg)
    med = float(np.median(d))
    keep = d <= max(2.5 * med, 1.5)
    if keep.sum() >= 10 and keep.sum() < len(pts):
        (cx, cy), (w_e, h_e), ang = cv2.fitEllipse(pts[keep].astype(np.float32).reshape(-1, 1, 2))
        if w_e >= h_e:
            a, b = 0.5 * w_e, 0.5 * h_e
            angle_deg = float(ang)
        else:
            a, b = 0.5 * h_e, 0.5 * w_e
            angle_deg = float((ang + 90.0) % 180.0)
        d = _sampson_dist(pts[keep], cx, cy, a, b, angle_deg)
    rms = float(np.sqrt(np.mean(d ** 2)))
    return float(cx), float(cy), float(a), float(b), float(angle_deg), rms


def detect_disc_ellipse(bgr: np.ndarray, bg_bgr: np.ndarray, predict_xy: tuple[float, float] | None = None,
                        search_radius: float = 180.0, roi: Sequence[int] | None = None,
                        disc_bgr: np.ndarray | None = None, diff_thresh: float = 28.0,
                        min_area_px: int = 180, max_area_px: int = 80000,
                        exclude_mask: np.ndarray | None = None) -> Ellipse2D | None:
    """Detect the flying disc's outline in one frame against static background `bg_bgr`, returning a sub-pixel Ellipse2D.

    Extracts the 50% linear-alpha iso-contour of the disc against `bg_bgr`, which is mathematically unbiased under
    both anti-aliasing and linear motion blur.
    """
    h, w = bgr.shape[:2]
    if predict_xy is not None:
        px, py = float(predict_xy[0]), float(predict_xy[1])
        sr = int(max(60, round(search_radius)))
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

    crop = bgr[ya:yb, xa:xb].astype(np.float32)
    bg_c = bg_bgr[ya:yb, xa:xb].astype(np.float32)
    if crop.size == 0:
        return None

    # Mild spatial smoothing (sigma=0.8) suppresses sensor noise before foreground segmentation without shifting 50% edge.
    diff_vec = cv2.GaussianBlur(crop - bg_c, (3, 3), 0.8)
    diff_mag = np.linalg.norm(diff_vec, axis=2)

    fg = diff_mag >= diff_thresh
    if exclude_mask is not None:
        fg &= ~(exclude_mask[ya:yb, xa:xb] > 0)
    if disc_bgr is not None:
        d_col = np.linalg.norm(crop - np.asarray(disc_bgr, np.float32)[None, None, :], axis=2)
        # Keep pixels that are either close to disc colour or blended between disc and background.
        fg &= d_col < 140.0

    # Morphological opening cleans isolated noise speckles; closing fills minor specular holes.
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k3)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k3)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if n_labels <= 1:
        return None

    plx, ply = px - xa, py - ya
    best = None
    for idx in range(1, n_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px or area > max_area_px:
            continue
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw < 10 or bh < 6:
            continue
        comp = labels == idx
        # Check ellipticity / solidity: a solid disc fills ~75-85% of its convex hull and ~pi/4 of its rotated box.
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts or len(cnts[0]) < 15:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / max(hull_area, 1.0)
        if solidity < 0.72:
            continue
        # Reject components touching the image border (clipped disc biases the ellipse!).
        bx, by = int(stats[idx, cv2.CC_STAT_LEFT]), int(stats[idx, cv2.CC_STAT_TOP])
        if (xa + bx <= 2) or (ya + by <= 2) or (xa + bx + bw >= w - 2) or (ya + by + bh >= h - 2):
            continue

        cx_l, cy_l = float(centroids[idx][0]), float(centroids[idx][1])
        dist = float(np.hypot(cx_l - plx, cy_l - ply)) if predict_xy is not None else 0.0
        prox = np.exp(-0.5 * (dist / max(search_radius * 0.5, 25.0)) ** 2) if predict_xy is not None else 1.0
        mean_diff = float(np.median(diff_mag[comp]))
        score = prox * solidity * np.sqrt(area) * mean_diff
        if best is None or score > best[0]:
            best = (score, idx, area, bx, by, bw, bh)

    if best is None:
        return None

    _, idx, area, bx, by, bw, bh = best
    comp = labels == idx
    # Estimate the disc's pure interior BGR colour from eroded core pixels.
    eroded = cv2.erode(comp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    core = eroded if eroded.sum() >= 30 else comp
    disc_col = np.median(crop[core], axis=0).astype(np.float32)

    # Local padded box around the component for sub-pixel alpha iso-contour extraction.
    pad = 8
    lx0, lx1 = max(0, bx - pad), min(crop.shape[1], bx + bw + pad)
    ly0, ly1 = max(0, by - pad), min(crop.shape[0], by + bh + pad)
    sub_img = crop[ly0:ly1, lx0:lx1]
    sub_bg = bg_c[ly0:ly1, lx0:lx1]

    # Per-pixel linear unmixing alpha against exact static background sub_bg(x, y)!
    d_vec = disc_col[None, None, :] - sub_bg                    # exact background-to-disc colour vector at every pixel
    d_norm2 = np.sum(d_vec * d_vec, axis=2)
    contrast = float(np.sqrt(np.median(d_norm2)))
    if contrast < 18.0:
        return None
    alpha = np.sum((sub_img - sub_bg) * d_vec, axis=2) / np.maximum(d_norm2, 100.0)
    alpha = np.clip(alpha, 0.0, 1.2)
    # Mild Gaussian blur on alpha removes sensor noise while keeping the 0.5 level set exact on smooth edges.
    alpha_s = cv2.GaussianBlur(alpha.astype(np.float32), (3, 3), 0.7)

    # Mask alpha to a dilated neighbourhood of the winning component so nearby moving objects don't leak into contour.
    comp_sub = comp[ly0:ly1, lx0:lx1].astype(np.uint8)
    near_comp = cv2.dilate(comp_sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    alpha_s = np.where(near_comp, alpha_s, 0.0)

    pts_local = _iso_contour_half(alpha_s, level=0.5)
    if len(pts_local) < 12:
        return None
    pts_global = pts_local + np.array([xa + lx0, ya + ly0], dtype=float)

    fitted = _ellipse_params_from_contour(pts_global)
    if fitted is None:
        return None
    cx, cy, a, b, angle_deg, rms = fitted
    # Guard against wild ellipse fits (e.g. non-elliptical blobs or severe occlusion).
    if rms > max(2.5, 0.08 * b):
        return None
    return Ellipse2D(cx=cx, cy=cy, a=a, b=b, angle_deg=angle_deg, contour_px=pts_global,
                     fit_rms_px=rms, contrast=contrast)


# ---------------------------------------------------------------- disambiguation & pre-contact velocity fit

def _canonical_normal(n: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Orient unoriented plane normal so it points into the +up hemisphere (for consistent averaging/angles)."""
    n = np.asarray(n, dtype=float)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    return n if float(n @ up) >= 0 else -n


def _plane_angle_deg(n1: np.ndarray, n2: np.ndarray) -> float:
    """Unsigned angle in degrees between two unoriented plane normals (in [0, 90])."""
    return float(np.degrees(np.arccos(np.clip(abs(float(n1 @ n2)), 0.0, 1.0))))


def _ballistic_fit(times: np.ndarray, centers: np.ndarray, up: np.ndarray,
                   t_ref: float | None = None) -> dict:
    """Fit C(t) = C0 + v0*(t - t_ref) + 0.5*g*(t - t_ref)^2 with known gravity g = -GRAVITY_MPS2 * up."""
    times = np.asarray(times, dtype=float)
    centers = np.asarray(centers, dtype=float)
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    g_vec = -GRAVITY_MPS2 * up
    t0 = float(times[0] if t_ref is None else t_ref)
    tau = times - t0
    Y = centers - 0.5 * np.outer(tau ** 2, g_vec)            # (N, 3) linear in tau!
    X = np.column_stack([np.ones_like(tau), tau])            # (N, 2)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)             # (2, 3): [C0; v0]
    C0, v0 = coef[0], coef[1]
    pred = C0[None, :] + np.outer(tau, v0) + 0.5 * np.outer(tau ** 2, g_vec)
    res = centers - pred                                     # (N, 3)
    rms_m = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))

    dof = max(1, len(times) - 2)
    s2_xyz = np.sum(res ** 2, axis=0) / dof                  # per-axis variance (3,)
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
        c0_sigma = np.sqrt(np.maximum(xtx_inv[0, 0] * s2_xyz, 0.0))
        v0_sigma = np.sqrt(np.maximum(xtx_inv[1, 1] * s2_xyz, 0.0))
    except np.linalg.LinAlgError:
        c0_sigma = np.full(3, np.nan)
        v0_sigma = np.full(3, np.nan)

    speed = float(np.linalg.norm(v0))
    speed_sigma = float(np.sqrt(np.sum((v0 / max(speed, 1e-9)) ** 2 * (v0_sigma ** 2)))) if speed > 1e-9 else float(np.linalg.norm(v0_sigma))
    return dict(
        t_ref_s=t0,
        center_m=C0,
        center_sigma_m=c0_sigma,
        velocity_mps=v0,
        velocity_sigma_mps=v0_sigma,
        speed_mps=speed,
        speed_sigma_mps=speed_sigma,
        rms_m=rms_m,
        residuals_m=res,
    )


def _mean_normal(normals: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Mean unit plane normal (unoriented -> via top eigenvector of sum n_i n_i^T), RMS spread and 1-sigma in deg."""
    M = normals.T @ normals
    _, vecs = np.linalg.eigh(M)
    mean_n = _canonical_normal(vecs[:, -1], up)
    angs = np.array([_plane_angle_deg(n, mean_n) for n in normals])
    rms_deg = float(np.sqrt(np.mean(angs ** 2)))
    sigma_deg = float(rms_deg / np.sqrt(max(len(normals) - 1, 1)))
    return mean_n, rms_deg, sigma_deg


def _build_two_branches(valid_frames: list[DiscFrame]) -> tuple[list[int], list[int]]:
    """Link per-frame 2-solution CirclePoses into 2 globally continuous branches (branch 0 and branch 1)."""
    n = len(valid_frames)
    if n == 0:
        return [], []
    # Start branch 0 at solution 0 of frame 0, branch 1 at solution 1 of frame 0.
    b0 = [0]
    b1 = [1 if len(valid_frames[0].solutions) > 1 else 0]
    for i in range(1, n):
        sols = valid_frames[i].solutions
        if len(sols) < 2:
            b0.append(0)
            b1.append(0)
            continue
        p0_prev = valid_frames[i - 1].solutions[b0[-1]]
        p1_prev = valid_frames[i - 1].solutions[b1[-1]]
        # Compare matching (0->0, 1->1) vs swapping (0->1, 1->0) using normal continuity + centre continuity.
        def _cost(pa: CirclePose, pb: CirclePose) -> float:
            ang = _plane_angle_deg(pa.normal_world, pb.normal_world)
            dc = float(np.linalg.norm(pa.center_world - pb.center_world)) * 100.0  # cm
            return ang + 0.5 * dc

        c_same = _cost(p0_prev, sols[0]) + _cost(p1_prev, sols[1])
        c_swap = _cost(p0_prev, sols[1]) + _cost(p1_prev, sols[0])
        if c_same <= c_swap:
            b0.append(0)
            b1.append(1)
        else:
            b0.append(1)
            b1.append(0)
    return b0, b1


def disambiguate_and_fit_disc(frames: list[DiscFrame], up: Sequence[float] = (0.0, 0.0, 1.0),
                              contact_time_s: float | None = None,
                              diameter_m: float = DEFAULT_DISC_DIAMETER_M) -> DiscTrack:
    """Choose between the two per-frame circle-pose solutions by continuity and gravity, and fit pre-contact velocity.

    Reports `ambiguous=True` with explanation when continuity and gravity cannot cleanly separate the two branches.
    """
    up_v = np.asarray(up, dtype=float)
    up_v = up_v / np.linalg.norm(up_v)

    valid_all = [f for f in frames if f.valid and len(f.solutions) >= 1 and not f.edge_on]
    if contact_time_s is not None:
        pre = [f for f in valid_all if f.time_s <= contact_time_s]
    else:
        pre = valid_all

    if len(pre) < 2:
        for f in valid_all:
            f.chosen_idx = 0
        return DiscTrack(
            frames=frames, diameter_m=diameter_m, ambiguous=True, disambiguation="none",
            why_ambiguous=f"fewer than 2 non-edge-on pre-contact frames ({len(pre)})",
            entry_fit=None,
        )

    # Auto-trim post-contact frames if contact_time_s wasn't provided: detect sudden trajectory deflection.
    b0_all, b1_all = _build_two_branches(pre)

    # Score each branch on (a) normal steadiness (spin-axis constancy) and (b) ballistic gravity fit RMS.
    scores = []
    for bi, b_idx in enumerate((b0_all, b1_all)):
        ts = np.array([f.time_s for f in pre], dtype=float)
        Cs = np.array([f.solutions[k].center_world for f, k in zip(pre, b_idx)], dtype=float)
        Ns = np.array([_canonical_normal(f.solutions[k].normal_world, up_v) for f, k in zip(pre, b_idx)], dtype=float)
        bf = _ballistic_fit(ts, Cs, up_v, t_ref=float(ts[-1]))
        mean_n, n_rms_deg, n_sig_deg = _mean_normal(Ns, up_v)
        # Combined dimensionless cost: 1 degree of normal drift ~ 5 mm of ballistic RMS.
        combined = n_rms_deg + (bf["rms_m"] / 0.005)
        scores.append(dict(
            branch=bi,
            normal_rms_deg=round(n_rms_deg, 3),
            normal_sigma_deg=round(n_sig_deg, 3),
            ballistic_rms_m=round(bf["rms_m"], 5),
            combined_cost=round(combined, 4),
            mean_normal=[round(float(v), 5) for v in mean_n],
            entry_velocity_mps=[round(float(v), 4) for v in bf["velocity_mps"]],
            entry_speed_mps=round(bf["speed_mps"], 4),
            _bf=bf,
            _mean_n=mean_n,
            _n_rms=n_rms_deg,
            _n_sig=n_sig_deg,
            _idx=b_idx,
        ))

    # Median separation between the two branches' normals across pre-contact frames.
    seps = [f.normal_separation_deg for f in pre if f.normal_separation_deg is not None]
    med_sep = float(np.median(seps)) if seps else 0.0

    # Decide winner vs ambiguity!
    s0, s1 = scores[0], scores[1]
    if s0["combined_cost"] <= s1["combined_cost"]:
        win, lose = s0, s1
    else:
        win, lose = s1, s0

    normal_margin = lose["_n_rms"] - win["_n_rms"]
    grav_margin_m = lose["_bf"]["rms_m"] - win["_bf"]["rms_m"]
    cost_ratio = lose["combined_cost"] / max(win["combined_cost"], 1e-4)

    if med_sep < 3.0:
        # Nearly face-on: both solutions coincide anyway!
        ambiguous = False
        disamb = "unique (nearly face-on)"
        why_amb = ""
    elif (normal_margin >= 1.2 and cost_ratio >= 1.35) or (grav_margin_m >= 0.004 and cost_ratio >= 1.35):
        ambiguous = False
        parts = []
        if normal_margin >= 1.2:
            parts.append(f"normal continuity ({win['_n_rms']:.2f}° vs {lose['_n_rms']:.2f}°)")
        if grav_margin_m >= 0.004:
            parts.append(f"gravity ({win['_bf']['rms_m'] * 100:.2f} cm vs {lose['_bf']['rms_m'] * 100:.2f} cm)")
        disamb = " + ".join(parts)
        why_amb = ""
    else:
        # Continuity and gravity do not clearly separate the two branches! Report ambiguity honestly.
        ambiguous = True
        disamb = "ambiguous"
        why_amb = (
            f"continuity and gravity do not cleanly separate the two circle-pose branches "
            f"(branch separation {med_sep:.1f}°; normal RMS {win['_n_rms']:.2f}° vs {lose['_n_rms']:.2f}°, "
            f"gravity RMS {win['_bf']['rms_m'] * 100:.2f} cm vs {lose['_bf']['rms_m'] * 100:.2f} cm)"
        )

    # Apply chosen branch indices to pre-contact frames, and propagate smoothly to any post-contact frames.
    pre_map = {f.ordinal: k for f, k in zip(pre, win["_idx"])}
    prev_pose: CirclePose | None = None
    for f in frames:
        if not f.valid or not f.solutions:
            continue
        if f.ordinal in pre_map:
            f.chosen_idx = pre_map[f.ordinal]
            prev_pose = f.pose
        elif prev_pose is not None and len(f.solutions) >= 2:
            c0 = _plane_angle_deg(prev_pose.normal_world, f.solutions[0].normal_world)
            c1 = _plane_angle_deg(prev_pose.normal_world, f.solutions[1].normal_world)
            f.chosen_idx = 0 if c0 <= c1 else 1
            prev_pose = f.pose
        else:
            f.chosen_idx = 0
            prev_pose = f.pose

    bf = win["_bf"]
    entry_fit = dict(
        ok=len(pre) >= 3,
        n_frames=len(pre),
        t_start_s=round(float(pre[0].time_s), 6),
        t_entry_s=round(float(pre[-1].time_s), 6),
        entry_center_m=[round(float(v), 5) for v in bf["center_m"]],
        entry_center_sigma_m=[round(float(v), 5) for v in bf["center_sigma_m"]],
        entry_velocity_mps=[round(float(v), 4) for v in bf["velocity_mps"]],
        entry_velocity_sigma_mps=[round(float(v), 4) for v in bf["velocity_sigma_mps"]],
        entry_speed_mps=round(float(bf["speed_mps"]), 4),
        entry_speed_sigma_mps=round(float(bf["speed_sigma_mps"]), 4),
        ballistic_rms_m=round(float(bf["rms_m"]), 5),
        spin_axis=[round(float(v), 5) for v in win["_mean_n"]],
        spin_axis_rms_deg=round(float(win["_n_rms"]), 3),
        spin_axis_sigma_deg=round(float(win["_n_sig"]), 3),
    )

    clean_scores = [{k: v for k, v in s.items() if not k.startswith("_")} for s in scores]
    return DiscTrack(
        frames=frames,
        diameter_m=diameter_m,
        ambiguous=ambiguous,
        disambiguation=disamb,
        why_ambiguous=why_amb,
        branch_scores=clean_scores,
        entry_fit=entry_fit,
    )


def track_disc(frames: Iterable[tuple[int, float, np.ndarray]], bg_bgr: np.ndarray,
               camera, cam_from_world, diameter_m: float = DEFAULT_DISC_DIAMETER_M,
               up: Sequence[float] = (0.0, 0.0, 1.0), contact_time_s: float | None = None,
               roi: Sequence[int] | None = None, disc_bgr: np.ndarray | None = None,
               exclude_mask: np.ndarray | None = None, diff_thresh: float = 28.0,
               min_aspect_ratio: float = 0.12, refine_pose: bool = True) -> DiscTrack:
    """Detect the disc's ellipse, solve its 2-branch 3D circle pose per frame, disambiguate, and fit entry velocity."""
    results: list[DiscFrame] = []
    last_xy: tuple[float, float] | None = None
    last_v: tuple[float, float] = (0.0, 0.0)
    last_t: float | None = None
    missed = 0

    for ordinal, t, bgr in frames:
        pred = None
        sr = 180.0
        if last_xy is not None and last_t is not None and missed < 12:
            dt = max(t - last_t, 1e-4)
            pred = (last_xy[0] + last_v[0] * dt, last_xy[1] + last_v[1] * dt)
            sr = min(320.0, 110.0 + 25.0 * missed)

        ell = detect_disc_ellipse(
            bgr, bg_bgr, predict_xy=pred, search_radius=sr, roi=roi,
            disc_bgr=disc_bgr, diff_thresh=diff_thresh, exclude_mask=exclude_mask,
        )
        if ell is None and pred is not None:
            ell = detect_disc_ellipse(
                bgr, bg_bgr, predict_xy=None, roi=roi,
                disc_bgr=disc_bgr, diff_thresh=diff_thresh, exclude_mask=exclude_mask,
            )

        if ell is None:
            missed += 1
            results.append(DiscFrame(int(ordinal), float(t), False, reason="not_detected"))
            continue

        edge_on = ell.aspect_ratio < min_aspect_ratio
        sols = solve_circle_pose(camera, cam_from_world, ell, diameter_m=diameter_m, refine=refine_pose)
        if not sols:
            missed += 1
            results.append(DiscFrame(int(ordinal), float(t), False, ellipse=ell, edge_on=edge_on,
                                     reason="circle_pose_failed"))
            continue

        sep = _plane_angle_deg(sols[0].normal_world, sols[1].normal_world) if len(sols) >= 2 else 0.0
        if last_xy is not None and last_t is not None and missed <= 2:
            dt = t - last_t
            if dt > 1e-6:
                vx, vy = (ell.cx - last_xy[0]) / dt, (ell.cy - last_xy[1]) / dt
                last_v = (0.5 * last_v[0] + 0.5 * vx, 0.5 * last_v[1] + 0.5 * vy)
        else:
            last_v = (0.0, 0.0)
        last_xy = (ell.cx, ell.cy)
        last_t = float(t)
        missed = 0

        results.append(DiscFrame(
            ordinal=int(ordinal),
            time_s=float(t),
            valid=True,
            ellipse=ell,
            solutions=sols,
            normal_separation_deg=sep,
            edge_on=edge_on,
            reason="edge_on" if edge_on else "",
        ))

    return disambiguate_and_fit_disc(results, up=up, contact_time_s=contact_time_s, diameter_m=diameter_m)
