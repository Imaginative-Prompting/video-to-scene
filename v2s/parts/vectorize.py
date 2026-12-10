"""General vector primitive fitting (lines, circular arcs, circles, stadiums) and exact
analytical rectilinear grid-maze ply construction for laser-cut parts.

Recovers crisp CAD-grade outlines from noisy raster masks:
  - Straight lines (SVD total least squares) with near-orthogonal snapping
  - Circular arcs (Taubin algebraic init + Gauss-Newton radial refinement) with tangent smoothing
  - Mirror-symmetry enforcement across a symmetry axis (fitting both sides together)
  - Exact circles and stadiums (two semicircles + two parallel lines)
  - Exact analytical rectilinear maze polygons from fitted grid-graph JSONs (zero raster wobble)
  - Quantitative verification gates: outline-vs-raster RMS / max error, mirror agreement, primitive counts
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .plies import polygon_signed_area


# =====================================================================
# Vector Primitives
# =====================================================================

@dataclass(frozen=True)
class LineSeg:
    p0: tuple[float, float]
    p1: tuple[float, float]

    @property
    def start(self) -> tuple[float, float]:
        return self.p0

    @property
    def end(self) -> tuple[float, float]:
        return self.p1

    def length(self) -> float:
        return math.hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1])

    def tangent_at_start(self) -> tuple[float, float]:
        dx, dy = self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]
        n = math.hypot(dx, dy)
        return (dx / n, dy / n) if n > 1e-12 else (1.0, 0.0)

    def tangent_at_end(self) -> tuple[float, float]:
        return self.tangent_at_start()

    def sample(self, max_chord_err: float = 0.02, max_angle_deg: float = 5.0) -> np.ndarray:
        return np.array([self.p0, self.p1], dtype=np.float64)

    def reversed(self) -> "LineSeg":
        return LineSeg(self.p1, self.p0)

    def mirrored_x(self, x0: float = 0.0) -> "LineSeg":
        return LineSeg((2.0 * x0 - self.p0[0], self.p0[1]), (2.0 * x0 - self.p1[0], self.p1[1]))


@dataclass(frozen=True)
class ArcSeg:
    center: tuple[float, float]
    radius: float
    start_angle: float
    end_angle: float
    ccw: bool = True

    def sweep(self) -> float:
        """Signed angular sweep in radians (> 0 for ccw, < 0 for cw)."""
        if self.ccw:
            d = (self.end_angle - self.start_angle) % (2.0 * math.pi)
            return d if d > 1e-9 else 2.0 * math.pi
        d = (self.start_angle - self.end_angle) % (2.0 * math.pi)
        return -(d if d > 1e-9 else 2.0 * math.pi)

    @property
    def start(self) -> tuple[float, float]:
        return (
            self.center[0] + self.radius * math.cos(self.start_angle),
            self.center[1] + self.radius * math.sin(self.start_angle),
        )

    @property
    def end(self) -> tuple[float, float]:
        return (
            self.center[0] + self.radius * math.cos(self.end_angle),
            self.center[1] + self.radius * math.sin(self.end_angle),
        )

    def tangent_at_start(self) -> tuple[float, float]:
        s = 1.0 if self.ccw else -1.0
        return (-s * math.sin(self.start_angle), s * math.cos(self.start_angle))

    def tangent_at_end(self) -> tuple[float, float]:
        s = 1.0 if self.ccw else -1.0
        return (-s * math.sin(self.end_angle), s * math.cos(self.end_angle))

    def sample(self, max_chord_err: float = 0.02, max_angle_deg: float = 5.0) -> np.ndarray:
        sw = self.sweep()
        r = max(self.radius, 1e-9)
        max_step = math.radians(max_angle_deg)
        if 0 < max_chord_err < r:
            chord_step = 2.0 * math.acos(max(-1.0, 1.0 - max_chord_err / r))
            max_step = min(max_step, chord_step)
        n = max(4, int(math.ceil(abs(sw) / max(max_step, 1e-3))))
        ang = self.start_angle + sw * np.linspace(0.0, 1.0, n + 1)
        return np.column_stack([self.center[0] + r * np.cos(ang), self.center[1] + r * np.sin(ang)])

    def reversed(self) -> "ArcSeg":
        return ArcSeg(self.center, self.radius, self.end_angle, self.start_angle, not self.ccw)

    def mirrored_x(self, x0: float = 0.0) -> "ArcSeg":
        mc = (2.0 * x0 - self.center[0], self.center[1])
        # Reflecting angle theta across vertical line maps theta -> pi - theta and flips orientation
        a0 = math.pi - self.start_angle
        a1 = math.pi - self.end_angle
        return ArcSeg(mc, self.radius, a0, a1, not self.ccw)


@dataclass(frozen=True)
class CircleLoop:
    center: tuple[float, float]
    radius: float

    def to_polygon(self, max_chord_err: float = 0.02, max_angle_deg: float = 5.0, ccw: bool = True) -> np.ndarray:
        r = max(self.radius, 1e-9)
        max_step = math.radians(max_angle_deg)
        if 0 < max_chord_err < r:
            max_step = min(max_step, 2.0 * math.acos(max(-1.0, 1.0 - max_chord_err / r)))
        n = max(24, int(math.ceil(2.0 * math.pi / max(max_step, 1e-3))))
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        if not ccw:
            ang = -ang
        return np.column_stack([self.center[0] + r * np.cos(ang), self.center[1] + r * np.sin(ang)])

    def primitive_counts(self) -> dict[str, int]:
        return {"lines": 0, "arcs": 0, "circles": 1, "stadiums": 0, "total": 1}


@dataclass(frozen=True)
class StadiumLoop:
    p0: tuple[float, float]
    p1: tuple[float, float]
    radius: float

    def to_polygon(self, max_chord_err: float = 0.02, max_angle_deg: float = 5.0, ccw: bool = True) -> np.ndarray:
        dx = self.p1[0] - self.p0[0]
        dy = self.p1[1] - self.p0[1]
        L = math.hypot(dx, dy)
        if L < 1e-9:
            return CircleLoop(self.p0, self.radius).to_polygon(max_chord_err, max_angle_deg, ccw=ccw)
        theta = math.atan2(dy, dx)
        # CCW: semicircle at p1 from theta - pi/2 to theta + pi/2, then semicircle at p0 from theta + pi/2 to theta + 3pi/2
        arc1 = ArcSeg(self.p1, self.radius, theta - 0.5 * math.pi, theta + 0.5 * math.pi, ccw=True)
        arc2 = ArcSeg(self.p0, self.radius, theta + 0.5 * math.pi, theta + 1.5 * math.pi, ccw=True)
        pts = np.vstack([arc1.sample(max_chord_err, max_angle_deg), arc2.sample(max_chord_err, max_angle_deg)])
        poly = _dedup_closed_poly(pts)
        area = polygon_signed_area(poly)
        if (ccw and area < 0) or ((not ccw) and area > 0):
            poly = poly[::-1].copy()
        return poly

    def primitive_counts(self) -> dict[str, int]:
        return {"lines": 2, "arcs": 2, "circles": 0, "stadiums": 1, "total": 4}


@dataclass
class VectorLoop:
    primitives: list[LineSeg | ArcSeg]
    closed: bool = True

    def to_polygon(
        self,
        max_chord_err: float = 0.02,
        max_angle_deg: float = 5.0,
        ccw: bool | None = None,
    ) -> np.ndarray:
        chunks = [p.sample(max_chord_err, max_angle_deg) for p in self.primitives]
        if not chunks:
            return np.zeros((0, 2), dtype=np.float64)
        pts = np.vstack(chunks)
        dedup_tol = max(1e-4, 0.01 * max_chord_err)
        poly = _dedup_closed_poly(pts, tol=dedup_tol) if self.closed else _dedup_open_poly(pts, tol=dedup_tol)
        if ccw is not None and self.closed and len(poly) >= 3:
            area = polygon_signed_area(poly)
            if (ccw and area < 0) or ((not ccw) and area > 0):
                poly = poly[::-1].copy()
        return poly

    def primitive_counts(self) -> dict[str, int]:
        n_l = sum(1 for p in self.primitives if isinstance(p, LineSeg))
        n_a = sum(1 for p in self.primitives if isinstance(p, ArcSeg))
        return {"lines": n_l, "arcs": n_a, "circles": 0, "stadiums": 0, "total": n_l + n_a}


def _dedup_open_poly(pts: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    if len(pts) <= 1:
        return pts.copy()
    keep = [pts[0].copy()]
    for p in pts[1:]:
        if math.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) > tol:
            keep.append(p.copy())
        else:
            # Collapse near-duplicate pairs to their midpoint to preserve exact mirror symmetry
            keep[-1] = 0.5 * (keep[-1] + p)
    return np.asarray(keep, dtype=np.float64)


def _dedup_closed_poly(pts: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    out = _dedup_open_poly(pts, tol=tol)
    while len(out) > 2 and math.hypot(out[0, 0] - out[-1, 0], out[0, 1] - out[-1, 1]) <= tol:
        out[0] = 0.5 * (out[0] + out[-1])
        out = out[:-1]
    return out


# =====================================================================
# Distance Metrics & Verification Gates
# =====================================================================

def point_to_polyline_distances(pts: np.ndarray, poly: np.ndarray, closed: bool = True) -> np.ndarray:
    """Exact minimum Euclidean distance from each point in `pts (N, 2)` to segments of `poly (M, 2)`."""
    P = np.asarray(pts, dtype=np.float64)
    V = np.asarray(poly, dtype=np.float64)
    if len(P) == 0 or len(V) < 2:
        return np.zeros(len(P), dtype=np.float64)
    A = V if closed else V[:-1]
    B = np.roll(V, -1, axis=0) if closed else V[1:]
    AB = B - A
    ab2 = np.sum(AB * AB, axis=1)
    ab2_safe = np.where(ab2 > 1e-18, ab2, 1.0)

    # Chunk over P so memory stays small even for large contours
    out = np.empty(len(P), dtype=np.float64)
    chunk = 512
    for i0 in range(0, len(P), chunk):
        Pc = P[i0 : i0 + chunk]  # (C, 2)
        AP = Pc[:, None, :] - A[None, :, :]  # (C, S, 2)
        t = np.sum(AP * AB[None, :, :], axis=2) / ab2_safe[None, :]
        t = np.clip(t, 0.0, 1.0)
        proj = A[None, :, :] + t[:, :, None] * AB[None, :, :]
        diff = Pc[:, None, :] - proj
        d2 = np.sum(diff * diff, axis=2)
        out[i0 : i0 + chunk] = np.sqrt(np.min(d2, axis=1))
    return out


def evaluate_vector_fit(
    vector_poly: np.ndarray,
    raster_pts: np.ndarray,
    *,
    rms_bar: float = 0.2,
    max_bar: float = 0.6,
) -> dict:
    """Evaluate RMS / P95 / max Euclidean deviation of raster boundary points from a fitted vector outline."""
    d = point_to_polyline_distances(raster_pts, vector_poly, closed=True)
    if len(d) == 0:
        return {"n_pts": 0, "rms": 0.0, "p95": 0.0, "max": 0.0, "rms_bar": rms_bar, "max_bar": max_bar, "ok": True}
    rms = float(np.sqrt(np.mean(d * d)))
    p95 = float(np.percentile(d, 95))
    mx = float(np.max(d))
    return {
        "n_pts": int(len(d)),
        "rms": round(rms, 4),
        "p95": round(p95, 4),
        "max": round(mx, 4),
        "rms_bar": rms_bar,
        "max_bar": max_bar,
        "ok": bool(rms <= rms_bar and mx <= max_bar),
    }


def evaluate_mirror_symmetry(
    pts: np.ndarray,
    mirror_x: float = 0.0,
    *,
    bar: float = 0.3,
    closed_polyline: bool = False,
) -> dict:
    """Measure bilateral symmetry agreement of an outline against its reflection across `x = mirror_x`.

    Uses `cKDTree` by default (safe for gapped/masked raster point clouds), or exact polyline distance
    when `closed_polyline=True` (for sparse vector polygons).
    """
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 3:
        return {"rms": 0.0, "p95": 0.0, "max": 0.0, "bar": bar, "ok": True}
    P_ref = P.copy()
    P_ref[:, 0] = 2.0 * mirror_x - P_ref[:, 0]
    if closed_polyline:
        d = point_to_polyline_distances(P_ref, P, closed=True)
    else:
        d, _ = cKDTree(P).query(P_ref)
    rms = float(np.sqrt(np.mean(d * d)))
    p95 = float(np.percentile(d, 95))
    mx = float(np.max(d))
    return {
        "rms": round(rms, 4),
        "p95": round(p95, 4),
        "max": round(mx, 4),
        "bar": bar,
        "ok": bool(rms <= bar),
    }


# =====================================================================
# Raster Contour Extraction
# =====================================================================

def extract_raster_contours(
    mask: np.ndarray,
    origin_2d: tuple[float, float] = (0.0, 0.0),
    pixel_size: float = 1.0,
    *,
    v_down: bool = True,
    min_points: int = 8,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract outer and hole boundary point loops in world coordinates from a binary raster mask."""
    bin_mask = (np.asarray(mask) > 0).astype(np.uint8)
    h, _ = bin_mask.shape
    contours, hierarchy = cv2.findContours(bin_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(contours) == 0:
        return [], []
    hier = hierarchy[0]
    ox, oy = float(origin_2d[0]), float(origin_2d[1])
    outers: list[np.ndarray] = []
    holes: list[np.ndarray] = []
    for idx, cnt in enumerate(contours):
        pts_px = cnt[:, 0, :].astype(np.float64)
        if len(pts_px) < min_points:
            continue
        u = ox + (pts_px[:, 0] + 0.5) * pixel_size
        v = oy + ((h - 1 - pts_px[:, 1]) + 0.5) * pixel_size if v_down else oy + (pts_px[:, 1] + 0.5) * pixel_size
        loop = np.column_stack([u, v])
        if hier[idx][3] == -1:
            if polygon_signed_area(loop) < 0:
                loop = loop[::-1].copy()
            outers.append(loop)
        else:
            if polygon_signed_area(loop) > 0:
                loop = loop[::-1].copy()
            holes.append(loop)
    return outers, holes


# =====================================================================
# Primitive Fitters: Circle, Stadium, Line, Circular Arc
# =====================================================================

def _fit_line_tls(pts: np.ndarray, snap_ortho_deg: float = 4.0) -> tuple[LineSeg, float, float]:
    """Total least-squares orthogonal line fit with optional horizontal/vertical snapping."""
    P = np.asarray(pts, dtype=np.float64)
    mean = P.mean(axis=0)
    Q = P - mean
    _, _, vt = np.linalg.svd(Q, full_matrices=False)
    direction = vt[0]
    # Orient direction along P[0] -> P[-1]
    if float(np.dot(direction, P[-1] - P[0])) < 0:
        direction = -direction
    ang = math.degrees(math.atan2(direction[1], direction[0]))
    snapped_dir = direction.copy()
    if snap_ortho_deg > 0:
        for ref_deg in (0.0, 90.0, 180.0, -90.0, -180.0):
            if abs(((ang - ref_deg + 180.0) % 360.0) - 180.0) <= snap_ortho_deg:
                rad = math.radians(ref_deg)
                snapped_dir = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
                break

    def _eval(d_vec: np.ndarray) -> tuple[LineSeg, float, float]:
        n_vec = np.array([-d_vec[1], d_vec[0]])
        perp = np.abs((P - mean) @ n_vec)
        t0 = float(np.dot(P[0] - mean, d_vec))
        t1 = float(np.dot(P[-1] - mean, d_vec))
        p0 = mean + t0 * d_vec
        p1 = mean + t1 * d_vec
        return LineSeg((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))), float(np.sqrt(np.mean(perp * perp))), float(np.max(perp))

    seg_raw, rms_raw, max_raw = _eval(direction)
    seg_sn, rms_sn, max_sn = _eval(snapped_dir)
    if max_sn <= max(max_raw * 1.25, max_raw + 0.04):
        return seg_sn, rms_sn, max_sn
    return seg_raw, rms_raw, max_raw


def _fit_circle_raw(pts: np.ndarray, *, refine: bool = True) -> tuple[float, float, float, float, float]:
    """Kasa algebraic circle init + optional Gauss-Newton radial refinement -> (cx, cy, r, rms, p98_err)."""
    P = np.asarray(pts, dtype=np.float64)
    mean = P.mean(axis=0)
    Q = P - mean
    A = np.column_stack([2.0 * Q[:, 0], 2.0 * Q[:, 1], np.ones(len(Q))])
    b = Q[:, 0] ** 2 + Q[:, 1] ** 2
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = float(sol[0] + mean[0]), float(sol[1] + mean[1])
    r = max(float(np.mean(np.hypot(P[:, 0] - cx, P[:, 1] - cy))), 1e-4)

    if refine:
        def res(x: np.ndarray) -> np.ndarray:
            return np.hypot(P[:, 0] - x[0], P[:, 1] - x[1]) - x[2]

        opt = least_squares(res, np.array([cx, cy, r]), method="lm", max_nfev=30)
        cx, cy, r = float(opt.x[0]), float(opt.x[1]), abs(float(opt.x[2]))

    err = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
    return cx, cy, r, float(np.sqrt(np.mean(err * err))), float(np.max(err))


def fit_circle(pts: np.ndarray) -> tuple[CircleLoop, dict]:
    """Fit an exact circle to a closed ring contour and return `(CircleLoop, metrics)`."""
    cx, cy, r, rms, mx = _fit_circle_raw(pts)
    return CircleLoop((cx, cy), r), {"n_pts": int(len(pts)), "rms": round(rms, 4), "max": round(mx, 4)}


def fit_stadium(pts: np.ndarray, *, snap_ortho_deg: float = 4.0) -> tuple[StadiumLoop, dict]:
    """Fit an exact stadium (two parallel lines + two semicircles) via SDF nonlinear least squares."""
    P = np.asarray(pts, dtype=np.float64)
    mean = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - mean, full_matrices=False)
    axis = vt[0]
    ang = math.degrees(math.atan2(axis[1], axis[0]))
    if snap_ortho_deg > 0:
        for ref_deg in (0.0, 90.0, 180.0, -90.0, -180.0):
            if abs(((ang - ref_deg + 180.0) % 360.0) - 180.0) <= snap_ortho_deg:
                rad = math.radians(ref_deg)
                axis = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
                break
    perp = np.array([-axis[1], axis[0]], dtype=np.float64)

    u = (P - mean) @ axis
    v = (P - mean) @ perp
    u_min, u_max = float(np.min(u)), float(np.max(u))
    v_min, v_max = float(np.min(v)), float(np.max(v))
    r0 = max(0.5 * (v_max - v_min), 1e-3)
    hl0 = max(0.5 * (u_max - u_min) - r0, 0.0)
    cu0 = 0.5 * (u_min + u_max)
    cv0 = 0.5 * (v_min + v_max)

    def sdf_res(x: np.ndarray) -> np.ndarray:
        cu, cv, hl, r = x
        hl = max(hl, 0.0)
        du = np.maximum(np.abs(u - cu) - hl, 0.0)
        dv = v - cv
        return np.hypot(du, dv) - abs(r)

    opt = least_squares(
        sdf_res,
        np.array([cu0, cv0, hl0, r0]),
        bounds=([-np.inf, -np.inf, 0.0, 1e-4], [np.inf, np.inf, np.inf, np.inf]),
        max_nfev=120,
    )
    cu, cv, hl, r = float(opt.x[0]), float(opt.x[1]), float(opt.x[2]), float(opt.x[3])
    err = np.abs(sdf_res(opt.x))
    center = mean + cu * axis + cv * perp
    p0 = center - hl * axis
    p1 = center + hl * axis
    loop = StadiumLoop((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), r)
    return loop, {
        "n_pts": int(len(P)),
        "rms": round(float(np.sqrt(np.mean(err * err))), 4),
        "max": round(float(np.max(err)), 4),
    }


def _fit_arc_segment(
    pts: np.ndarray,
    *,
    min_arc_angle_deg: float = 16.0,
    max_radius_ratio: float = 18.0,
    refine: bool = True,
) -> tuple[ArcSeg | None, float, float]:
    """Fit a circular arc to an ordered point chain; returns `(ArcSeg | None, rms, p98_err)`."""
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 5:
        return None, float("inf"), float("inf")
    chord = math.hypot(P[-1, 0] - P[0, 0], P[-1, 1] - P[0, 1])
    if chord < 1e-6:
        return None, float("inf"), float("inf")
    cx, cy, r, rms, _ = _fit_circle_raw(P, refine=refine)
    if not (math.isfinite(r) and r > 1e-4 and r <= max_radius_ratio * max(chord, 1.0)):
        return None, float("inf"), float("inf")

    err = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
    p98 = float(np.percentile(err, 98))

    angles = np.unwrap(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
    total_d = float(angles[-1] - angles[0])
    if abs(total_d) < math.radians(min_arc_angle_deg) or abs(total_d) > 2.0 * math.pi * 0.98:
        return None, float("inf"), float("inf")

    # Verify monotonicity (no U-turns along the arc)
    ccw = total_d > 0
    diffs = np.diff(angles)
    wrong = np.sum(diffs < -0.15) if ccw else np.sum(diffs > 0.15)
    if wrong > max(3, int(0.12 * len(diffs))):
        return None, float("inf"), float("inf")

    arc = ArcSeg((cx, cy), r, float(angles[0]), float(angles[-1]), ccw=ccw)
    return arc, rms, p98


# =====================================================================
# Corner Detection & Segment-and-Merge Line/Arc Loop Fitter
# =====================================================================

def filter_points_outside_circles(
    pts: np.ndarray,
    circles: Sequence[tuple[float, float, float]],
) -> np.ndarray:
    """Drop contour points occluded by known hardware circles `(cx, cy, radius)`."""
    P = np.asarray(pts, dtype=np.float64)
    if len(P) == 0 or not circles:
        return P
    keep = np.ones(len(P), dtype=bool)
    for cx, cy, r in circles:
        keep &= ((P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2) > (r * r)
    return P[keep]


def symmetrize_binary_mask(mask: np.ndarray, mirror_col: float, *, mode: str = "mean") -> np.ndarray:
    """Symmetrize a binary raster mask across vertical pixel column `mirror_col` via exact
    signed-distance combination:
      - `mode="mean"`: `0.5 * (sdf + flip(sdf)) >= 0` (exact bilateral median boundary)
      - `mode="intersect"`: `min(sdf, flip(sdf)) >= 0` (eliminates one-sided foreground shadow spurs)
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = m.shape
    d_in = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    sdf = d_in - d_out
    xs = np.arange(w, dtype=np.float32)
    map_x = (2.0 * float(mirror_col) - xs)[None, :].repeat(h, axis=0)
    map_y = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1)
    sdf_ref = cv2.remap(sdf, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if mode == "intersect":
        return (np.minimum(sdf, sdf_ref) >= 0.0).astype(np.uint8)
    return (0.5 * (sdf + sdf_ref) >= 0.0).astype(np.uint8)


def _detect_corners_open(pts: np.ndarray, corner_angle_deg: float = 25.0, window_len: float | None = None) -> list[int]:
    """Detect sharp corner indices on an open ordered chain using smoothed tangent vectors."""
    n = len(pts)
    if n < 10:
        return [0, n - 1]
    step = float(np.median(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))
    if window_len is not None and step > 1e-9:
        w = max(5, min(n // 4, int(round(window_len / step))))
    else:
        w = max(6, min(16, n // 12))

    # Mild moving-average smoothing ONLY for turning-angle estimation (never alters raw pts!)
    k = min(5, max(3, w // 2) | 1)
    pad = k // 2
    padded = np.vstack([np.repeat(pts[:1], pad, axis=0), pts, np.repeat(pts[-1:], pad, axis=0)])
    kern = np.ones(k, dtype=np.float64) / k
    sm = np.column_stack([np.convolve(padded[:, 0], kern, mode="valid"), np.convolve(padded[:, 1], kern, mode="valid")])

    turns = np.zeros(n, dtype=np.float64)
    for i in range(w, n - w):
        v1 = sm[i] - sm[i - w]
        v2 = sm[i + w] - sm[i]
        n1 = math.hypot(v1[0], v1[1])
        n2 = math.hypot(v2[0], v2[1])
        if n1 > 1e-9 and n2 > 1e-9:
            cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
            turns[i] = math.degrees(math.acos(cos_a))

    thresh = corner_angle_deg
    corners = [0]
    i = w
    while i < n - w:
        if turns[i] >= thresh:
            lo = max(w, i - w)
            hi = min(n - w, i + w + 1)
            pk = lo + int(np.argmax(turns[lo:hi]))
            if pk - corners[-1] >= w:
                corners.append(pk)
            i = max(i + 1, pk + w)
        else:
            i += 1
    if n - 1 - corners[-1] < w and len(corners) > 1:
        corners[-1] = n - 1
    else:
        corners.append(n - 1)
    return corners


def _fit_chain_recursive(
    pts: np.ndarray,
    *,
    line_tol: float,
    arc_tol: float,
    snap_ortho_deg: float,
    min_arc_angle_deg: float,
    min_seg_pts: int,
    depth: int = 0,
    max_depth: int = 7,
) -> list[tuple[LineSeg | ArcSeg, np.ndarray]]:
    """Segment an open smooth chain into minimal lines & circular arcs within tolerances."""
    n = len(pts)
    if n <= 2:
        return [(LineSeg((float(pts[0, 0]), float(pts[0, 1])), (float(pts[-1, 0]), float(pts[-1, 1]))), pts)]

    lseg, lrms, lmax = _fit_line_tls(pts, snap_ortho_deg=snap_ortho_deg)
    # Robust acceptance: accept line if max <= line_tol OR (rms <= 0.65*line_tol and max <= 1.8*line_tol)
    if lmax <= line_tol or (lrms <= 0.65 * line_tol and lmax <= 1.8 * line_tol):
        return [(lseg, pts)]

    # Fast algebraic arc check first; refine with LM only if promising
    arc, arms, ap98 = _fit_arc_segment(pts, min_arc_angle_deg=min_arc_angle_deg, refine=False)
    if arc is not None and (ap98 <= arc_tol * 1.4 or arms <= arc_tol * 0.9):
        arc, arms, ap98 = _fit_arc_segment(pts, min_arc_angle_deg=min_arc_angle_deg, refine=True)
        if arc is not None and (ap98 <= arc_tol or arms <= 0.65 * arc_tol):
            return [(arc, pts)]

    if n < 2 * min_seg_pts or depth >= max_depth:
        if arc is not None and arms < lrms:
            return [(arc, pts)]
        return [(lseg, pts)]

    a, b = pts[0], pts[-1]
    ab = b - a
    ab_len = math.hypot(ab[0], ab[1])
    if ab_len > 1e-9:
        n_vec = np.array([-ab[1] / ab_len, ab[0] / ab_len])
        dev = np.abs((pts - a) @ n_vec)
    else:
        dev = np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    dev[:min_seg_pts] = -1.0
    dev[-min_seg_pts:] = -1.0
    split_k = int(np.argmax(dev))
    if dev[split_k] < 0:
        split_k = n // 2

    left = _fit_chain_recursive(
        pts[: split_k + 1],
        line_tol=line_tol,
        arc_tol=arc_tol,
        snap_ortho_deg=snap_ortho_deg,
        min_arc_angle_deg=min_arc_angle_deg,
        min_seg_pts=min_seg_pts,
        depth=depth + 1,
        max_depth=max_depth,
    )
    right = _fit_chain_recursive(
        pts[split_k:],
        line_tol=line_tol,
        arc_tol=arc_tol,
        snap_ortho_deg=snap_ortho_deg,
        min_arc_angle_deg=min_arc_angle_deg,
        min_seg_pts=min_seg_pts,
        depth=depth + 1,
        max_depth=max_depth,
    )
    return left + right


def _merge_adjacent_primitives(
    items: list[tuple[LineSeg | ArcSeg, np.ndarray]],
    *,
    line_tol: float,
    arc_tol: float,
    snap_ortho_deg: float,
    min_arc_angle_deg: float,
) -> list[tuple[LineSeg | ArcSeg, np.ndarray]]:
    """Iteratively merge consecutive collinear lines or co-circular arcs when combined error stays in bar."""
    if len(items) <= 1:
        return items
    changed = True
    cur = list(items)
    while changed and len(cur) > 1:
        changed = False
        nxt: list[tuple[LineSeg | ArcSeg, np.ndarray]] = []
        i = 0
        while i < len(cur):
            if i + 1 < len(cur):
                p1, pts1 = cur[i]
                p2, pts2 = cur[i + 1]
                comb = np.vstack([pts1, pts2[1:]])
                if isinstance(p1, LineSeg) and isinstance(p2, LineSeg):
                    lseg, _, lmax = _fit_line_tls(comb, snap_ortho_deg=snap_ortho_deg)
                    if lmax <= line_tol * 1.15:
                        nxt.append((lseg, comb))
                        i += 2
                        changed = True
                        continue
                # Merge consecutive Arc+Arc, Line+Arc, Arc+Line, or multi-chord Line+Line into one smooth ArcSeg!
                if len(comb) >= 6:
                    aseg, arms, ap98 = _fit_arc_segment(comb, min_arc_angle_deg=min_arc_angle_deg, refine=False)
                    if aseg is not None and (ap98 <= arc_tol * 1.35 or arms <= arc_tol * 0.85):
                        aseg, arms, ap98 = _fit_arc_segment(comb, min_arc_angle_deg=min_arc_angle_deg, refine=True)
                        if aseg is not None and (ap98 <= arc_tol * 1.15 or arms <= arc_tol * 0.7):
                            nxt.append((aseg, comb))
                            i += 2
                            changed = True
                            continue
            nxt.append(cur[i])
            i += 1
        cur = nxt
    return cur


def _intersect_lines(l1: LineSeg, l2: LineSeg) -> tuple[float, float] | None:
    x1, y1 = l1.p0
    x2, y2 = l1.p1
    x3, y3 = l2.p0
    x4, y4 = l2.p1
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-10:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return (px, py)


def _stitch_primitives(prims: list[LineSeg | ArcSeg], closed: bool, max_snap: float = 0.5) -> list[LineSeg | ArcSeg]:
    """Ensure exact endpoint continuity across consecutive primitives, intersecting adjacent lines cleanly."""
    k = len(prims)
    if k == 0:
        return []
    out = list(prims)
    n_joins = k if closed else k - 1
    for i in range(n_joins):
        j = (i + 1) % k
        a = out[i]
        b = out[j]
        ae, bs = a.end, b.start
        mid = (0.5 * (ae[0] + bs[0]), 0.5 * (ae[1] + bs[1]))

        if isinstance(a, LineSeg) and isinstance(b, LineSeg):
            inter = _intersect_lines(a, b)
            join = inter if (inter is not None and math.hypot(inter[0] - mid[0], inter[1] - mid[1]) <= max_snap) else mid
            out[i] = LineSeg(a.p0, join)
            out[j] = LineSeg(join, b.p1)
        elif isinstance(a, ArcSeg) and isinstance(b, LineSeg):
            # Snap line start onto the arc's end (or project join onto arc)
            ang_e = math.atan2(mid[1] - a.center[1], mid[0] - a.center[0])
            join = (a.center[0] + a.radius * math.cos(ang_e), a.center[1] + a.radius * math.sin(ang_e))
            out[i] = ArcSeg(a.center, a.radius, a.start_angle, ang_e, a.ccw)
            out[j] = LineSeg(join, b.p1)
        elif isinstance(a, LineSeg) and isinstance(b, ArcSeg):
            ang_s = math.atan2(mid[1] - b.center[1], mid[0] - b.center[0])
            join = (b.center[0] + b.radius * math.cos(ang_s), b.center[1] + b.radius * math.sin(ang_s))
            out[i] = LineSeg(a.p0, join)
            out[j] = ArcSeg(b.center, b.radius, ang_s, b.end_angle, b.ccw)
        elif isinstance(a, ArcSeg) and isinstance(b, ArcSeg):
            # Project midpoint onto both arcs' endpoint angles; keep tiny gap closed by snapping end angle
            ang_a = math.atan2(mid[1] - a.center[1], mid[0] - a.center[0])
            ang_b = math.atan2(mid[1] - b.center[1], mid[0] - b.center[0])
            out[i] = ArcSeg(a.center, a.radius, a.start_angle, ang_a, a.ccw)
            out[j] = ArcSeg(b.center, b.radius, ang_b, b.end_angle, b.ccw)
    return out


def _symmetrize_half_chain(pts: np.ndarray, mirror_x: float) -> np.ndarray | None:
    """Extract the right-half ordered open chain (x >= mirror_x) of a closed symmetric contour,
    averaging each point with its reflected left-half twin so both sides are fit together.
    """
    P = np.asarray(pts, dtype=np.float64)
    n = len(P)
    # Find crossings from x < mirror_x to x >= mirror_x
    side = P[:, 0] >= mirror_x
    crossings = []
    for i in range(n):
        j = (i + 1) % n
        if side[i] != side[j]:
            dx = P[j, 0] - P[i, 0]
            t = (mirror_x - P[i, 0]) / dx if abs(dx) > 1e-12 else 0.5
            yc = P[i, 1] + t * (P[j, 1] - P[i, 1])
            crossings.append((i, j, side[j], yc))

    # Extract all contiguous right-side runs; pick the longest run spanning top-to-bottom
    enter_idxs = [c for c in crossings if c[2]]  # enters right half at j
    if not enter_idxs:
        return None
    best_chain = None
    for start_i, start_j, _, y_start in enter_idxs:
        run_pts = [[mirror_x, y_start]]
        idx = start_j
        steps = 0
        while side[idx] and steps < n:
            run_pts.append([float(P[idx, 0]), float(P[idx, 1])])
            idx = (idx + 1) % n
            steps += 1
        prev_idx = (idx - 1) % n
        dx = P[idx, 0] - P[prev_idx, 0]
        t = (mirror_x - P[prev_idx, 0]) / dx if abs(dx) > 1e-12 else 0.5
        y_end = P[prev_idx, 1] + t * (P[idx, 1] - P[prev_idx, 1])
        run_pts.append([mirror_x, float(y_end)])
        if best_chain is None or len(run_pts) > len(best_chain):
            best_chain = run_pts
    if best_chain is None or len(best_chain) < 6:
        return None
    R = np.asarray(best_chain, dtype=np.float64)

    # Average each interior right-half point with nearest reflected left-half point (joint bilateral fit!)
    L = P[~side]
    if len(L) >= 5:
        L_ref = L.copy()
        L_ref[:, 0] = 2.0 * mirror_x - L_ref[:, 0]
        min_d, nn = cKDTree(L_ref).query(R[1:-1])
        close = min_d <= 1.2
        R_avg = R.copy()
        R_avg[1:-1][close] = 0.5 * (R[1:-1][close] + L_ref[nn[close]])
        R_avg[0, 0] = mirror_x
        R_avg[-1, 0] = mirror_x
        return R_avg
    return R


def fit_line_arc_loop(
    pts: np.ndarray,
    *,
    line_tol: float = 0.16,
    arc_tol: float = 0.16,
    snap_ortho_deg: float = 4.0,
    corner_angle_deg: float = 25.0,
    min_arc_angle_deg: float = 16.0,
    min_seg_pts: int = 5,
    mirror_x: float | None = None,
) -> tuple[VectorLoop, dict]:
    """Fit a closed laser-cut contour with lines & circular arcs (optionally mirror-symmetric)."""
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 6:
        raise ValueError("Need at least 6 contour points to fit a vector loop")

    # Ensure consistent CCW orientation for fitting
    if polygon_signed_area(P) < 0:
        P = P[::-1].copy()

    def _fit_open_chain(chain: np.ndarray) -> list[LineSeg | ArcSeg]:
        corners = _detect_corners_open(chain, corner_angle_deg=corner_angle_deg)
        fitted: list[tuple[LineSeg | ArcSeg, np.ndarray]] = []
        for ci in range(len(corners) - 1):
            sub = chain[corners[ci] : corners[ci + 1] + 1]
            fitted.extend(
                _fit_chain_recursive(
                    sub,
                    line_tol=line_tol,
                    arc_tol=arc_tol,
                    snap_ortho_deg=snap_ortho_deg,
                    min_arc_angle_deg=min_arc_angle_deg,
                    min_seg_pts=min_seg_pts,
                )
            )
        merged = _merge_adjacent_primitives(
            fitted,
            line_tol=line_tol,
            arc_tol=arc_tol,
            snap_ortho_deg=snap_ortho_deg,
            min_arc_angle_deg=min_arc_angle_deg,
        )
        return _stitch_primitives([m[0] for m in merged], closed=False, max_snap=max(0.5, 3.0 * line_tol))

    sym_metrics = None
    if mirror_x is not None:
        sym_metrics = evaluate_mirror_symmetry(P, mirror_x=mirror_x)
        half = _symmetrize_half_chain(P, mirror_x=mirror_x)
        if half is not None and len(half) >= 6:
            r_prims = _fit_open_chain(half)
            # Snap first primitive start & last primitive end strictly onto x = mirror_x
            if r_prims:
                p_first = r_prims[0]
                if isinstance(p_first, LineSeg):
                    r_prims[0] = LineSeg((mirror_x, p_first.p0[1]), p_first.p1)
                else:
                    # Project onto x=mirror_x by keeping endpoint angle y-consistent if close
                    pass
                p_last = r_prims[-1]
                if isinstance(p_last, LineSeg):
                    r_prims[-1] = LineSeg(p_last.p0, (mirror_x, p_last.p1[1]))

            l_prims = [p.mirrored_x(mirror_x).reversed() for p in reversed(r_prims)]
            all_prims = _stitch_primitives(r_prims + l_prims, closed=True, max_snap=max(0.5, 3.0 * line_tol))
            vloop = VectorLoop(all_prims, closed=True)
            poly = vloop.to_polygon(ccw=True)
            metrics = evaluate_vector_fit(poly, P)
            metrics["mirror_symmetry"] = sym_metrics
            metrics["primitives"] = vloop.primitive_counts()
            return vloop, metrics

    # Non-mirrored closed loop: rotate start to sharpest detected corner so no primitive splits across wrap
    n = len(P)
    w = max(3, min(7, n // 12))
    best_i, best_turn = 0, -1.0
    for i in range(n):
        v1 = P[i] - P[(i - w) % n]
        v2 = P[(i + w) % n] - P[i]
        n1, n2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
        if n1 > 1e-9 and n2 > 1e-9:
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))))
            if ang > best_turn:
                best_turn, best_i = ang, i
    P_rot = np.vstack([np.roll(P, -best_i, axis=0), P[best_i : best_i + 1]])
    prims = _fit_open_chain(P_rot)
    prims = _stitch_primitives(prims, closed=True, max_snap=max(0.5, 3.0 * line_tol))
    vloop = VectorLoop(prims, closed=True)
    poly = vloop.to_polygon(ccw=True)
    metrics = evaluate_vector_fit(poly, P)
    metrics["primitives"] = vloop.primitive_counts()
    if sym_metrics is not None:
        metrics["mirror_symmetry"] = sym_metrics
    return vloop, metrics


# =====================================================================
# Exact Analytical Rectilinear Grid-Maze Regions (Zero Raster Wobble)
# =====================================================================

def fit_mirrored_stadium_pair(
    left_pts: np.ndarray,
    right_pts: np.ndarray,
    *,
    mirror_x: float = 0.0,
    snap_ortho_deg: float = 4.0,
) -> tuple[StadiumLoop, StadiumLoop, dict]:
    """Fit a mirror-symmetric pair of stadiums jointly to both left and right contour points."""
    L = np.asarray(left_pts, dtype=np.float64)
    R = np.asarray(right_pts, dtype=np.float64)
    L_ref = L.copy()
    L_ref[:, 0] = 2.0 * mirror_x - L_ref[:, 0]
    comb = np.vstack([R, L_ref]) if len(R) and len(L_ref) else (R if len(R) else L_ref)
    stad_r, m_r = fit_stadium(comb, snap_ortho_deg=snap_ortho_deg)
    stad_l = StadiumLoop(
        (2.0 * mirror_x - stad_r.p1[0], stad_r.p1[1]),
        (2.0 * mirror_x - stad_r.p0[0], stad_r.p0[1]),
        stad_r.radius,
    )
    ev_l = evaluate_vector_fit(stad_l.to_polygon(ccw=True), L) if len(L) else {"rms": 0.0, "max": 0.0, "ok": True}
    ev_r = evaluate_vector_fit(stad_r.to_polygon(ccw=True), R) if len(R) else {"rms": 0.0, "max": 0.0, "ok": True}
    sym = evaluate_mirror_symmetry(np.vstack([L, R]), mirror_x=mirror_x) if (len(L) and len(R)) else {"rms": 0.0, "ok": True}
    return stad_l, stad_r, {
        "combined_rms": m_r["rms"],
        "combined_max": m_r["max"],
        "left": ev_l,
        "right": ev_r,
        "mirror_symmetry": sym,
        "primitives_each": stad_r.primitive_counts(),
    }


def fit_mirrored_loop_pair(
    left_pts: np.ndarray,
    right_pts: np.ndarray,
    *,
    mirror_x: float = 0.0,
    line_tol: float = 0.16,
    arc_tol: float = 0.16,
    snap_ortho_deg: float = 4.0,
    corner_angle_deg: float = 25.0,
    min_arc_angle_deg: float = 16.0,
) -> tuple[VectorLoop, VectorLoop, dict]:
    """Fit a mirror-symmetric pair of closed hole loops jointly across `x = mirror_x`."""
    L = np.asarray(left_pts, dtype=np.float64)
    R = np.asarray(right_pts, dtype=np.float64)
    L_ref = L.copy()
    L_ref[:, 0] = 2.0 * mirror_x - L_ref[:, 0]
    if polygon_signed_area(R) < 0:
        R = R[::-1].copy()
    # Average each right-contour point with its nearest reflected left-contour twin
    min_d, nn = cKDTree(L_ref).query(R)
    close = min_d <= 1.2
    R_avg = R.copy()
    R_avg[close] = 0.5 * (R[close] + L_ref[nn[close]])
    vl_r, _ = fit_line_arc_loop(
        R_avg,
        line_tol=line_tol,
        arc_tol=arc_tol,
        snap_ortho_deg=snap_ortho_deg,
        corner_angle_deg=corner_angle_deg,
        min_arc_angle_deg=min_arc_angle_deg,
        mirror_x=None,
    )
    l_prims = [p.mirrored_x(mirror_x).reversed() for p in reversed(vl_r.primitives)]
    vl_l = VectorLoop(l_prims, closed=True)
    ev_l = evaluate_vector_fit(vl_l.to_polygon(ccw=True), L)
    ev_r = evaluate_vector_fit(vl_r.to_polygon(ccw=True), R)
    sym = evaluate_mirror_symmetry(np.vstack([L, R]), mirror_x=mirror_x)
    return vl_l, vl_r, {
        "left": ev_l,
        "right": ev_r,
        "mirror_symmetry": sym,
        "primitives_each": vl_r.primitive_counts(),
    }


def _trace_rectilinear_loops(grid: np.ndarray, X: np.ndarray, Y: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Trace exact directed boundary loops of a boolean rectilinear grid `grid[r, c]`
    where cell `(r, c)` spans `[X[c], X[c+1]] x [Y[r+1], Y[r]]` (`Y` descending, `X` ascending).

    Returns `(ccw_loops, cw_loops)` with collinear consecutive vertices strictly merged.
    When `grid` marks OPEN channels (`True` = channel, `False` = wood):
      - `ccw_loops` are outer boundaries of open channel components (so reversing to CW gives holes in wood!)
      - `cw_loops` are inner boundaries around disconnected solid wood islands (so reversing to CCW gives solid islands!)
    """
    H, W = grid.shape
    # Collect directed half-edges keeping True cells on the LEFT (standard CCW around True regions).
    # Grid vertex (vr, vc) has coordinates (X[vc], Y[vr]) with vr in 0..H, vc in 0..W.
    # Cell (r, c) has corners: TL=(r, c), BL=(r+1, c), BR=(r+1, c+1), TR=(r, c+1).
    # In math XY (X right, Y up), CCW around cell (r, c) is:
    #   TL -> BL (down), BL -> BR (right), BR -> TR (up), TR -> TL (left)
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def add_edge(a: tuple[int, int], b: tuple[int, int]) -> None:
        adj.setdefault(a, []).append(b)

    for r in range(H):
        for c in range(W):
            if not grid[r, c]:
                continue
            if c == 0 or not grid[r, c - 1]:
                add_edge((r, c), (r + 1, c))          # left edge: down
            if r == H - 1 or not grid[r + 1, c]:
                add_edge((r + 1, c), (r + 1, c + 1))  # bottom edge: right
            if c == W - 1 or not grid[r, c + 1]:
                add_edge((r + 1, c + 1), (r, c + 1))  # right edge: up
            if r == 0 or not grid[r - 1, c]:
                add_edge((r, c + 1), (r, c))          # top edge: left

    # Trace closed loops; at any 4-way kissing vertex, pick right-most turn so polygons never self-cross
    used: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_loops: list[list[tuple[int, int]]] = []

    def dir_vec(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        # Math XY direction (dx, dy) where Y decreases with r
        return (b[1] - a[1], -(b[0] - a[0]))

    for u, nbrs in adj.items():
        for v in nbrs:
            if (u, v) in used:
                continue
            loop = [u]
            cur_u, cur_v = u, v
            while True:
                used.add((cur_u, cur_v))
                if cur_v == u:
                    break
                loop.append(cur_v)
                cands = [w for w in adj.get(cur_v, ()) if (cur_v, w) not in used]
                if not cands:
                    break
                if len(cands) == 1:
                    nxt = cands[0]
                else:
                    # Prefer sharpest right turn (keeps True on left, splits kissing corners cleanly)
                    dx, dy = dir_vec(cur_u, cur_v)
                    def _turn_key(w: tuple[int, int]) -> int:
                        nx, ny = dir_vec(cur_v, w)
                        cross = dx * ny - dy * nx
                        dot = dx * nx + dy * ny
                        if cross < 0:
                            return 0  # right turn
                        if dot > 0:
                            return 1  # straight
                        return 2      # left turn
                    nxt = min(cands, key=_turn_key)
                cur_u, cur_v = cur_v, nxt
            if len(loop) >= 4:
                raw_loops.append(loop)

    ccw_loops: list[np.ndarray] = []
    cw_loops: list[np.ndarray] = []
    for lp in raw_loops:
        pts = np.array([[float(X[vc]), float(Y[vr])] for vr, vc in lp], dtype=np.float64)
        # Merge collinear consecutive vertices strictly
        simp = []
        m = len(pts)
        for i in range(m):
            p0 = pts[(i - 1) % m]
            p1 = pts[i]
            p2 = pts[(i + 1) % m]
            if abs((p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])) > 1e-12:
                simp.append(p1)
        poly = np.asarray(simp, dtype=np.float64)
        if len(poly) < 3:
            continue
        if polygon_signed_area(poly) > 0:
            ccw_loops.append(poly)
        else:
            cw_loops.append(poly)
    return ccw_loops, cw_loops


def maze_regions_from_grid_json(
    grid_doc: Mapping,
    outer_polygon_mm: np.ndarray,
    *,
    scale_to_m: float = 1e-3,
) -> tuple[list[tuple[np.ndarray, list[np.ndarray]]], dict]:
    """Build exact analytical laser-cut ply regions `[(outer, holes), (island, []), ...]`
    directly from a fitted `maze_*_grid.json` (zero raster wobble!).

    Every channel wall lies on the exact analytical grid coordinates derived from
    `(origin_x_mm, origin_y_mm, pitch_x_mm, pitch_y_mm, channel_width_x_mm, channel_width_y_mm)`.
    """
    geom = grid_doc["geometry"]
    n_rows = int(geom["n_rows"])
    n_cols = int(geom["n_cols"])
    ox = float(geom["origin_x_mm"])
    oy = float(geom["origin_y_mm"])
    px = float(geom["pitch_x_mm"])
    py = float(geom["pitch_y_mm"])
    cwx = float(geom["channel_width_x_mm"])
    cwy = float(geom["channel_width_y_mm"])
    hwx, hwy = 0.5 * cwx, 0.5 * cwy

    # Exact ascending X edges (2*n_cols) and descending Y edges (2*n_rows)
    X = np.empty(2 * n_cols, dtype=np.float64)
    for c in range(n_cols):
        cx = ox + c * px
        X[2 * c] = cx - hwx
        X[2 * c + 1] = cx + hwx

    Y = np.empty(2 * n_rows, dtype=np.float64)
    for r in range(n_rows):
        cy = oy - r * py
        Y[2 * r] = cy + hwy
        Y[2 * r + 1] = cy - hwy

    # Boolean open-channel sub-grid of size (2*n_rows - 1, 2*n_cols - 1)
    open_grid = np.zeros((2 * n_rows - 1, 2 * n_cols - 1), dtype=bool)
    for cell in grid_doc["cells"]:
        if cell["state"] == "channel":
            open_grid[2 * int(cell["r"]), 2 * int(cell["c"])] = True
    for e in grid_doc["h_edges"]:
        if e["state"] == "channel":
            open_grid[2 * int(e["r"]), 2 * int(e["c"]) + 1] = True
    for e in grid_doc["v_edges"]:
        if e["state"] == "channel":
            open_grid[2 * int(e["r"]) + 1, 2 * int(e["c"])] = True

    ccw_chan, cw_islands = _trace_rectilinear_loops(open_grid, X, Y)

    outer = np.asarray(outer_polygon_mm, dtype=np.float64)
    if polygon_signed_area(outer) < 0:
        outer = outer[::-1].copy()

    # Channel outer loops become CW holes inside outer_polygon; channel inner loops become CCW solid wood islands
    holes_cw = [lp[::-1].copy() * scale_to_m for lp in ccw_chan]
    islands_ccw = [lp[::-1].copy() * scale_to_m for lp in cw_islands]

    regions: list[tuple[np.ndarray, list[np.ndarray]]] = [(outer * scale_to_m, holes_cw)]
    for isl in islands_ccw:
        regions.append((isl, []))

    n_channel_segs = sum(len(lp) for lp in ccw_chan) + sum(len(lp) for lp in cw_islands)
    stats = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "channel_holes": len(holes_cw),
        "wood_islands": len(islands_ccw),
        "rectilinear_edges": int(n_channel_segs),
        "bounds_maze_mm": [float(X[0]), float(X[-1]), float(Y[-1]), float(Y[0])],
    }
    return regions, stats
