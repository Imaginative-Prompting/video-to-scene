"""2D free-space channel representations (rasters and polygons) with exact radius erosion."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class ChannelQuery:
    allowed: bool
    clearance: float
    reason: str  # "ok" | "wall" | "out_of_bounds" | "unseen"
    in_unseen: bool = False


class Channel2D:
    """Base interface for 2D channels defined in a host body's local frame."""

    id: str
    wall_name: str
    min_feature_size: float

    def query(self, u: float, v: float, radius: float = 0.0, tol: float = 1e-9) -> ChannelQuery:
        raise NotImplementedError


class RasterChannel(Channel2D):
    """2D raster channel mask with exact sub-pixel Euclidean distance transform erosion.

    Mask values:
      0 = wall
      1 = free channel
      2 = unseen (treated as wall or free per `treat_unseen`; always flagged in `in_unseen`)

    Coordinate mapping:
      pixel center (ix, iy) lies at:
        u = origin[0] + (ix + 0.5) * pixel_size
        v = origin[1] + (iy + 0.5) * pixel_size  (when v_down=False)
        v = origin[1] + (H - 1 - iy + 0.5) * pixel_size  (when v_down=True, image top-down)
    """

    def __init__(
        self,
        id: str,
        mask: np.ndarray,
        origin: Sequence[float] = (0.0, 0.0),
        pixel_size: float = 1.0,
        *,
        wall_name: str | None = None,
        treat_unseen: str = "wall",
        v_down: bool = False,
    ) -> None:
        if mask.ndim != 2:
            raise ValueError(f"RasterChannel {id}: mask must be 2D, got shape {mask.shape}")
        if pixel_size <= 0:
            raise ValueError(f"RasterChannel {id}: pixel_size must be > 0")
        if treat_unseen not in ("wall", "free"):
            raise ValueError(f"RasterChannel {id}: treat_unseen must be 'wall' or 'free'")

        self.id = str(id)
        self.wall_name = wall_name or f"{self.id}_wall"
        self.mask = np.asarray(mask, dtype=np.uint8)
        self.height, self.width = self.mask.shape
        self.origin_u = float(origin[0])
        self.origin_v = float(origin[1])
        self.pixel_size = float(pixel_size)
        self.min_feature_size = self.pixel_size
        self.treat_unseen = treat_unseen
        self.v_down = bool(v_down)

        free = (self.mask == 1) | ((self.mask == 2) & (treat_unseen == "free"))
        self.unseen_mask = self.mask == 2

        # Pad free mask with a 1-pixel wall border so distance to raster boundary is captured.
        padded_free = np.pad(free, 1, mode="constant", constant_values=False)
        dist_in = distance_transform_edt(padded_free)[1:-1, 1:-1] * self.pixel_size
        dist_out = distance_transform_edt(~free) * self.pixel_size

        # Subtract 0.5 * pixel_size so sdf == 0 lies exactly on pixel boundaries.
        half = 0.5 * self.pixel_size
        self.sdf = np.where(free, dist_in - half, -(dist_out - half)).astype(np.float64)

        self.u_min = self.origin_u
        self.u_max = self.origin_u + self.width * self.pixel_size
        self.v_min = self.origin_v
        self.v_max = self.origin_v + self.height * self.pixel_size

    def _to_pixel_coords(self, u: float, v: float) -> tuple[float, float]:
        fx = (u - self.origin_u) / self.pixel_size - 0.5
        if self.v_down:
            fy = (self.v_max - v) / self.pixel_size - 0.5
        else:
            fy = (v - self.origin_v) / self.pixel_size - 0.5
        return fx, fy

    def query(self, u: float, v: float, radius: float = 0.0, tol: float = 1e-9) -> ChannelQuery:
        # Out-of-bounds check (including follower radius clearance to raster outer boundary)
        dx_out = max(self.u_min - u, u - self.u_max, 0.0)
        dy_out = max(self.v_min - v, v - self.v_max, 0.0)
        if dx_out > 0.0 or dy_out > 0.0:
            dist_out = math.hypot(dx_out, dy_out)
            return ChannelQuery(False, -dist_out - radius, "out_of_bounds", False)

        fx, fy = self._to_pixel_coords(u, v)
        # Nearest pixel for unseen reporting
        nx = min(max(int(round(fx)), 0), self.width - 1)
        ny = min(max(int(round(fy)), 0), self.height - 1)
        in_unseen = bool(self.unseen_mask[ny, nx])

        # Bilinear interpolation of sub-pixel SDF (clamped at outer pixel centers)
        cx = min(max(fx, 0.0), self.width - 1.0)
        cy = min(max(fy, 0.0), self.height - 1.0)
        x0 = int(math.floor(cx))
        y0 = int(math.floor(cy))
        x1 = min(x0 + 1, self.width - 1)
        y1 = min(y0 + 1, self.height - 1)
        tx = cx - x0
        ty = cy - y0

        s00 = self.sdf[y0, x0]
        s10 = self.sdf[y0, x1]
        s01 = self.sdf[y1, x0]
        s11 = self.sdf[y1, x1]
        sdf_val = (1.0 - ty) * ((1.0 - tx) * s00 + tx * s10) + ty * ((1.0 - tx) * s01 + tx * s11)

        # Also enforce exact distance to raster outer border (in case fx/fy is in outer half-pixel)
        border_dist = min(u - self.u_min, self.u_max - u, v - self.v_min, self.v_max - v)
        if sdf_val > border_dist:
            sdf_val = border_dist

        clearance = float(sdf_val - radius)
        if clearance >= -tol:
            return ChannelQuery(True, clearance, "ok", in_unseen)
        reason = "unseen" if (in_unseen and self.treat_unseen == "wall" and self.mask[ny, nx] == 2) else "wall"
        return ChannelQuery(False, clearance, reason, in_unseen)


def _point_in_polygon(u: float, v: float, poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test for a simple polygon of shape (N, 2)."""
    x = poly[:, 0]
    y = poly[:, 1]
    x2 = np.roll(x, -1)
    y2 = np.roll(y, -1)
    cond = (y > v) != (y2 > v)
    if not np.any(cond):
        return False
    x_int = x[cond] + (v - y[cond]) * (x2[cond] - x[cond]) / (y2[cond] - y[cond])
    return bool(np.count_nonzero(u < x_int) & 1)


def _min_dist_to_segments(u: float, v: float, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
    """Minimum Euclidean distance from point (u, v) to segments seg_a -> seg_b."""
    if len(seg_a) == 0:
        return float("inf")
    ab = seg_b - seg_a
    ab_len2 = np.sum(ab * ab, axis=1)
    ap_x = u - seg_a[:, 0]
    ap_y = v - seg_a[:, 1]
    dot = ap_x * ab[:, 0] + ap_y * ab[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ab_len2 > 1e-18, dot / ab_len2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    dx = ap_x - t * ab[:, 0]
    dy = ap_y - t * ab[:, 1]
    return float(math.sqrt(float(np.min(dx * dx + dy * dy))))


def _segment_intersection_t(a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray) -> float | None:
    """Return parameter t in (0, 1) where segment a1->b1 crosses segment a2->b2, or None."""
    d1 = b1 - a1
    d2 = b2 - a2
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-12:
        return None
    diff = a2 - a1
    t = (diff[0] * d2[1] - diff[1] * d2[0]) / cross
    s = (diff[0] * d1[1] - diff[1] * d1[0]) / cross
    if 1e-9 < t < 1.0 - 1e-9 and -1e-9 <= s <= 1.0 + 1e-9:
        return float(t)
    return None


def _strictly_inside(u: float, v: float, poly: np.ndarray, eps: float = 1e-8) -> bool:
    if not _point_in_polygon(u, v, poly):
        return False
    seg_a = poly
    seg_b = np.roll(poly, -1, axis=0)
    return _min_dist_to_segments(u, v, seg_a, seg_b) > eps


def _extract_union_boundary(
    free_polys: list[np.ndarray],
    obstacle_polys: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact boundary segments of (Union(free_polys) \\ Union(obstacle_polys)).

    Splits every polygon edge at all pairwise intersections and discards any sub-segment
    whose midpoint lies strictly inside the free union (for free edges) or strictly outside
    the free union / strictly inside another obstacle (for obstacle edges).
    """
    all_polys = [(p, True) for p in free_polys] + [(p, False) for p in obstacle_polys]
    all_edges: list[tuple[np.ndarray, np.ndarray, int, bool]] = []
    for pidx, (poly, is_free) in enumerate(all_polys):
        n = len(poly)
        for i in range(n):
            all_edges.append((poly[i], poly[(i + 1) % n], pidx, is_free))

    kept_a: list[np.ndarray] = []
    kept_b: list[np.ndarray] = []

    for ei, (a1, b1, pidx, is_free) in enumerate(all_edges):
        ts = [0.0, 1.0]
        d1 = b1 - a1
        len1_sq = float(d1[0] * d1[0] + d1[1] * d1[1])
        if len1_sq < 1e-18:
            continue
        for ej, (a2, b2, pidx2, _) in enumerate(all_edges):
            if pidx == pidx2:
                continue
            t = _segment_intersection_t(a1, b1, a2, b2)
            if t is not None:
                ts.append(t)
            else:
                # Also split at collinear endpoints lying strictly on segment a1->b1
                for pt in (a2, b2):
                    ap = pt - a1
                    perp = abs(ap[0] * d1[1] - ap[1] * d1[0])
                    if perp < 1e-9 * math.sqrt(len1_sq):
                        proj = float((ap[0] * d1[0] + ap[1] * d1[1]) / len1_sq)
                        if 1e-9 < proj < 1.0 - 1e-9:
                            ts.append(proj)
        ts.sort()
        for k in range(len(ts) - 1):
            t0, t1 = ts[k], ts[k + 1]
            if t1 - t0 < 1e-9:
                continue
            p0 = a1 + t0 * d1
            p1 = a1 + t1 * d1
            mid = 0.5 * (p0 + p1)
            mu, mv = float(mid[0]), float(mid[1])

            if is_free:
                # Discard if midpoint is strictly inside ANY other free polygon or ANY obstacle
                covered = False
                for j, fp in enumerate(free_polys):
                    if j != pidx and _strictly_inside(mu, mv, fp):
                        covered = True
                        break
                if not covered:
                    for op in obstacle_polys:
                        if _strictly_inside(mu, mv, op):
                            covered = True
                            break
                if not covered:
                    kept_a.append(p0)
                    kept_b.append(p1)
            else:
                # Obstacle edge: keep only if midpoint is inside the free union and not strictly inside another obstacle
                in_free = any(_point_in_polygon(mu, mv, fp) for fp in free_polys)
                if not in_free:
                    continue
                obs_idx = pidx - len(free_polys)
                hidden = False
                for j, op in enumerate(obstacle_polys):
                    if j != obs_idx and _strictly_inside(mu, mv, op):
                        hidden = True
                        break
                if not hidden:
                    kept_a.append(p0)
                    kept_b.append(p1)

    if not kept_a:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    return np.asarray(kept_a, dtype=np.float64), np.asarray(kept_b, dtype=np.float64)


class PolygonChannel(Channel2D):
    """Exact 2D polygon channel: union of `free_polygons` minus optional `obstacle_polygons`.

    Supports overlapping corridor rectangles/polygons seamlessly via exact boundary extraction,
    and evaluates exact Euclidean signed distance eroded by follower radius.
    """

    def __init__(
        self,
        id: str,
        free_polygons: Sequence[Sequence[Sequence[float]]],
        obstacle_polygons: Sequence[Sequence[Sequence[float]]] = (),
        *,
        wall_name: str | None = None,
        min_feature_size: float | None = None,
    ) -> None:
        self.id = str(id)
        self.wall_name = wall_name or f"{self.id}_wall"
        self.free_polys = [np.asarray(p, dtype=np.float64) for p in free_polygons]
        self.obstacle_polys = [np.asarray(p, dtype=np.float64) for p in obstacle_polygons]
        if not self.free_polys:
            raise ValueError(f"PolygonChannel {id}: requires at least one free polygon")
        for p in self.free_polys + self.obstacle_polys:
            if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 3:
                raise ValueError(f"PolygonChannel {id}: each polygon must have shape (N>=3, 2)")

        self.seg_a, self.seg_b = _extract_union_boundary(self.free_polys, self.obstacle_polys)
        all_pts = np.vstack(self.free_polys)
        self.u_min = float(np.min(all_pts[:, 0]))
        self.u_max = float(np.max(all_pts[:, 0]))
        self.v_min = float(np.min(all_pts[:, 1]))
        self.v_max = float(np.max(all_pts[:, 1]))

        if min_feature_size is not None:
            self.min_feature_size = float(min_feature_size)
        else:
            # Conservative default based on shortest boundary edge
            if len(self.seg_a) > 0:
                lens = np.linalg.norm(self.seg_b - self.seg_a, axis=1)
                self.min_feature_size = max(float(np.min(lens)) * 0.25, 1e-4)
            else:
                self.min_feature_size = 1e-3

    @classmethod
    def from_rects(
        cls,
        id: str,
        rects: Sequence[tuple[float, float, float, float]],
        obstacle_rects: Sequence[tuple[float, float, float, float]] = (),
        **kwargs,
    ) -> "PolygonChannel":
        """Build a channel from axis-aligned rectangles `(u0, v0, u1, v1)`."""
        to_poly = lambda r: [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]
        return cls(
            id=id,
            free_polygons=[to_poly(r) for r in rects],
            obstacle_polygons=[to_poly(r) for r in obstacle_rects],
            **kwargs,
        )

    def query(self, u: float, v: float, radius: float = 0.0, tol: float = 1e-9) -> ChannelQuery:
        # Fast bounding box reject
        if u < self.u_min - tol or u > self.u_max + tol or v < self.v_min - tol or v > self.v_max + tol:
            dist = _min_dist_to_segments(u, v, self.seg_a, self.seg_b)
            return ChannelQuery(False, -dist - radius, "wall", False)

        in_free = any(_point_in_polygon(u, v, fp) for fp in self.free_polys)
        in_obs = any(_point_in_polygon(u, v, op) for op in self.obstacle_polys) if in_free else False
        dist = _min_dist_to_segments(u, v, self.seg_a, self.seg_b)

        # Points directly on the boundary have dist == 0
        inside = (in_free and not in_obs)
        sdf = dist if inside else -dist
        clearance = sdf - radius
        if clearance >= -tol:
            return ChannelQuery(True, clearance, "ok", False)
        return ChannelQuery(False, clearance, "wall", False)
