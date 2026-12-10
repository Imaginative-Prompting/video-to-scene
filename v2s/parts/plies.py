"""Laser-cut & flat parts from measured outlines (rasters or polygons with holes),
layered ply stacks exported to glTF (`scene.glb`) with `part:`/`joint:` nodes and provenance,
and collision-checked exploded-view keyframed tracks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import trimesh

from .library import _place, basis, lathe
from .model import Model, Z_UP_TO_Y_UP, to_gltf


# =====================================================================
# 2D polygon geometry & exact polygon-with-holes ear-clipping
# =====================================================================

def polygon_signed_area(pts: np.ndarray) -> float:
    """Signed area of a 2D closed polygon (> 0 for CCW, < 0 for CW)."""
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 3:
        return 0.0
    return float(0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def _point_in_poly_2d(x: float, y: float, poly: np.ndarray) -> bool:
    px = poly[:, 0]
    py = poly[:, 1]
    px2 = np.roll(px, -1)
    py2 = np.roll(py, -1)
    cond = (py > y) != (py2 > y)
    if not np.any(cond):
        return False
    x_int = px[cond] + (y - py[cond]) * (px2[cond] - px[cond]) / (py2[cond] - py[cond])
    return bool(np.count_nonzero(x < x_int) & 1)


def _clean_loop(pts: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Remove consecutive duplicate vertices and closing duplicate from a 2D loop."""
    P = np.asarray(pts, dtype=np.float64)
    if len(P) == 0:
        return P.reshape(0, 2)
    keep = [P[0]]
    for i in range(1, len(P)):
        if math.hypot(P[i, 0] - keep[-1][0], P[i, 1] - keep[-1][1]) > eps:
            keep.append(P[i])
    while len(keep) > 1 and math.hypot(keep[-1][0] - keep[0][0], keep[-1][1] - keep[0][1]) <= eps:
        keep.pop()
    return np.asarray(keep, dtype=np.float64)


def _bridge_hole_into_outer(
    outer_idx: list[int],
    hole_idx: list[int],
    V: np.ndarray,
) -> list[int]:
    """Eberly (2002) mutually-visible bridge splicing a CW hole loop into a CCW outer loop."""
    # 1. Rightmost vertex M of hole
    m_pos = max(range(len(hole_idx)), key=lambda k: (V[hole_idx[k], 0], -V[hole_idx[k], 1]))
    m_v = hole_idx[m_pos]
    mx, my = float(V[m_v, 0]), float(V[m_v, 1])

    # 2. Cast horizontal ray +X from M against all edges of outer_idx
    n_out = len(outer_idx)
    best_x = float("inf")
    best_edge = -1
    hit_vertex_pos = -1

    for k in range(n_out):
        a = outer_idx[k]
        b = outer_idx[(k + 1) % n_out]
        ax, ay = float(V[a, 0]), float(V[a, 1])
        bx, by = float(V[b, 0]), float(V[b, 1])

        # Exact hit on vertex a with ax >= mx
        if abs(ay - my) < 1e-12 and ax >= mx - 1e-12:
            if ax < best_x:
                best_x = ax
                best_edge = k
                hit_vertex_pos = k
            continue

        # Strictly straddling edge (one endpoint above, one below/on)
        if (ay <= my < by) or (by <= my < ay):
            # Only consider edges where interior is to the left (going up crosses from inside to outside)
            t = (my - ay) / (by - ay)
            ix = ax + t * (bx - ax)
            if ix >= mx - 1e-12 and ix < best_x:
                best_x = ix
                best_edge = k
                hit_vertex_pos = -1

    if best_edge < 0:
        raise ValueError("Hole does not lie inside outer polygon (no +X ray intersection)")

    if hit_vertex_pos >= 0:
        p_pos = hit_vertex_pos
    else:
        k0 = best_edge
        k1 = (best_edge + 1) % n_out
        x0, x1 = float(V[outer_idx[k0], 0]), float(V[outer_idx[k1], 0])
        if abs(x0 - x1) < 1e-12:
            # Vertical edge: pick endpoint closer in Y to avoid sweeping past vertically stacked holes
            p_pos = k0 if abs(float(V[outer_idx[k0], 1]) - my) <= abs(float(V[outer_idx[k1], 1]) - my) else k1
        else:
            p_pos = k0 if x0 > x1 else k1
        px, py = float(V[outer_idx[p_pos], 0]), float(V[outer_idx[p_pos], 1])
        ix, iy = best_x, my

        # Check all reflex vertices of outer loop strictly inside triangle (M, I, P)
        # Triangle orientation
        tri_area = (ix - mx) * (py - my) - (iy - my) * (px - mx)
        if abs(tri_area) > 1e-15:
            best_ang = float("inf")
            best_dist2 = float("inf")
            cand_pos = -1
            for k in range(n_out):
                vk = outer_idx[k]
                if vk == outer_idx[p_pos] or vk == m_v:
                    continue
                rx, ry = float(V[vk, 0]), float(V[vk, 1])
                if rx < mx - 1e-12:
                    continue
                # Check if reflex vertex in CCW outer loop: cross(prev->cur, cur->next) < 0
                prev_v = outer_idx[k - 1]
                next_v = outer_idx[(k + 1) % n_out]
                c_ref = (rx - V[prev_v, 0]) * (V[next_v, 1] - ry) - (ry - V[prev_v, 1]) * (V[next_v, 0] - rx)
                if c_ref > 1e-12:
                    continue  # strictly convex -> cannot block visibility

                # Point-in-triangle (M, I, P)
                s1 = (ix - mx) * (ry - my) - (iy - my) * (rx - mx)
                s2 = (px - ix) * (ry - iy) - (py - iy) * (rx - ix)
                s3 = (mx - px) * (ry - py) - (my - py) * (rx - px)
                if tri_area > 0:
                    in_tri = s1 >= -1e-12 and s2 >= -1e-12 and s3 >= -1e-12
                else:
                    in_tri = s1 <= 1e-12 and s2 <= 1e-12 and s3 <= 1e-12
                if not in_tri:
                    continue
                dx = rx - mx
                dy = ry - my
                dist2 = dx * dx + dy * dy
                ang = abs(math.atan2(dy, dx))
                if ang < best_ang - 1e-12 or (abs(ang - best_ang) <= 1e-12 and dist2 < best_dist2):
                    best_ang = ang
                    best_dist2 = dist2
                    cand_pos = k
            if cand_pos >= 0:
                p_pos = cand_pos

    # Splice hole (starting at m_pos) into outer at p_pos via bridge P -> M -> ... -> M -> P
    hole_rot = hole_idx[m_pos:] + hole_idx[:m_pos]
    return outer_idx[: p_pos + 1] + hole_rot + [m_v, outer_idx[p_pos]] + outer_idx[p_pos + 1 :]


def triangulate_polygon_with_holes(
    outer: np.ndarray,
    holes: Sequence[np.ndarray] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D triangulation of a CCW outer polygon with zero or more CW holes.

    Returns `(V2, tris)` where `V2` has shape `(N, 2)` (unique vertices: outer followed by holes,
    outer CCW, each hole CW) and `tris` has shape `(T, 3)` of CCW triangle indices into `V2`.
    """
    out_clean = _clean_loop(outer)
    if len(out_clean) < 3:
        raise ValueError("Outer polygon requires at least 3 vertices")
    if polygon_signed_area(out_clean) < 0:
        out_clean = out_clean[::-1].copy()

    hole_loops: list[np.ndarray] = []
    for h in holes:
        hc = _clean_loop(h)
        if len(hc) < 3:
            continue
        if polygon_signed_area(hc) > 0:
            hc = hc[::-1].copy()
        hole_loops.append(hc)

    # Concatenate all unique vertices: outer first, then holes
    all_loops = [out_clean] + hole_loops
    V = np.vstack(all_loops)
    offsets = []
    off = 0
    for lp in all_loops:
        offsets.append(off)
        off += len(lp)

    merged: list[int] = list(range(0, len(out_clean)))

    # Sort holes by descending max X so each bridge only touches already-merged exterior
    hole_order = sorted(
        range(len(hole_loops)),
        key=lambda hi: float(np.max(hole_loops[hi][:, 0])),
        reverse=True,
    )
    for hi in hole_order:
        h_off = offsets[hi + 1]
        h_idx = list(range(h_off, h_off + len(hole_loops[hi])))
        merged = _bridge_hole_into_outer(merged, h_idx, V)

    # Ear-clipping on `merged` (indices into V; bridges create repeated vertex indices)
    tris: list[list[int]] = []

    def pt_in_tri(px: float, py: float, ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
        d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
        d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
        d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
        return (d1 >= -1e-12) and (d2 >= -1e-12) and (d3 >= -1e-12)

    idx = list(merged)
    # Remove immediate fold-backs (i0 == i2) and collinear zero-area spikes if any
    max_steps = 4 * len(idx) * len(idx) + 100
    steps = 0

    while len(idx) > 3 and steps < max_steps:
        steps += 1
        # Strip any zero-length / fold-back duplicates first
        stripped = False
        n = len(idx)
        for k in range(n):
            if idx[k] == idx[(k + 1) % n]:
                idx.pop(k)
                stripped = True
                break
            if idx[k - 1] == idx[(k + 1) % n]:
                idx.pop(k)
                stripped = True
                break
        if stripped:
            continue

        ear_found = False
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            ax, ay = float(V[i0, 0]), float(V[i0, 1])
            bx, by = float(V[i1, 0]), float(V[i1, 1])
            cx, cy = float(V[i2, 0]), float(V[i2, 1])
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if cross <= 1e-14:
                continue  # reflex or collinear

            # Check no other distinct vertex lies inside/on triangle (a, b, c)
            blocked = False
            for j in idx:
                if j == i0 or j == i1 or j == i2:
                    continue
                px, py = float(V[j, 0]), float(V[j, 1])
                if (abs(px - ax) < 1e-12 and abs(py - ay) < 1e-12) or \
                   (abs(px - bx) < 1e-12 and abs(py - by) < 1e-12) or \
                   (abs(px - cx) < 1e-12 and abs(py - cy) < 1e-12):
                    continue
                if pt_in_tri(px, py, ax, ay, bx, by, cx, cy):
                    blocked = True
                    break
            if blocked:
                continue

            tris.append([i0, i1, i2])
            idx.pop(k)
            ear_found = True
            break

        if not ear_found:
            # Relax collinear tolerance slightly to clear degenerate collinear ear along bridges
            cleared = False
            for k in range(len(idx)):
                i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
                ax, ay = float(V[i0, 0]), float(V[i0, 1])
                bx, by = float(V[i1, 0]), float(V[i1, 1])
                cx, cy = float(V[i2, 0]), float(V[i2, 1])
                cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                if abs(cross) <= 1e-10:
                    idx.pop(k)
                    cleared = True
                    break
            if not cleared:
                raise ValueError("Failed to triangulate polygon with holes (self-intersection or degenerate boundary)")

    if len(idx) == 3:
        i0, i1, i2 = idx
        if i0 != i1 and i1 != i2 and i2 != i0:
            cross = (V[i1, 0] - V[i0, 0]) * (V[i2, 1] - V[i0, 1]) - (V[i1, 1] - V[i0, 1]) * (V[i2, 0] - V[i0, 0])
            if cross > 1e-15:
                tris.append([i0, i1, i2])

    return V, np.asarray(tris, dtype=np.int64)


# =====================================================================
# Sub-pixel Marching Squares contour extraction & simplification
# =====================================================================

def _rdp_open(pts: np.ndarray, tol: float) -> list[np.ndarray]:
    """Ramer-Douglas-Peucker simplification on an open polyline."""
    if len(pts) <= 2:
        return [pts[0], pts[-1]] if len(pts) == 2 else [pts[0]]
    a, b = pts[0], pts[-1]
    ab = b - a
    ab_len = float(np.linalg.norm(ab))
    if ab_len < 1e-15:
        dists = np.linalg.norm(pts[1:-1] - a, axis=1)
    else:
        rel = pts[1:-1] - a
        dists = np.abs(rel[:, 0] * ab[1] - rel[:, 1] * ab[0]) / ab_len
    k = int(np.argmax(dists))
    if float(dists[k]) > tol:
        left = _rdp_open(pts[: k + 2], tol)
        right = _rdp_open(pts[k + 1 :], tol)
        return left[:-1] + right
    return [a, b]


def simplify_closed_polygon(pts: np.ndarray, tol: float) -> np.ndarray:
    """Simplify a closed 2D polygon within Euclidean tolerance `tol`, preserving sharp corners."""
    P = _clean_loop(pts)
    n = len(P)
    if n <= 3 or tol <= 0:
        return P

    # First remove strictly collinear interior vertices
    non_col = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        ab = b - a
        bc = c - b
        la = float(np.linalg.norm(ab))
        lb = float(np.linalg.norm(bc))
        if la < 1e-15 or lb < 1e-15:
            continue
        cross = abs(ab[0] * bc[1] - ab[1] * bc[0]) / (la * lb)
        dot = (ab[0] * bc[0] + ab[1] * bc[1]) / (la * lb)
        if cross > 1e-9 or dot < 0:
            non_col.append(b)
    if len(non_col) < 3:
        return P
    P = np.asarray(non_col, dtype=np.float64)
    n = len(P)
    if n <= 3:
        return P

    # Anchor RDP split at the two sharpest / farthest corners so straight edges never break
    i0 = int(np.argmin(P[:, 0] + 1e-6 * P[:, 1]))
    d_from_i0 = np.sum((P - P[i0]) ** 2, axis=1)
    i1 = int(np.argmax(d_from_i0))
    if i0 > i1:
        i0, i1 = i1, i0

    arc1 = P[i0 : i1 + 1]
    arc2 = np.vstack([P[i1:], P[: i0 + 1]])
    s1 = _rdp_open(arc1, tol)
    s2 = _rdp_open(arc2, tol)
    out = np.asarray(s1[:-1] + s2[:-1], dtype=np.float64)
    return _clean_loop(out)


def _snap_binary_90deg_corners(pts: np.ndarray, pixel_size: float) -> np.ndarray:
    """Restore exact sharp 90-degree corners where marching squares chamfers a binary
    horizontal-vertical corner by a single 0.5*pixel_size diagonal step.

    Only snaps isolated 45-degree chamfer segments (|dx| ~ 0.5p, |dy| ~ 0.5p) flanked on
    BOTH sides by straight axis-aligned runs of length >= 1.5*p, so curved arcs stay smooth.
    """
    P = _clean_loop(pts)
    n = len(P)
    if n < 6:
        return P

    # First merge consecutive strictly horizontal or strictly vertical micro-segments into maximal runs
    # so we can measure the true length of each flanking straight wall!
    merged: list[np.ndarray] = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        ab = b - a
        bc = c - b
        la = math.hypot(ab[0], ab[1])
        lb = math.hypot(bc[0], bc[1])
        if la < 1e-15 or lb < 1e-15:
            continue
        if abs(ab[0] * bc[1] - ab[1] * bc[0]) <= 1e-10 * la * lb and (ab[0] * bc[0] + ab[1] * bc[1]) > 0:
            continue
        merged.append(b)
    if len(merged) < 4:
        return P
    Q = np.asarray(merged, dtype=np.float64)
    m = len(Q)

    half_p = 0.5 * pixel_size
    tol_p = 0.08 * pixel_size
    min_run = 1.45 * pixel_size

    def seg_axis(u: np.ndarray, v: np.ndarray) -> tuple[str, float]:
        dx, dy = abs(v[0] - u[0]), abs(v[1] - u[1])
        if dy <= tol_p and dx >= min_run:
            return "H", dx
        if dx <= tol_p and dy >= min_run:
            return "V", dy
        if abs(dx - half_p) <= tol_p and abs(dy - half_p) <= tol_p:
            return "D", math.hypot(dx, dy)
        return "O", math.hypot(dx, dy)

    skip = [False] * m
    replacements: dict[int, np.ndarray] = {}

    for i in range(m):
        p_prev = Q[(i - 1) % m]
        p0 = Q[i]
        p1 = Q[(i + 1) % m]
        p_next = Q[(i + 2) % m]
        k_mid, _ = seg_axis(p0, p1)
        if k_mid != "D":
            continue
        k_before, _ = seg_axis(p_prev, p0)
        k_after, _ = seg_axis(p1, p_next)
        if k_before == "H" and k_after == "V":
            # Horizontal y = p0[1], vertical x = p1[0] -> exact corner (p1[0], p0[1])
            replacements[i] = np.array([p1[0], p0[1]], dtype=np.float64)
            skip[(i + 1) % m] = True
        elif k_before == "V" and k_after == "H":
            # Vertical x = p0[0], horizontal y = p1[1] -> exact corner (p0[0], p1[1])
            replacements[i] = np.array([p0[0], p1[1]], dtype=np.float64)
            skip[(i + 1) % m] = True

    if not replacements:
        return Q

    out = []
    for i in range(m):
        if skip[i]:
            continue
        out.append(replacements.get(i, Q[i]))
    return _clean_loop(np.asarray(out, dtype=np.float64))


def trace_raster_contours(
    mask: np.ndarray,
    origin: Sequence[float] = (0.0, 0.0),
    pixel_size: float = 1.0,
    *,
    level: float = 0.5,
    simplify_tol: float | None = None,
    snap_corners: bool = True,
    v_down: bool = False,
    min_area: float | None = None,
) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Trace sub-pixel closed contours with hierarchy `(outer_ccw, [hole_cw, ...])` from a 2D raster.

    `mask > level` (or `mask > 0` for binary masks) represents SOLID ply material; `0` is empty/hole.
    Pixel `(ix, iy)` has physical center `(origin[0] + (ix + 0.5) * pixel_size, origin[1] + (iy + 0.5) * pixel_size)`
    (flipped vertically when `v_down=True`).
    """
    arr = np.asarray(mask, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {arr.shape}")
    if v_down:
        arr = arr[::-1, :]
    is_binary = bool(np.all((arr == 0.0) | (arr == 1.0)))

    # Pad with 1-pixel zero border so boundary-touching shapes close cleanly
    F = np.pad(arr, 1, mode="constant", constant_values=0.0)
    H, W = F.shape
    ou, ov = float(origin[0]), float(origin[1])
    p = float(pixel_size)

    # Edge identifier:
    #   horizontal edge between (ix, iy) and (ix+1, iy): ('H', ix, iy)
    #   vertical edge between (ix, iy) and (ix, iy+1):   ('V', ix, iy)
    # Each edge crossed by the level has a unique interpolated coordinate.
    # Orient every segment so SOLID (> level) is on the LEFT (giving CCW outers and CW holes!).
    edge_next: dict[tuple[str, int, int], tuple[str, int, int]] = {}
    edge_coord: dict[tuple[str, int, int], tuple[float, float]] = {}

    def interp_h(ix: int, iy: int, va: float, vb: float) -> tuple[float, float]:
        t = (level - va) / (vb - va) if abs(vb - va) > 1e-15 else 0.5
        # Unpadded pixel center for padded index k is (k - 1) + 0.5 = k - 0.5
        u = ou + (ix - 0.5 + t) * p
        v = ov + (iy - 0.5) * p
        return (u, v)

    def interp_v(ix: int, iy: int, va: float, vb: float) -> tuple[float, float]:
        t = (level - va) / (vb - va) if abs(vb - va) > 1e-15 else 0.5
        u = ou + (ix - 0.5) * p
        v = ov + (iy - 0.5 + t) * p
        return (u, v)

    # Marching-squares directed edge transitions (solid on LEFT of directed segment):
    # Corner bitmask: b0 = (0,0) BL, b1 = (1,0) BR, b2 = (1,1) TR, b3 = (0,1) TL
    # Local edges: 0 = bottom H(i,j), 1 = right V(i+1,j), 2 = top H(i,j+1), 3 = left V(i,j)
    MS_TABLE: dict[int, list[tuple[int, int]]] = {
        0: [],
        1: [(3, 0)],          # BL solid -> left to bottom (solid on left)
        2: [(0, 1)],          # BR solid -> bottom to right
        3: [(3, 1)],          # BL+BR -> left to right
        4: [(1, 2)],          # TR solid -> right to top
        6: [(0, 2)],          # BR+TR -> bottom to top
        7: [(3, 2)],          # all except TL -> left to top
        8: [(2, 3)],          # TL solid -> top to left
        9: [(2, 0)],          # BL+TL -> top to bottom
        11: [(2, 1)],         # all except TR -> top to right
        12: [(1, 3)],         # TR+TL -> right to left
        13: [(1, 0)],         # all except BR -> right to bottom
        14: [(0, 3)],         # all except BL -> bottom to left
        15: [],
    }

    # Vectorized identification of active 2x2 cells (only iterate over boundary cells!)
    b0 = F[:-1, :-1] > level
    b1 = F[:-1, 1:] > level
    b2 = F[1:, 1:] > level
    b3 = F[1:, :-1] > level
    code = (b0.astype(np.uint8)) | (b1.astype(np.uint8) << 1) | (b2.astype(np.uint8) << 2) | (b3.astype(np.uint8) << 3)
    ys, xs = np.nonzero((code != 0) & (code != 15))

    for j_np, i_np in zip(ys, xs):
        i = int(i_np)
        j = int(j_np)
        c = int(code[j, i])
        if c == 5:
            center_val = 0.25 * (F[j, i] + F[j, i + 1] + F[j + 1, i + 1] + F[j + 1, i])
            segs = [(3, 2), (1, 0)] if center_val > level else [(3, 0), (1, 2)]
        elif c == 10:
            center_val = 0.25 * (F[j, i] + F[j, i + 1] + F[j + 1, i + 1] + F[j + 1, i])
            segs = [(0, 3), (2, 1)] if center_val > level else [(0, 1), (2, 3)]
        else:
            segs = MS_TABLE[c]

        keys = (
            ("H", i, j),
            ("V", i + 1, j),
            ("H", i, j + 1),
            ("V", i, j),
        )
        for e_from, e_to in segs:
            kf = keys[e_from]
            kt = keys[e_to]
            if kf not in edge_coord:
                if e_from == 0:
                    edge_coord[kf] = interp_h(i, j, F[j, i], F[j, i + 1])
                elif e_from == 1:
                    edge_coord[kf] = interp_v(i + 1, j, F[j, i + 1], F[j + 1, i + 1])
                elif e_from == 2:
                    edge_coord[kf] = interp_h(i, j + 1, F[j + 1, i], F[j + 1, i + 1])
                else:
                    edge_coord[kf] = interp_v(i, j, F[j, i], F[j + 1, i])
            if kt not in edge_coord:
                if e_to == 0:
                    edge_coord[kt] = interp_h(i, j, F[j, i], F[j, i + 1])
                elif e_to == 1:
                    edge_coord[kt] = interp_v(i + 1, j, F[j, i + 1], F[j + 1, i + 1])
                elif e_to == 2:
                    edge_coord[kt] = interp_h(i, j + 1, F[j + 1, i], F[j + 1, i + 1])
                else:
                    edge_coord[kt] = interp_v(i, j, F[j, i], F[j + 1, i])
            edge_next[kf] = kt

    # Trace closed loops
    visited: set[tuple[str, int, int]] = set()
    raw_loops: list[np.ndarray] = []
    for start_k in edge_next:
        if start_k in visited:
            continue
        loop_pts = []
        cur = start_k
        while cur not in visited:
            visited.add(cur)
            loop_pts.append(edge_coord[cur])
            cur = edge_next[cur]
        if len(loop_pts) >= 3:
            raw_loops.append(np.asarray(loop_pts, dtype=np.float64))

    tol = 0.45 * p if simplify_tol is None else float(simplify_tol)
    area_floor = (0.5 * p * p) if min_area is None else float(min_area)

    loops: list[np.ndarray] = []
    for lp in raw_loops:
        if snap_corners and is_binary:
            lp = _snap_binary_90deg_corners(lp, p)
        if tol > 0:
            lp = simplify_closed_polygon(lp, tol)
        if len(lp) >= 3 and abs(polygon_signed_area(lp)) >= area_floor:
            loops.append(lp)

    return classify_contours(loops)


def classify_contours(loops: Sequence[np.ndarray]) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Group closed 2D loops into `(outer_ccw, [hole_cw, ...])` regions via exact nesting depth."""
    if not loops:
        return []
    indexed = [(abs(polygon_signed_area(lp)), np.asarray(lp, dtype=np.float64)) for lp in loops]
    # Largest area first so every container precedes its contents
    indexed.sort(key=lambda x: x[0], reverse=True)
    polys = [lp for _, lp in indexed]
    n = len(polys)

    # Determine immediate parent of each polygon (smallest-area polygon strictly containing its first vertex)
    parent: list[int] = [-1] * n
    depth: list[int] = [0] * n
    for i in range(n):
        px, py = float(polys[i][0, 0]), float(polys[i][0, 1])
        # Search larger polygons from smallest to largest (j = i - 1 down to 0)
        for j in range(i - 1, -1, -1):
            if _point_in_poly_2d(px, py, polys[j]):
                parent[i] = j
                depth[i] = depth[j] + 1
                break

    regions: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}
    for i in range(n):
        if depth[i] % 2 == 0:
            p = polys[i].copy()
            if polygon_signed_area(p) < 0:
                p = p[::-1].copy()
            regions[i] = (p, [])
        else:
            p = polys[i].copy()
            if polygon_signed_area(p) > 0:
                p = p[::-1].copy()
            regions[parent[i]][1].append(p)

    return [regions[k] for k in sorted(regions)]


# =====================================================================
# Watertight extruded ply & hardware meshes
# =====================================================================

def extrude_region(
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
    thickness: float,
    *,
    z_center: float = 0.0,
    normal: Sequence[float] = (0.0, 0.0, 1.0),
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    ref: Sequence[float] | None = None,
) -> trimesh.Trimesh:
    """Build a watertight 3D mesh for one 2D region `(outer, holes)` extruded to `thickness`."""
    if thickness <= 0:
        raise ValueError(f"thickness must be > 0, got {thickness}")

    out_c = _clean_loop(outer)
    if polygon_signed_area(out_c) < 0:
        out_c = out_c[::-1].copy()
    hole_cs = []
    for h in holes:
        hc = _clean_loop(h)
        if len(hc) >= 3:
            if polygon_signed_area(hc) > 0:
                hc = hc[::-1].copy()
            hole_cs.append(hc)

    V2, tris = triangulate_polygon_with_holes(out_c, hole_cs)
    N = len(V2)
    h2 = 0.5 * thickness
    V_bot = np.c_[V2, np.full(N, -h2, dtype=np.float64)]
    V_top = np.c_[V2, np.full(N, +h2, dtype=np.float64)]
    V = np.vstack([V_bot, V_top])

    F: list[list[int]] = []
    # Top cap (+Z normal) and bottom cap (-Z normal)
    for a, b, c in tris:
        F.append([int(a) + N, int(b) + N, int(c) + N])
        F.append([int(a), int(c), int(b)])

    # Side walls for outer (CCW -> outward) and every hole (CW -> inward into hole = outward from solid)
    off = 0
    for loop in [out_c] + hole_cs:
        m = len(loop)
        for j in range(m):
            u = off + j
            v = off + (j + 1) % m
            F.append([u, v, v + N])
            F.append([u, v + N, u + N])
        off += m

    mesh = trimesh.Trimesh(vertices=V, faces=np.asarray(F, dtype=np.int64), process=True)
    if mesh.volume < 0:
        mesh.invert()

    n_unit = np.asarray(normal, dtype=np.float64)
    n_unit = n_unit / np.linalg.norm(n_unit)
    center = np.asarray(origin, dtype=np.float64) + z_center * n_unit
    return _place(mesh, center, n_unit, ref)


def ply_from_polygons(
    regions: Sequence[tuple[np.ndarray, Sequence[np.ndarray]]],
    thickness: float,
    *,
    z_center: float = 0.0,
    normal: Sequence[float] = (0.0, 0.0, 1.0),
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    ref: Sequence[float] | None = None,
) -> trimesh.Trimesh:
    """Build a watertight ply mesh from one or more `(outer, holes)` 2D polygon regions."""
    if not regions:
        raise ValueError("ply_from_polygons requires at least one region")
    meshes = [
        extrude_region(outer, holes, thickness, z_center=z_center, normal=normal, origin=origin, ref=ref)
        for outer, holes in regions
    ]
    return meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)


def ply_from_raster(
    mask: np.ndarray,
    origin_2d: Sequence[float],
    pixel_size: float,
    thickness: float,
    *,
    z_center: float = 0.0,
    normal: Sequence[float] = (0.0, 0.0, 1.0),
    origin_3d: Sequence[float] = (0.0, 0.0, 0.0),
    ref: Sequence[float] | None = None,
    simplify_tol: float | None = None,
    snap_corners: bool = True,
    v_down: bool = False,
) -> tuple[trimesh.Trimesh, list[tuple[np.ndarray, list[np.ndarray]]]]:
    """Trace sub-pixel contours with holes from a 2D metric raster (`mask > 0` = solid)
    and extrude a watertight ply mesh at `thickness` and stack depth `z_center`.
    Returns `(mesh, regions)`.
    """
    regions = trace_raster_contours(
        mask,
        origin=origin_2d,
        pixel_size=pixel_size,
        simplify_tol=simplify_tol,
        snap_corners=snap_corners,
        v_down=v_down,
    )
    mesh = ply_from_polygons(
        regions,
        thickness,
        z_center=z_center,
        normal=normal,
        origin=origin_3d,
        ref=ref,
    )
    return mesh, regions


def pin_mesh(
    center: Sequence[float],
    axis: Sequence[float],
    shaft_radius: float,
    shaft_length: float,
    *,
    head_radius: float | None = None,
    head_height: float = 0.0,
    head_both: bool = False,
    sections: int = 32,
) -> trimesh.Trimesh:
    """Watertight short cylinder pin or headed rivet built as a single closed lathe solid."""
    h2 = 0.5 * shaft_length
    has_head = head_radius is not None and head_radius > shaft_radius and head_height > 0

    if not has_head:
        profile = [
            (0.0, -h2),
            (shaft_radius, -h2),
            (shaft_radius, +h2),
            (0.0, +h2),
        ]
    elif head_both:
        profile = [
            (0.0, -h2 - head_height),
            (head_radius, -h2 - head_height),
            (head_radius, -h2),
            (shaft_radius, -h2),
            (shaft_radius, +h2),
            (head_radius, +h2),
            (head_radius, +h2 + head_height),
            (0.0, +h2 + head_height),
        ]
    else:
        # Head on the +axis end
        profile = [
            (0.0, -h2),
            (shaft_radius, -h2),
            (shaft_radius, +h2),
            (head_radius, +h2),
            (head_radius, +h2 + head_height),
            (0.0, +h2 + head_height),
        ]
    m = lathe(center, axis, profile, sections=sections)
    if m.volume < 0:
        m.invert()
    return m


def shackle_mesh(
    outline: np.ndarray,
    thickness: float,
    *,
    holes: Sequence[np.ndarray] = (),
    z_center: float = 0.0,
    normal: Sequence[float] = (0.0, 0.0, 1.0),
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    ref: Sequence[float] | None = None,
) -> trimesh.Trimesh:
    """Extruded shackle outline (may be mounted on a revolute or prismatic joint)."""
    return extrude_region(outline, holes, thickness, z_center=z_center, normal=normal, origin=origin, ref=ref)


# =====================================================================
# Ply stack -> Model (scene.glb + parts.json + mechanism.json + exploded track)
# =====================================================================

@dataclass
class StackPart:
    id: str
    name: str
    mesh: trimesh.Trimesh
    layer_index: int
    thickness: float
    z_center: float
    color: tuple[int, int, int] = (200, 180, 145)
    joint: str | None = None
    provenance: str = "seen"  # "seen" | "notes:<id>" | "inferred"
    how: str = ""
    numbers: list[str] = field(default_factory=list)
    edge_color: tuple[int, int, int] | None = None
    material: str | None = None


class PlyStack:
    """Ordered stack of laser-cut plies & hardware along a stack normal (default +Z in world metres).

    Computes non-overlapping z-positions for each layer, exports `scene.glb` + `parts.json`
    (with provenance) + `mechanism.json` (with joints and a verified non-intersecting exploded track).
    """

    def __init__(
        self,
        title: str,
        *,
        normal: Sequence[float] = (0.0, 0.0, 1.0),
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        ref: Sequence[float] | None = None,
    ) -> None:
        self.title = title
        self.u, self.v, self.normal = basis(normal, ref)
        self.origin = np.asarray(origin, dtype=np.float64)
        self.ref = ref
        self.parts: list[StackPart] = []
        self.joints: list[dict] = []
        self._cursor_z = 0.0
        self._layer_count = 0

    def add_joint(
        self,
        jid: str,
        kind: str,
        point: Sequence[float],
        axis: Sequence[float],
        *,
        limits: tuple[float, float] | None = None,
        note: str = "",
        parent: str | None = None,
    ) -> None:
        if kind not in ("prismatic", "revolute"):
            raise ValueError(f"Unsupported joint kind {kind!r}")
        self.joints.append(
            {
                "id": jid,
                "kind": kind,
                "point": np.asarray(point, dtype=np.float64),
                "axis": np.asarray(axis, dtype=np.float64),
                "limits": limits,
                "note": note,
                "parent": parent,
            }
        )

    def add_ply(
        self,
        pid: str,
        name: str,
        thickness: float,
        *,
        regions: Sequence[tuple[np.ndarray, Sequence[np.ndarray]]] | None = None,
        mask: np.ndarray | None = None,
        origin_2d: Sequence[float] = (0.0, 0.0),
        pixel_size: float = 1.0,
        simplify_tol: float | None = None,
        gap_before: float = 0.0,
        same_layer_as: str | None = None,
        color: tuple[int, int, int] = (210, 190, 155),
        edge_color: tuple[int, int, int] | None = None,
        material: str | None = None,
        joint: str | None = None,
        provenance: str = "seen",
        how: str = "",
        numbers: Sequence[str] = (),
        v_down: bool = False,
    ) -> StackPart:
        """Add a laser-cut ply from either `regions` or `mask`.

        Pass `same_layer_as=<existing_part_id>` when two co-planar parts share one ply layer
        (e.g. left and right maze halves sitting side-by-side at the same z!).
        """
        if same_layer_as is not None:
            peer = next((p for p in self.parts if p.id == same_layer_as), None)
            if peer is None:
                raise ValueError(f"same_layer_as: unknown part {same_layer_as!r}")
            z_center = peer.z_center
            layer_idx = peer.layer_index
        else:
            z_center = self._cursor_z + gap_before + 0.5 * thickness
            self._cursor_z = z_center + 0.5 * thickness
            layer_idx = self._layer_count
            self._layer_count += 1

        if mask is not None:
            mesh, _ = ply_from_raster(
                mask,
                origin_2d=origin_2d,
                pixel_size=pixel_size,
                thickness=thickness,
                z_center=z_center,
                normal=self.normal,
                origin_3d=self.origin,
                ref=self.ref,
                simplify_tol=simplify_tol,
                v_down=v_down,
            )
        elif regions is not None:
            mesh = ply_from_polygons(
                regions,
                thickness,
                z_center=z_center,
                normal=self.normal,
                origin=self.origin,
                ref=self.ref,
            )
        else:
            raise ValueError(f"add_ply({pid!r}): provide either `mask` or `regions`")

        sp = StackPart(
            id=pid,
            name=name,
            mesh=mesh,
            layer_index=layer_idx,
            thickness=thickness,
            z_center=z_center,
            color=color,
            edge_color=edge_color,
            material=material,
            joint=joint,
            provenance=provenance,
            how=how,
            numbers=list(numbers),
        )
        self.parts.append(sp)
        return sp

    def add_mesh_part(
        self,
        pid: str,
        name: str,
        mesh: trimesh.Trimesh,
        *,
        layer_index: int | None = None,
        color: tuple[int, int, int] = (180, 180, 185),
        edge_color: tuple[int, int, int] | None = None,
        material: str | None = None,
        joint: str | None = None,
        provenance: str = "seen",
        how: str = "",
        numbers: Sequence[str] = (),
    ) -> StackPart:
        """Add an already-placed mesh (e.g. pin, rivet, or shackle) assigned to a stack layer index."""
        proj = mesh.vertices @ self.normal
        z_min, z_max = float(proj.min()), float(proj.max())
        lidx = self._layer_count if layer_index is None else int(layer_index)
        if layer_index is None:
            self._layer_count += 1
        sp = StackPart(
            id=pid,
            name=name,
            mesh=mesh,
            layer_index=lidx,
            thickness=z_max - z_min,
            z_center=0.5 * (z_min + z_max),
            color=color,
            edge_color=edge_color,
            material=material,
            joint=joint,
            provenance=provenance,
            how=how,
            numbers=list(numbers),
        )
        self.parts.append(sp)
        return sp

    def to_model(self) -> Model:
        """Convert the stack into a `v2s.parts.model.Model` following stage 4 conventions."""
        model = Model(self.title)
        for j in self.joints:
            if j["kind"] == "revolute":
                model.revolute(j["id"], j["point"], j["axis"], limits=j["limits"], note=j["note"], parent=j.get("parent"))
            else:
                model.prismatic(j["id"], j["point"], j["axis"], limits=j["limits"], note=j["note"], parent=j.get("parent"))
        for p in self.parts:
            model.add(
                p.id,
                p.name,
                p.mesh,
                how=p.how or f"ply layer {p.layer_index}",
                numbers=p.numbers,
                color=p.color,
                joint=p.joint,
                provenance=p.provenance,
            )
        return model

    def build_exploded_track(
        self,
        *,
        spacing: float = 0.025,
        duration: float = 1.5,
        hold_exploded: float = 1.0,
        reassemble: bool = True,
        track_id: str = "explode",
        interpolation: str = "smoothstep",
        in_gltf_frame: bool = False,
        anchor: str = "bottom",
    ) -> dict:
        """Generate a keyframed track that separates every layer monotonically along the stack normal
        so no two layers ever intersect during explosion or reassembly.

        `anchor="bottom"` keeps layer 0 seated on the studio surface while upper layers lift cleanly;
        `anchor="center"` expands symmetrically around the stack midpoint.
        """
        if not self.parts:
            raise ValueError("Cannot build exploded track for an empty stack")
        unique_layers = sorted({p.layer_index for p in self.parts})
        rank_of = {li: idx for idx, li in enumerate(unique_layers)}
        ref_rank = 0.0 if anchor == "bottom" else 0.5 * (len(unique_layers) - 1)

        n_vec = np.asarray(to_gltf(self.normal), dtype=np.float64) if in_gltf_frame else self.normal

        assembled: dict[str, dict] = {}
        exploded: dict[str, dict] = {}
        for p in self.parts:
            delta = (rank_of[p.layer_index] - ref_rank) * spacing
            off = delta * n_vec
            assembled[p.id] = {"pos": [0.0, 0.0, 0.0]}
            exploded[p.id] = {"pos": [round(float(off[0]), 6), round(float(off[1]), 6), round(float(off[2]), 6)]}

        kfs = [
            {"t": 0.0, "bodies": assembled},
            {"t": round(duration, 6), "bodies": exploded},
        ]
        t = duration
        if hold_exploded > 0:
            t += hold_exploded
            kfs.append({"t": round(t, 6), "bodies": exploded})
        if reassemble:
            t += duration
            kfs.append({"t": round(t, 6), "bodies": assembled})
        return {
            "id": track_id,
            "interpolation": interpolation,
            "duration": round(t, 6),
            "keyframes": kfs,
        }

    def export(
        self,
        out: str | Path,
        *,
        explode_spacing: float = 0.025,
        extra_tracks: Sequence[dict] = (),
    ) -> dict:
        """Export `scene.glb`, `parts.json` (with provenance & watertight flags), and `mechanism.json`."""
        out_dir = Path(out)
        model = self.to_model()
        res = model.export(out_dir)

        # Enrich parts.json with stack layer info and watertight status
        parts_path = out_dir / "parts.json"
        parts_doc = json.loads(parts_path.read_text())
        by_id = {p.id: p for p in self.parts}
        for entry in parts_doc["parts"]:
            sp = by_id[entry["id"]]
            entry["layer_index"] = sp.layer_index
            entry["thickness_m"] = round(float(sp.thickness), 6)
            entry["z_center_m"] = round(float(sp.z_center), 6)
            entry["watertight"] = bool(sp.mesh.is_watertight)
            if sp.edge_color is not None:
                entry["edge_color"] = [int(c) for c in sp.edge_color]
            if sp.material is not None:
                entry["material"] = str(sp.material)
        parts_path.write_text(json.dumps(parts_doc, indent=1, ensure_ascii=False) + "\n")

        # Attach exploded track (+ any solve tracks) into mechanism.json
        explode_tr = self.build_exploded_track(spacing=explode_spacing, in_gltf_frame=False)
        mech_path = out_dir / "mechanism.json"
        mech_doc = json.loads(mech_path.read_text())
        mech_doc["tracks"] = [explode_tr, *extra_tracks]
        mech_path.write_text(json.dumps(mech_doc, indent=1, ensure_ascii=False) + "\n")

        res["parts_doc"] = parts_doc
        res["mechanism"] = mech_doc
        res["explode_track"] = explode_tr
        return res


def _eval_body_offsets(track: Mapping, t: float) -> dict[str, np.ndarray]:
    """Evaluate body translation offsets from a keyframed track at time `t`."""
    kfs = track["keyframes"]
    if not kfs:
        return {}
    if t <= kfs[0]["t"]:
        return {bid: np.asarray(d["pos"], dtype=np.float64) for bid, d in kfs[0].get("bodies", {}).items()}
    if t >= kfs[-1]["t"]:
        return {bid: np.asarray(d["pos"], dtype=np.float64) for bid, d in kfs[-1].get("bodies", {}).items()}
    for i in range(len(kfs) - 1):
        t0, t1 = float(kfs[i]["t"]), float(kfs[i + 1]["t"])
        if t0 <= t <= t1:
            a = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            if track.get("interpolation") == "smoothstep":
                a = a * a * (3.0 - 2.0 * a)
            b0 = kfs[i].get("bodies", {})
            b1 = kfs[i + 1].get("bodies", {})
            out: dict[str, np.ndarray] = {}
            for bid in set(b0) | set(b1):
                p0 = np.asarray(b0.get(bid, b1[bid])["pos"], dtype=np.float64)
                p1 = np.asarray(b1.get(bid, b0[bid])["pos"], dtype=np.float64)
                out[bid] = p0 + a * (p1 - p0)
            return out
    return {}


def verify_exploded_track_no_intersection(
    parts: Sequence[StackPart],
    track: Mapping,
    *,
    samples: int = 80,
    tol: float = 1e-6,
) -> tuple[bool, list[dict]]:
    """Verify across `samples` timestamps that no two parts' bounding volumes ever strictly
    intersect along the exploded-view animation track.

    Returns `(ok, collisions)` where each collision names `(t, part_a, part_b, overlap_m)`.
    """
    dur = float(track.get("duration", track["keyframes"][-1]["t"]))
    times = np.linspace(0.0, dur, max(samples, 2))
    base_bounds = [(p.id, p.mesh.bounds[0].copy(), p.mesh.bounds[1].copy()) for p in parts]
    collisions: list[dict] = []

    for t in times:
        offs = _eval_body_offsets(track, float(t))
        shifted = []
        for pid, bmin, bmax in base_bounds:
            o = offs.get(pid, np.zeros(3))
            shifted.append((pid, bmin + o, bmax + o))

        for i in range(len(shifted)):
            id_a, amin, amax = shifted[i]
            for j in range(i + 1, len(shifted)):
                id_b, bmin, bmax = shifted[j]
                ov = np.minimum(amax, bmax) - np.maximum(amin, bmin)
                if float(np.min(ov)) > tol:
                    collisions.append(
                        {
                            "t": round(float(t), 5),
                            "part_a": id_a,
                            "part_b": id_b,
                            "overlap_m": [round(float(x), 6) for x in ov],
                        }
                    )
    return len(collisions) == 0, collisions
