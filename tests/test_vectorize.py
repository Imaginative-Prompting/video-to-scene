"""Synthetic tests for general vector primitive fitting (lines, arcs, circles, stadiums,
mirror symmetry) and exact analytical grid-maze ply construction (`v2s/parts/vectorize.py`).

Gate bars enforced:
  - Recovered vector outline vs ground-truth & noisy raster edge: RMS <= 0.2 mm, max <= 0.6 mm
  - Bilateral mirror symmetry agreement: <= 0.3 mm
  - Watertight 3D extrusion of recovered outlines and analytical grid mazes
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from v2s.parts.plies import ply_from_polygons
from v2s.parts.vectorize import (
    ArcSeg,
    CircleLoop,
    LineSeg,
    StadiumLoop,
    VectorLoop,
    evaluate_mirror_symmetry,
    evaluate_vector_fit,
    extract_raster_contours,
    fit_circle,
    fit_line_arc_loop,
    fit_stadium,
    maze_regions_from_grid_json,
)

GATE_RMS_MM = 0.20
GATE_MAX_MM = 0.60
GATE_MIRROR_MM = 0.30


def _rasterize_polys(
    outers: list[np.ndarray],
    holes: list[np.ndarray],
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    px: float = 0.1,
    noise_px: float = 0.0,
    seed: int = 7,
) -> np.ndarray:
    """Rasterize 2D mm polygons into a binary mask at `px` mm/px with optional deterministic boundary noise."""
    w = int(round((x_max - x_min) / px))
    h = int(round((y_max - y_min) / px))
    mask = np.zeros((h, w), dtype=np.uint8)

    def to_px(poly: np.ndarray) -> np.ndarray:
        u = np.rint((poly[:, 0] - x_min) / px - 0.5).astype(np.int32)
        v = np.rint((y_max - poly[:, 1]) / px - 0.5).astype(np.int32)
        return np.column_stack([u, v]).reshape(-1, 1, 2)

    for o in outers:
        cv2.fillPoly(mask, [to_px(o)], 1)
    for ho in holes:
        cv2.fillPoly(mask, [to_px(ho)], 0)

    if noise_px > 0:
        rng = np.random.default_rng(seed)
        # Perturb boundary pixels deterministically by +-1 px (~0.1 mm)
        k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        dil = cv2.dilate(mask, k)
        ero = cv2.erode(mask, k)
        band = (dil ^ ero).astype(bool)
        flips = rng.random(mask.shape) < min(0.25 * noise_px, 0.45)
        mask[band & flips] ^= 1
        # Keep clean single-pixel connected edge via 1-px open/close? No — test raw noisy boundary directly!
    return mask


def test_recover_symmetric_polygon_with_arcs_circle_and_stadium_from_noisy_raster():
    """Rasterize a known mirror-symmetric plate (lines + circular arcs + circle hole + stadium slot)
    at 0.1 mm/px with boundary noise, and verify recovery within RMS<=0.2 mm, max<=0.6 mm, mirror<=0.3 mm.
    """
    # Ground-truth mirror-symmetric outer contour (flat bottom, curved circular sides, flat top shoulders)
    # Right half from bottom center (0, -40) -> (25, -40) -> circular side arc -> (25, 40) -> (0, 40)
    # Arc passes through (25, -40), (45, 0), (25, 40): center at (-15, 0)? Wait:
    # (25 - cx)^2 + 40^2 = (45 - cx)^2 => 625 - 50cx + 1600 = 2025 - 90cx => 40cx = -200 => cx = -5, R = 50!
    cx_arc, R_arc = -5.0, 50.0
    a_bot = math.atan2(-40.0, 25.0 - cx_arc)
    a_top = math.atan2(+40.0, 25.0 - cx_arc)
    right_prims = [
        LineSeg((0.0, -40.0), (25.0, -40.0)),
        ArcSeg((cx_arc, 0.0), R_arc, a_bot, a_top, ccw=True),
        LineSeg((25.0, 40.0), (0.0, 40.0)),
    ]
    left_prims = [p.mirrored_x(0.0).reversed() for p in reversed(right_prims)]
    gt_outer = VectorLoop(right_prims + left_prims, closed=True).to_polygon(max_chord_err=0.01, ccw=True)

    gt_circle = CircleLoop((0.0, 12.0), 10.5)
    gt_stadium = StadiumLoop((-16.0, -16.0), (16.0, -16.0), 3.6)

    px = 0.1
    mask = _rasterize_polys(
        [gt_outer],
        [gt_circle.to_polygon(ccw=False), gt_stadium.to_polygon(ccw=False)],
        x_min=-55.0, x_max=55.0, y_min=-50.0, y_max=50.0,
        px=px, noise_px=1.0, seed=42,
    )
    outers, holes = extract_raster_contours(mask, origin_2d=(-55.0, -50.0), pixel_size=px, v_down=True, min_points=40)
    assert len(outers) == 1
    assert len(holes) == 2

    # 1. Recover mirror-symmetric outer outline
    rec_outer, m_outer = fit_line_arc_loop(outers[0], mirror_x=0.0, line_tol=0.18, arc_tol=0.18)
    rec_poly = rec_outer.to_polygon(ccw=True)
    assert m_outer["rms"] <= GATE_RMS_MM, f"Outer RMS {m_outer['rms']} > {GATE_RMS_MM}"
    assert m_outer["max"] <= GATE_MAX_MM, f"Outer max {m_outer['max']} > {GATE_MAX_MM}"
    assert m_outer["mirror_symmetry"]["rms"] <= GATE_MIRROR_MM
    assert m_outer["primitives"]["arcs"] >= 2
    assert m_outer["primitives"]["lines"] >= 2
    # Also verify directly against clean ground-truth curve!
    gt_eval = evaluate_vector_fit(rec_poly, gt_outer, rms_bar=GATE_RMS_MM, max_bar=GATE_MAX_MM)
    assert gt_eval["ok"], f"Recovered outer vs GT failed: {gt_eval}"
    # Verify exact mathematical symmetry of recovered polygon
    sym_rec = evaluate_mirror_symmetry(rec_poly, mirror_x=0.0, bar=0.05, closed_polyline=True)
    assert sym_rec["rms"] < 0.02

    # 2. Identify and recover circle & stadium holes
    holes_sorted = sorted(holes, key=lambda h: float(np.mean(h[:, 1])))
    stadium_pts, circle_pts = holes_sorted[0], holes_sorted[1]

    rec_circ, m_circ = fit_circle(circle_pts)
    assert abs(rec_circ.center[0] - 0.0) < 0.15
    assert abs(rec_circ.center[1] - 12.0) < 0.15
    assert abs(rec_circ.radius - 10.5) < 0.15
    assert m_circ["rms"] <= GATE_RMS_MM
    assert m_circ["max"] <= GATE_MAX_MM

    rec_stad, m_stad = fit_stadium(stadium_pts)
    assert abs(rec_stad.radius - 3.6) < 0.15
    assert abs(rec_stad.p0[1] - (-16.0)) < 0.15
    assert abs(rec_stad.p1[1] - (-16.0)) < 0.15
    assert m_stad["rms"] <= GATE_RMS_MM
    assert m_stad["max"] <= GATE_MAX_MM

    # 3. Extrude recovered vector ply and verify strictly watertight!
    mesh = ply_from_polygons(
        [(rec_poly * 1e-3, [rec_circ.to_polygon(ccw=False) * 1e-3, rec_stad.to_polygon(ccw=False) * 1e-3])],
        thickness=0.0034,
    )
    assert mesh.is_watertight
    assert mesh.volume > 0


def test_maze_regions_from_grid_json_exact_rectilinear_with_wood_island():
    """Verify exact analytical grid-maze builder handles loops enclosing disconnected wood islands,
    places every vertex strictly on grid coordinates, and extrudes to a watertight 3D ply.
    """
    # 3x3 grid with an open perimeter loop around center (1, 1) -> encloses a solid wood island at (1, 1)?
    # Even better: 2x2 ring of open channels around a solid wood post between cells (0,0)-(0,1)-(1,1)-(1,0)!
    cells = [{"r": r, "c": c, "state": "channel"} for r in range(3) for c in range(3)]
    h_edges = [
        {"r": 0, "c": 0, "state": "channel"},
        {"r": 0, "c": 1, "state": "wall"},
        {"r": 1, "c": 0, "state": "channel"},
        {"r": 1, "c": 1, "state": "channel"},
        {"r": 2, "c": 0, "state": "wall"},
        {"r": 2, "c": 1, "state": "channel"},
    ]
    v_edges = [
        {"r": 0, "c": 0, "state": "channel"},
        {"r": 0, "c": 1, "state": "channel"},
        {"r": 0, "c": 2, "state": "channel"},
        {"r": 1, "c": 0, "state": "wall"},
        {"r": 1, "c": 1, "state": "channel"},
        {"r": 1, "c": 2, "state": "channel"},
    ]
    grid_doc = {
        "geometry": {
            "n_rows": 3,
            "n_cols": 3,
            "origin_x_mm": 10.0,
            "origin_y_mm": 30.0,
            "pitch_x_mm": 8.7,
            "pitch_y_mm": 8.7,
            "channel_width_x_mm": 4.7,
            "channel_width_y_mm": 4.7,
        },
        "cells": cells,
        "h_edges": h_edges,
        "v_edges": v_edges,
    }
    outer_mm = np.array([[4.0, 6.0], [34.0, 6.0], [34.0, 36.0], [4.0, 36.0]], dtype=np.float64)
    regions, stats = maze_regions_from_grid_json(grid_doc, outer_mm, scale_to_m=1e-3)

    # Two 2x2 loops -> 2 wood islands; cell (2,0) is isolated -> 2 channel holes (main maze + cell (2,0))
    assert stats["wood_islands"] == 2
    assert stats["channel_holes"] == 2
    assert len(regions) == 3  # outer + 2 islands

    # Every hole & island edge must be strictly horizontal or vertical (dx=0 or dy=0)
    for _, holes in regions:
        for h in holes:
            diffs = np.roll(h, -1, axis=0) - h
            assert np.all(np.minimum(np.abs(diffs[:, 0]), np.abs(diffs[:, 1])) < 1e-12)

    mesh = ply_from_polygons(regions, thickness=0.00343)
    assert mesh.is_watertight
    assert mesh.volume > 0


def test_vector_loop_dedups_mirror_axis_seam_for_watertight_extrusion():
    """Near-duplicate vertices (e.g. ~1e-6 mm apart on a mirror axis) must collapse cleanly
    in VectorLoop.to_polygon() so 3D extrusion stays strictly watertight with exact symmetry.
    """
    outer = np.array([[-30.0, -30.0], [30.0, -30.0], [30.0, 30.0], [-30.0, 30.0]], dtype=np.float64)
    # Mirrored diamond hole whose seam vertices on x=0 sit 3e-6 mm apart
    vl = VectorLoop(
        [
            LineSeg((1.5e-6, -10.0), (12.0, 0.0)),
            LineSeg((12.0, 0.0), (1.5e-6, 10.0)),
            LineSeg((-1.5e-6, 10.0), (-12.0, 0.0)),
            LineSeg((-12.0, 0.0), (-1.5e-6, -10.0)),
        ],
        closed=True,
    )
    hole = vl.to_polygon(max_chord_err=0.02, ccw=False)
    assert len(hole) == 4
    sym = evaluate_mirror_symmetry(hole, mirror_x=0.0, bar=1e-6, closed_polyline=True)
    assert sym["rms"] < 1e-9
    mesh = ply_from_polygons([(outer * 1e-3, [hole * 1e-3])], thickness=0.0034)
    assert mesh.is_watertight
    assert mesh.volume > 0


def test_stacked_holes_with_identical_max_x_extrude_watertight():
    """Vertically stacked holes sharing the exact same rightmost x (such as two 4x4 grid mazes
    inside one ply) must bridge cleanly into the outer boundary and extrude watertight.
    """
    outer = np.array([[-25.0, -40.0], [25.0, -40.0], [25.0, 40.0], [-25.0, 40.0]], dtype=np.float64)
    h_top = np.array([[-15.0, 5.0], [-15.0, 30.0], [10.0, 30.0], [10.0, 5.0]], dtype=np.float64)
    h_bot = np.array([[-15.0, -30.0], [-15.0, -5.0], [10.0, -5.0], [10.0, -30.0]], dtype=np.float64)
    mesh = ply_from_polygons([(outer * 1e-3, [h_top * 1e-3, h_bot * 1e-3])], thickness=0.0034)
    assert mesh.is_watertight
    assert mesh.volume > 0
