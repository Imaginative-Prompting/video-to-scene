#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate the public synthetic planar-maze sample (`samples/planar-maze-synthetic/`).

Creates an original 3x5 twin-slider planar mechanism completely from first principles:
  1. Writes analytical 3x5 grid definitions (`maps/maze_{left,right}_grid.json`) and
     0.2 mm/px label rasters (`maps/maze_{left,right}_labels.png`).
  2. Loads those label rasters into `v2s.mechanism.RasterChannel`, builds the 4D coupled
     `Mechanism` at shaft radius r = 1.5 mm, and solves it via `StateSpaceSearch.bfs`
     with continuous segment collision checking (`model/search_result.json`).
  3. Builds a watertight 4-ply laser-cut CAD assembly via `v2s.parts.plies.PlyStack` and
     `v2s.parts.vectorize.maze_regions_from_grid_json`, exporting `model/scene.glb`,
     `model/parts.json`, `model/mechanism.json`, and `model/sequence.json`.
  4. Optionally packages the stage-8 static viewer (`--package-viewer <dir>`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from v2s.mechanism import (
    BodySpec,
    ChannelBinding,
    FollowerSpec,
    JointSpec,
    Mechanism,
    RasterChannel,
    StateSpaceSearch,
    build_oneshot_sequence,
    explode_track,
    path_to_track,
    reverse_track,
)
from v2s.parts.plies import PlyStack, pin_mesh, verify_exploded_track_no_intersection
from v2s.parts.vectorize import CircleLoop, StadiumLoop, maze_regions_from_grid_json
from v2s.stages.s08_app.stage import package_app

MM = 1e-3

# Original 3x5 synthetic twin-slider maze specification (all values in mm).
PITCH_MM = 10.0
CHANNEL_W_MM = 5.0
SHAFT_RADIUS_MM = 1.5
CAP_RADIUS_MM = 4.0
PIN_Y_TOP_MM = 10.0
PIN_Y_BOT_MM = -10.0
LEFT_ORIGIN_X_MM = -30.0   # columns c = 0, 1, 2 -> x = -30, -20, -10 mm
RIGHT_ORIGIN_X_MM = 10.0   # columns c = 0, 1, 2 -> x = +10, +20, +30 mm (link offset = 40.0 mm)
GRID_ORIGIN_Y_MM = 20.0    # rows r = 0..4 -> y = +20, +10, 0, -10, -20 mm
LINK_OFFSET_MM = RIGHT_ORIGIN_X_MM - LEFT_ORIGIN_X_MM  # 40.0 mm
RELEASE_RISE_MM = 12.0
RASTER_PX_MM = 0.2

# Original connected 3x5 maze graphs (rows 0..4 top-to-bottom, cols 0..2 left-to-right).
# h_edges: 5 rows x 2 horizontal openings (r,c)-(r,c+1)
# v_edges: 4 rows x 3 vertical openings (r,c)-(r+1,c)
LEFT_H = [
    [1, 1],
    [0, 1],
    [1, 1],
    [0, 1],
    [1, 1],
]
LEFT_V = [
    [1, 0, 1],
    [0, 1, 1],
    [0, 1, 0],
    [1, 0, 1],
]
RIGHT_H = [
    [1, 1],
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 0],
]
RIGHT_V = [
    [1, 1, 1],
    [0, 1, 0],
    [1, 1, 1],
    [0, 1, 1],
]

START_GRID = (2, 2, 0, 0)  # (rL, rR, cT, cB)
GOAL_GRID = (0, 0, 2, 2)
EXPECTED_MOVES = 12
EXPECTED_REACHABLE = 68

RIVETS_MM = {
    "rivet_tl": (-42.0, 34.0),
    "rivet_tr": (42.0, 34.0),
    "rivet_bl": (-42.0, -34.0),
    "rivet_br": (42.0, -34.0),
}


def _rounded_rect_mm(x0: float, x1: float, y0: float, y1: float, r: float, *, n_arc: int = 8, ccw: bool = True) -> np.ndarray:
    """Build a clean rounded rectangle polygon in mm."""
    corners = [
        (x1 - r, y1 - r, 0.0, math.pi / 2),
        (x0 + r, y1 - r, math.pi / 2, math.pi),
        (x0 + r, y0 + r, math.pi, 1.5 * math.pi),
        (x1 - r, y0 + r, 1.5 * math.pi, 2.0 * math.pi),
    ]
    pts: list[tuple[float, float]] = []
    for cx, cy, a0, a1 in corners:
        for i in range(n_arc + 1):
            a = a0 + (a1 - a0) * (i / n_arc)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    arr = np.asarray(pts, dtype=np.float64)
    return arr if ccw else arr[::-1].copy()


def _rect_mm(x0: float, x1: float, y0: float, y1: float, *, ccw: bool = True) -> np.ndarray:
    pts = np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    return pts if ccw else pts[::-1].copy()


def build_grid_json(side: str, origin_x_mm: float, h_mat: list[list[int]], v_mat: list[list[int]]) -> dict:
    """Build a schema-compatible 3x5 orthogonal maze grid JSON."""
    n_rows, n_cols = 5, 3
    cells = [
        {"r": r, "c": c, "state": "channel", "seen": True}
        for r in range(n_rows)
        for c in range(n_cols)
    ]
    h_edges = [
        {"r": r, "c": c, "state": "channel" if h_mat[r][c] else "wall", "seen": True}
        for r in range(n_rows)
        for c in range(n_cols - 1)
    ]
    v_edges = [
        {"r": r, "c": c, "state": "channel" if v_mat[r][c] else "wall", "seen": True}
        for r in range(n_rows - 1)
        for c in range(n_cols)
    ]
    return {
        "id": f"maze_{side}",
        "provenance": "synthetic:planar-maze-synthetic",
        "geometry": {
            "n_rows": n_rows,
            "n_cols": n_cols,
            "origin_x_mm": origin_x_mm,
            "origin_y_mm": GRID_ORIGIN_Y_MM,
            "pitch_x_mm": PITCH_MM,
            "pitch_y_mm": PITCH_MM,
            "channel_width_x_mm": CHANNEL_W_MM,
            "channel_width_y_mm": CHANNEL_W_MM,
        },
        "cells": cells,
        "h_edges": h_edges,
        "v_edges": v_edges,
    }


def slider_outer_polygon_mm(origin_x_mm: float) -> np.ndarray:
    """Outer silhouette of one sliding maze ply (with integral bottom grip tab)."""
    x0 = origin_x_mm - 7.5
    x1 = origin_x_mm + 2.0 * PITCH_MM + 7.5
    y_top = GRID_ORIGIN_Y_MM + 8.0
    y_bot = GRID_ORIGIN_Y_MM - 4.0 * PITCH_MM - 8.0
    xm = 0.5 * (x0 + x1)
    tw = 7.0
    tab_y = y_bot - 12.0
    return np.asarray(
        [
            [x0, y_bot],
            [xm - tw, y_bot],
            [xm - tw, tab_y],
            [xm + tw, tab_y],
            [xm + tw, y_bot],
            [x1, y_bot],
            [x1, y_top],
            [x0, y_top],
        ],
        dtype=np.float64,
    )


def _points_in_polygon_mask(xx: np.ndarray, yy: np.ndarray, poly_mm: np.ndarray) -> np.ndarray:
    """Exact vectorised ray-casting point-in-polygon mask evaluated at pixel centres (xx, yy)."""
    inside = np.zeros(xx.shape, dtype=bool)
    x1 = poly_mm[:, 0]
    y1 = poly_mm[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)
    for i in range(len(poly_mm)):
        yi, yj = float(y1[i]), float(y2[i])
        xi, xj = float(x1[i]), float(x2[i])
        if yi == yj:
            continue
        cond = (yi > yy) != (yj > yy)
        if not np.any(cond):
            continue
        x_int = xi + (yy[cond] - yi) * (xj - xi) / (yj - yi)
        inside[cond] ^= xx[cond] < x_int
    return inside


def rasterize_maze_labels(
    regions_m: list[tuple[np.ndarray, list[np.ndarray]]],
    *,
    px_mm: float = RASTER_PX_MM,
) -> tuple[np.ndarray, dict]:
    """Render a 0.2 mm/px binary label raster (0 = solid wall, 1 = open channel) by exact
    pixel-centre sampling (a pixel is channel iff its centre falls outside every solid wood
    region / inside a channel hole), avoiding cv2.fillPoly's +1 px boundary inflation.

    Bounds are half-pixel-aligned (`(k + 0.5) * px_mm`) so pixel boundaries coincide with
    exact `.5 mm` channel edges while pixel centres fall strictly inside channels/walls on
    `.0, .2, .4, .6, .8 mm` (zero boundary ambiguity, zero centreline shift).
    """
    all_pts = np.vstack([r[0] for r in regions_m]) / MM
    pad = 4.0
    x_min = (math.floor((float(all_pts[:, 0].min()) - pad) / px_mm - 0.5) + 0.5) * px_mm
    x_max = (math.ceil((float(all_pts[:, 0].max()) + pad) / px_mm - 0.5) + 0.5) * px_mm
    y_min = (math.floor((float(all_pts[:, 1].min()) - pad) / px_mm - 0.5) + 0.5) * px_mm
    y_max = (math.ceil((float(all_pts[:, 1].max()) + pad) / px_mm - 0.5) + 0.5) * px_mm
    w = int(round((x_max - x_min) / px_mm))
    h = int(round((y_max - y_min) / px_mm))

    xs = x_min + (np.arange(w, dtype=np.float64) + 0.5) * px_mm
    ys = y_max - (np.arange(h, dtype=np.float64) + 0.5) * px_mm
    xx, yy = np.meshgrid(xs, ys)

    wood = np.zeros((h, w), dtype=bool)
    for outer_m, holes_m in regions_m:
        wood |= _points_in_polygon_mask(xx, yy, outer_m / MM)
        for hm in holes_m:
            wood &= ~_points_in_polygon_mask(xx, yy, hm / MM)

    labels = (~wood).astype(np.uint8)  # 0 = wall, 1 = channel
    meta = {
        "width_px": w,
        "height_px": h,
        "pixel_size_mm": px_mm,
        "origin_mm": [round(x_min, 4), round(y_min, 4)],
        "v_down": True,
        "encoding": {"0": "wall", "1": "channel"},
    }
    return labels, meta


def state_grid_to_mm(r_l: int, r_r: int, c_t: int, c_b: int) -> np.ndarray:
    """Convert discrete grid state (rL, rR, cT, cB) to continuous joint coordinates (mm).

    Slider height q_y = y_pin_top - y_grid(r) = 10 - (20 - 10*r) = 10*r - 10:
      r = 2 -> q_y = +10 mm (locked top stop; top pin in row 2, bottom pin in row 4)
      r = 1 -> q_y =   0 mm (mid stop; top pin in row 1, bottom pin in row 3)
      r = 0 -> q_y = -10 mm (slid down; top pin in row 0, bottom pin in row 2)
    Pin pair coordinate q_x = LEFT_ORIGIN_X_MM + c * PITCH_MM in {-30, -20, -10} mm.
    """
    return np.asarray(
        [
            PIN_Y_TOP_MM - (GRID_ORIGIN_Y_MM - r_l * PITCH_MM),
            PIN_Y_TOP_MM - (GRID_ORIGIN_Y_MM - r_r * PITCH_MM),
            LEFT_ORIGIN_X_MM + c_t * PITCH_MM,
            LEFT_ORIGIN_X_MM + c_b * PITCH_MM,
        ],
        dtype=np.float64,
    )


def build_search_mechanism(
    left_labels_png: Path,
    left_meta: dict,
    right_labels_png: Path,
    right_meta: dict,
    *,
    shaft_radius_mm: float = SHAFT_RADIUS_MM,
) -> Mechanism:
    """Build the 4D coupled Mechanism from the two label rasters via `v2s.mechanism`."""
    lbl_l = cv2.imread(str(left_labels_png), cv2.IMREAD_GRAYSCALE)
    lbl_r = cv2.imread(str(right_labels_png), cv2.IMREAD_GRAYSCALE)
    if lbl_l is None or lbl_r is None:
        raise FileNotFoundError("Missing maze label PNGs")

    ch_l = RasterChannel(
        "maze_left",
        lbl_l,
        origin=tuple(left_meta["origin_mm"]),
        pixel_size=float(left_meta["pixel_size_mm"]),
        wall_name="maze_left_wall",
        treat_unseen="wall",
        v_down=bool(left_meta.get("v_down", True)),
    )
    ch_r = RasterChannel(
        "maze_right",
        lbl_r,
        origin=tuple(right_meta["origin_mm"]),
        pixel_size=float(right_meta["pixel_size_mm"]),
        wall_name="maze_right_wall",
        treat_unseen="wall",
        v_down=bool(right_meta.get("v_down", True)),
    )

    bodies = [
        BodySpec(
            "maze_left",
            joint=JointSpec("maze_left_y", "prismatic", (0.0, 1.0, 0.0), (-10.0, 10.0), default=10.0),
        ),
        BodySpec(
            "maze_right",
            joint=JointSpec("maze_right_y", "prismatic", (0.0, 1.0, 0.0), (-10.0, 10.0), default=10.0),
        ),
        BodySpec(
            "top_pins",
            joint=JointSpec("top_x", "prismatic", (1.0, 0.0, 0.0), (-30.0, -10.0), default=-30.0),
        ),
        BodySpec(
            "bot_pins",
            joint=JointSpec("bot_x", "prismatic", (1.0, 0.0, 0.0), (-30.0, -10.0), default=-30.0),
        ),
    ]
    bindings = [
        ChannelBinding(ch_l, "maze_left"),
        ChannelBinding(ch_r, "maze_right"),
    ]
    followers = [
        FollowerSpec("pin_tl", "top_pins", (0.0, PIN_Y_TOP_MM, 0.0), radius=shaft_radius_mm, channels=("maze_left",)),
        FollowerSpec("pin_tr", "top_pins", (LINK_OFFSET_MM, PIN_Y_TOP_MM, 0.0), radius=shaft_radius_mm, channels=("maze_right",)),
        FollowerSpec("pin_bl", "bot_pins", (0.0, PIN_Y_BOT_MM, 0.0), radius=shaft_radius_mm, channels=("maze_left",)),
        FollowerSpec("pin_br", "bot_pins", (LINK_OFFSET_MM, PIN_Y_BOT_MM, 0.0), radius=shaft_radius_mm, channels=("maze_right",)),
    ]
    return Mechanism(bodies=bodies, channels=bindings, followers=followers)


def solve_synthetic_maze(mech: Mechanism) -> dict:
    """Run continuous-checked 4D search on the raster channels and verify the solve."""
    start_q = state_grid_to_mm(*START_GRID)
    goal_q = state_grid_to_mm(*GOAL_GRID)

    search = StateSpaceSearch(mech, resolution=PITCH_MM)
    res = search.search(
        start=start_q,
        goal=goal_q,
        explore_all=True,
        max_states=2000,
    )
    if not res.found or not res.path:
        raise RuntimeError(f"Synthetic 3x5 maze failed to solve: {res}")

    # Verify every segment along the found path passes continuous collision checking at r=1.5 mm
    for i in range(len(res.path) - 1):
        seg = mech.check_segment(res.path[i], res.path[i + 1])
        if not seg.allowed:
            raise RuntimeError(f"Solve segment {i} failed continuous check: {seg}")

    grid_path = []
    for q in res.path:
        r_l = int(round((GRID_ORIGIN_Y_MM - (PIN_Y_TOP_MM - q[0])) / PITCH_MM))
        r_r = int(round((GRID_ORIGIN_Y_MM - (PIN_Y_TOP_MM - q[1])) / PITCH_MM))
        c_t = int(round((q[2] - LEFT_ORIGIN_X_MM) / PITCH_MM))
        c_b = int(round((q[3] - LEFT_ORIGIN_X_MM) / PITCH_MM))
        grid_path.append([r_l, r_r, c_t, c_b])

    return {
        "found": True,
        "moves": len(res.path) - 1,
        "reachable_states": int(res.reachable_count),
        "total_grid_states": int(res.total_grid_states),
        "shaft_radius_mm": SHAFT_RADIUS_MM,
        "start_grid": list(START_GRID),
        "goal_grid": list(GOAL_GRID),
        "path_grid": grid_path,
        "path_mm": [[round(float(v), 3) for v in q] for q in res.path],
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_sample(sample_dir: Path, *, package_viewer_dir: Path | None = None) -> dict:
    """Generate all synthetic sample files deterministically into `sample_dir`."""
    maps_dir = sample_dir / "maps"
    model_dir = sample_dir / "model"
    maps_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Grid JSONs + analytical maze ply regions + 0.2 mm/px label rasters
    gl = build_grid_json("left", LEFT_ORIGIN_X_MM, LEFT_H, LEFT_V)
    gr = build_grid_json("right", RIGHT_ORIGIN_X_MM, RIGHT_H, RIGHT_V)
    ml_outer_mm = slider_outer_polygon_mm(LEFT_ORIGIN_X_MM)
    mr_outer_mm = slider_outer_polygon_mm(RIGHT_ORIGIN_X_MM)
    ml_regions, ml_stats = maze_regions_from_grid_json(gl, ml_outer_mm, scale_to_m=MM)
    mr_regions, mr_stats = maze_regions_from_grid_json(gr, mr_outer_mm, scale_to_m=MM)

    lbl_l, meta_l = rasterize_maze_labels(ml_regions, px_mm=RASTER_PX_MM)
    lbl_r, meta_r = rasterize_maze_labels(mr_regions, px_mm=RASTER_PX_MM)
    gl["raster"] = meta_l
    gr["raster"] = meta_r

    left_grid_path = maps_dir / "maze_left_grid.json"
    right_grid_path = maps_dir / "maze_right_grid.json"
    left_png_path = maps_dir / "maze_left_labels.png"
    right_png_path = maps_dir / "maze_right_labels.png"

    left_grid_path.write_text(json.dumps(gl, indent=2) + "\n")
    right_grid_path.write_text(json.dumps(gr, indent=2) + "\n")
    cv2.imwrite(str(left_png_path), lbl_l)
    cv2.imwrite(str(right_png_path), lbl_r)

    # 2. Solve directly from the raster label maps via v2s.mechanism.StateSpaceSearch
    mech = build_search_mechanism(left_png_path, meta_l, right_png_path, meta_r)
    solve_doc = solve_synthetic_maze(mech)
    search_path = model_dir / "search_result.json"
    search_path.write_text(json.dumps(solve_doc, indent=2) + "\n")

    # 3. Build watertight 4-ply laser-cut CAD assembly via PlyStack
    stack = PlyStack("Twin-Slider Planar Maze (Synthetic 3x5)", normal=(0, 0, 1))
    gap = 0.00025

    stack.add_joint("maze_left_y", "prismatic", [0, 0, 0], [0, 1, 0], limits=(-0.022, 0.002), note="Left 3x5 maze slider vertical travel")
    stack.add_joint("maze_right_y", "prismatic", [0, 0, 0], [0, 1, 0], limits=(-0.022, 0.002), note="Right 3x5 maze slider vertical travel")
    stack.add_joint("top_x", "prismatic", [0, 0, 0], [1, 0, 0], limits=(-0.002, 0.022), note="Linked top pin pair horizontal travel")
    stack.add_joint("bot_x", "prismatic", [0, 0, 0], [1, 0, 0], limits=(-0.002, 0.022), note="Linked bottom pin pair horizontal travel")
    stack.add_joint("latch_rise", "prismatic", [0, 0, 0], [0, 1, 0], limits=(0.0, 0.014), note="Check-layer latch release slide")

    outer_m = _rounded_rect_mm(-50.0, 50.0, -42.0, 42.0, 10.0, n_arc=8, ccw=True) * MM
    slot_r_mm = 2.6
    slot_holes_m = [
        StadiumLoop((-30.0, PIN_Y_TOP_MM), (-10.0, PIN_Y_TOP_MM), slot_r_mm).to_polygon(max_chord_err=0.05, ccw=False) * MM,
        StadiumLoop((10.0, PIN_Y_TOP_MM), (30.0, PIN_Y_TOP_MM), slot_r_mm).to_polygon(max_chord_err=0.05, ccw=False) * MM,
        StadiumLoop((-30.0, PIN_Y_BOT_MM), (-10.0, PIN_Y_BOT_MM), slot_r_mm).to_polygon(max_chord_err=0.05, ccw=False) * MM,
        StadiumLoop((10.0, PIN_Y_BOT_MM), (30.0, PIN_Y_BOT_MM), slot_r_mm).to_polygon(max_chord_err=0.05, ccw=False) * MM,
    ]
    rivet_holes_m = [
        CircleLoop((rx, ry), 1.8).to_polygon(max_chord_err=0.04, ccw=False) * MM
        for rx, ry in RIVETS_MM.values()
    ]

    TEAL = (28, 92, 82)
    BIRCH = (214, 186, 152)
    LASER_EDGE = (108, 68, 46)
    CHARCOAL = (36, 38, 42)
    STEEL = (196, 198, 202)

    # Ply 4 (back): Charcoal back plate
    back_ply = stack.add_ply(
        "back_plate", "Back plate",
        thickness=3.0 * MM,
        regions=[(outer_m, slot_holes_m + rivet_holes_m)],
        color=CHARCOAL, material="matte_black", provenance="synthetic",
        how="100x84 mm rounded-rectangle back plate with 4 stadium slots and 4 corner rivet holes",
    )

    # Ply 3: Check latch plate with vertical c=2 release slots + integral top latch tongue
    latch_outer_mm = np.asarray(
        [
            [-39.0, -30.0],
            [39.0, -30.0],
            [39.0, 29.0],
            [18.0, 29.0],
            [18.0, 50.0],
            [-18.0, 50.0],
            [-18.0, 29.0],
            [-39.0, 29.0],
        ],
        dtype=np.float64,
    )
    latch_window_mm = _rect_mm(-10.0, 10.0, 35.0, 44.0, ccw=False)
    latch_slots_mm = [
        _rect_mm(-12.5, -7.5, PIN_Y_TOP_MM - RELEASE_RISE_MM - 2.5, PIN_Y_TOP_MM + 2.5, ccw=False),
        _rect_mm(27.5, 32.5, PIN_Y_TOP_MM - RELEASE_RISE_MM - 2.5, PIN_Y_TOP_MM + 2.5, ccw=False),
        _rect_mm(-12.5, -7.5, PIN_Y_BOT_MM - RELEASE_RISE_MM - 2.5, PIN_Y_BOT_MM + 2.5, ccw=False),
        _rect_mm(27.5, 32.5, PIN_Y_BOT_MM - RELEASE_RISE_MM - 2.5, PIN_Y_BOT_MM + 2.5, ccw=False),
    ]
    stack.add_ply(
        "check_latch", "Check latch plate",
        thickness=3.0 * MM, gap_before=gap,
        regions=[(latch_outer_mm * MM, [latch_window_mm * MM] + [s * MM for s in latch_slots_mm])],
        color=BIRCH, edge_color=LASER_EDGE, material="birch_ply", joint="latch_rise",
        provenance="synthetic",
        how="check plate with 4 vertical column-2 release slots (+12.0 mm travel) and integral top latch handle",
    )

    # Ply 2: Co-planar left and right 3x5 analytical maze sliders
    stack.add_ply(
        "maze_left", "Left 3x5 maze slider",
        thickness=4.0 * MM, gap_before=gap,
        regions=ml_regions,
        color=BIRCH, edge_color=LASER_EDGE, material="birch_ply", joint="maze_left_y",
        provenance="synthetic",
        how=f"analytical 3x5 grid maze (pitch 10.0 mm, channel 5.0 mm, {ml_stats['rectilinear_edges']} straight edges)",
    )
    stack.add_ply(
        "maze_right", "Right 3x5 maze slider",
        thickness=4.0 * MM,
        same_layer_as="maze_left",
        regions=mr_regions,
        color=BIRCH, edge_color=LASER_EDGE, material="birch_ply", joint="maze_right_y",
        provenance="synthetic",
        how=f"analytical 3x5 grid maze (pitch 10.0 mm, channel 5.0 mm, {mr_stats['rectilinear_edges']} straight edges)",
    )

    # Ply 1 (front): Deep forest-teal front frame with maze viewing windows & 4 stadium slots
    win_l_m = _rounded_rect_mm(-35.5, -4.5, -26.5, 26.5, 3.0, n_arc=6, ccw=False) * MM
    win_r_m = _rounded_rect_mm(4.5, 35.5, -26.5, 26.5, 3.0, n_arc=6, ccw=False) * MM
    # Keep solid cross-bars along the slot tracks by placing 2 upper/lower viewing windows per side
    front_holes_m = [
        _rounded_rect_mm(-35.0, -5.0, 14.5, 27.5, 2.5, n_arc=6, ccw=False) * MM,
        _rounded_rect_mm(5.0, 35.0, 14.5, 27.5, 2.5, n_arc=6, ccw=False) * MM,
        _rounded_rect_mm(-35.0, -5.0, -5.5, 5.5, 2.5, n_arc=6, ccw=False) * MM,
        _rounded_rect_mm(5.0, 35.0, -5.5, 5.5, 2.5, n_arc=6, ccw=False) * MM,
        _rounded_rect_mm(-35.0, -5.0, -27.5, -14.5, 2.5, n_arc=6, ccw=False) * MM,
        _rounded_rect_mm(5.0, 35.0, -27.5, -14.5, 2.5, n_arc=6, ccw=False) * MM,
        *slot_holes_m,
        *rivet_holes_m,
    ]
    front_ply = stack.add_ply(
        "front_frame", "Front frame",
        thickness=3.0 * MM, gap_before=gap,
        regions=[(outer_m, front_holes_m)],
        color=TEAL, edge_color=LASER_EDGE, material="painted_wood", provenance="synthetic",
        how="100x84 mm rounded-rectangle front frame with 6 viewing windows, 4 stadium slots, and 4 rivet holes",
    )
    del win_l_m, win_r_m

    # Fasteners: 4 steel follower pins (Ø 3.0 mm shaft, Ø 8.0 mm cap) + 4 corner rivets
    z_bot = back_ply.z_center - 0.5 * back_ply.thickness
    z_top = front_ply.z_center + 0.5 * front_ply.thickness
    z_mid = 0.5 * (z_bot + z_top)
    shaft_len = z_top - z_bot
    pin_layer = stack._layer_count
    stack._layer_count += 1

    for pid, px_mm, py_mm, jid in [
        ("pin_tl", LEFT_ORIGIN_X_MM, PIN_Y_TOP_MM, "top_x"),
        ("pin_tr", RIGHT_ORIGIN_X_MM, PIN_Y_TOP_MM, "top_x"),
        ("pin_bl", LEFT_ORIGIN_X_MM, PIN_Y_BOT_MM, "bot_x"),
        ("pin_br", RIGHT_ORIGIN_X_MM, PIN_Y_BOT_MM, "bot_x"),
    ]:
        pm = pin_mesh(
            [px_mm * MM, py_mm * MM, z_mid], [0, 0, 1],
            shaft_radius=SHAFT_RADIUS_MM * MM, shaft_length=shaft_len,
            head_radius=CAP_RADIUS_MM * MM, head_height=2.0 * MM,
        )
        stack.add_mesh_part(
            pid, f"Follower pin ({pid})", pm,
            layer_index=pin_layer, color=STEEL, material="steel", joint=jid,
            provenance="synthetic",
            how="steel follower pin (Ø 3.0 mm shaft, Ø 8.0 mm cap) riding in 3x5 maze channel",
        )

    for rid, (rx, ry) in RIVETS_MM.items():
        rm = pin_mesh(
            [rx * MM, ry * MM, z_mid], [0, 0, 1],
            shaft_radius=1.6 * MM, shaft_length=shaft_len,
            head_radius=3.5 * MM, head_height=1.6 * MM,
        )
        stack.add_mesh_part(
            rid, f"Corner rivet ({rid})", rm,
            layer_index=pin_layer, color=STEEL, material="steel",
            provenance="synthetic",
            how="corner structural rivet clamping front frame and back plate",
        )

    # 4. Build tracks (explode, solve, release, reverse_to_locked) + continuous 20 s sequence
    q0 = np.asarray(solve_doc["path_mm"][0], dtype=np.float64)
    solve_rel_m = [(np.asarray(q, dtype=np.float64) - q0) * MM for q in solve_doc["path_mm"]]

    # Build solve track directly via v2s.mechanism.path_to_track (12 moves * 0.01 m @ 0.025 m/s + holds)
    tr_solve = path_to_track(
        mech,
        solve_rel_m,
        track_id="solve",
        speed=0.025,
        interpolation="smoothstep",
        hold_start=0.5,
        hold_end=0.5,
    )
    for kf in tr_solve["keyframes"]:
        kf["joints"]["latch_rise"] = 0.0

    q_end_joints = dict(tr_solve["keyframes"][-1]["joints"])
    tr_release = {
        "id": "release",
        "interpolation": "smoothstep",
        "duration": 2.5,
        "keyframes": [
            {"t": 0.0, "joints": {**q_end_joints, "latch_rise": 0.0}},
            {"t": 0.3, "joints": {**q_end_joints, "latch_rise": 0.0}},
            {"t": 1.5, "joints": {**q_end_joints, "latch_rise": round(RELEASE_RISE_MM * MM, 6)}},
            {"t": 2.5, "joints": {**q_end_joints, "latch_rise": round(RELEASE_RISE_MM * MM, 6)}},
        ],
    }

    tr_rev_solve = reverse_track(tr_solve, track_id="reverse_solve")
    tr_reverse = {
        "id": "reverse_to_locked",
        "interpolation": "smoothstep",
        "duration": 4.0,
        "keyframes": [
            {"t": 0.0, "joints": {**q_end_joints, "latch_rise": round(RELEASE_RISE_MM * MM, 6)}},
            {"t": 0.8, "joints": {**q_end_joints, "latch_rise": 0.0}},
        ] + [
            {
                "t": round(0.8 + 3.2 * (kf["t"] / max(tr_rev_solve["duration"], 1e-6)), 4),
                "joints": {**kf["joints"], "latch_rise": 0.0},
            }
            for kf in tr_rev_solve["keyframes"][1:]
        ],
    }

    ply_only = [p for p in stack.parts if p.layer_index < pin_layer]
    tr_explode_check = explode_track(
        {p.id: [0.0, 0.0, 0.0] for p in ply_only},
        {p.id: [0.0, 0.0, 0.022 * p.layer_index] for p in ply_only},
        duration=1.5,
        hold_exploded=2.0,
        reassemble=True,
    )
    ok_exp, cols_exp = verify_exploded_track_no_intersection(ply_only, tr_explode_check, samples=40)
    if not ok_exp:
        raise RuntimeError(f"Exploded view intersection failure: {cols_exp}")
    if not all(p.mesh.is_watertight for p in stack.parts):
        raise RuntimeError("Non-watertight mesh in synthetic planar maze stack")

    stack.export(model_dir, explode_spacing=0.024, extra_tracks=[tr_solve, tr_release, tr_reverse])

    # Build continuous 20 s looping sequence with time-aware Catmull-Rom camera
    bounds = np.vstack([p.mesh.bounds for p in stack.parts])
    bmin, bmax = bounds.min(axis=0), bounds.max(axis=0)
    # World (+Z up) -> glTF (+Y up): (x, z, -y)
    center_gltf = [
        float(0.5 * (bmin[0] + bmax[0])),
        float(0.5 * (bmin[2] + bmax[2])),
        float(-0.5 * (bmin[1] + bmax[1])),
    ]
    size_gltf = [
        float(bmax[0] - bmin[0]),
        float(bmax[2] - bmin[2]),
        float(bmax[1] - bmin[1]),
    ]
    seq = build_oneshot_sequence(
        center_gltf,
        size_gltf,
        sequence_id="oneshot",
        name="Synthetic 3x5 Twin-Slider Planar Maze (20 s)",
        explode_height=0.125,
        duration=20.0,
        fps=30,
        beats=(2.5, 5.0, 6.0, 2.5, 4.0),
    )
    seq["camera"]["loop"] = True
    seq["annotations"] = [
        {
            "id": "check_latch_callout",
            "text": "Check latch",
            "subtext": "hidden in the assembled view",
            "targets": ["check_latch"],
            "screenPos": [0.64, 0.62],
            "start": 4.2,
            "end": 5.8,
            "fade": 0.25,
        }
    ]
    seq_path = model_dir / "sequence.json"
    seq_path.write_text(json.dumps(seq, indent=2) + "\n")

    # 5. Write sample.json with licences and SHA-256 checksums
    tracked_files = [
        "maps/maze_left_grid.json",
        "maps/maze_right_grid.json",
        "maps/maze_left_labels.png",
        "maps/maze_right_labels.png",
        "model/scene.glb",
        "model/parts.json",
        "model/mechanism.json",
        "model/sequence.json",
        "model/search_result.json",
    ]
    media_files = [
        "maps/maze_left_labels.png",
        "maps/maze_right_labels.png",
    ]
    sample_doc = {
        "id": "planar-maze-synthetic",
        "title": "Synthetic 3x5 Twin-Slider Planar Maze",
        "get": "generated directly in-repo by python samples/planar-maze-synthetic/generate.py",
        "license_assets": "CC-BY-4.0",
        "license_code": "MIT",
        "generator": "generate.py",
        "grid": {"rows": 5, "cols": 3, "pitch_mm": PITCH_MM, "channel_width_mm": CHANNEL_W_MM},
        "shaft_radius_mm": SHAFT_RADIUS_MM,
        "solve": {
            "start_grid": solve_doc["start_grid"],
            "goal_grid": solve_doc["goal_grid"],
            "moves": solve_doc["moves"],
            "reachable_states": solve_doc["reachable_states"],
            "total_grid_states": solve_doc["total_grid_states"],
        },
        "parts_count": len(stack.parts),
        "all_watertight": True,
        "explode_no_intersection": True,
        "media": [
            {
                "file": rel,
                "bytes": (sample_dir / rel).stat().st_size,
                "sha256": _sha256(sample_dir / rel),
            }
            for rel in media_files
        ],
        "files": [
            {
                "file": rel,
                "bytes": (sample_dir / rel).stat().st_size,
                "sha256": _sha256(sample_dir / rel),
            }
            for rel in tracked_files
        ],
    }
    (sample_dir / "sample.json").write_text(json.dumps(sample_doc, indent=2) + "\n")

    if package_viewer_dir is not None:
        package_app(
            package_viewer_dir,
            scene_glb=model_dir / "scene.glb",
            parts_json=model_dir / "parts.json",
            mechanism_json=model_dir / "mechanism.json",
            sequence_json=seq_path,
            title="Synthetic 3x5 Twin-Slider Planar Maze",
        )

    return sample_doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output sample directory (default: directory of this script)",
    )
    ap.add_argument(
        "--package-viewer",
        type=Path,
        default=None,
        help="Optional output directory to package a self-contained stage-8 viewer app",
    )
    args = ap.parse_args()
    doc = generate_sample(args.out, package_viewer_dir=args.package_viewer)
    print(
        f"Generated {doc['id']}: {doc['parts_count']} watertight parts, "
        f"3x5 raster BFS solved in {doc['solve']['moves']} moves "
        f"({doc['solve']['reachable_states']}/{doc['solve']['total_grid_states']} reachable)"
    )


if __name__ == "__main__":
    main()
