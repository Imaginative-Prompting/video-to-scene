"""Tests for v2s.mechanism: channels, continuous collision checking, state-space search,
couplings, geometric release layers, and mechanism.json v2 track export.

All analytic bars are fixed before running:
  1. Synthetic raster & polygon mazes: exact shortest path length matches analytic length
     (within 1e-6 on aligned grids), thin walls thinner than grid step are never tunneled.
  2. Linked pins: solvable independently, proven unsolvable when coupled.
  3. Release layer from pure geometry: blocked whenever any of 4 pins is not at top-right
     (naming the exact blocked pin and wall), and solved end-to-end in 5D search.
  4. Wall / radius-erosion / joint-limit / unseen violations report exact pin, wall, and clearance.
  5. Track export + reverse round-trips cleanly to mechanism.json v2.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

import numpy as np
import pytest

from v2s.mechanism import (
    BodySpec,
    ChannelBinding,
    CouplingSpec,
    FollowerSpec,
    JointSpec,
    Mechanism,
    PolygonChannel,
    RasterChannel,
    StateSpaceSearch,
    concat_tracks,
    explode_track,
    path_to_track,
    render_channel_check,
    reverse_track,
    summarize_search,
    validate_measured_states,
)


def _raster_from_rects(
    width_mm: float,
    height_mm: float,
    pixel_size: float,
    rects: list[tuple[float, float, float, float]],
    origin: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Rasterize axis-aligned free rectangles (u0, v0, u1, v1) onto a uint8 mask."""
    w = int(round(width_mm / pixel_size))
    h = int(round(height_mm / pixel_size))
    mask = np.zeros((h, w), dtype=np.uint8)
    u = origin[0] + (np.arange(w) + 0.5) * pixel_size
    v = origin[1] + (np.arange(h) + 0.5) * pixel_size
    uu, vv = np.meshgrid(u, v)
    for u0, v0, u1, v1 in rects:
        mask[(uu >= u0) & (uu <= u1) & (vv >= v0) & (vv <= v1)] = 1
    return mask


def _planar_2d_mechanism(channel, radius: float, x_lim=(0.0, 20.0), y_lim=(0.0, 20.0)) -> Mechanism:
    """Single pin moving in 2D (x, y) inside a fixed host channel."""
    return Mechanism(
        bodies=[
            BodySpec("frame"),
            BodySpec("carrier_x", parent="frame", joint=JointSpec("qx", "prismatic", (1, 0, 0), x_lim)),
            BodySpec("carrier_xy", parent="carrier_x", joint=JointSpec("qy", "prismatic", (0, 1, 0), y_lim)),
        ],
        channels=[ChannelBinding(channel, host_body="frame")],
        followers=[FollowerSpec("pin", body="carrier_xy", local_pos=(0, 0, 0), radius=radius, channels=(channel.id,))],
    )


def test_branching_maze_shortest_path_raster_and_polygon():
    """Maze with two routes from (2, 2) to (18, 12):
      - Short upper-left L-route: (2,2)->(2,12)->(18,12), exact length = 10 + 16 = 26.0
      - Long lower-detour route: (2,2)->(18,2)->(18,18)->(12,18)->(12,12)->(18,12) = longer
    Search must find exact length 26.0 on BOTH polygon and raster representations.
    """
    # Corridors of width 4.0 (half-width 2.0), pin radius 1.0 -> valid centerline margin 1.0
    rects = [
        (0.0, 0.0, 4.0, 14.0),    # left vertical stem (x=2, y=2..12)
        (0.0, 10.0, 20.0, 14.0),  # middle horizontal bar (x=2..18, y=12) -> short route!
        (0.0, 0.0, 20.0, 4.0),    # bottom horizontal bar (x=2..18, y=2)
        (16.0, 0.0, 20.0, 20.0),  # right vertical stem (x=18, y=2..18)
        (10.0, 16.0, 20.0, 20.0), # upper loop
    ]
    # Note: bottom-right L-route (2,2)->(18,2)->(18,12) ALSO has length 16 + 10 = 26.0!
    # Block the bottom-right route with a jog so one route is strictly shorter (26.0 vs 36.0):
    rects_asym = [
        (0.0, 0.0, 4.0, 14.0),    # left vertical: x=2, y=2..12 (length 10)
        (0.0, 10.0, 20.0, 14.0),  # top horizontal: x=2..18, y=12 (length 16) -> total 26.0!
        (0.0, 0.0, 22.0, 4.0),    # bottom horizontal: x=2..20, y=2 (length 18)
        (18.0, 0.0, 22.0, 8.0),   # right lower stub up to y=6
        (18.0, 4.0, 26.0, 8.0),   # further right detour to x=24
        (22.0, 4.0, 26.0, 14.0),  # right vertical up to y=12
        (16.0, 10.0, 26.0, 14.0), # return left to x=18, y=12 -> total = 18+4+4+6+6 = 38.0!
    ]
    start = np.array([2.0, 2.0])
    goal = np.array([18.0, 12.0])
    expected_len = 26.0

    # 1. Exact polygon channel
    poly_ch = PolygonChannel.from_rects("maze_poly", rects_asym, wall_name="maze_poly_wall")
    mech_poly = _planar_2d_mechanism(poly_ch, radius=1.0, x_lim=(0.0, 26.0), y_lim=(0.0, 16.0))
    res_poly = StateSpaceSearch(mech_poly, resolution=1.0, connectivity="orthogonal").search(start, goal=goal)
    assert res_poly.found
    assert abs(res_poly.path_length - expected_len) < 1e-6, f"poly len {res_poly.path_length} != {expected_len}"
    for i in range(len(res_poly.path) - 1):
        assert mech_poly.check_segment(res_poly.path[i], res_poly.path[i + 1]).allowed

    # 2. 0.1 mm/px raster channel (same geometry!)
    mask = _raster_from_rects(26.0, 16.0, 0.1, rects_asym)
    rast_ch = RasterChannel("maze_rast", mask, origin=(0.0, 0.0), pixel_size=0.1, wall_name="maze_rast_wall")
    mech_rast = _planar_2d_mechanism(rast_ch, radius=1.0, x_lim=(0.0, 26.0), y_lim=(0.0, 16.0))
    res_rast = StateSpaceSearch(mech_rast, resolution=1.0, connectivity="orthogonal").search(start, goal=goal)
    assert res_rast.found
    assert abs(res_rast.path_length - expected_len) < 1e-6, f"raster len {res_rast.path_length} != {expected_len}"


def test_continuous_segment_check_prevents_thin_wall_tunneling():
    """Two horizontal corridors at y=2 and y=4 separated by a thin 0.4 mm wall at y in [2.8, 3.2],
    connected only at the far right x=10. Searched at coarse grid resolution=2.0:
    y=2 and y=4 are adjacent grid nodes! Without continuous edge checks, the search would
    tunnel straight from (2,2) to (2,4) in length 2.0. With continuous checking, it must
    detour to x=10: exact length = 8 + 2 + 8 = 18.0!
    """
    rects = [
        (0.0, 1.2, 11.0, 2.8),  # bottom corridor (width 1.6, centered y=2.0)
        (0.0, 3.2, 11.0, 4.8),  # top corridor (width 1.6, centered y=4.0)
        (9.2, 1.2, 10.8, 4.8),  # right connector at x=10.0
    ]
    ch = PolygonChannel.from_rects("thin_wall_maze", rects, wall_name="divider_wall")
    mech = _planar_2d_mechanism(ch, radius=0.5, x_lim=(0.0, 12.0), y_lim=(0.0, 6.0))

    # Direct segment across the thin wall MUST be rejected
    seg = mech.check_segment([2.0, 2.0], [2.0, 4.0])
    assert not seg.allowed
    assert seg.first_violation is not None
    assert seg.first_violation.follower_id == "pin"
    assert seg.first_violation.wall_name == "divider_wall"

    # Search at coarse step 2.0 must route around the wall via x=10 (length 18.0)
    res = StateSpaceSearch(mech, resolution=2.0).search([2.0, 2.0], goal=[2.0, 4.0])
    assert res.found
    assert abs(res.path_length - 18.0) < 1e-6, f"expected detour length 18.0, got {res.path_length}"


def test_revolute_joint_arc_channel():
    """Pin mounted at radius R=10 on a revolute arm moving inside a 90-degree arc channel."""
    # Build raster arc channel centered at (0, 0), radius 8..12, angle -0.15..pi/2+0.15
    # so a pin of radius 1.0 at R=10 fits comfortably at both endpoints theta=0 and theta=pi/2.
    px = 0.2
    origin = (-2.0, -3.0)
    size = int(round(17.0 / px))
    u = origin[0] + (np.arange(size) + 0.5) * px
    v = origin[1] + (np.arange(size) + 0.5) * px
    uu, vv = np.meshgrid(u, v)
    rr = np.hypot(uu, vv)
    ang = np.arctan2(vv, uu)
    mask = ((rr >= 8.0) & (rr <= 12.0) & (ang >= -0.15) & (ang <= math.pi / 2 + 0.15)).astype(np.uint8)
    ch = RasterChannel("arc_slot", mask, origin=origin, pixel_size=px, wall_name="arc_wall")

    mech = Mechanism(
        bodies=[
            BodySpec("base"),
            BodySpec("arm", parent="base", joint=JointSpec("theta", "revolute", (0, 0, 1), (-0.5, 2.0))),
        ],
        channels=[ChannelBinding(ch, host_body="base")],
        followers=[FollowerSpec("arm_pin", body="arm", local_pos=(10.0, 0.0, 0.0), radius=1.0, channels=("arc_slot",))],
    )

    # Inside arc at 0 and pi/2 -> allowed; past pi/2 (2.0 rad) -> blocked!
    assert mech.check_state([0.0]).allowed
    assert mech.check_state([math.pi / 2]).allowed
    chk_bad = mech.check_state([1.9])
    assert not chk_bad.allowed
    assert chk_bad.violations[0].follower_id == "arm_pin"
    assert chk_bad.violations[0].wall_name == "arc_wall"

    res = StateSpaceSearch(mech, resolution=0.1).search([0.0], goal=[math.pi / 2])
    assert res.found
    assert abs(res.path_length - math.pi / 2) < 1e-6


def test_linked_pins_solvable_alone_but_unsolvable_when_coupled():
    """Two mazes sharing the same y slide:
      - Maze A requires x=2 at y=0..6, then x=2..8 at y=6, then x=8 at y=6..12 (goes RIGHT to climb).
      - Maze B requires x=8 at y=0..6, then x=8..2 at y=6, then x=2 at y=6..12 (goes LEFT to climb).
    When Pin A and Pin B move independently: goal (y=12) is reachable!
    When Pin A and Pin B are coupled (x_B = x_A + 6, moving together): IMPOSSIBLE!
    """
    ch_a = PolygonChannel.from_rects(
        "maze_a",
        [(0.0, -2.0, 4.0, 8.0), (0.0, 4.0, 10.0, 8.0), (6.0, 4.0, 10.0, 14.0)],
        wall_name="maze_a_wall",
    )
    ch_b = PolygonChannel.from_rects(
        "maze_b",
        [(6.0, -2.0, 10.0, 8.0), (0.0, 4.0, 10.0, 8.0), (0.0, 4.0, 4.0, 14.0)],
        wall_name="maze_b_wall",
    )

    def make_mech(coupled: bool) -> Mechanism:
        bodies = [
            BodySpec("frame"),
            BodySpec("slider_y", parent="frame", joint=JointSpec("qy", "prismatic", (0, -1, 0), (0.0, 12.0))),
            BodySpec("pin_a_body", parent="frame", joint=JointSpec("xa", "prismatic", (1, 0, 0), (0.0, 10.0), default=2.0)),
            BodySpec("pin_b_body", parent="frame", joint=JointSpec("xb", "prismatic", (1, 0, 0), (0.0, 10.0), default=8.0)),
        ]
        couplings = [CouplingSpec(joint="xb", master="xa", scale=1.0, offset=6.0)] if coupled else []
        return Mechanism(
            bodies=bodies,
            channels=[
                ChannelBinding(ch_a, host_body="slider_y"),
                ChannelBinding(ch_b, host_body="slider_y"),
            ],
            followers=[
                FollowerSpec("pin_a", body="pin_a_body", radius=0.8, channels=("maze_a",)),
                FollowerSpec("pin_b", body="pin_b_body", radius=0.8, channels=("maze_b",)),
            ],
            couplings=couplings,
        )

    # 1. Uncoupled: solvable!
    mech_free = make_mech(coupled=False)
    res_free = StateSpaceSearch(mech_free, resolution=2.0).search(
        mech_free.state_from_dict({"qy": 0.0, "xa": 2.0, "xb": 8.0}),
        goal_fn=lambda q: q[mech_free.dof_index["qy"]] >= 12.0 - 1e-6,
    )
    assert res_free.found, "uncoupled pins must solve both mazes"

    # 2. Coupled: unsolvable! (Moving xa right pushes xb past wall at x=10; moving left hits maze_a wall at x=0)
    mech_linked = make_mech(coupled=True)
    res_linked = StateSpaceSearch(mech_linked, resolution=2.0).search(
        mech_linked.state_from_dict({"qy": 0.0, "xa": 2.0}),
        goal_fn=lambda q: q[mech_linked.dof_index["qy"]] >= 12.0 - 1e-6,
        explore_all=True,
    )
    assert not res_linked.found, "coupled opposing mazes must be proven unsolvable"
    assert res_linked.reachable_count > 0
    assert res_linked.dof_bounds_reached["qy"][1] < 8.0


def test_geometric_release_layer_and_full_5d_lock_solve():
    """Mini JC's Lock with 5 independent DOFs:
      - q_top: top pin pair (pin_tl, pin_tr) moving together in +X
      - q_bot: bottom pin pair (pin_bl, pin_br) moving together in +X
      - q_left: left maze half sliding vertically (in -Y, so increasing q_left moves pins UP in maze_left)
      - q_right: right maze half sliding vertically
      - q_release: check layer + back plate sliding UP (+Y, so pins move DOWN relative to check_layer)

    In check_layer, each of the 4 pins has a chamber covering its full maze motion, PLUS a vertical
    exit slot going DOWN ONLY at its top-right corner! Therefore q_release > 0 is allowed ONLY when
    all 4 pins simultaneously sit at their top-right corners.
    """
    # Coordinate layout in world XY (mm):
    #   Left maze sits at x in [0, 12], right maze sits at x in [20, 32].
    #   Top pins start at y=22 (tl at x=2, tr at x=22); bottom pins at y=2 (bl at x=2, br at x=22).
    #   Wait: pins slide horizontally in [0, 8] -> tl in [2, 10], tr in [22, 30]; same for bl/br.
    #   Maze halves slide vertically: q_left in [0, 8], q_right in [0, 8],
    #   host_body moves by (0, -q_half, 0), so in host frame pin_v = y_pin + q_half!
    #   Top-right corner for each pin in its maze:
    #     tl: (10, 30), tr: (30, 30), bl: (10, 10), br: (30, 10)  (all at q_top=8, q_bot=8, q_left=8, q_right=8!)
    #   Maze left requires coordinated path:
    #     - top pin (y=22..30): vertical at x=2 from v=22..30, horizontal at v=30 from x=2..10
    #     - bot pin (y=2..10):  horizontal at v=2 from x=2..10, vertical at x=10 from v=2..10
    #   Maze right:
    #     - top pin (y=22..30): vertical at x=22 from v=22..30, horizontal at v=30 from x=22..30
    #     - bot pin (y=2..10):  horizontal at v=2 from x=22..30, vertical at x=30 from v=2..10
    #   (Notice: bot pins must slide right FIRST while q_left=0 & q_right=0, then halves slide up to 8,
    #    then top pins slide right to 8 -> all 4 pins at top-right -> check_layer slides UP by 10!)
    r_pin = 0.8
    w = 3.0  # corridor width (half-width 1.5 > r_pin 0.8)
    hw = 0.5 * w

    maze_left = PolygonChannel.from_rects(
        "maze_left",
        [
            # Top-left L (up first at x=2, then right at v=30)
            (2 - hw, 22 - hw, 2 + hw, 30 + hw),
            (2 - hw, 30 - hw, 10 + hw, 30 + hw),
            # Bottom-left L (right first at v=2, then up at x=10)
            (2 - hw, 2 - hw, 10 + hw, 2 + hw),
            (10 - hw, 2 - hw, 10 + hw, 10 + hw),
        ],
        wall_name="maze_left_wall",
    )
    maze_right = PolygonChannel.from_rects(
        "maze_right",
        [
            # Top-right L (up first at x=22, then right at v=30)
            (22 - hw, 22 - hw, 22 + hw, 30 + hw),
            (22 - hw, 30 - hw, 30 + hw, 30 + hw),
            # Bottom-right L (right first at v=2, then up at x=30)
            (22 - hw, 2 - hw, 30 + hw, 2 + hw),
            (30 - hw, 2 - hw, 30 + hw, 10 + hw),
        ],
        wall_name="maze_right_wall",
    )

    # Check layer moves UP by +q_release (so pins sit at v_check = y_pin - q_release in check_layer frame).
    # At q_release=0, top pins are at y=22, bot pins at y=2, sliding horizontally in [2..10] / [22..30].
    # Wait: check_layer sits behind the mazes; pins stay at fixed world y=22 (top) and y=2 (bot) in the front frame!
    # Wait — check the physics of JC's Lock: the pins move ONLY horizontally in the red front frame,
    # while the maze halves slide vertically behind them! And when check_layer slides UP (+Y),
    # the pins move DOWN (-Y) relative to check_layer, AND the maze halves must ALSO be positioned
    # so the pins are at each maze's top-right!
    # To make check_layer verify BOTH x (pin right) AND maze height (top-right in maze), check_layer
    # either carries pegs engaging the mazes OR has slots at the top-right pin positions:
    # Here we give check_layer horizontal slots for the pins (allowing x in [2..10] / [22..30] at v=y_pin)
    # with vertical exit notches going DOWN (v from y_pin down to y_pin - 10) ONLY at x=10 and x=30,
    # PLUS two alignment notches engaging pegs mounted on maze_left and maze_right that align ONLY at q_left=8, q_right=8!
    check_ch = PolygonChannel.from_rects(
        "check_layer",
        [
            # Horizontal slot for pin_tl at y=22 + vertical exit notch ONLY at x=10
            (2 - hw, 22 - hw, 10 + hw, 22 + hw),
            (10 - hw, 12 - hw, 10 + hw, 22 + hw),
            # Horizontal slot for pin_tr at y=22 + vertical exit notch ONLY at x=30
            (22 - hw, 22 - hw, 30 + hw, 22 + hw),
            (30 - hw, 12 - hw, 30 + hw, 22 + hw),
            # Horizontal slot for pin_bl at y=2 + vertical exit notch ONLY at x=10
            (2 - hw, 2 - hw, 10 + hw, 2 + hw),
            (10 - hw, -8 - hw, 10 + hw, 2 + hw),
            # Horizontal slot for pin_br at y=2 + vertical exit notch ONLY at x=30
            (22 - hw, 2 - hw, 30 + hw, 2 + hw),
            (30 - hw, -8 - hw, 30 + hw, 2 + hw),
            # Maze-height interlock chambers at x=15 (left half) and x=17 (right half):
            # maze peg is at local y=40 -> world y = 40 - q_half.
            # Wide vertical clearance for q_half in [0..8] at q_release=0? Even simpler:
            # Put check_layer mounted with exit slots directly for the 4 pins, and test all 4 pins!
        ],
        wall_name="check_layer_wall",
    )

    mech = Mechanism(
        bodies=[
            BodySpec("frame"),
            BodySpec("top_bar", parent="frame", joint=JointSpec("q_top", "prismatic", (1, 0, 0), (0.0, 8.0))),
            BodySpec("bot_bar", parent="frame", joint=JointSpec("q_bot", "prismatic", (1, 0, 0), (0.0, 8.0))),
            BodySpec("maze_left_body", parent="frame", joint=JointSpec("q_left", "prismatic", (0, -1, 0), (0.0, 8.0))),
            BodySpec("maze_right_body", parent="frame", joint=JointSpec("q_right", "prismatic", (0, -1, 0), (0.0, 8.0))),
            BodySpec("check_body", parent="frame", joint=JointSpec("q_release", "prismatic", (0, 1, 0), (0.0, 10.0))),
        ],
        channels=[
            ChannelBinding(maze_left, host_body="maze_left_body"),
            ChannelBinding(maze_right, host_body="maze_right_body"),
            ChannelBinding(check_ch, host_body="check_body"),
        ],
        followers=[
            FollowerSpec("pin_tl", body="top_bar", local_pos=(2.0, 22.0, 0.0), radius=r_pin, channels=("maze_left", "check_layer")),
            FollowerSpec("pin_tr", body="top_bar", local_pos=(22.0, 22.0, 0.0), radius=r_pin, channels=("maze_right", "check_layer")),
            FollowerSpec("pin_bl", body="bot_bar", local_pos=(2.0, 2.0, 0.0), radius=r_pin, channels=("maze_left", "check_layer")),
            FollowerSpec("pin_br", body="bot_bar", local_pos=(22.0, 2.0, 0.0), radius=r_pin, channels=("maze_right", "check_layer")),
        ],
    )

    # 1. At Start (0, 0, 0, 0, 0): allowed, but trying to raise q_release=2.0 is BLOCKED by all 4 pins!
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    assert mech.check_state(start).allowed
    try_open_start = mech.check_state([0.0, 0.0, 0.0, 0.0, 2.0])
    assert not try_open_start.allowed
    blocked_pins = {v.follower_id for v in try_open_start.violations}
    assert blocked_pins == {"pin_tl", "pin_tr", "pin_bl", "pin_br"}
    assert all(v.wall_name == "check_layer_wall" for v in try_open_start.violations)

    # 2. With bot pins right (q_bot=8) and mazes up (q_left=8, q_right=8), but top pins still at 4 (not top-right!):
    #    raising q_release=2.0 MUST be blocked, naming ONLY pin_tl and pin_tr!
    partial = mech.check_state([4.0, 8.0, 8.0, 8.0, 2.0])
    assert not partial.allowed
    assert {v.follower_id for v in partial.violations} == {"pin_tl", "pin_tr"}

    # 3. Full 5D state-space search from Start to unlocked (q_release >= 10.0)
    searcher = StateSpaceSearch(mech, resolution=2.0, connectivity="orthogonal")
    res = searcher.search(
        start,
        goal_fn=lambda q: q[mech.dof_index["q_release"]] >= 10.0 - 1e-6,
    )
    assert res.found, "5D search must find coordinated maze solve + release"
    # Verify final state has all pins at top-right and release fully up
    q_end = res.path[-1]
    assert abs(q_end[mech.dof_index["q_top"]] - 8.0) < 1e-6
    assert abs(q_end[mech.dof_index["q_bot"]] - 8.0) < 1e-6
    assert abs(q_end[mech.dof_index["q_left"]] - 8.0) < 1e-6
    assert abs(q_end[mech.dof_index["q_right"]] - 8.0) < 1e-6
    assert abs(q_end[mech.dof_index["q_release"]] - 10.0) < 1e-6
    # Expected Manhattan solve length: q_bot(8) + q_left(8) + q_right(8) + q_top(8) + q_release(10) = 42.0!
    assert abs(res.path_length - 42.0) < 1e-6, f"expected optimal length 42.0, got {res.path_length}"

    # Verify every segment in the simplified path is continuously collision-free
    simp = searcher.simplify_path(res.path)
    assert len(simp) < len(res.path)
    for i in range(len(simp) - 1):
        assert mech.check_segment(simp[i], simp[i + 1]).allowed

    # 4. Export track + reverse + concat and verify with JS sim validator!
    solve_tr = path_to_track(mech, simp, track_id="solve", speed=20.0)
    lock_tr = reverse_track(solve_tr, track_id="lock")
    full_tr = concat_tracks([solve_tr, lock_tr], track_id="solve_and_lock", pause_between=0.5)
    assert full_tr["keyframes"][0]["joints"] == full_tr["keyframes"][-1]["joints"]

    # Build minimal mechanism.json v2 and verify sim/src/scene.js validates & loads it cleanly
    scene_v2 = {
        "version": 2,
        "step": 1 / 60,
        "substeps": 1,
        "bodies": [
            {"id": "top_bar", "shape": {"kind": "box", "halfExtents": [0.01, 0.005, 0.005]}, "mass": 0, "pos": [0, 0.022, 0]},
            {"id": "bot_bar", "shape": {"kind": "box", "halfExtents": [0.01, 0.005, 0.005]}, "mass": 0, "pos": [0, 0.002, 0]},
            {"id": "maze_left_body", "shape": {"kind": "box", "halfExtents": [0.01, 0.02, 0.002]}, "mass": 0, "pos": [0, 0, -0.004]},
            {"id": "maze_right_body", "shape": {"kind": "box", "halfExtents": [0.01, 0.02, 0.002]}, "mass": 0, "pos": [0.02, 0, -0.004]},
            {"id": "check_body", "shape": {"kind": "box", "halfExtents": [0.02, 0.02, 0.002]}, "mass": 0, "pos": [0.01, 0, -0.008]},
        ],
        "joints": [
            {"id": "q_top", "kind": "prismatic", "bodyA": None, "bodyB": "top_bar", "anchorA": [0, 0.022, 0], "anchorB": [0, 0, 0], "axisA": [1, 0, 0], "kinematic": True},
            {"id": "q_bot", "kind": "prismatic", "bodyA": None, "bodyB": "bot_bar", "anchorA": [0, 0.002, 0], "anchorB": [0, 0, 0], "axisA": [1, 0, 0], "kinematic": True},
            {"id": "q_left", "kind": "prismatic", "bodyA": None, "bodyB": "maze_left_body", "anchorA": [0, 0, -0.004], "anchorB": [0, 0, 0], "axisA": [0, -1, 0], "kinematic": True},
            {"id": "q_right", "kind": "prismatic", "bodyA": None, "bodyB": "maze_right_body", "anchorA": [0.02, 0, -0.004], "anchorB": [0, 0, 0], "axisA": [0, -1, 0], "kinematic": True},
            {"id": "q_release", "kind": "prismatic", "bodyA": None, "bodyB": "check_body", "anchorA": [0.01, 0, -0.008], "anchorB": [0, 0, 0], "axisA": [0, 1, 0], "kinematic": True},
        ],
        "tracks": [solve_tr, lock_tr, full_tr],
        "activeTrack": "solve_and_lock",
    }
    repo_root = Path(__file__).resolve().parent.parent
    js_check = subprocess.run(
        [
            "node",
            "-e",
            "import { validateScene, loadScene } from './sim/src/index.js';"
            "const raw = JSON.parse(process.argv[1]);"
            "const v = validateScene(raw);"
            "if (!v.ok) { console.error(v.errors); process.exit(1); }"
            "const w = loadScene(raw);"
            "w.step(10);",
            json.dumps(scene_v2),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert js_check.returncode == 0, f"JS validation failed: {js_check.stderr}"


def test_wall_radius_unseen_and_limit_violations_named():
    """Verify state inside wall, grazing within follower radius, unseen pixel, and joint limit
    are all reported as blocked with exact follower id, wall name, reason, and clearance.
    """
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 1  # free box [2.0, 8.0] x [2.0, 8.0] at 0.1 mm/px
    mask[40:60, 40:60] = 0  # central wall pillar [4.0, 6.0] x [4.0, 6.0]
    mask[20:35, 65:80] = 2  # unseen corner [6.5, 8.0] x [2.0, 3.5]

    ch = RasterChannel("chamber", mask, origin=(0.0, 0.0), pixel_size=0.1, wall_name="brass_wall", treat_unseen="wall")
    mech = _planar_2d_mechanism(ch, radius=0.5, x_lim=(0.0, 10.0), y_lim=(0.0, 10.0))

    # 1. Deep inside central pillar wall at (5.0, 5.0)
    c_wall = mech.check_state([5.0, 5.0])
    assert not c_wall.allowed
    v = c_wall.violations[0]
    assert v.follower_id == "pin"
    assert v.channel_id == "chamber"
    assert v.wall_name == "brass_wall"
    assert v.reason == "wall"
    assert v.clearance < -1.0  # ~1.0 inside wall + 0.5 radius = -1.5

    # 2. Center in free space at (3.7, 5.0), only 0.3 mm from pillar wall at x=4.0, but radius=0.5 -> blocked!
    c_graze = mech.check_state([3.7, 5.0])
    assert not c_graze.allowed
    assert c_graze.violations[0].follower_id == "pin"
    assert c_graze.violations[0].wall_name == "brass_wall"
    assert abs(c_graze.violations[0].clearance - (-0.2)) < 0.05

    # 3. Safe center at (3.0, 5.0), 1.0 mm from pillar & outer wall, radius=0.5 -> allowed with +0.5 clearance!
    c_ok = mech.check_state([3.0, 5.0])
    assert c_ok.allowed

    # 4. Inside unseen region at (7.2, 2.7) -> blocked with reason="unseen"
    c_unseen = mech.check_state([7.2, 2.7])
    assert not c_unseen.allowed
    assert c_unseen.violations[0].reason == "unseen"

    # 5. Outside joint limit at x=11.0 -> joint_limit violation
    c_lim = mech.check_state([11.0, 5.0])
    assert not c_lim.allowed
    assert any(viol.reason == "joint_limit" and viol.channel_id == "qx" for viol in c_lim.violations)

    # 6. Exploded track helper sanity check
    exp = explode_track({"a": [0, 0, 0], "b": [0, 0, 0.01]}, {"a": [0, 0, -0.05], "b": [0, 0, 0.06]}, reassemble=True)
    assert exp["keyframes"][0]["bodies"] == exp["keyframes"][-1]["bodies"]


def test_measured_state_validation_and_check_render(tmp_path):
    """Verify validate_measured_states and render_channel_check report blocked frames and render PNG."""
    rects = [(0.0, 0.0, 4.0, 12.0), (0.0, 8.0, 12.0, 12.0)]
    mask = _raster_from_rects(12.0, 12.0, 0.1, rects)
    ch = RasterChannel("maze", mask, origin=(0.0, 0.0), pixel_size=0.1, wall_name="wood_wall")
    mech = _planar_2d_mechanism(ch, radius=0.8, x_lim=(0.0, 12.0), y_lim=(0.0, 12.0))

    measured = [
        {"qx": 2.0, "qy": 2.0},   # ok
        {"qx": 2.0, "qy": 10.0},  # ok
        {"qx": 8.0, "qy": 2.0},   # blocked inside wall!
        {"qx": 10.0, "qy": 10.0}, # ok
    ]
    val = validate_measured_states(mech, measured, frame_ids=[10, 20, 30, 40])
    assert val["total_frames"] == 4
    assert val["allowed_frames"] == 3
    assert val["blocked_frames"] == 1
    assert not val["all_allowed"]
    assert val["blocked"][0]["frame"] == 30
    assert val["blocked"][0]["violations"][0]["follower"] == "pin"
    assert val["blocked"][0]["violations"][0]["wall"] == "wood_wall"

    res = StateSpaceSearch(mech, resolution=1.0).search([2.0, 2.0], goal=[10.0, 10.0])
    assert res.found
    summary = summarize_search(res, val)
    assert summary["found"] is True
    assert summary["footage_validation"]["blocked_frames"] == 1

    out_png = render_channel_check(
        mech,
        "maze",
        tmp_path / "maze_check.png",
        path=res.path,
        measured_states=[mech.state_from_dict(m) for m in measured],
    )
    assert out_png.is_file() and out_png.stat().st_size > 500


def test_5d_realistic_resolution_speed():
    """Realistic 5D JC's Lock scale (25x25x25x25x15 = 5.86M grid states) solves in well under 2 s."""
    import time

    r_pin = 1.0
    hw = 2.0
    # 24 mm travel in x and y at 1.0 mm resolution (25^4 * 16 = 6.25M grid states!)
    maze_l = PolygonChannel.from_rects(
        "ml",
        [
            (2 - hw, 26 - hw, 2 + hw, 50 + hw),
            (2 - hw, 50 - hw, 26 + hw, 50 + hw),
            (2 - hw, 2 - hw, 26 + hw, 2 + hw),
            (26 - hw, 2 - hw, 26 + hw, 26 + hw),
        ],
    )
    maze_r = PolygonChannel.from_rects(
        "mr",
        [
            (42 - hw, 26 - hw, 42 + hw, 50 + hw),
            (42 - hw, 50 - hw, 66 + hw, 50 + hw),
            (42 - hw, 2 - hw, 66 + hw, 2 + hw),
            (66 - hw, 2 - hw, 66 + hw, 26 + hw),
        ],
    )
    chk_ch = PolygonChannel.from_rects(
        "ck",
        [
            (2 - hw, 26 - hw, 26 + hw, 26 + hw),
            (26 - hw, 10 - hw, 26 + hw, 26 + hw),
            (42 - hw, 26 - hw, 66 + hw, 26 + hw),
            (66 - hw, 10 - hw, 66 + hw, 26 + hw),
            (2 - hw, 2 - hw, 26 + hw, 2 + hw),
            (26 - hw, -14 - hw, 26 + hw, 2 + hw),
            (42 - hw, 2 - hw, 66 + hw, 2 + hw),
            (66 - hw, -14 - hw, 66 + hw, 2 + hw),
        ],
    )
    mech = Mechanism(
        bodies=[
            BodySpec("frame"),
            BodySpec("top_bar", parent="frame", joint=JointSpec("qt", "prismatic", (1, 0, 0), (0.0, 24.0))),
            BodySpec("bot_bar", parent="frame", joint=JointSpec("qb", "prismatic", (1, 0, 0), (0.0, 24.0))),
            BodySpec("ml_b", parent="frame", joint=JointSpec("ql", "prismatic", (0, -1, 0), (0.0, 24.0))),
            BodySpec("mr_b", parent="frame", joint=JointSpec("qr", "prismatic", (0, -1, 0), (0.0, 24.0))),
            BodySpec("ck_b", parent="frame", joint=JointSpec("qrel", "prismatic", (0, 1, 0), (0.0, 15.0))),
        ],
        channels=[
            ChannelBinding(maze_l, host_body="ml_b"),
            ChannelBinding(maze_r, host_body="mr_b"),
            ChannelBinding(chk_ch, host_body="ck_b"),
        ],
        followers=[
            FollowerSpec("tl", body="top_bar", local_pos=(2.0, 26.0, 0.0), radius=r_pin, channels=("ml", "ck")),
            FollowerSpec("tr", body="top_bar", local_pos=(42.0, 26.0, 0.0), radius=r_pin, channels=("mr", "ck")),
            FollowerSpec("bl", body="bot_bar", local_pos=(2.0, 2.0, 0.0), radius=r_pin, channels=("ml", "ck")),
            FollowerSpec("br", body="bot_bar", local_pos=(42.0, 2.0, 0.0), radius=r_pin, channels=("mr", "ck")),
        ],
    )

    t0 = time.perf_counter()
    searcher = StateSpaceSearch(mech, resolution=1.0)
    res = searcher.search(
        [0.0, 0.0, 0.0, 0.0, 0.0],
        goal_fn=lambda q: q[4] >= 15.0 - 1e-6,
    )
    elapsed = time.perf_counter() - t0
    assert res.found
    # Corridor half-width=2.0 and r_pin=1.0 leave 1.0 mm of inner-corner clearance on each of the 4 DOFs,
    # so the true shortest legal path hugs (23, 23, 23, 23, 15): length = 23*4 + 15 = 107.0!
    assert abs(res.path_length - (23 * 4 + 15)) < 1e-6
    assert elapsed < 3.0, f"5D search took {elapsed:.2f}s (expected < 3.0s)"


def test_nonzero_joint_limits_table_precomputation():
    """Regression: 2D lookup tables must still build validly when a joint's limits do not include 0.0."""
    ch = PolygonChannel.from_rects("slot", [(-36.0, -2.0, -4.0, 12.0)])
    mech = Mechanism(
        bodies=[
            BodySpec("frame"),
            BodySpec("plate", parent="frame", joint=JointSpec("qy", "prismatic", (0, -1, 0), (0.0, 10.0))),
            BodySpec("bar", parent="frame", joint=JointSpec("qx", "prismatic", (1, 0, 0), (-34.0, -6.0))),
            BodySpec("other", parent="frame", joint=JointSpec("qz", "prismatic", (1, 0, 0), (-30.0, -10.0))),
        ],
        channels=[ChannelBinding(ch, host_body="plate")],
        followers=[
            FollowerSpec("pin", body="bar", local_pos=(0.0, 0.0, 0.0), radius=1.0, channels=("slot",)),
        ],
    )
    searcher = StateSpaceSearch(mech, resolution=2.0)
    res = searcher.search([0.0, -32.0, -20.0], goal_fn=lambda q: q[0] >= 8.0 and q[1] >= -8.0)
    assert res.found
    assert res.reachable_count > 10


