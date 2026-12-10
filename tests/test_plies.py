"""Tests for v2s.parts.plies: laser-cut plies with holes, sub-pixel raster tracing,
channel-width fidelity, watertight genus, PlyStack glTF export with part:/joint: nodes
and provenance, and collision-free exploded tracks.

Bars fixed before running:
  1. Square ply with square hole: exact area and volume (within 1e-9 for polygons, < 0.1% raster),
     watertight manifold, genus 1 (euler_number == 0), straight edges kept to 4+4 vertices.
  2. Circular ring from 0.1 mm/px raster: watertight, genus 1 (euler_number == 0), round outline.
  3. Maze raster at 0.1 mm/px: recovered 3D channel widths match ground truth within 0.05 mm.
  4. PlyStack glTF loads with exact `part:<id>` and `joint:<id>` hierarchy and provenance in `parts.json`.
  5. Exploded track never intersects across 100 samples (and verifier catches a deliberately intersecting track).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import trimesh

from v2s.parts.plies import (
    PlyStack,
    pin_mesh,
    ply_from_polygons,
    ply_from_raster,
    shackle_mesh,
    verify_exploded_track_no_intersection,
)


def test_square_ply_with_square_hole_exact_area_volume_and_genus():
    """20 mm x 20 mm square with a 10 mm x 10 mm centered square hole, 3 mm thick."""
    s_out = 0.020
    s_in = 0.010
    thick = 0.003

    outer = np.array([[0, 0], [s_out, 0], [s_out, s_out], [0, s_out]], dtype=float)
    hole = np.array([[0.005, 0.005], [0.005, 0.015], [0.015, 0.015], [0.015, 0.005]], dtype=float)

    expected_vol = (s_out**2 - s_in**2) * thick
    expected_area = 2 * (s_out**2 - s_in**2) + (4 * s_out + 4 * s_in) * thick

    # 1. Direct polygon ply
    m_poly = ply_from_polygons([(outer, [hole])], thickness=thick)
    assert m_poly.is_watertight
    assert m_poly.is_volume
    assert m_poly.euler_number == 0, f"genus 1 requires euler_number=0, got {m_poly.euler_number}"
    assert abs(m_poly.volume - expected_vol) < 1e-12
    assert abs(m_poly.area - expected_area) < 1e-12

    # 2. Same geometry rasterized at 0.1 mm/px (0.0001 m/px)
    px = 0.0001
    n = int(round(s_out / px))
    mask = np.ones((n, n), dtype=np.uint8)
    mask[50:150, 50:150] = 0  # 10 mm x 10 mm hole
    m_rast, regions = ply_from_raster(mask, origin_2d=(0.0, 0.0), pixel_size=px, thickness=thick)

    assert len(regions) == 1
    traced_outer, traced_holes = regions[0]
    assert len(traced_holes) == 1
    # Straight laser-cut edges must simplify cleanly to 4 corners each!
    assert len(traced_outer) == 4, f"expected 4 outer corners, got {len(traced_outer)}"
    assert len(traced_holes[0]) == 4, f"expected 4 hole corners, got {len(traced_holes[0])}"
    assert m_rast.is_watertight
    assert m_rast.is_volume
    assert m_rast.euler_number == 0
    assert abs(m_rast.volume - expected_vol) / expected_vol < 1e-6
    assert abs(m_rast.area - expected_area) / expected_area < 1e-6


def test_ring_stays_a_ring_genus_1():
    """Circular ring (R_out=20 mm, R_in=12 mm, t=3 mm) traced from 0.1 mm/px raster stays watertight genus 1."""
    px = 0.0001
    r_out = 0.020
    r_in = 0.012
    thick = 0.003

    size_m = 0.044
    n = int(round(size_m / px))
    origin = (-0.5 * size_m, -0.5 * size_m)
    coords = origin[0] + (np.arange(n) + 0.5) * px
    xx, yy = np.meshgrid(coords, coords)
    rr = np.hypot(xx, yy)
    mask = ((rr <= r_out) & (rr >= r_in)).astype(np.uint8)

    mesh, regions = ply_from_raster(mask, origin_2d=origin, pixel_size=px, thickness=thick, simplify_tol=0.00005)
    assert len(regions) == 1
    outer, holes = regions[0]
    assert len(holes) == 1
    assert mesh.is_watertight
    assert mesh.is_volume
    assert mesh.euler_number == 0, f"ring must be genus 1 (euler_number=0), got {mesh.euler_number}"

    # Verify roundness: every outer vertex near r_out and every inner vertex near r_in
    r_o_err = np.max(np.abs(np.hypot(outer[:, 0], outer[:, 1]) - r_out))
    r_i_err = np.max(np.abs(np.hypot(holes[0][:, 0], holes[0][:, 1]) - r_in))
    assert r_o_err < 0.00012, f"outer radius error {r_o_err*1000:.3f} mm"
    assert r_i_err < 0.00012, f"inner radius error {r_i_err*1000:.3f} mm"

    expected_vol = math.pi * (r_out**2 - r_in**2) * thick
    rel_vol_err = abs(mesh.volume - expected_vol) / expected_vol
    assert rel_vol_err < 0.01, f"ring volume error {rel_vol_err*100:.2f}%"


def test_maze_raster_channel_widths_within_0p05mm():
    """A 0.1 mm/px maze raster with known horizontal and vertical channel widths
    (3.2 mm, 4.5 mm, 2.6 mm) must yield 3D mesh channel widths within 0.05 mm!
    """
    px = 0.0001  # 0.1 mm/px
    W_m, H_m = 0.040, 0.040
    nw, nh = int(round(W_m / px)), int(round(H_m / px))

    # Solid ply (1) with carved maze channels (0) of exact pixel widths:
    #   Channel A (vertical):   x in [6.0, 9.2] mm   -> width = 3.20 mm, y in [4.0, 34.0] mm
    #   Channel B (horizontal): y in [22.0, 26.5] mm -> width = 4.50 mm, x in [6.0, 34.0] mm
    #   Channel C (vertical):   x in [28.4, 31.0] mm -> width = 2.60 mm, y in [6.0, 26.5] mm
    mask = np.ones((nh, nw), dtype=np.uint8)
    mask[40:340, 60:92] = 0    # Channel A: 32 px = 3.20 mm
    mask[220:265, 60:340] = 0  # Channel B: 45 px = 4.50 mm
    mask[60:265, 284:310] = 0  # Channel C: 26 px = 2.60 mm

    thick = 0.003
    mesh, regions = ply_from_raster(mask, origin_2d=(0.0, 0.0), pixel_size=px, thickness=thick)
    assert mesh.is_watertight
    assert mesh.is_volume
    assert mesh.euler_number == 0  # one connected maze cutout hole!

    # Measure actual 3D mesh channel widths via exact Möller–Trumbore ray-triangle intersections
    # directly against the extruded 3D mesh faces at z = 0 (mid-thickness).
    tris = mesh.triangles  # (T, 3, 3)

    def nearest_hit_dist(ray_origin, ray_dir):
        orig = np.asarray(ray_origin, dtype=float)
        d = np.asarray(ray_dir, dtype=float)
        d = d / np.linalg.norm(d)
        v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
        e1 = v1 - v0
        e2 = v2 - v0
        h = np.cross(d, e2)
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > 1e-12
        inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
        s = orig - v0
        u = inv_a * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = inv_a * np.einsum("ij,j->i", q, d)
        t = inv_a * np.einsum("ij,ij->i", e2, q)
        hits = valid & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (t > 1e-9)
        assert np.any(hits), f"ray from {orig} along {d} missed mesh"
        return float(np.min(t[hits]))

    def measure_span(ray_origin, ray_dir):
        return nearest_hit_dist(ray_origin, ray_dir) + nearest_hit_dist(ray_origin, -np.asarray(ray_dir, float))

    w_a = measure_span([0.0076, 0.012, 0.0], [1, 0, 0])
    w_b = measure_span([0.018, 0.0242, 0.0], [0, 1, 0])
    w_c = measure_span([0.0297, 0.014, 0.0], [1, 0, 0])

    assert abs(w_a - 0.0032) < 0.00005, f"Channel A width {w_a*1000:.4f} mm vs 3.20 mm"
    assert abs(w_b - 0.0045) < 0.00005, f"Channel B width {w_b*1000:.4f} mm vs 4.50 mm"
    assert abs(w_c - 0.0026) < 0.00005, f"Channel C width {w_c*1000:.4f} mm vs 2.60 mm"


def test_ply_stack_glb_nodes_provenance_and_exploded_track_no_intersection(tmp_path):
    """Build a multi-ply lock stack (back plate, check layer, left+right co-planar maze halves,
    front frame with slot, headed rivet, and revolute shackle), export scene.glb + parts.json +
    mechanism.json, verify glTF node names & hierarchy, provenance, and zero-intersection explode track.
    """
    stack = PlyStack("Synthetic Layered Lock", normal=(0, 0, 1))

    # Joints: prismatic maze halves, prismatic check layer, revolute shackle
    stack.add_joint("maze_left_slide", "prismatic", [0.01, 0.02, 0.008], [0, -1, 0], limits=(0.0, 0.02))
    stack.add_joint("maze_right_slide", "prismatic", [0.03, 0.02, 0.008], [0, -1, 0], limits=(0.0, 0.02))
    stack.add_joint("check_slide", "prismatic", [0.02, 0.02, 0.0045], [0, 1, 0], limits=(0.0, 0.015))
    stack.add_joint("shackle_turn", "revolute", [0.01, 0.042, 0.0045], [0, 0, 1], limits=(0.0, 1.5))

    plate_full = np.array([[0, 0], [0.04, 0], [0.04, 0.04], [0, 0.04]], dtype=float)
    left_half = np.array([[0, 0], [0.019, 0], [0.019, 0.04], [0, 0.04]], dtype=float)
    right_half = np.array([[0.021, 0], [0.04, 0], [0.04, 0.04], [0.021, 0.04]], dtype=float)
    slot_hole = np.array([[0.006, 0.017], [0.006, 0.023], [0.034, 0.023], [0.034, 0.017]], dtype=float)

    # Layer 0: back plate
    stack.add_ply(
        "back_plate", "Back plate", thickness=0.003,
        regions=[(plate_full, [])], color=(35, 35, 38),
        provenance="seen", how="back face clip",
    )
    # Layer 1: check layer (moves on check_slide)
    stack.add_ply(
        "check_layer", "Check layer", thickness=0.003, gap_before=0.0005,
        regions=[(plate_full, [slot_hole])], color=(225, 210, 180),
        joint="check_slide", provenance="notes:check-layer", how="from notes and glimpses",
    )
    # Layer 2: two co-planar maze halves (left and right share the same layer!)
    stack.add_ply(
        "maze_left", "Left maze half", thickness=0.003, gap_before=0.0005,
        regions=[(left_half, [])], color=(230, 215, 185),
        joint="maze_left_slide", provenance="seen", how="stitched front frames",
    )
    stack.add_ply(
        "maze_right", "Right maze half", thickness=0.003,
        regions=[(right_half, [])], same_layer_as="maze_left", color=(230, 215, 185),
        joint="maze_right_slide", provenance="seen", how="stitched front frames",
    )
    # Layer 3: front frame with horizontal pin slot
    stack.add_ply(
        "front_frame", "Front frame", thickness=0.003, gap_before=0.0005,
        regions=[(plate_full, [slot_hole])], color=(155, 55, 45),
        provenance="seen", how="canonical front outline",
    )
    # Layer 4: front rivet head (hardware primitive)
    rivet = pin_mesh([0.02, 0.004, 0.016], [0, 0, 1], shaft_radius=0.0018, shaft_length=0.003, head_radius=0.0032, head_height=0.001)
    assert rivet.is_watertight and rivet.volume > 0
    stack.add_mesh_part(
        "rivet_bot", "Bottom rivet", rivet,
        color=(180, 180, 185), provenance="seen", how="short cylinder with head",
    )
    # Shackle on revolute joint (co-planar with check layer, above top edge y in [0.042, 0.062])
    sh_outer = np.array([[0.007, 0.042], [0.033, 0.042], [0.033, 0.062], [0.007, 0.062]], dtype=float)
    sh_hole = np.array([[0.013, 0.046], [0.013, 0.056], [0.027, 0.056], [0.027, 0.046]], dtype=float)
    sh = shackle_mesh(sh_outer, thickness=0.003, holes=[sh_hole], z_center=stack.parts[1].z_center)
    assert sh.is_watertight and sh.euler_number == 0
    stack.add_mesh_part(
        "shackle", "Shackle", sh, layer_index=stack.parts[1].layer_index,
        color=(155, 55, 45), joint="shackle_turn", provenance="inferred", how="revolving shackle",
    )

    out = stack.export(tmp_path, explode_spacing=0.020)

    # 1. Reload scene.glb and check part:<id> and joint:<id> node names & parent hierarchy
    sc = trimesh.load(out["glb"])
    assert isinstance(sc, trimesh.Scene)
    nodes = set(sc.graph.nodes)
    for p in stack.parts:
        assert f"part:{p.id}" in nodes, f"missing node part:{p.id} in glb"
    for j in stack.joints:
        assert f"joint:{j['id']}" in nodes, f"missing node joint:{j['id']} in glb"

    # Verify moving parts sit under their joint:<id> parent in the scene graph
    assert sc.graph.transforms.parents["part:maze_left"] == "joint:maze_left_slide"
    assert sc.graph.transforms.parents["part:maze_right"] == "joint:maze_right_slide"
    assert sc.graph.transforms.parents["part:check_layer"] == "joint:check_slide"
    assert sc.graph.transforms.parents["part:shackle"] == "joint:shackle_turn"

    # 2. Verify provenance & watertightness recorded in parts.json
    parts_doc = json.loads((tmp_path / "parts.json").read_text())
    prov_by_id = {p["id"]: p["provenance"] for p in parts_doc["parts"]}
    assert prov_by_id["back_plate"] == "seen"
    assert prov_by_id["check_layer"] == "notes:check-layer"
    assert prov_by_id["shackle"] == "inferred"
    assert all(p["watertight"] is True for p in parts_doc["parts"])

    # 3. Verify exploded track NEVER intersects across 100 samples
    explode_tr = out["explode_track"]
    ok, collisions = verify_exploded_track_no_intersection(stack.parts, explode_tr, samples=100)
    assert ok, f"exploded track had collisions: {collisions[:3]}"

    # 4. Negative control: swap layer 0 (back_plate) and layer 3 (front_frame) explode targets -> MUST detect collision!
    bad_tr = json.loads(json.dumps(explode_tr))
    swapped = 0
    for kf in bad_tr["keyframes"]:
        if kf["t"] > 0 and (
            kf["bodies"]["back_plate"]["pos"][2] != 0
            or kf["bodies"]["front_frame"]["pos"][2] != 0
        ):
            bp = kf["bodies"]["back_plate"]["pos"]
            ff = kf["bodies"]["front_frame"]["pos"]
            kf["bodies"]["back_plate"]["pos"] = ff
            kf["bodies"]["front_frame"]["pos"] = bp
            swapped += 1
    assert swapped > 0
    ok_bad, bad_cols = verify_exploded_track_no_intersection(stack.parts, bad_tr, samples=100)
    assert not ok_bad and len(bad_cols) > 0


def test_multi_hole_frame_with_slots_and_rivet_holes_watertight_exact_genus():
    """Frame with 2 horizontal slots + 4 circular rivet holes = 6 holes (genus 6, euler_number = -10)."""
    px = 0.0001  # 0.1 mm/px
    W_m, H_m = 0.060, 0.080
    nw, nh = int(round(W_m / px)), int(round(H_m / px))
    x = (np.arange(nw) + 0.5) * px
    y = (np.arange(nh) + 0.5) * px
    xx, yy = np.meshgrid(x, y)

    # Rounded outer frame (solid)
    mask = np.ones((nh, nw), dtype=np.uint8)
    # 2 horizontal slots
    mask[(yy >= 0.025) & (yy <= 0.031) & (xx >= 0.010) & (xx <= 0.050)] = 0
    mask[(yy >= 0.049) & (yy <= 0.055) & (xx >= 0.010) & (xx <= 0.050)] = 0
    # 4 circular rivet holes (r = 2.5 mm)
    for cx, cy in [(0.010, 0.010), (0.050, 0.010), (0.010, 0.070), (0.050, 0.070)]:
        mask[np.hypot(xx - cx, yy - cy) <= 0.0025] = 0

    thick = 0.003
    mesh, regions = ply_from_raster(mask, origin_2d=(0.0, 0.0), pixel_size=px, thickness=thick)
    assert len(regions) == 1
    _, holes = regions[0]
    assert len(holes) == 6
    assert mesh.is_watertight
    assert mesh.is_volume
    assert mesh.euler_number == 2 - 2 * 6, f"expected euler_number=-10 (genus 6), got {mesh.euler_number}"

    expected_area = W_m * H_m - 2 * (0.040 * 0.006) - 4 * math.pi * (0.0025**2)
    expected_vol = expected_area * thick
    assert abs(mesh.volume - expected_vol) / expected_vol < 0.005

