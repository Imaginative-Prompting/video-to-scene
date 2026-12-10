"""End-to-end public proof: synthetic rendered video -> planar registration, parallax depth,
state recovery, stitched maps, clearance audit (with negative control), and held-out edge check
on `samples/planar-maze-synthetic/`.

No browser and no checked-in video: frames are rendered deterministically in NumPy/OpenCV from
the sample's exact generated geometry and solved 12-move trajectory.

Pre-run bars (fixed before execution):
  - Depth parallax recovery: |d_est - 3.25| <= 0.40 mm
  - Sharp-frame pin x tracking: RMS <= 0.25 mm, max <= 0.50 mm
  - Sharp-frame sliding-half y tracking: RMS <= 0.25 mm
  - Visited discrete grid states: 100% exact match to the 12-move ground-truth solve path
  - Stitched wall/channel IoU where seen: >= 0.95 on both halves
  - Clearance audit at r = 1.5 mm:
      * 100% in-channel on clean sharp frames (0 misses > 0.62 mm)
      * injected blurred miss frames flagged as "blur"
      * sharp negative-control frame (pin displaced ~1.1 mm into wall) flagged as "unexplained" (not "blur")
  - Held-out model-vs-footage edge distance: front frame & maze walls median <= 0.30 mm, p90 <= 0.80 mm
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from v2s.planar import (
    CHANNEL,
    WALL,
    CanonicalFrame,
    ChannelMap,
    FollowerObservation,
    PlanarRegistrar,
    SlideSpec,
    SlotSpec,
    audit_follower_clearance,
    classify_orthogonal_grid,
    estimate_layer_depth,
    fit_orthogonal_grid,
    homography_at_depth,
    local_box_sharpness,
    pinhole_K,
    stitch_layer_raster,
    track_sliding_layer,
    track_slot_pin,
    view_cos_angle,
)
from v2s.parts.vectorize import CircleLoop, StadiumLoop

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "samples" / "planar-maze-synthetic"

# Deterministic camera & physical constants matching samples/planar-maze-synthetic/generate.py
IMG_W, IMG_H = 960, 540
FOCAL_PX = 900.0
K_MAT = pinhole_K(FOCAL_PX, IMG_W, IMG_H)

D_MAZE_TRUE_MM = 3.25   # 3.0 mm front frame + 0.25 mm gap
Z_CAP_TRUE_MM = -2.0    # 2.0 mm pin cap height protruding toward camera
Z_RIVET_TRUE_MM = -1.6  # 1.6 mm corner rivet head height

CANON_X = (-56.0, 56.0)
CANON_Y = (-48.0, 48.0)
CANON_MM_PX = 0.25

# Colours in BGR (matching generate.py's RGB TEAL, BIRCH, CHARCOAL, STEEL)
TEAL_BGR = np.array([82.0, 92.0, 28.0], dtype=np.float32)
BIRCH_BGR = np.array([152.0, 186.0, 214.0], dtype=np.float32)
CHARCOAL_BGR = np.array([42.0, 38.0, 36.0], dtype=np.float32)
BG_BGR = np.array([172.0, 180.0, 188.0], dtype=np.float32)
STEEL_BGR = (205, 202, 198)


def _load_generator():
    spec = importlib.util.spec_from_file_location("planar_maze_gen_e2e", SAMPLE_DIR / "generate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pose_H_img_from_mm(yaw_deg: float, pitch_deg: float, roll_deg: float, tx: float, ty: float, tz: float) -> np.ndarray:
    """Homography mapping canonical front-plane mm (x right, y up, z=0) -> image pixels (u right, v down)."""
    cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
    cr, sr = np.cos(np.deg2rad(roll_deg)), np.sin(np.deg2rad(roll_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float64)
    R = Rz @ Rx @ Ry
    # Flip y from canonical +Y up to camera +Y down (right-handed: r3 = r1 x r2 points into lock, +Z camera).
    R_cam = np.diag([1.0, -1.0, 1.0]) @ R
    H = K_MAT @ np.column_stack([R_cam[:, 0], R_cam[:, 1], np.array([tx, ty, tz], dtype=np.float64)])
    return H / H[2, 2]


def _poly_mm_to_px(poly_mm: np.ndarray, origin_mm: tuple[float, float], mm_per_px: float) -> np.ndarray:
    u = np.rint((poly_mm[:, 0] - origin_mm[0]) / mm_per_px).astype(np.int32)
    v = np.rint((origin_mm[1] - poly_mm[:, 1]) / mm_per_px).astype(np.int32)
    return np.column_stack([u, v]).reshape(-1, 1, 2)


def _build_front_frame_polygons(gen) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Exact front frame outer loop, 6 viewing windows, and 4 stadium slots from generate.py."""
    outer = gen._rounded_rect_mm(-50.0, 50.0, -42.0, 42.0, 10.0, n_arc=8, ccw=True)
    windows = [
        gen._rounded_rect_mm(-35.0, -5.0, 14.5, 27.5, 2.5, n_arc=6, ccw=False),
        gen._rounded_rect_mm(5.0, 35.0, 14.5, 27.5, 2.5, n_arc=6, ccw=False),
        gen._rounded_rect_mm(-35.0, -5.0, -5.5, 5.5, 2.5, n_arc=6, ccw=False),
        gen._rounded_rect_mm(5.0, 35.0, -5.5, 5.5, 2.5, n_arc=6, ccw=False),
        gen._rounded_rect_mm(-35.0, -5.0, -27.5, -14.5, 2.5, n_arc=6, ccw=False),
        gen._rounded_rect_mm(5.0, 35.0, -27.5, -14.5, 2.5, n_arc=6, ccw=False),
    ]
    slots = [
        StadiumLoop((-30.0, gen.PIN_Y_TOP_MM), (-10.0, gen.PIN_Y_TOP_MM), 2.6).to_polygon(max_chord_err=0.05, ccw=False),
        StadiumLoop((10.0, gen.PIN_Y_TOP_MM), (30.0, gen.PIN_Y_TOP_MM), 2.6).to_polygon(max_chord_err=0.05, ccw=False),
        StadiumLoop((-30.0, gen.PIN_Y_BOT_MM), (-10.0, gen.PIN_Y_BOT_MM), 2.6).to_polygon(max_chord_err=0.05, ccw=False),
        StadiumLoop((10.0, gen.PIN_Y_BOT_MM), (30.0, gen.PIN_Y_BOT_MM), 2.6).to_polygon(max_chord_err=0.05, ccw=False),
    ]
    return outer, windows, slots


def _build_front_masks(gen, shape: tuple[int, int], origin_mm: tuple[float, float], mm_per_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (front_solid_mask, windows_open_mask) on the canonical pixel grid."""
    h, w = shape
    outer, windows, slots = _build_front_frame_polygons(gen)
    solid = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(solid, [_poly_mm_to_px(outer, origin_mm, mm_per_px)], 1)
    win_m = np.zeros((h, w), dtype=np.uint8)
    for wp in windows:
        cv2.fillPoly(solid, [_poly_mm_to_px(wp, origin_mm, mm_per_px)], 0)
        cv2.fillPoly(win_m, [_poly_mm_to_px(wp, origin_mm, mm_per_px)], 1)
    for sp in slots:
        cv2.fillPoly(solid, [_poly_mm_to_px(sp, origin_mm, mm_per_px)], 0)
    return solid > 0, win_m > 0


def _render_synthetic_frame(
    H_front: np.ndarray,
    maze_left_tex: np.ndarray,
    maze_left_T: np.ndarray,
    maze_right_tex: np.ndarray,
    maze_right_T: np.ndarray,
    front_solid_u8: np.ndarray,
    T_canon_mm_from_px: np.ndarray,
    gen,
    *,
    q_y_left_mm: float,
    q_y_right_mm: float,
    pins_xy_mm: dict[str, tuple[float, float]],
    rng: np.random.Generator,
    blur_sigma: float = 0.0,
    noise_sigma: float = 2.0,
) -> np.ndarray:
    """Deterministically render one perspective frame with true 3D layer depths (z=0, d_maze=3.25, z_cap=-2.0)."""
    img = np.broadcast_to(BG_BGR[None, None, :], (IMG_H, IMG_W, 3)).copy()

    # 1. Dark back-plate interior visible behind the front frame outer silhouette
    outer_mm, _, _ = _build_front_frame_polygons(gen)
    pts_o = np.column_stack([outer_mm, np.ones(len(outer_mm))])
    proj_o = (H_front @ pts_o.T).T
    px_o = np.round(proj_o[:, :2] / proj_o[:, 2:3]).astype(np.int32)
    cv2.fillPoly(img, [px_o], tuple(float(c) for c in CHARCOAL_BGR))

    # 2. Recessed co-planar maze sliders at d = +D_MAZE_TRUE_MM (each translated by q_y_mm!)
    H_maze = homography_at_depth(H_front, K_MAT, D_MAZE_TRUE_MM)
    for tex, T_mm_from_px, qy in [
        (maze_left_tex, maze_left_T, q_y_left_mm),
        (maze_right_tex, maze_right_T, q_y_right_mm),
    ]:
        T_shift = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(qy)], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_tex = H_maze @ T_shift @ T_mm_from_px
        # tex[:,:,3] is alpha (255 on wood, 0 in open channels/outside)
        warped = cv2.warpPerspective(tex, H_tex, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = warped[..., 3:4].astype(np.float32) / 255.0
        img = a * warped[..., :3].astype(np.float32) + (1.0 - a) * img

    # 3. Rigid forest-teal front frame at z = 0
    H_tpl = H_front @ T_canon_mm_from_px
    front_a = cv2.warpPerspective(front_solid_u8, H_tpl, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    img = front_a[..., None] * TEAL_BGR[None, None, :] + (1.0 - front_a[..., None]) * img

    # 4. Corner structural rivets at z = Z_RIVET_TRUE_MM
    H_riv = homography_at_depth(H_front, K_MAT, Z_RIVET_TRUE_MM)
    th = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    for rx, ry in gen.RIVETS_MM.values():
        pts = np.column_stack([rx + 3.5 * np.cos(th), ry + 3.5 * np.sin(th), np.ones(len(th))])
        proj = (H_riv @ pts.T).T
        px = np.round(proj[:, :2] / proj[:, 2:3]).astype(np.int32)
        cv2.fillPoly(img, [px], STEEL_BGR)
        cv2.polylines(img, [px], True, (55, 58, 60), 2, cv2.LINE_AA)

    # 5. Four steel follower pin caps at z = Z_CAP_TRUE_MM
    H_cap = homography_at_depth(H_front, K_MAT, Z_CAP_TRUE_MM)
    for px_mm, py_mm in pins_xy_mm.values():
        pts = np.column_stack([px_mm + gen.CAP_RADIUS_MM * np.cos(th), py_mm + gen.CAP_RADIUS_MM * np.sin(th), np.ones(len(th))])
        proj = (H_cap @ pts.T).T
        px = np.round(proj[:, :2] / proj[:, 2:3]).astype(np.int32)
        cv2.fillPoly(img, [px], STEEL_BGR)
        cv2.polylines(img, [px], True, (45, 48, 52), 2, cv2.LINE_AA)
        # Subtle inner concentric bevel ring so cap interior has crisp local texture
        pts_in = np.column_stack([px_mm + 2.2 * np.cos(th), py_mm + 2.2 * np.sin(th), np.ones(len(th))])
        proj_in = (H_cap @ pts_in.T).T
        px_in = np.round(proj_in[:, :2] / proj_in[:, 2:3]).astype(np.int32)
        cv2.polylines(img, [px_in], True, (150, 152, 156), 1, cv2.LINE_AA)

    if blur_sigma > 0.0:
        k = max(3, int(round(blur_sigma * 4.0)) | 1)
        img = cv2.GaussianBlur(img, (k, k), blur_sigma)
    if noise_sigma > 0.0:
        img = img + rng.normal(0.0, noise_sigma, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def _maze_rgba_texture(grid_dict: dict, px_mm: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Render exact analytical birch-wood RGBA slider texture from grid_dict (matching scene.glb).

    Uses straight-alpha compositing (wood colour populated across the full texture, mask in alpha only)
    so bilinear perspective warping never double-premultiplies `a^2 * WOOD` or shifts Sobel edge peaks.
    """
    g = grid_dict["geometry"]
    ox, oy = float(g["origin_x_mm"]), float(g["origin_y_mm"])
    p = float(g["pitch_x_mm"])
    hw = 0.5 * float(g["channel_width_x_mm"])
    rm = grid_dict["raster"]
    x_min = float(rm["origin_mm"][0])
    y_min = float(rm["origin_mm"][1])
    x_max = x_min + int(rm["width_px"]) * float(rm["pixel_size_mm"])
    y_max = y_min + int(rm["height_px"]) * float(rm["pixel_size_mm"])
    w = int(round((x_max - x_min) / px_mm))
    h = int(round((y_max - y_min) / px_mm))
    xs = x_min + (np.arange(w, dtype=np.float64) + 0.5) * px_mm
    ys = y_max - (np.arange(h, dtype=np.float64) + 0.5) * px_mm
    XX, YY = np.meshgrid(xs, ys)

    # Exact outer slider slab + lower pull tab matching generate.py
    is_left = ox < 0.0
    sx0, sx1 = (-37.5, -2.5) if is_left else (2.5, 37.5)
    sy0, sy1 = (-27.5, 27.5)
    in_slab = (XX >= sx0) & (XX <= sx1) & (YY >= sy0) & (YY <= sy1)
    xm = 0.5 * (sx0 + sx1)
    in_slab |= (XX >= xm - 5.0) & (XX <= xm + 5.0) & (YY >= sy0 - 12.0) & (YY <= sy0)

    ch = np.zeros((h, w), dtype=bool)
    for cell in grid_dict["cells"]:
        if cell["state"] == "channel":
            cx, cy = ox + cell["c"] * p, oy - cell["r"] * p
            ch |= (np.abs(XX - cx) <= hw) & (np.abs(YY - cy) <= hw)
    for e in grid_dict["h_edges"]:
        if e["state"] == "channel":
            r, c = e["r"], e["c"]
            cx0, cx1, cy = ox + c * p, ox + (c + 1) * p, oy - r * p
            ch |= (XX >= cx0 - hw) & (XX <= cx1 + hw) & (np.abs(YY - cy) <= hw)
    for e in grid_dict["v_edges"]:
        if e["state"] == "channel":
            r, c = e["r"], e["c"]
            cx, cy0, cy1 = ox + c * p, oy - r * p, oy - (r + 1) * p
            ch |= (np.abs(XX - cx) <= hw) & (YY >= cy1 - hw) & (YY <= cy0 + hw)

    wood = in_slab & (~ch)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Subtle wood grain modulation along y so sliding correlation has strong vertical texture
    yy = np.arange(h, dtype=np.float32)[:, None]
    grain = (6.0 * np.sin(yy * (0.35 * px_mm / 0.2)) + 4.0 * np.cos(yy * (0.13 * px_mm / 0.2))).astype(np.float32)
    for c in range(3):
        rgba[..., c] = np.clip(BIRCH_BGR[c] + grain, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(wood, 255, 0).astype(np.uint8)
    T_mm_from_px = np.array(
        [[px_mm, 0.0, x_min + 0.5 * px_mm], [0.0, -px_mm, y_max - 0.5 * px_mm], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return rgba, T_mm_from_px


@pytest.fixture(scope="module")
def synthetic_sample(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, object]:
    out_dir = tmp_path_factory.mktemp("planar_video_e2e")
    gen = _load_generator()
    gen.generate_sample(out_dir)
    return out_dir, gen


def test_public_planar_video_end_to_end_and_negative_control(synthetic_sample: tuple[Path, object]):
    """Full video -> planar registration, parallax depth, state recovery, stitching, clearance audit
    (including blurred frames and a sharp negative control), and held-out edge overlay on the public sample."""
    out_dir, gen = synthetic_sample
    rng = np.random.default_rng(3409)

    gl = json.loads((out_dir / "maps" / "maze_left_grid.json").read_text())
    gr = json.loads((out_dir / "maps" / "maze_right_grid.json").read_text())
    lbl_l_gt = cv2.imread(str(out_dir / "maps" / "maze_left_labels.png"), cv2.IMREAD_GRAYSCALE)
    lbl_r_gt = cv2.imread(str(out_dir / "maps" / "maze_right_labels.png"), cv2.IMREAD_GRAYSCALE)
    solve_doc = json.loads((out_dir / "model" / "search_result.json").read_text())

    tex_l, T_l = _maze_rgba_texture(gl)
    tex_r, T_r = _maze_rgba_texture(gr)

    w_c = int(round((CANON_X[1] - CANON_X[0]) / CANON_MM_PX))
    h_c = int(round((CANON_Y[1] - CANON_Y[0]) / CANON_MM_PX))
    origin_c = (CANON_X[0], CANON_Y[1])
    front_solid, win_open = _build_front_masks(gen, (h_c, w_c), origin_c, CANON_MM_PX)
    front_solid_u8 = front_solid.astype(np.uint8) * 255
    T_canon_mm_from_px = np.array([[CANON_MM_PX, 0.0, origin_c[0]], [0.0, -CANON_MM_PX, origin_c[1]], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 1. Build a 31-frame deterministic clip walking through ALL 13 discrete states of the 12-move solve:
    #    - frames 0..25: 2 frames per state (26 sharp tilted frames, 0..11 deg)
    #    - frames 26..29: 4 Gaussian-blurred frames (sigma=4.0 px) with +1.15 mm pin intrusion -> audit MUST tag "blur"
    #    - frame 30: SHARP frontal NEGATIVE CONTROL with pin_tr displaced +1.15 mm into solid wall -> audit MUST tag "unexplained"
    #    - frame 31: HELD-OUT tilted frame (NOT used in stitching) for stage-9 model->image edge check
    path_grid = solve_doc["path_grid"]
    path_mm = solve_doc["path_mm"]
    assert len(path_grid) == 13

    frame_specs: list[dict] = []
    for s_idx, (sg, sm) in enumerate(zip(path_grid, path_mm)):
        # Insert 1 smooth midpoint frame whenever a slider moves by 10 mm so the incremental mosaic never aliases a full pitch!
        if s_idx > 0:
            prev_sm = [float(v) for v in path_mm[s_idx - 1]]
            cur_sm = [float(v) for v in sm]
            if abs(cur_sm[0] - prev_sm[0]) >= 5.0 or abs(cur_sm[1] - prev_sm[1]) >= 5.0:
                mid_sm = [0.5 * (a + b) for a, b in zip(prev_sm, cur_sm)]
                frame_specs.append(dict(
                    kind="transition", state_idx=s_idx, state_grid=None,
                    q_l=mid_sm[0], q_r=mid_sm[1],
                    pins={"pin_tl": (mid_sm[2], gen.PIN_Y_TOP_MM), "pin_tr": (mid_sm[2] + gen.LINK_OFFSET_MM, gen.PIN_Y_TOP_MM),
                          "pin_bl": (mid_sm[3], gen.PIN_Y_BOT_MM), "pin_br": (mid_sm[3] + gen.LINK_OFFSET_MM, gen.PIN_Y_BOT_MM)},
                    H=_pose_H_img_from_mm(float(rng.uniform(-9.0, 9.0)), float(rng.uniform(-8.0, 8.0)),
                                          float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-4.0, 4.0)),
                                          float(rng.uniform(-3.0, 3.0)), float(rng.uniform(188.0, 206.0))),
                    blur=0.0,
                ))
        for rep in range(2):
            yaw = 0.0 if (s_idx == 0 and rep == 0) else float(rng.uniform(-11.0, 11.0))
            pitch = 0.0 if (s_idx == 0 and rep == 0) else float(rng.uniform(-10.0, 10.0))
            roll = 0.0 if (s_idx == 0 and rep == 0) else float(rng.uniform(-4.0, 4.0))
            tz = 195.0 if (s_idx == 0 and rep == 0) else float(rng.uniform(185.0, 210.0))
            tx = 0.0 if (s_idx == 0 and rep == 0) else float(rng.uniform(-5.0, 5.0))
            ty = 0.0 if (s_idx == 0 and rep == 0) else float(rng.uniform(-4.0, 4.0))
            q_l, q_r, x_t, x_b = [float(v) for v in sm]
            frame_specs.append(dict(
                kind="clean", state_idx=s_idx, state_grid=sg,
                q_l=q_l, q_r=q_r,
                pins={"pin_tl": (x_t, gen.PIN_Y_TOP_MM), "pin_tr": (x_t + gen.LINK_OFFSET_MM, gen.PIN_Y_TOP_MM),
                      "pin_bl": (x_b, gen.PIN_Y_BOT_MM), "pin_br": (x_b + gen.LINK_OFFSET_MM, gen.PIN_Y_BOT_MM)},
                H=_pose_H_img_from_mm(yaw, pitch, roll, tx, ty, tz), blur=0.0,
            ))

    # 4 blurred frames with pin_tr displaced +2.0 mm from channel center (= 1.0 mm play + 1.0 mm into closed right wall!)
    closed_tr_idx = next(
        i for i, sg in enumerate(path_grid)
        if sg[2] == 2 or (sg[2] < 2 and gen.RIGHT_H[sg[1]][sg[2]] == 0)
    )
    sm_c = [float(v) for v in path_mm[closed_tr_idx]]
    for b_i in range(4):
        q_l, q_r, x_t, x_b = sm_c
        frame_specs.append(dict(
            kind="blurred_miss", state_idx=closed_tr_idx, state_grid=path_grid[closed_tr_idx],
            q_l=q_l, q_r=q_r,
            pins={"pin_tl": (x_t, gen.PIN_Y_TOP_MM), "pin_tr": (x_t + gen.LINK_OFFSET_MM + 2.0, gen.PIN_Y_TOP_MM),
                  "pin_bl": (x_b, gen.PIN_Y_BOT_MM), "pin_br": (x_b + gen.LINK_OFFSET_MM, gen.PIN_Y_BOT_MM)},
            H=_pose_H_img_from_mm(float(rng.uniform(-4, 4)), float(rng.uniform(-4, 4)), 0.0, 0.0, 0.0, 195.0),
            blur=4.2,
        ))

    # 1 SHARP, near-frontal NEGATIVE CONTROL frame (pin_tr displaced +2.0 mm from center = ~1.0 mm into closed right wall!)
    q_l, q_r, x_t, x_b = sm_c
    neg_ctrl_ord = len(frame_specs)
    frame_specs.append(dict(
        kind="negative_control", state_idx=closed_tr_idx, state_grid=path_grid[closed_tr_idx],
        q_l=q_l, q_r=q_r,
        pins={"pin_tl": (x_t, gen.PIN_Y_TOP_MM), "pin_tr": (x_t + gen.LINK_OFFSET_MM + 2.0, gen.PIN_Y_TOP_MM),
              "pin_bl": (x_b, gen.PIN_Y_BOT_MM), "pin_br": (x_b + gen.LINK_OFFSET_MM, gen.PIN_Y_BOT_MM)},
        H=_pose_H_img_from_mm(2.0, -2.0, 0.5, 0.0, 0.0, 195.0),
        blur=0.0,
    ))

    # 1 HELD-OUT tilted frame (mid-solve state 6, NEVER used in stitching or depth estimation!)
    ho_idx = 6
    sm_ho = [float(v) for v in path_mm[ho_idx]]
    heldout_ord = len(frame_specs)
    frame_specs.append(dict(
        kind="heldout", state_idx=ho_idx, state_grid=path_grid[ho_idx],
        q_l=sm_ho[0], q_r=sm_ho[1],
        pins={"pin_tl": (sm_ho[2], gen.PIN_Y_TOP_MM), "pin_tr": (sm_ho[2] + gen.LINK_OFFSET_MM, gen.PIN_Y_TOP_MM),
              "pin_bl": (sm_ho[3], gen.PIN_Y_BOT_MM), "pin_br": (sm_ho[3] + gen.LINK_OFFSET_MM, gen.PIN_Y_BOT_MM)},
        H=_pose_H_img_from_mm(7.5, -6.5, 2.5, 2.0, -2.0, 198.0),
        blur=0.0,
    ))

    frames = [
        (i, i / 30.0, _render_synthetic_frame(
            sp["H"], tex_l, T_l, tex_r, T_r, front_solid_u8, T_canon_mm_from_px, gen,
            q_y_left_mm=sp["q_l"], q_y_right_mm=sp["q_r"], pins_xy_mm=sp["pins"],
            rng=rng, blur_sigma=sp["blur"], noise_sigma=0.0 if i == 0 else 2.0,
        ))
        for i, sp in enumerate(frame_specs)
    ]

    # 2. Canonical frame from frame 0 & PlanarRegistrar across the entire clip
    tpl_bgr = cv2.warpPerspective(frames[0][2], frame_specs[0]["H"] @ T_canon_mm_from_px, (w_c, h_c), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    canon = CanonicalFrame(tpl_bgr, front_solid, CANON_MM_PX, origin_c, ref_width_mm=100.0, landmarks_mm=dict(gen.RIVETS_MM))
    registrar = PlanarRegistrar(canon, rigid_bgr=TEAL_BGR, ecc_scale=0.5, min_ecc_cc=0.72, max_edge_rms_px=3.0)
    regs = registrar.register_clip(frames, max_gap=6, backfill=True)
    for i, sp in enumerate(frame_specs):
        if sp["kind"] in ("clean", "negative_control", "heldout"):
            assert regs[i].ok, f"sharp frame {i} ({sp['kind']}) failed registration: {regs[i].why}"

    # 3. Estimate recessed maze depth from parallax on static state-0 frames (frames 0, 1) plus a 3rd multi-angle static view
    #    (Use frames 0..1 plus 2 extra static-state-0 views at +/-14 deg so parallax has strong baseline!)
    static_frames = [(0, frames[0][2]), (1, frames[1][2])]
    static_regs = [regs[0], regs[1]]
    for extra_i, (yw, pt) in enumerate([(14.0, -10.0), (-14.0, 11.0)], start=100):
        H_e = _pose_H_img_from_mm(yw, pt, 2.0, 0.0, 0.0, 195.0)
        im_e = _render_synthetic_frame(
            H_e, tex_l, T_l, tex_r, T_r, front_solid_u8, T_canon_mm_from_px, gen,
            q_y_left_mm=frame_specs[0]["q_l"], q_y_right_mm=frame_specs[0]["q_r"],
            pins_xy_mm=frame_specs[0]["pins"], rng=rng, blur_sigma=0.0, noise_sigma=2.0,
        )
        r_e = registrar.register(im_e, ordinal=extra_i, init_H_img_from_tpl=regs[0].H_img_from_tpl)
        assert r_e.ok
        static_frames.append((extra_i, im_e))
        static_regs.append(r_e)

    win_eroded = cv2.erode(win_open.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    depth_views = [(bgr, r.H_img_from_mm) for (_, bgr), r in zip(static_frames, static_regs) if r.H_img_from_mm is not None]
    depth_est = estimate_layer_depth(depth_views, K_MAT, canon.T_mm_from_px, canon.shape, win_eroded, depth_range_mm=(0.0, 8.0))
    assert depth_est.ok, f"depth estimation failed: {depth_est}"
    assert abs(depth_est.depth_mm - D_MAZE_TRUE_MM) <= 0.40, (
        f"depth error {abs(depth_est.depth_mm - D_MAZE_TRUE_MM):.3f} mm > 0.40 mm bar (est={depth_est.depth_mm:.2f})"
    )

    # 4. Track all 4 follower pins at z_cap via exact homography_at_depth AND both sliding maze halves at d_est
    pin_slots = [
        SlotSpec("pin_tl", "x", gen.PIN_Y_TOP_MM, (-32.0, -8.0), pin_radius_mm=gen.CAP_RADIUS_MM),
        SlotSpec("pin_tr", "x", gen.PIN_Y_TOP_MM, (8.0, 32.0), pin_radius_mm=gen.CAP_RADIUS_MM),
        SlotSpec("pin_bl", "x", gen.PIN_Y_BOT_MM, (-32.0, -8.0), pin_radius_mm=gen.CAP_RADIUS_MM),
        SlotSpec("pin_br", "x", gen.PIN_Y_BOT_MM, (8.0, 32.0), pin_radius_mm=gen.CAP_RADIUS_MM),
    ]
    yy_c, xx_c = np.mgrid[0:h_c, 0:w_c]
    xmm_c = origin_c[0] + xx_c * CANON_MM_PX
    ymm_c = origin_c[1] - yy_c * CANON_MM_PX

    tracked_pins: list[dict[str, object]] = []
    warped_maze_seq: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    for (oid, ts, bgr), reg in zip(frames, regs):
        assert reg.H_img_from_mm is not None
        H_cap = homography_at_depth(reg.H_img_from_mm, K_MAT, Z_CAP_TRUE_MM) @ canon.T_mm_from_px
        w_cap = cv2.warpPerspective(bgr, H_cap, (w_c, h_c), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        p_row = {}
        for sl in pin_slots:
            p_row[sl.id] = track_slot_pin(w_cap, canon, sl, rigid_bgr=TEAL_BGR, min_score=0.35)
        tracked_pins.append(p_row)

        H_mz = homography_at_depth(reg.H_img_from_mm, K_MAT, depth_est.depth_mm) @ canon.T_mm_from_px
        w_mz = cv2.warpPerspective(bgr, H_mz, (w_c, h_c), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        vm = win_eroded.copy()
        for sl in pin_slots:
            ob = p_row[sl.id]
            if ob.ok and ob.coord_mm is not None:
                vm &= (np.hypot(xmm_c - ob.coord_mm, ymm_c - sl.fixed_coord_mm) > gen.CAP_RADIUS_MM + 1.0)
        warped_maze_seq.append((oid, ts, w_mz, vm))

    slide_specs = [
        SlideSpec("maze_left", "y", (-36.0, -4.0), (-28.0, 28.0), travel_range_mm=(-22.0, 4.0)),
        SlideSpec("maze_right", "y", (4.0, 36.0), (-28.0, 28.0), travel_range_mm=(-22.0, 4.0)),
    ]
    slide_tracks = {sp.id: track_sliding_layer(warped_maze_seq, canon, sp, step_window_mm=24.0) for sp in slide_specs}

    # Verify sharp-frame continuous tracking bars AND 100% exact visited discrete states!
    q0_l, q0_r = frame_specs[0]["q_l"], frame_specs[0]["q_r"]
    pin_errs, half_errs = [], []
    recovered_states: list[list[int]] = []
    for i, sp in enumerate(frame_specs):
        if sp["kind"] != "clean":
            continue
        sl_l = slide_tracks["maze_left"][i]
        sl_r = slide_tracks["maze_right"][i]
        assert sl_l.ok and sl_r.ok and sl_l.shift_mm is not None and sl_r.shift_mm is not None
        q_l_est = q0_l + float(sl_l.shift_mm)
        q_r_est = q0_r + float(sl_r.shift_mm)
        half_errs.extend([q_l_est - sp["q_l"], q_r_est - sp["q_r"]])

        for pid, (x_true, _) in sp["pins"].items():
            ob = tracked_pins[i][pid]
            assert ob.ok and ob.coord_mm is not None, f"frame {i} {pid} failed tracking"
            pin_errs.append(float(ob.coord_mm) - x_true)

        # Quantize recovered continuous pose to discrete grid state (rL, rR, cT, cB)
        r_l = int(round((gen.GRID_ORIGIN_Y_MM - (gen.PIN_Y_TOP_MM - q_l_est)) / gen.PITCH_MM))
        r_r = int(round((gen.GRID_ORIGIN_Y_MM - (gen.PIN_Y_TOP_MM - q_r_est)) / gen.PITCH_MM))
        c_t = int(round((float(tracked_pins[i]["pin_tl"].coord_mm) - gen.LEFT_ORIGIN_X_MM) / gen.PITCH_MM))
        c_b = int(round((float(tracked_pins[i]["pin_bl"].coord_mm) - gen.LEFT_ORIGIN_X_MM) / gen.PITCH_MM))
        st_rec = [r_l, r_r, c_t, c_b]
        assert st_rec == sp["state_grid"], f"frame {i} discrete state {st_rec} != ground truth {sp['state_grid']}"
        if not recovered_states or recovered_states[-1] != st_rec:
            recovered_states.append(st_rec)

    assert recovered_states == path_grid, f"visited state sequence mismatch: {recovered_states} != {path_grid}"
    pin_rms = float(np.sqrt(np.mean(np.square(pin_errs))))
    pin_max = float(np.max(np.abs(pin_errs)))
    half_rms = float(np.sqrt(np.mean(np.square(half_errs))))
    assert pin_rms <= 0.25, f"sharp pin x RMS {pin_rms:.3f} mm > 0.25 mm bar"
    assert pin_max <= 0.50, f"sharp pin x max {pin_max:.3f} mm > 0.50 mm bar"
    assert half_rms <= 0.25, f"sharp half y RMS {half_rms:.3f} mm > 0.25 mm bar"

    # 5. Stitch channel maps from clean + transition frames ONLY (excluding blurred, negative control, and held-out!)
    clean_idx = [i for i, sp in enumerate(frame_specs) if sp["kind"] in ("clean", "transition")]
    stitched_maps: dict[str, ChannelMap] = {}
    for mid, x_b, roi_b, gt_lbl, gt_meta in [
        ("maze_left", (-38.0, -2.0), (-36.0, -4.0, -26.0, 26.0), lbl_l_gt, gl["raster"]),
        ("maze_right", (2.0, 38.0), (4.0, 36.0, -26.0, 26.0), lbl_r_gt, gr["raster"]),
    ]:
        s_frames = [(frames[i][0], frames[i][2]) for i in clean_idx]
        s_regs = [regs[i] for i in clean_idx]
        s_shifts = [(0.0, float(q0_l if mid == "maze_left" else q0_r) + float(slide_tracks[mid][i].shift_mm)) for i in clean_idx]

        def _make_vis(x_range):
            def _vis(k, _bgr, _reg):
                i_orig = clean_idx[k]
                vm = warped_maze_seq[i_orig][3]
                return vm & (xmm_c >= x_range[0] + 0.5) & (xmm_c <= x_range[1] - 0.5)
            return _vis

        st = stitch_layer_raster(
            mid, s_frames, s_regs, s_shifts, K_MAT, depth_est.depth_mm,
            x_bounds_mm=x_b, y_bounds_mm=(-28.0, 28.0), mm_per_px=0.1,
            valid_mask_in_canonical=_make_vis(x_b), canonical=canon, min_view_cos=0.80,
        )
        geom = fit_orthogonal_grid(st, roi_bounds_mm=roi_b, pitch_range_mm=(8.0, 12.5))
        assert abs(geom.pitch_x_mm - gen.PITCH_MM) <= 0.25
        assert abs(geom.pitch_y_mm - gen.PITCH_MM) <= 0.25
        assert abs(geom.channel_width_x_mm - gen.CHANNEL_W_MM) <= 0.15, (
            f"{mid} channel_width_x {geom.channel_width_x_mm:.3f} vs true {gen.CHANNEL_W_MM:.2f}"
        )
        assert abs(geom.channel_width_y_mm - gen.CHANNEL_W_MM) <= 0.15, (
            f"{mid} channel_width_y {geom.channel_width_y_mm:.3f} vs true {gen.CHANNEL_W_MM:.2f}"
        )
        gc = classify_orthogonal_grid(st, geom)
        cl_lbl = gc.classified_layer.labels

        # Compare stitched classification against ground-truth binary raster (0=wall, 1=channel) inside the 3x5 ROI!
        sh, sw = cl_lbl.shape
        gy, gx = np.mgrid[0:sh, 0:sw]
        mx = st.origin_mm[0] + gx * st.mm_per_px
        my = st.origin_mm[1] - gy * st.mm_per_px
        ox_g, oy_min_g = float(gt_meta["origin_mm"][0]), float(gt_meta["origin_mm"][1])
        px_g = float(gt_meta["pixel_size_mm"])
        oy_max_g = oy_min_g + gt_lbl.shape[0] * px_g
        u_g = np.clip(np.rint((mx - ox_g) / px_g - 0.5).astype(int), 0, gt_lbl.shape[1] - 1)
        v_g = np.clip(np.rint((oy_max_g - my) / px_g - 0.5).astype(int), 0, gt_lbl.shape[0] - 1)
        gt_ch = gt_lbl[v_g, u_g] == 1
        in_roi = (mx >= roi_b[0] + 1.5) & (mx <= roi_b[1] - 1.5) & (my >= roi_b[2] + 1.5) & (my <= roi_b[3] - 1.5) & (cl_lbl != 0)
        pred_ch = cl_lbl == CHANNEL
        inter = float((pred_ch & gt_ch & in_roi).sum())
        union = float(((pred_ch | gt_ch) & in_roi).sum())
        iou = inter / max(union, 1.0)
        assert iou >= 0.95, f"{mid} stitched channel IoU {iou:.4f} < 0.95 bar"
        stitched_maps[mid] = ChannelMap(mid, cl_lbl, st.origin_mm, st.mm_per_px)

    # 6. Per-observation clearance audit across clean + blurred_miss + sharp negative_control frames!
    pin_to_maze = {"pin_tl": "maze_left", "pin_bl": "maze_left", "pin_tr": "maze_right", "pin_br": "maze_right"}
    slot_y = {"pin_tl": gen.PIN_Y_TOP_MM, "pin_tr": gen.PIN_Y_TOP_MM, "pin_bl": gen.PIN_Y_BOT_MM, "pin_br": gen.PIN_Y_BOT_MM}
    audit_obs: list[FollowerObservation] = []
    for i in range(heldout_ord):  # exclude held-out frame from sequence audit
        reg = regs[i]
        bgr = frames[i][2]
        ang = float(np.degrees(np.arccos(np.clip(view_cos_angle(reg.H_img_from_mm, K_MAT), 0.0, 1.0))))
        H_cap_img = homography_at_depth(reg.H_img_from_mm, K_MAT, Z_CAP_TRUE_MM)
        for pid in ("pin_tl", "pin_bl", "pin_tr", "pin_br"):
            mid = pin_to_maze[pid]
            ob = tracked_pins[i][pid]
            sl_ob = slide_tracks[mid][i]
            if not (ob.ok and ob.coord_mm is not None and sl_ob.ok and sl_ob.shift_mm is not None):
                continue
            q_y = (q0_l if mid == "maze_left" else q0_r) + float(sl_ob.shift_mm)
            x_m = float(ob.coord_mm)
            y_layer = slot_y[pid] - q_y
            sh_in = local_box_sharpness(bgr, H_cap_img, x_m, slot_y[pid], box_mm=6.0)
            sh_rm = local_box_sharpness(bgr, H_cap_img, x_m, slot_y[pid], box_mm=10.0)
            audit_obs.append(FollowerObservation(
                clip="synthetic", ordinal=i, follower_id=pid, layer_id=mid,
                x_mm=x_m, y_mm=y_layer, score=float(ob.score), view_angle_deg=ang,
                sharpness_inner=sh_in, sharpness_rim=sh_rm,
                prev_follower_disp_mm=0.0, prev_layer_disp_mm=0.0, occluder_frac=0.0,
            ))

    # Clean-only subset must achieve 100% in-channel at r = 1.5 mm (0 misses > 0.62 mm)!
    clean_obs = [o for o in audit_obs if frame_specs[o.ordinal]["kind"] == "clean"]
    rep_clean = audit_follower_clearance(
        clean_obs, stitched_maps, radii_mm=(0.0, 1.0, gen.SHAFT_RADIUS_MM),
        eval_radius_mm=gen.SHAFT_RADIUS_MM, intrusion_threshold_mm=0.62,
    )
    assert rep_clean.in_channel_by_radius[f"{gen.SHAFT_RADIUS_MM:.2f}"]["all"] == 100.0, (
        f"clean sharp frames clearance < 100%: {rep_clean.in_channel_by_radius}"
    )
    assert rep_clean.n_misses_above_threshold == 0

    # Full audit including the 4 blurred miss frames AND the sharp negative-control frame:
    rep_full = audit_follower_clearance(
        audit_obs, stitched_maps, radii_mm=(0.0, 1.0, gen.SHAFT_RADIUS_MM),
        eval_radius_mm=gen.SHAFT_RADIUS_MM, intrusion_threshold_mm=0.62,
    )
    miss_by_ord = {(m.ordinal, m.follower_id): m for m in rep_full.misses}
    # Negative control: MUST be detected as a >0.62 mm miss AND flagged "unexplained" (NOT "blur")!
    assert (neg_ctrl_ord, "pin_tr") in miss_by_ord, f"negative control frame {neg_ctrl_ord} was not caught by clearance audit!"
    neg_row = miss_by_ord[(neg_ctrl_ord, "pin_tr")]
    assert neg_row.primary_reason == "unexplained", f"negative control misclassified as {neg_row.reasons} instead of unexplained"
    assert "blur" not in neg_row.reasons

    # Blurred miss frames: ALL 4 must be caught AND flagged as "blur"!
    blur_ords = [i for i, sp in enumerate(frame_specs) if sp["kind"] == "blurred_miss"]
    for bo in blur_ords:
        assert (bo, "pin_tr") in miss_by_ord, f"blurred miss frame {bo} not caught by clearance audit"
        assert miss_by_ord[(bo, "pin_tr")].primary_reason == "blur", (
            f"blurred frame {bo} classified as {miss_by_ord[(bo, 'pin_tr')].reasons} instead of blur"
        )

    # 7. Stage-9 held-out model-vs-footage edge check on heldout_ord (NEVER used in stitching!)
    im_ho = frames[heldout_ord][2]
    reg_ho = regs[heldout_ord]
    gray_ho = cv2.cvtColor(im_ho, cv2.COLOR_BGR2GRAY)
    edges_ho = cv2.Canny(cv2.GaussianBlur(gray_ho, (3, 3), 0.7), 30, 90)
    edt_ho = cv2.distanceTransform((edges_ho == 0).astype(np.uint8), cv2.DIST_L2, 5)

    def _edge_med_p90_mm(H_part: np.ndarray, pts_mm: np.ndarray, valid_mask_img: np.ndarray | None = None) -> tuple[float, float]:
        ones = np.ones((len(pts_mm), 1))
        q = (H_part @ np.hstack([pts_mm, ones]).T).T
        uv = q[:, :2] / q[:, 2:3]
        qx = (H_part @ np.hstack([pts_mm + np.array([0.5, 0.0]), ones]).T).T
        qy = (H_part @ np.hstack([pts_mm + np.array([0.0, 0.5]), ones]).T).T
        ppm = np.sqrt((np.linalg.norm(qx[:, :2] / qx[:, 2:3] - uv, axis=1) / 0.5) *
                      (np.linalg.norm(qy[:, :2] / qy[:, 2:3] - uv, axis=1) / 0.5))
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 4) & (u < IMG_W - 4) & (v >= 4) & (v < IMG_H - 4)
        u, v, ppm = u[ok], v[ok], ppm[ok]
        if valid_mask_img is not None:
            vm = valid_mask_img[v, u]
            u, v, ppm = u[vm], v[vm], ppm[vm]
        d_mm = edt_ho[v, u] / np.maximum(ppm, 1e-6)
        return float(np.median(d_mm)), float(np.percentile(d_mm, 90))

    H_ho_mz = homography_at_depth(reg_ho.H_img_from_mm, K_MAT, depth_est.depth_mm)
    win_img = cv2.warpPerspective(warped_maze_seq[heldout_ord][3].astype(np.uint8), reg_ho.H_img_from_mm @ T_canon_mm_from_px, (IMG_W, IMG_H), flags=cv2.INTER_NEAREST) > 0

    # 7a. PRIMARY Stage-9 check: RECOVERED model (segmented front frame + stitched/classified maze maps) vs held-out footage!
    rec_front_mask = (np.linalg.norm(canon.template_bgr.astype(np.float32) - TEAL_BGR[None, None, :], axis=2) < 35.0).astype(np.uint8)
    rec_ff_cnts, _ = cv2.findContours(rec_front_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rec_ff_pts = []
    for c in rec_ff_cnts:
        if len(c) < 12:
            continue
        pts_px = c.reshape(-1, 2)
        rec_ff_pts.append(np.column_stack([origin_c[0] + pts_px[:, 0] * CANON_MM_PX, origin_c[1] - pts_px[:, 1] * CANON_MM_PX]))
    rec_ff_med, rec_ff_p90 = _edge_med_p90_mm(reg_ho.H_img_from_mm, np.vstack(rec_ff_pts))
    assert rec_ff_med <= 0.30 and rec_ff_p90 <= 0.80, (
        f"held-out RECOVERED front_frame failed: med={rec_ff_med:.3f}, p90={rec_ff_p90:.3f} mm"
    )

    rec_mz_pts = []
    k3 = np.ones((3, 3), dtype=np.uint8)
    for mid, q0 in [("maze_left", q0_l), ("maze_right", q0_r)]:
        cmap = stitched_maps[mid]
        q_y_ho = q0 + float(slide_tracks[mid][heldout_ord].shift_mm)
        wall_u8 = (cmap.labels == 1).astype(np.uint8)
        near_ch = cv2.dilate((cmap.labels == CHANNEL).astype(np.uint8), k3) > 0
        cnts, _ = cv2.findContours(wall_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            pts_px = c.reshape(-1, 2)
            # Keep only genuine wall-to-channel boundaries (exclude artificial seen/unseen stitch borders)
            keep = near_ch[pts_px[:, 1], pts_px[:, 0]]
            if not np.any(keep):
                continue
            pts_px = pts_px[keep]
            pts_mm = np.column_stack([
                cmap.origin_mm[0] + pts_px[:, 0] * cmap.mm_per_px,
                cmap.origin_mm[1] - pts_px[:, 1] * cmap.mm_per_px + q_y_ho,
            ])
            rec_mz_pts.append(pts_mm)
    rec_mz_med, rec_mz_p90 = _edge_med_p90_mm(H_ho_mz, np.vstack(rec_mz_pts), valid_mask_img=win_img)
    assert rec_mz_med <= 0.30 and rec_mz_p90 <= 0.80, (
        f"held-out RECOVERED maze_walls failed: med={rec_mz_med:.3f}, p90={rec_mz_p90:.3f} mm"
    )

    # 7b. SECONDARY 'pose-only' check: generator ground-truth geometry projected through recovered pose/depth/slides
    outer_mm, wins_mm, _ = _build_front_frame_polygons(gen)
    ff_pts = []
    for poly in [outer_mm] + wins_mm:
        for k in range(len(poly)):
            a, b = poly[k], poly[(k + 1) % len(poly)]
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.5)))
            t = np.linspace(0.0, 1.0, n, endpoint=False)
            ff_pts.append(a[None, :] + t[:, None] * (b - a)[None, :])
    pose_ff_med, pose_ff_p90 = _edge_med_p90_mm(reg_ho.H_img_from_mm, np.vstack(ff_pts))
    assert pose_ff_med <= 0.30 and pose_ff_p90 <= 0.80, (
        f"held-out pose-only front_frame failed: med={pose_ff_med:.3f}, p90={pose_ff_p90:.3f} mm"
    )

    pose_mz_pts = []
    for mid, tex_gt, T_gt, q0 in [("maze_left", tex_l, T_l, q0_l), ("maze_right", tex_r, T_r, q0_r)]:
        q_y_ho = q0 + float(slide_tracks[mid][heldout_ord].shift_mm)
        cnts, _ = cv2.findContours((tex_gt[..., 3] > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            pts_px = c.reshape(-1, 2)
            pts_mm = np.column_stack([
                T_gt[0, 0] * pts_px[:, 0] + T_gt[0, 2],
                T_gt[1, 1] * pts_px[:, 1] + T_gt[1, 2] + q_y_ho,
            ])
            pose_mz_pts.append(pts_mm)
    pose_mz_med, pose_mz_p90 = _edge_med_p90_mm(H_ho_mz, np.vstack(pose_mz_pts), valid_mask_img=win_img)
    assert pose_mz_med <= 0.30 and pose_mz_p90 <= 0.80, (
        f"held-out pose-only maze_walls failed: med={pose_mz_med:.3f}, p90={pose_mz_p90:.3f} mm"
    )
