"""Synthetic 1920x1080 ground-truth tests for v2s.planar (layered flat mechanisms moved by hand).

Bars fixed before running (from docs/briefs/puzzle-track.md):
  - Render a 3D layered flat puzzle (rigid frame at z=0 with slots and 5 rivets, two sliding maze halves at true
    depth d=6.0 mm with known channels, linked pins proud at z=-1.5 mm, stationary check layer at z=9.0 mm) under
    random tilted camera poses, sensor noise, and blur at 1920x1080.
  - Recover layer depth within 0.3 mm of ground truth.
  - Recover pin x and maze-half y states within 0.2 mm RMS, and verify linked pin pairs.
  - Recover each sliding maze map at 0.1 mm/px with IoU >= 0.98 where seen (both wall and channel).
  - Recover the recessed check layer through moving maze channels with IoU >= 0.95 where seen.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from v2s.planar.depth import (
    decompose_homography,
    estimate_layer_depth,
    homography_at_depth,
    pinhole_K,
    project_point_between_depths,
)
from v2s.planar.frame import CanonicalFrame, PlanarRegistrar
from v2s.planar.grid import classify_orthogonal_grid, fit_orthogonal_grid
from v2s.planar.state import (
    SlideSpec,
    SlotSpec,
    check_linked_pairs,
    track_sliding_layer,
    track_slot_pin,
)
from v2s.planar.stitch import (
    CHANNEL,
    UNSEEN,
    WALL,
    classify_layer_wall_channel,
    stitch_layer_raster,
    stitch_through_apertures,
)

W_IMG, H_IMG = 1920, 1080
FOCAL_PX = 1600.0
K_MAT = pinhole_K(FOCAL_PX, W_IMG, H_IMG)

FRAME_BGR = np.array([32.0, 35.0, 82.0], dtype=np.float32)      # matte red wood frame
MAZE_WALL_BGR = np.array([150.0, 175.0, 195.0], dtype=np.float32)  # cream birch wood
CHECK_WALL_BGR = np.array([105.0, 122.0, 138.0], dtype=np.float32) # recessed cream check layer
DARK_BG_BGR = np.array([22.0, 24.0, 28.0], dtype=np.float32)    # black cut-out channel

D_MAZE_TRUE = 6.0    # mm behind front frame z = 0
D_CHECK_TRUE = 9.0   # mm behind front frame z = 0
D_PIN_TRUE = -1.5    # mm proud of front frame z = 0

RIVETS = {
    "rivet_tl": [-16.0, 68.0],
    "rivet_tr": [16.0, 68.0],
    "rivet_ml": [-50.0, 0.0],
    "rivet_mr": [50.0, 0.0],
    "rivet_bc": [0.0, -44.0],
}

CANON_X = (-68.0, 68.0)
CANON_Y = (-64.0, 92.0)
CANON_MM_PX = 0.2

PIN_SLOTS = [
    SlotSpec("pin_tl", "x", fixed_coord_mm=20.0, range_mm=(-36.0, -6.0), pin_radius_mm=4.5, depth_mm=D_PIN_TRUE),
    SlotSpec("pin_tr", "x", fixed_coord_mm=20.0, range_mm=(6.0, 36.0), pin_radius_mm=4.5, depth_mm=D_PIN_TRUE),
    SlotSpec("pin_bl", "x", fixed_coord_mm=-14.0, range_mm=(-36.0, -6.0), pin_radius_mm=4.5, depth_mm=D_PIN_TRUE),
    SlotSpec("pin_br", "x", fixed_coord_mm=-14.0, range_mm=(6.0, 36.0), pin_radius_mm=4.5, depth_mm=D_PIN_TRUE),
]


def _make_ground_truth_maze(side: str, x_bounds: tuple[float, float], y_bounds: tuple[float, float],
                            mm_per_px: float = 0.1) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Build an exact known orthogonal maze half raster at 0.1 mm/px (1=WALL, 2=CHANNEL)."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    w = int(round((x1 - x0) / mm_per_px))
    h = int(round((y1 - y0) / mm_per_px))
    labels = np.full((h, w), WALL, dtype=np.uint8)

    def carve(xa: float, xb: float, ya: float, yb: float) -> None:
        c0 = max(0, int(round((xa - x0) / mm_per_px)))
        c1 = min(w, int(round((xb - x0) / mm_per_px)))
        r0 = max(0, int(round((y1 - yb) / mm_per_px)))
        r1 = min(h, int(round((y1 - ya) / mm_per_px)))
        labels[r0:r1, c0:c1] = CHANNEL

    if side == "left":
        # Rich orthogonal maze corridors spanning [-36, -6] x [-30, +62] mm (5 mm wide corridors).
        carve(-35.0, -30.0, -24.0, 56.0)
        carve(-35.0, -14.0, 51.0, 56.0)
        carve(-19.0, -14.0, 26.0, 56.0)
        carve(-28.0, -14.0, 26.0, 31.0)
        carve(-28.0, -23.0, 6.0, 31.0)
        carve(-28.0, -8.0, 6.0, 11.0)
        carve(-13.0, -8.0, -20.0, 11.0)
        carve(-35.0, -8.0, -20.0, -15.0)
        carve(-25.0, -20.0, -20.0, -2.0)
    else:
        carve(8.0, 13.0, -24.0, 56.0)
        carve(8.0, 34.0, 51.0, 56.0)
        carve(29.0, 34.0, 22.0, 56.0)
        carve(18.0, 34.0, 22.0, 27.0)
        carve(18.0, 23.0, 2.0, 27.0)
        carve(18.0, 35.0, 2.0, 7.0)
        carve(30.0, 35.0, -22.0, 7.0)
        carve(8.0, 35.0, -22.0, -17.0)
        carve(18.0, 23.0, -17.0, -4.0)

    T_px_from_mm = np.array([[1.0 / mm_per_px, 0.0, -x0 / mm_per_px],
                             [0.0, -1.0 / mm_per_px, y1 / mm_per_px],
                             [0.0, 0.0, 1.0]], dtype=np.float64)
    return labels, T_px_from_mm, (x0, y1)


def _make_ground_truth_check(x_bounds=(-42.0, 42.0), y_bounds=(-38.0, 58.0), mm_per_px=0.1):
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    w = int(round((x1 - x0) / mm_per_px))
    h = int(round((y1 - y0) / mm_per_px))
    labels = np.full((h, w), WALL, dtype=np.uint8)

    def carve(xa, xb, ya, yb):
        c0 = max(0, int(round((xa - x0) / mm_per_px)))
        c1 = min(w, int(round((xb - x0) / mm_per_px)))
        r0 = max(0, int(round((y1 - yb) / mm_per_px)))
        r1 = min(h, int(round((y1 - ya) / mm_per_px)))
        labels[r0:r1, c0:c1] = CHANNEL

    # Two top-right check-layer release cutouts (one per half).
    carve(-22.0, -4.0, 22.0, 56.0)
    carve(14.0, 38.0, 22.0, 56.0)
    carve(28.0, 36.0, -24.0, 22.0)
    T_px = np.array([[1.0 / mm_per_px, 0.0, -x0 / mm_per_px],
                     [0.0, -1.0 / mm_per_px, y1 / mm_per_px],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
    return labels, T_px, (x0, y1)


def _make_rigid_frame_mask(x_mm: np.ndarray, y_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (full_red_mask, strict_ecc_mask) for the synthetic red front frame in canonical mm."""
    # Oval lock body with top square shoulders and flat bottom.
    oval = ((x_mm / 60.0) ** 2 + ((y_mm - 8.0) / 72.0) ** 2) <= 1.0
    shoulders = (np.abs(x_mm) <= 44.0) & (y_mm >= 50.0) & (y_mm <= 74.0)
    body = (oval | shoulders) & (y_mm >= -52.0) & (y_mm <= 74.0)
    # Cut out the inner viewing window.
    win = (np.abs(x_mm) <= 40.0) & (y_mm >= -38.0) & (y_mm <= 56.0)
    full_red = body & (~win)
    # Add back the top U-tongue, bottom semicircle, central ring, and 2 horizontal slot bars!
    full_red |= (x_mm ** 2 + (y_mm - 56.0) ** 2) <= (15.0 ** 2)
    full_red |= (x_mm ** 2 + (y_mm + 44.0) ** 2) <= (14.0 ** 2)
    full_red |= (((x_mm ** 2 + (y_mm - 3.0) ** 2) <= (12.0 ** 2)) & ((x_mm ** 2 + (y_mm - 3.0) ** 2) >= (8.0 ** 2)))
    for sy in (20.0, -14.0):
        bar = (np.abs(x_mm) <= 42.0) & (np.abs(y_mm - sy) <= 5.0)
        slot_l = (x_mm >= -36.0) & (x_mm <= -6.0) & (np.abs(y_mm - sy) <= 2.2)
        slot_r = (x_mm >= 6.0) & (x_mm <= 36.0) & (np.abs(y_mm - sy) <= 2.2)
        full_red |= bar & (~slot_l) & (~slot_r)
    full_red &= (y_mm >= -52.0) & (y_mm <= 74.0)

    ecc_mask = full_red.copy()
    for sl in PIN_SLOTS:
        in_band = (x_mm >= sl.range_mm[0] - 6.0) & (x_mm <= sl.range_mm[1] + 6.0) & (np.abs(y_mm - sl.fixed_coord_mm) <= 6.0)
        ecc_mask &= ~in_band
    for rx, ry in RIVETS.values():
        ecc_mask |= ((x_mm - rx) ** 2 + (y_mm - ry) ** 2) <= (4.6 ** 2)
    return full_red, ecc_mask


def _pose_H_img_from_mm(yaw_deg: float, pitch_deg: float, roll_deg: float, tx: float, ty: float, tz: float) -> np.ndarray:
    """Exact 3D pinhole homography H_img_from_mm mapping canonical front plane (z=0, +x right, +y up) to 1920x1080 px."""
    # Base camera looks along +Z_cam at the front plane (+x_mm -> +x_cam, +y_mm -> -y_cam, +z_into -> +z_cam).
    R0 = np.diag([1.0, -1.0, 1.0])
    rx, ry, rz = np.deg2rad([pitch_deg, yaw_deg, roll_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx @ R0
    t = np.array([tx, ty, tz], dtype=np.float64)
    H = K_MAT @ np.column_stack([R[:, 0], R[:, 1], t])
    return H / H[2, 2]


def _render_layered_frame(
    H_front: np.ndarray,
    maze_left_gt, maze_right_gt, check_gt,
    full_red_canon: np.ndarray, canon: CanonicalFrame,
    y_left_mm: float, y_right_mm: float,
    pins_x_mm: dict[str, float],
    rng: np.random.Generator,
    noise_sigma: float = 4.0,
    blur_sigma: float = 0.5,
) -> np.ndarray:
    """Physically projective 3D rendering of all 4 depth planes (check z=9, mazes z=6, frame z=0, pins z=-1.5)."""
    # Textured neutral background (carpet/table).
    img = np.full((H_IMG, W_IMG, 3), 125.0, dtype=np.float32)

    # 1. Stationary check layer at z = D_CHECK_TRUE (9.0 mm behind front frame).
    chk_lbl, chk_Tpx, _ = check_gt
    chk_bgr = np.where((chk_lbl == WALL)[..., None], CHECK_WALL_BGR, DARK_BG_BGR).astype(np.uint8)
    H_chk_img_from_px = homography_at_depth(H_front, K_MAT, D_CHECK_TRUE) @ np.linalg.inv(chk_Tpx)
    w_chk = cv2.warpPerspective(chk_bgr, H_chk_img_from_px, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR)
    m_chk = cv2.warpPerspective(np.full(chk_lbl.shape, 255, np.uint8), H_chk_img_from_px, (W_IMG, H_IMG),
                                flags=cv2.INTER_NEAREST) > 127
    img[m_chk] = w_chk[m_chk]

    # 2. Left & right sliding maze halves at z = D_MAZE_TRUE (6.0 mm behind front frame), shifted by y_left / y_right!
    H_mz_base = homography_at_depth(H_front, K_MAT, D_MAZE_TRUE)
    for (m_lbl, m_Tpx, _), dy in [(maze_left_gt, y_left_mm), (maze_right_gt, y_right_mm)]:
        T_shift = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_m = H_mz_base @ T_shift @ np.linalg.inv(m_Tpx)
        # Only maze WALL pixels are opaque cream wood; CHANNEL pixels are transparent cut-outs showing the check layer!
        wall_alpha = (m_lbl == WALL).astype(np.float32)
        wa_img = cv2.warpPerspective(wall_alpha, H_m, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR)
        img = wa_img[..., None] * MAZE_WALL_BGR[None, None, :] + (1.0 - wa_img[..., None]) * img

    # 3. Rigid red front frame + 5 fixed metallic rivets at z = 0.0 mm!
    H_f_px = H_front @ canon.T_mm_from_px
    red_a = cv2.warpPerspective(full_red_canon.astype(np.float32), H_f_px, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR)
    img = red_a[..., None] * FRAME_BGR[None, None, :] + (1.0 - red_a[..., None]) * img

    # Draw 5 fixed metallic rivets on front plane z = 0.
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for rx, ry in RIVETS.values():
        pts_m = np.column_stack([rx + 4.3 * np.cos(th), ry + 4.3 * np.sin(th), np.ones(48)])
        proj = (H_front @ pts_m.T).T
        px = np.round(proj[:, :2] / proj[:, 2:3]).astype(np.int32)
        cv2.fillPoly(img, [px], (205.0, 210.0, 215.0))
        cv2.polylines(img, [px], True, (70.0, 72.0, 75.0), 2, cv2.LINE_AA)

    # 4. Four moving circular pins proud at z = D_PIN_TRUE (-1.5 mm in front of frame), with varying specular shade!
    H_pin = homography_at_depth(H_front, K_MAT, D_PIN_TRUE)
    for idx_p, sl in enumerate(PIN_SLOTS):
        px_m = pins_x_mm[sl.id]
        py_m = sl.fixed_coord_mm
        pts_m = np.column_stack([px_m + sl.pin_radius_mm * np.cos(th), py_m + sl.pin_radius_mm * np.sin(th), np.ones(48)])
        proj = (H_pin @ pts_m.T).T
        px = np.round(proj[:, :2] / proj[:, 2:3]).astype(np.int32)
        # Vary metallic cap brightness (some dark reflection, some bright silver) to prove reflection invariance!
        shade = float(90.0 + 115.0 * ((idx_p % 2) == 0))
        cv2.fillPoly(img, [px], (shade, shade + 4.0, shade + 6.0))
        cv2.polylines(img, [px], True, (235.0, 238.0, 240.0), 2, cv2.LINE_AA)

    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (3, 3), blur_sigma)
    if noise_sigma > 0:
        # Fast tiled+local noise across 1080p image
        tile = rng.normal(0.0, noise_sigma, (270, 480, 3)).astype(np.float32)
        img = img + np.tile(tile, (4, 4, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_planar_puzzle_depth_states_and_maze_iou_1080p():
    """Bars (fixed before running):
      - Layer depth error <= 0.3 mm (true 6.0 mm).
      - Pin x RMS <= 0.2 mm & linked pairs verified.
      - Sliding maze half y RMS <= 0.2 mm (for both halves).
      - Recovered 0.1 mm/px maze maps IoU >= 0.98 where seen (both wall and channel, both halves).
      - Recovered check layer through moving maze holes IoU >= 0.95 where seen.
    """
    rng = np.random.default_rng(2026)
    w_c = int(round((CANON_X[1] - CANON_X[0]) / CANON_MM_PX))
    h_c = int(round((CANON_Y[1] - CANON_Y[0]) / CANON_MM_PX))
    yy, xx = np.mgrid[0:h_c, 0:w_c]
    x_mm = CANON_X[0] + xx * CANON_MM_PX
    y_mm = CANON_Y[1] - yy * CANON_MM_PX
    full_red, ecc_mask = _make_rigid_frame_mask(x_mm, y_mm)

    maze_left_gt = _make_ground_truth_maze("left", (-41.0, -1.0), (-38.0, 74.0), mm_per_px=0.1)
    maze_right_gt = _make_ground_truth_maze("right", (1.0, 41.0), (-38.0, 74.0), mm_per_px=0.1)
    check_gt = _make_ground_truth_check((-42.0, 42.0), (-38.0, 58.0), mm_per_px=0.1)

    # Render a clean canonical reference template image (face-on at z=320 mm).
    canon_tmp = CanonicalFrame(np.zeros((h_c, w_c, 3), np.uint8), ecc_mask, CANON_MM_PX,
                               (CANON_X[0], CANON_Y[1]), ref_width_mm=120.0, landmarks_mm=dict(RIVETS))
    H_ref = _pose_H_img_from_mm(0.0, 0.0, 0.0, 0.0, 12.0, 300.0)
    ref_img = _render_layered_frame(
        H_ref, maze_left_gt, maze_right_gt, check_gt, full_red, canon_tmp,
        0.0, 0.0, {"pin_tl": -32.5, "pin_tr": 7.5, "pin_bl": -22.5, "pin_br": 17.5},
        rng, noise_sigma=0.0, blur_sigma=0.0,
    )
    tpl_bgr = cv2.warpPerspective(ref_img, H_ref @ canon_tmp.T_mm_from_px, (w_c, h_c),
                                  flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    canon = CanonicalFrame(tpl_bgr, ecc_mask, CANON_MM_PX, (CANON_X[0], CANON_Y[1]),
                           ref_width_mm=120.0, landmarks_mm=dict(RIVETS))
    registrar = PlanarRegistrar(canon, rigid_bgr=FRAME_BGR, ecc_scale=0.5, min_ecc_cc=0.75, max_edge_rms_px=2.0)

    # ---- 1. Layer depth recovery from 8 random tilted static views (yaw/pitch up to +/-25 deg)!
    depth_views = []
    for k in range(8):
        yaw = float(rng.uniform(-24.0, 24.0))
        pitch = float(rng.uniform(-22.0, 22.0))
        roll = float(rng.uniform(-12.0, 12.0))
        tz = float(rng.uniform(270.0, 360.0))
        H_gt = _pose_H_img_from_mm(yaw, pitch, roll, float(rng.uniform(-15, 15)), float(rng.uniform(-5, 20)), tz)
        im = _render_layered_frame(
            H_gt, maze_left_gt, maze_right_gt, check_gt, full_red, canon,
            0.0, 0.0, {"pin_tl": -32.5, "pin_tr": 7.5, "pin_bl": -22.5, "pin_br": 17.5},
            rng, noise_sigma=4.0, blur_sigma=0.5,
        )
        reg = registrar.register(im, ordinal=k, time_s=k / 30.0)
        assert reg.ok, f"static view {k} failed registration: {reg.why}"
        depth_views.append((im, reg.H_img_from_mm))

    k_d = max(5, int(round(4.0 / CANON_MM_PX)) | 1)
    red_dil_big = cv2.dilate(full_red.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_d, k_d))) > 0
    maze_depth_mask = (~red_dil_big) & (np.abs(x_mm) <= 38.0) & (y_mm >= -34.0) & (y_mm <= 52.0)
    maze_depth_mask &= (np.abs(y_mm - 20.0) > 8.0) & (np.abs(y_mm + 14.0) > 8.0)

    d_est = estimate_layer_depth(depth_views, K_MAT, canon.T_mm_from_px, canon.shape,
                                 maze_depth_mask, depth_range_mm=(0.0, 14.0))
    assert d_est.ok, d_est.why
    assert abs(d_est.depth_mm - D_MAZE_TRUE) <= 0.30, f"depth {d_est.depth_mm:.3f} vs {D_MAZE_TRUE} mm (>0.3 mm bar)"

    # ---- 2. Render 26 motion frames under random mild-to-moderate camera poses with independent maze slides & linked pins!
    n_seq = 26
    gt_y_left = np.concatenate([np.linspace(0.0, -22.0, 13), np.linspace(-20.0, 0.0, 13)])
    gt_y_right = np.concatenate([np.zeros(8), np.linspace(0.0, -22.0, 10), np.linspace(-18.0, 0.0, 8)])
    # Linked pairs: top offset = +40.0 mm, bottom offset = +40.0 mm, traveling 18 mm horizontally!
    gt_pin_tl = np.linspace(-32.5, -14.5, n_seq)
    gt_pin_tr = gt_pin_tl + 40.0
    gt_pin_bl = np.linspace(-12.5, -30.5, n_seq)
    gt_pin_br = gt_pin_bl + 40.0

    seq_frames = []
    for i in range(n_seq):
        yaw = float(rng.uniform(-10.0, 10.0))
        pitch = float(rng.uniform(-10.0, 10.0))
        roll = float(rng.uniform(-8.0, 8.0))
        tz = float(rng.uniform(270.0, 340.0))
        H_gt = _pose_H_img_from_mm(yaw, pitch, roll, float(rng.uniform(-12, 12)), float(rng.uniform(0, 18)), tz)
        pins_i = {"pin_tl": float(gt_pin_tl[i]), "pin_tr": float(gt_pin_tr[i]),
                  "pin_bl": float(gt_pin_bl[i]), "pin_br": float(gt_pin_br[i])}
        im = _render_layered_frame(
            H_gt, maze_left_gt, maze_right_gt, check_gt, full_red, canon,
            float(gt_y_left[i]), float(gt_y_right[i]), pins_i,
            rng, noise_sigma=4.0, blur_sigma=0.5,
        )
        seq_frames.append((i, i / 30.0, im))

    regs = registrar.register_clip(seq_frames)
    assert all(r.ok for r in regs), f"only {sum(r.ok for r in regs)}/{len(regs)} motion frames registered"

    # Track pins & sliding maze halves!
    k_red = max(3, int(round(2.4 / CANON_MM_PX)) | 1)
    red_dil = cv2.dilate(full_red.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_red, k_red))) > 0
    slot_bars = (np.abs(y_mm - 20.0) <= 6.2) | (np.abs(y_mm + 14.0) <= 6.2)

    pin_ser = {sl.id: [] for sl in PIN_SLOTS}
    warped_mz = []
    for (o, t, bgr), reg in zip(seq_frames, regs):
        H_p = homography_at_depth(reg.H_img_from_mm, K_MAT, D_PIN_TRUE) @ canon.T_mm_from_px
        w_p = cv2.warpPerspective(bgr, H_p, (w_c, h_c), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        for sl in PIN_SLOTS:
            pin_ser[sl.id].append(track_slot_pin(w_p, canon, sl, rigid_bgr=FRAME_BGR))
        H_m = homography_at_depth(reg.H_img_from_mm, K_MAT, d_est.depth_mm) @ canon.T_mm_from_px
        w_m = cv2.warpPerspective(bgr, H_m, (w_c, h_c), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        vm = (~red_dil) & (~slot_bars) & (np.abs(x_mm) <= 40.0) & (y_mm >= -37.0) & (y_mm <= 55.0)
        warped_mz.append((o, t, w_m, vm))

    # Check pin x RMS <= 0.20 mm bar & linkage verification!
    gt_pins_map = {"pin_tl": gt_pin_tl, "pin_tr": gt_pin_tr, "pin_bl": gt_pin_bl, "pin_br": gt_pin_br}
    for sid, gt_arr in gt_pins_map.items():
        obs = pin_ser[sid]
        assert all(o.ok for o in obs), f"pin {sid} missed frames"
        est = np.array([o.coord_mm for o in obs])
        rms = float(np.sqrt(np.mean((est - gt_arr) ** 2)))
        assert rms <= 0.20, f"pin {sid} RMS {rms:.3f} mm > 0.20 mm bar"

    linkage = check_linked_pairs(pin_ser, [("pin_tl", "pin_tr"), ("pin_bl", "pin_br")])
    for pair_k, info in linkage.items():
        assert info["linked"] is True, info
        assert abs(info["mean_offset_mm"] - 40.0) <= 0.20, info
        assert info["correlation"] >= 0.99, info

    # Check sliding maze half y RMS <= 0.20 mm bar!
    spec_l = SlideSpec("maze_left", "y", (-40.0, -1.5), (-37.0, 52.0), (-30.0, 5.0))
    spec_r = SlideSpec("maze_right", "y", (1.5, 40.0), (-37.0, 52.0), (-30.0, 5.0))
    tr_l = track_sliding_layer(warped_mz, canon, spec_l, step_window_mm=8.0, ref_frame_idx=0)
    tr_r = track_sliding_layer(warped_mz, canon, spec_r, step_window_mm=8.0, ref_frame_idx=0)
    est_yl = np.array([o.shift_mm for o in tr_l])
    est_yr = np.array([o.shift_mm for o in tr_r])
    rms_yl = float(np.sqrt(np.mean((est_yl - gt_y_left) ** 2)))
    rms_yr = float(np.sqrt(np.mean((est_yr - gt_y_right) ** 2)))
    assert rms_yl <= 0.20, f"maze_left y RMS {rms_yl:.3f} mm > 0.20 mm bar"
    assert rms_yr <= 0.20, f"maze_right y RMS {rms_yr:.3f} mm > 0.20 mm bar"

    # ---- 3. Stitch BOTH maze halves at 0.1 mm/px and verify IoU >= 0.98 where seen!
    frames_pair = [(o, bgr) for o, _, bgr in seq_frames]
    sh_l = [(0.0, float(v)) for v in est_yl]
    sh_r = [(0.0, float(v)) for v in est_yr]

    def _valid_fn(x_lo, x_hi):
        vis_static = (~red_dil) & (~slot_bars) & (x_mm >= x_lo) & (x_mm <= x_hi) & (y_mm >= -37.0) & (y_mm <= 55.0)
        return lambda _i, _bgr, _reg: vis_static

    cl_maps = {}
    for mid, x_b, sh_list, gt_pack in [
        ("maze_left", (-41.0, -1.0), sh_l, maze_left_gt),
        ("maze_right", (1.0, 41.0), sh_r, maze_right_gt),
    ]:
        st = stitch_layer_raster(
            mid, frames_pair, regs, sh_list, K_MAT, d_est.depth_mm,
            x_bounds_mm=x_b, y_bounds_mm=(-38.0, 74.0), mm_per_px=0.1,
            valid_mask_in_canonical=_valid_fn(x_b[0] + 0.5, x_b[1] - 0.5),
            canonical=canon, min_view_cos=0.75, obliquity_power=8.0,
        )
        cl = classify_layer_wall_channel(st, local_illum_mm=10.0, rel_wall_thresh=0.84,
                                         std_channel_thresh=0.0, morph_close_mm=0.2)
        cl_maps[mid] = cl
        gt_lbl = gt_pack[0]
        seen = cl.labels != UNSEEN
        assert seen.mean() > 0.65, f"{mid} seen share too low: {seen.mean():.2f}"
        for code, cname in [(WALL, "wall"), (CHANNEL, "channel")]:
            inter = int(((cl.labels == code) & (gt_lbl == code) & seen).sum())
            union = int((((cl.labels == code) | (gt_lbl == code)) & seen).sum())
            iou = inter / max(union, 1)
            assert iou >= 0.98, f"{mid} {cname} IoU {iou:.4f} < 0.98 bar"

    # ---- 4. Stitch stationary check layer through moving maze channels and verify IoU >= 0.95 where seen!
    vis_chk = (~red_dil) & (~slot_bars) & (np.abs(x_mm) <= 39.5) & (np.abs(x_mm) >= 1.5) & (y_mm >= -37.0) & (y_mm <= 55.0)
    chk_st = stitch_through_apertures(
        "check_layer", frames_pair, regs,
        [(cl_maps["maze_left"], sh_l), (cl_maps["maze_right"], sh_r)],
        K_MAT, D_CHECK_TRUE, (-42.0, 42.0), (-38.0, 58.0), mm_per_px=0.1,
        valid_mask_in_canonical=lambda _i, _b, _r: vis_chk, canonical=canon,
        aperture_erode_mm=0.5, min_view_cos=0.75,
    )
    chk_cl = classify_layer_wall_channel(chk_st, wall_luma_thresh=70.0, std_channel_thresh=0.0, morph_close_mm=0.2)
    gt_chk = check_gt[0]
    seen_c = chk_cl.labels != UNSEEN
    assert seen_c.mean() > 0.25
    for code, cname in [(WALL, "wall"), (CHANNEL, "channel")]:
        inter = int(((chk_cl.labels == code) & (gt_chk == code) & seen_c).sum())
        union = int((((chk_cl.labels == code) | (gt_chk == code)) & seen_c).sum())
        iou = inter / max(union, 1)
        assert iou >= 0.95, f"check_layer {cname} IoU {iou:.4f} < 0.95 bar"


def _make_orthogonal_grid_maze(
    origin_x: float, origin_y: float, pitch_x: float, pitch_y: float,
    cw_x: float, cw_y: float, n_rows: int, n_cols: int,
    open_h: set[tuple[int, int]], open_v: set[tuple[int, int]],
    x_bounds: tuple[float, float], y_bounds: tuple[float, float],
    mm_per_px: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Build an exact known orthogonal grid maze raster (1=WALL, 2=CHANNEL) at 0.1 mm/px."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    w = int(round((x1 - x0) / mm_per_px))
    h = int(round((y1 - y0) / mm_per_px))
    labels = np.full((h, w), WALL, dtype=np.uint8)
    ww_x, ww_y = pitch_x - cw_x, pitch_y - cw_y

    def carve(xa: float, xb: float, ya: float, yb: float) -> None:
        c0 = max(0, int(round((xa - x0) / mm_per_px)))
        c1 = min(w, int(round((xb - x0) / mm_per_px)))
        r0 = max(0, int(round((y1 - yb) / mm_per_px)))
        r1 = min(h, int(round((y1 - ya) / mm_per_px)))
        labels[r0:r1, c0:c1] = CHANNEL

    for r in range(n_rows):
        yc = origin_y - r * pitch_y
        for c in range(n_cols):
            xc = origin_x + c * pitch_x
            carve(xc - 0.5 * cw_x, xc + 0.5 * cw_x, yc - 0.5 * cw_y, yc + 0.5 * cw_y)
    for r, c in open_h:
        xc = origin_x + (c + 0.5) * pitch_x
        yc = origin_y - r * pitch_y
        carve(xc - 0.5 * ww_x, xc + 0.5 * ww_x, yc - 0.5 * cw_y, yc + 0.5 * cw_y)
    for r, c in open_v:
        xc = origin_x + c * pitch_x
        yc = origin_y - (r + 0.5) * pitch_y
        carve(xc - 0.5 * cw_x, xc + 0.5 * cw_x, yc - 0.5 * ww_y, yc + 0.5 * ww_y)

    T_px = np.array([[1.0 / mm_per_px, 0.0, -x0 / mm_per_px],
                     [0.0, -1.0 / mm_per_px, y1 / mm_per_px],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
    return labels, T_px, (x0, y1)


def _render_same_cream_recess_frame(
    H_front: np.ndarray,
    maze_left_gt, maze_right_gt, check_gt,
    full_red_canon: np.ndarray, canon: CanonicalFrame,
    y_left_mm: float, y_right_mm: float,
    rng: np.random.Generator,
    noise_sigma: float = 3.5,
    blur_sigma: float = 0.5,
) -> np.ndarray:
    """Render a 3D layered frame where the check layer under the maze has the EXACT SAME cream albedo as the maze
    top surface (`MAZE_WALL_BGR`), separated only by the 3.0 mm ply depth step, subtle recessed ambient occlusion
    (0.87x) inside the trench, directional wall drop shadows (0.64x along left/top channel rims), and some black
    cutouts in the check layer, plus a smooth lighting gradient across the lock."""
    img = np.full((H_IMG, W_IMG, 3), 125.0, dtype=np.float32)

    # 1. Stationary check layer at z = D_CHECK_TRUE (9.0 mm) with the EXACT SAME cream albedo as the maze top!
    chk_lbl, chk_Tpx, _ = check_gt
    # Mild recessed trench ambient occlusion (0.87x of MAZE_WALL_BGR) — deliberately bright enough that naive
    # colour thresholding confuses cream-over-cream channels with raised walls!
    recess_cream = MAZE_WALL_BGR * 0.87
    chk_bgr = np.where((chk_lbl == WALL)[..., None], recess_cream, DARK_BG_BGR).astype(np.uint8)
    H_chk = homography_at_depth(H_front, K_MAT, D_CHECK_TRUE) @ np.linalg.inv(chk_Tpx)
    w_chk = cv2.warpPerspective(chk_bgr, H_chk, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR)
    m_chk = cv2.warpPerspective(np.full(chk_lbl.shape, 255, np.uint8), H_chk, (W_IMG, H_IMG),
                                flags=cv2.INTER_NEAREST) > 127
    img[m_chk] = w_chk[m_chk]

    # 2. Directional wall drop shadows cast onto the recessed floor (shifted +1.0 mm right & -1.0 mm down in layer mm)
    #    at z = D_CHECK_TRUE, then raised maze top surface at z = D_MAZE_TRUE!
    H_mz_top = homography_at_depth(H_front, K_MAT, D_MAZE_TRUE)
    H_mz_bot = homography_at_depth(H_front, K_MAT, D_CHECK_TRUE)
    for (m_lbl, m_Tpx, _), dy in [(maze_left_gt, y_left_mm), (maze_right_gt, y_right_mm)]:
        wall_mask = (m_lbl == WALL).astype(np.float32)
        # Cast drop shadow on recessed floor (light from upper-left -> shadow shifts +1.1 mm in x, -1.1 mm in y).
        T_shad = np.array([[1.0, 0.0, 1.1], [0.0, 1.0, dy - 1.1], [0.0, 0.0, 1.0]], dtype=np.float64)
        shad_soft = cv2.GaussianBlur(wall_mask, (7, 7), 1.4)
        H_sh = H_mz_bot @ T_shad @ np.linalg.inv(m_Tpx)
        sh_img = cv2.warpPerspective(shad_soft, H_sh, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR)
        # Darken recessed floor where wall casts its drop shadow (down to 0.72x).
        img *= (1.0 - 0.28 * sh_img[..., None])

        # Raised top surface of the maze walls at z = D_MAZE_TRUE.
        T_shift = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_m = H_mz_top @ T_shift @ np.linalg.inv(m_Tpx)
        wa_img = cv2.warpPerspective(wall_mask, H_m, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR)
        img = wa_img[..., None] * MAZE_WALL_BGR[None, None, :] + (1.0 - wa_img[..., None]) * img

    # Smooth spatial lighting gradient across the scene (+/- 8% across image) to stress local top-surface fitting!
    gy_grad = np.linspace(1.07, 0.93, H_IMG, dtype=np.float32)[:, None, None]
    gx_grad = np.linspace(1.05, 0.95, W_IMG, dtype=np.float32)[None, :, None]
    img *= gy_grad * gx_grad

    # 3. Rigid red front frame + 5 rivets at z = 0.0 mm.
    H_f_px = H_front @ canon.T_mm_from_px
    red_a = cv2.warpPerspective(full_red_canon.astype(np.float32), H_f_px, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR)
    img = red_a[..., None] * FRAME_BGR[None, None, :] + (1.0 - red_a[..., None]) * img
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for rx, ry in RIVETS.values():
        pts_m = np.column_stack([rx + 4.3 * np.cos(th), ry + 4.3 * np.sin(th), np.ones(48)])
        proj = (H_front @ pts_m.T).T
        px = np.round(proj[:, :2] / proj[:, 2:3]).astype(np.int32)
        cv2.fillPoly(img, [px], (205.0, 210.0, 215.0))
        cv2.polylines(img, [px], True, (70.0, 72.0, 75.0), 2, cv2.LINE_AA)

    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (3, 3), blur_sigma)
    if noise_sigma > 0:
        tile = rng.normal(0.0, noise_sigma, (270, 480, 3)).astype(np.float32)
        img = img + np.tile(tile, (4, 4, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_cream_under_cream_grid_and_parallax_1080p():
    """Synthetic bar fixed before running:
      - Check layer under maze channels has the EXACT SAME cream albedo as the maze top walls (only the 3.0 mm
        depth step, drop shadows, rim edges, and partial black cutouts separate them).
      - Orthogonal grid fit recovers pitch within 0.15 mm, channel width within 0.25 mm, edge fit RMS <= 0.25 mm.
      - Grid-based top-surface + parallax classifier achieves IoU >= 0.98 where seen on BOTH halves (wall & channel)
        and 100% seen cell/edge classification accuracy.
    """
    rng = np.random.default_rng(2027)
    w_c = int(round((CANON_X[1] - CANON_X[0]) / CANON_MM_PX))
    h_c = int(round((CANON_Y[1] - CANON_Y[0]) / CANON_MM_PX))
    yy, xx = np.mgrid[0:h_c, 0:w_c]
    x_mm = CANON_X[0] + xx * CANON_MM_PX
    y_mm = CANON_Y[1] - yy * CANON_MM_PX
    full_red, ecc_mask = _make_rigid_frame_mask(x_mm, y_mm)

    # Known 4x7 orthogonal laser-cut maze on BOTH halves (pitch = 8.8 mm, channel = 5.0 mm, wall = 3.8 mm).
    pitch, cw = 8.8, 5.0
    n_rows, n_cols = 7, 4
    open_h_l = {(0, 0), (0, 1), (0, 2), (1, 1), (2, 0), (2, 2), (3, 0), (3, 1), (4, 2), (5, 0), (5, 1), (6, 0), (6, 1), (6, 2)}
    open_v_l = {(0, 0), (0, 3), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (4, 0), (4, 1), (4, 3), (5, 0), (5, 2), (5, 3)}
    open_h_r = {(0, 0), (0, 1), (1, 1), (1, 2), (2, 0), (2, 1), (3, 1), (3, 2), (4, 0), (4, 2), (5, 0), (5, 1), (6, 0), (6, 1), (6, 2)}
    open_v_r = {(0, 0), (0, 2), (0, 3), (1, 0), (1, 3), (2, 2), (3, 0), (3, 1), (3, 3), (4, 1), (4, 3), (5, 0), (5, 2)}

    gt_left = _make_orthogonal_grid_maze(-32.8, 46.0, pitch, pitch, cw, cw, n_rows, n_cols, open_h_l, open_v_l,
                                         (-41.0, -1.0), (-36.0, 68.0), mm_per_px=0.1)
    gt_right = _make_orthogonal_grid_maze(6.8, 46.0, pitch, pitch, cw, cw, n_rows, n_cols, open_h_r, open_v_r,
                                          (1.0, 41.0), (-36.0, 68.0), mm_per_px=0.1)
    # Check layer: MOSTLY uncut same-colour cream on the left half, mixed cream + black cutouts on the right half!
    check_gt = _make_ground_truth_check((-42.0, 42.0), (-38.0, 58.0), mm_per_px=0.1)

    canon_tmp = CanonicalFrame(np.zeros((h_c, w_c, 3), np.uint8), ecc_mask, CANON_MM_PX,
                               (CANON_X[0], CANON_Y[1]), ref_width_mm=120.0, landmarks_mm=dict(RIVETS))
    H_ref = _pose_H_img_from_mm(0.0, 0.0, 0.0, 0.0, 10.0, 300.0)
    ref_img = _render_same_cream_recess_frame(H_ref, gt_left, gt_right, check_gt, full_red, canon_tmp,
                                              0.0, 0.0, rng, noise_sigma=0.0, blur_sigma=0.0)
    tpl_bgr = cv2.warpPerspective(ref_img, H_ref @ canon_tmp.T_mm_from_px, (w_c, h_c),
                                  flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    canon = CanonicalFrame(tpl_bgr, ecc_mask, CANON_MM_PX, (CANON_X[0], CANON_Y[1]),
                           ref_width_mm=120.0, landmarks_mm=dict(RIVETS))
    registrar = PlanarRegistrar(canon, rigid_bgr=FRAME_BGR, ecc_scale=0.5, min_ecc_cc=0.75, max_edge_rms_px=2.0)

    # Render 22 multi-angle + face-on frames sliding both halves so every grid cell is seen with parallax!
    n_seq = 22
    gt_yl = np.linspace(0.0, -20.0, n_seq)
    gt_yr = np.linspace(-20.0, 0.0, n_seq)
    seq_frames, regs = [], []
    for k in range(n_seq):
        # Mix dead-face-on frames (sharp edges) and tilted frames up to +/-18 deg (two-depth parallax!).
        if k % 3 == 0:
            yaw, pitch_a = float(rng.uniform(-18.0, 18.0)), float(rng.uniform(-16.0, 16.0))
        else:
            yaw, pitch_a = float(rng.uniform(-4.0, 4.0)), float(rng.uniform(-4.0, 4.0))
        H_gt = _pose_H_img_from_mm(yaw, pitch_a, float(rng.uniform(-6, 6)),
                                   float(rng.uniform(-8, 8)), float(rng.uniform(2, 16)), float(rng.uniform(270, 330)))
        im = _render_same_cream_recess_frame(H_gt, gt_left, gt_right, check_gt, full_red, canon,
                                             float(gt_yl[k]), float(gt_yr[k]), rng)
        seq_frames.append((k, im))
        reg = registrar.register(im, ordinal=k, time_s=k / 30.0,
                                 init_H_img_from_tpl=regs[-1].H_img_from_tpl if (regs and regs[-1].ok) else None)
        assert reg.ok, f"frame {k} failed registration: {reg.why}"
        regs.append(reg)

    k_red = max(3, int(round(1.4 / CANON_MM_PX)) | 1)
    red_dil = cv2.dilate(full_red.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_red, k_red))) > 0

    for mid, x_b, roi_b, gt_y, gt_pack, exp_h, exp_v in [
        ("maze_left", (-41.0, -1.0), (-38.0, -4.0, -13.0, 52.0), gt_yl, gt_left, open_h_l, open_v_l),
        ("maze_right", (1.0, 41.0), (4.0, 38.0, -13.0, 52.0), gt_yr, gt_right, open_h_r, open_v_r),
    ]:
        sh_list = [(0.0, float(v)) for v in gt_y]
        vis_static = (~red_dil) & (x_mm >= x_b[0] + 0.5) & (x_mm <= x_b[1] - 0.5) & (y_mm >= -37.0) & (y_mm <= 55.0)
        st_top = stitch_layer_raster(
            mid, seq_frames, regs, sh_list, K_MAT, D_MAZE_TRUE,
            x_bounds_mm=x_b, y_bounds_mm=(-36.0, 68.0), mm_per_px=0.1,
            valid_mask_in_canonical=lambda _i, _b, _r, vm=vis_static: vm,
            canonical=canon, min_view_cos=0.75, obliquity_power=10.0,
        )
        st_rec = stitch_layer_raster(
            f"{mid}_rec", seq_frames, regs, sh_list, K_MAT, D_CHECK_TRUE,
            x_bounds_mm=x_b, y_bounds_mm=(-36.0, 68.0), mm_per_px=0.1,
            valid_mask_in_canonical=lambda _i, _b, _r, vm=vis_static: vm,
            canonical=canon, min_view_cos=0.75, obliquity_power=2.0,
        )
        geom = fit_orthogonal_grid(st_top, roi_bounds_mm=roi_b, pitch_range_mm=(6.5, 11.5))
        assert abs(geom.pitch_x_mm - pitch) <= 0.15, f"{mid} pitch_x={geom.pitch_x_mm:.3f} vs {pitch}"
        assert abs(geom.pitch_y_mm - pitch) <= 0.15, f"{mid} pitch_y={geom.pitch_y_mm:.3f} vs {pitch}"
        assert abs(geom.channel_width_x_mm - cw) <= 0.25, f"{mid} cw_x={geom.channel_width_x_mm:.3f} vs {cw}"
        assert abs(geom.channel_width_y_mm - cw) <= 0.25, f"{mid} cw_y={geom.channel_width_y_mm:.3f} vs {cw}"
        assert geom.edge_fit_rms_mm <= 0.25, f"{mid} edge_fit_rms={geom.edge_fit_rms_mm:.3f} mm"
        assert (geom.n_rows, geom.n_cols) == (n_rows, n_cols), f"{mid} shape {(geom.n_rows, geom.n_cols)} != {(n_rows, n_cols)}"

        gc = classify_orthogonal_grid(st_top, geom, stitched_recess=st_rec)
        # Verify 100% accuracy on every seen cell and edge!
        for e in gc.cells:
            if e.state != "unseen":
                assert e.state == "channel", f"{mid} cell {e.index} misclassified as {e.state} (lr={e.luma_ratio})"
        for e in gc.h_edges:
            if e.state != "unseen":
                want = "channel" if e.index in exp_h else "wall"
                assert e.state == want, f"{mid} h_edge {e.index}: got {e.state}, want {want} (lr={e.luma_ratio}, rim={e.rim_step_across}/{e.rim_step_along})"
        for e in gc.v_edges:
            if e.state != "unseen":
                want = "channel" if e.index in exp_v else "wall"
                assert e.state == want, f"{mid} v_edge {e.index}: got {e.state}, want {want} (lr={e.luma_ratio}, rim={e.rim_step_across}/{e.rim_step_along})"

        # Verify pixel-level IoU >= 0.98 where seen on BOTH wall and channel!
        gt_lbl = gt_pack[0]
        pred_lbl = gc.classified_layer.labels
        seen = pred_lbl != UNSEEN
        assert seen.mean() > 0.65, f"{mid} seen share {seen.mean():.2f}"
        for code, cname in [(WALL, "wall"), (CHANNEL, "channel")]:
            inter = int(((pred_lbl == code) & (gt_lbl == code) & seen).sum())
            union = int((((pred_lbl == code) | (gt_lbl == code)) & seen).sum())
            iou = inter / max(union, 1)
            assert iou >= 0.98, f"{mid} cream-under-cream {cname} IoU {iou:.4f} < 0.98 bar"


def test_pin_cap_parallax_and_exact_depth_homography() -> None:
    """Synthetic ground-truth parallax test for proud pin caps and exact H(0)==H depth homography.

    Bars written before running:
      1. Exact identity H(0) == H to < 1e-10 even when the reference homography has 3% y-aspect skew
         (regression test against SVD-column distortion in homography_at_depth).
      2. Analytical pin-axis recovery via project_point_between_depths(xy_z0, H, K, 0.0, z_cap) recovers
         exact 3D pin axes to < 1e-9 mm across 12 oblique views (yaw +-22 deg, pitch +-18 deg, tz 180-260 mm)
         where uncorrected z=0 projection error exceeds 0.65 mm RMS.
      3. End-to-end rendered circular metallic caps at z_cap = -2.20 mm (with sensor noise and blur):
         - Uncorrected z=0 tracking error > 0.50 mm RMS (confirms strong parallax regime).
         - Both project_point_between_depths(xy_z0, H, K, 0.0, z_cap) and direct homography_at_depth(H, K, z_cap)
           tracking recover true pin x within <= 0.12 mm RMS and <= 0.25 mm max error, with residual parallax
           slope <= 0.25 mm.
    """
    rng = np.random.default_rng(2026)

    # ---- 1. Regression bar: H(0) == H to < 1e-10 even under 3% aspect-skewed homography!
    H_base = _pose_H_img_from_mm(14.0, -11.0, 6.0, 15.0, -8.0, 220.0)
    H_skew = H_base @ np.diag([1.0, 0.97, 1.0])
    H_skew /= H_skew[2, 2]
    H_d0 = homography_at_depth(H_skew, K_MAT, 0.0)
    assert float(np.max(np.abs(H_d0 - H_skew))) < 1e-10, f"H(0) != H: max diff {np.max(np.abs(H_d0 - H_skew))}"
    # Verify depth linearity is symmetric for +d and -d without zero-jump discontinuity!
    p_a = np.array([-35.0, 0.0, 1.0])
    p_b = np.array([+35.0, 0.0, 1.0])
    def _span(Hm: np.ndarray) -> float:
        a, b = Hm @ p_a, Hm @ p_b
        return float(np.linalg.norm(a[:2] / a[2] - b[:2] / b[2]))
    sp0 = _span(H_skew)
    sp_pos = _span(homography_at_depth(H_skew, K_MAT, +2.0))
    sp_neg = _span(homography_at_depth(H_skew, K_MAT, -2.0))
    assert sp_pos < sp0 < sp_neg, f"monotonicity violated: {sp_pos:.2f}, {sp0:.2f}, {sp_neg:.2f}"
    # Rates |sp_pos - sp0| and |sp_neg - sp0| must agree within 5% (no step jump at d=0!)
    assert abs((sp_neg - sp0) - (sp0 - sp_pos)) / max(sp0 - sp_pos, 1e-6) < 0.05

    # ---- 2. Analytical & end-to-end rendered cap-to-axis parallax recovery at z_cap = -2.20 mm!
    z_cap_true = -2.20
    w_c = int(round((CANON_X[1] - CANON_X[0]) / CANON_MM_PX))
    h_c = int(round((CANON_Y[1] - CANON_Y[0]) / CANON_MM_PX))
    yy, xx = np.mgrid[0:h_c, 0:w_c]
    x_mm = CANON_X[0] + xx * CANON_MM_PX
    y_mm = CANON_Y[1] - yy * CANON_MM_PX
    full_red, ecc_mask = _make_rigid_frame_mask(x_mm, y_mm)
    tpl_bgr = np.zeros((h_c, w_c, 3), dtype=np.uint8)
    tpl_bgr[full_red] = FRAME_BGR
    canon = CanonicalFrame(tpl_bgr, ecc_mask, CANON_MM_PX, (CANON_X[0], CANON_Y[1]),
                           ref_width_mm=120.0, landmarks_mm=dict(RIVETS))
    pin_slots_test = [
        SlotSpec("pin_l", "x", fixed_coord_mm=20.0, range_mm=(-36.0, -6.0), pin_radius_mm=4.6),
        SlotSpec("pin_r", "x", fixed_coord_mm=-14.0, range_mm=(6.0, 36.0), pin_radius_mm=4.6),
    ]
    gt_pins = {"pin_l": -30.5, "pin_r": +28.0}

    poses = [
        (yaw, pitch, float(rng.uniform(-6.0, 6.0)), tx, ty, tz)
        for yaw, pitch, tx, ty, tz in [
            (-20.0, 10.0, -35.0, 8.0, 195.0),
            (-16.0, -12.0, -25.0, -10.0, 210.0),
            (-12.0, 15.0, 30.0, 12.0, 200.0),
            (-8.0, -16.0, 40.0, -6.0, 225.0),
            (-18.0, 6.0, -40.0, 15.0, 185.0),
            (18.0, -10.0, 35.0, -12.0, 195.0),
            (22.0, 12.0, 25.0, 6.0, 205.0),
            (15.0, -18.0, -30.0, -8.0, 215.0),
            (10.0, 14.0, -42.0, 10.0, 190.0),
            (20.0, -8.0, 42.0, 14.0, 230.0),
            (-22.0, -14.0, 20.0, -15.0, 200.0),
            (14.0, 16.0, -20.0, 4.0, 240.0),
        ]
    ]

    err_z0_ana, err_cor_ana = [], []
    err_z0_img, err_proj_img, err_warp_img = [], [], []
    slopes_img, res_proj_img = [], []

    for yaw, pitch, roll, tx, ty, tz in poses:
        H_gt = _pose_H_img_from_mm(yaw, pitch, roll, tx, ty, tz)
        H_cap = homography_at_depth(H_gt, K_MAT, z_cap_true)
        H_z0_inv = np.linalg.inv(H_gt)
        R_p, t_p, _ = decompose_homography(H_gt, K_MAT)
        C_cam = -R_p.T @ t_p

        # Build a clean synthetic front image with dark frame background and circular metallic caps rendered at z = z_cap_true!
        img_w, img_h = 1920, 1080
        canvas = np.full((img_h, img_w, 3), (70, 80, 95), dtype=np.uint8)
        frame_img = cv2.warpPerspective(canon.template_bgr, H_gt @ canon.T_mm_from_px, (img_w, img_h), flags=cv2.INTER_LINEAR)
        frame_msk = cv2.warpPerspective(full_red.astype(np.uint8) * 255, H_gt @ canon.T_mm_from_px, (img_w, img_h), flags=cv2.INTER_NEAREST) > 127
        canvas[frame_msk] = frame_img[frame_msk]

        # Render the 2 circular silver pin caps strictly on the z = z_cap_true plane!
        cap_layer = np.zeros((h_c, w_c, 3), dtype=np.uint8)
        cap_mask = np.zeros((h_c, w_c), dtype=np.uint8)
        for sl in pin_slots_test:
            xt, yt = gt_pins[sl.id], sl.fixed_coord_mm
            # Analytical projection of cap center at z_cap onto z=0 plane
            uv_cap = H_cap @ np.array([xt, yt, 1.0])
            p_z0 = H_z0_inv @ uv_cap
            xy_z0 = np.array([p_z0[0] / p_z0[2], p_z0[1] / p_z0[2]])
            err_z0_ana.append(float(np.hypot(xy_z0[0] - xt, xy_z0[1] - yt)))
            xy_rec = project_point_between_depths(xy_z0, H_gt, K_MAT, 0.0, z_cap_true)
            err_cor_ana.append(float(np.hypot(xy_rec[0] - xt, xy_rec[1] - yt)))

            c_px, r_px = canon.mm_to_px(np.array([xt, yt]))
            rad_px = int(round(sl.pin_radius_mm / CANON_MM_PX))
            cv2.circle(cap_layer, (int(round(c_px)), int(round(r_px))), rad_px, (185, 190, 195), -1, cv2.LINE_AA)
            cv2.circle(cap_layer, (int(round(c_px)), int(round(r_px))), rad_px, (45, 45, 48), 2, cv2.LINE_AA)
            cv2.circle(cap_mask, (int(round(c_px)), int(round(r_px))), rad_px + 1, 255, -1)

        cap_w = cv2.warpPerspective(cap_layer, H_cap @ canon.T_mm_from_px, (img_w, img_h), flags=cv2.INTER_LINEAR)
        cap_m = cv2.warpPerspective(cap_mask, H_cap @ canon.T_mm_from_px, (img_w, img_h), flags=cv2.INTER_NEAREST) > 127
        canvas[cap_m] = cap_w[cap_m]
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.5)
        noise = rng.normal(0.0, 3.0, canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # Track on z=0 warp (uncorrected), then project to z_cap; AND track directly on z=z_cap warp!
        w_z0 = cv2.warpPerspective(canvas, H_gt @ canon.T_mm_from_px, (w_c, h_c), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        w_cap = cv2.warpPerspective(canvas, H_cap @ canon.T_mm_from_px, (w_c, h_c), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        for sl in pin_slots_test:
            xt, yt = gt_pins[sl.id], sl.fixed_coord_mm
            obs_z0 = track_slot_pin(w_z0, canon, sl, rigid_bgr=FRAME_BGR, perp_tol_mm=2.5)
            obs_cap = track_slot_pin(w_cap, canon, sl, rigid_bgr=FRAME_BGR, perp_tol_mm=2.5)
            assert obs_z0.ok and obs_cap.ok
            err_z0_img.append(float(obs_z0.coord_mm - xt))
            xy_proj = project_point_between_depths((obs_z0.coord_mm, obs_z0.perp_mm), H_gt, K_MAT, 0.0, z_cap_true)
            err_proj_img.append(float(xy_proj[0] - xt))
            err_warp_img.append(float(obs_cap.coord_mm - xt))
            slopes_img.append(float((xt - C_cam[0]) / abs(C_cam[2])))
            res_proj_img.append(float(xy_proj[0] - xt))

    rms_z0_ana = float(np.sqrt(np.mean(np.square(err_z0_ana))))
    assert rms_z0_ana > 0.65, f"expected strong parallax >0.65 mm, got {rms_z0_ana:.3f} mm"
    assert float(np.max(err_cor_ana)) < 1e-9, f"analytical recovery error {max(err_cor_ana)}"

    rms_z0_img = float(np.sqrt(np.mean(np.square(err_z0_img))))
    rms_proj_img = float(np.sqrt(np.mean(np.square(err_proj_img))))
    rms_warp_img = float(np.sqrt(np.mean(np.square(err_warp_img))))
    assert rms_z0_img > 0.50, f"uncorrected z=0 RMS {rms_z0_img:.3f} mm too small to test parallax"
    assert rms_proj_img <= 0.12, f"project_point_between_depths RMS {rms_proj_img:.3f} mm > 0.12 mm bar"
    assert rms_warp_img <= 0.12, f"homography_at_depth(z_cap) RMS {rms_warp_img:.3f} mm > 0.12 mm bar"
    assert float(np.max(np.abs(err_proj_img))) <= 0.25, f"max proj error {np.max(np.abs(err_proj_img)):.3f} mm > 0.25 mm bar"
    assert float(np.max(np.abs(err_warp_img))) <= 0.25, f"max warp error {np.max(np.abs(err_warp_img)):.3f} mm > 0.25 mm bar"
    slope_res = float(np.polyfit(slopes_img, res_proj_img, 1)[0])
    assert abs(slope_res) <= 0.25, f"residual parallax slope {slope_res:.3f} mm > 0.25 mm bar"


def test_clearance_audit_radii_wall_directions_and_unseen_modes():
    """Synthetic bars (written before running):
      - Channel width 4.60 mm (x in [-2.30, +2.30], y in [-10.0, +10.0]) with an UNSEEN patch in y in [10.0, 15.0].
      - Exact clearance EDT agrees with analytical distance-to-wall to <= 0.12 mm.
      - Wall direction classifier identifies 'left', 'right', 'bottom' accurately.
      - Eroded in-channel share matches exact expected fractions at r = 0.0, 1.0, 1.7, 2.5 mm for both
        unseen_as_free=False (unseen is wall) and unseen_as_free=True (unseen is free).
    """
    from v2s.planar import (
        CHANNEL,
        UNSEEN,
        WALL,
        ChannelMap,
        FollowerObservation,
        audit_follower_clearance,
        channel_clearance_edt,
        wall_direction_from_edt,
    )

    mm_px = 0.1
    # Raster spans x in [-10, +10] mm, y in [-15, +20] mm
    w, h = 200, 350
    ox, oy = -10.0, 20.0
    lbl = np.full((h, w), WALL, dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    xmm = ox + xx * mm_px
    ymm = oy - yy * mm_px
    lbl[(xmm >= -2.3) & (xmm <= 2.3) & (ymm >= -10.0) & (ymm <= 10.0)] = CHANNEL
    lbl[(xmm >= -2.3) & (xmm <= 2.3) & (ymm > 10.0) & (ymm <= 15.0)] = UNSEEN

    cm = ChannelMap(layer_id="layer_a", labels=lbl, origin_mm=(ox, oy), mm_per_px=mm_px)
    dt_wall = channel_clearance_edt(lbl, mm_px, unseen_as_free=False)
    dt_free = channel_clearance_edt(lbl, mm_px, unseen_as_free=True)

    # Check exact analytical distance at center (0, 0) -> 2.30 mm; near right wall (+1.4, 0) -> 0.90 mm
    def rc(x: float, y: float) -> tuple[int, int]:
        return int(round((oy - y) / mm_px)), int(round((x - ox) / mm_px))

    assert abs(dt_wall[rc(0.0, 0.0)] - 2.30) <= 0.12
    assert abs(dt_wall[rc(1.4, 0.0)] - 0.90) <= 0.12
    assert wall_direction_from_edt(dt_wall, *rc(1.4, 0.0)) == "right"
    assert wall_direction_from_edt(dt_wall, *rc(-1.4, 0.0)) == "left"
    assert wall_direction_from_edt(dt_wall, *rc(0.0, -9.2)) == "bottom"
    # In the UNSEEN patch (0, 12.5): clearance is 0 under unseen_as_free=False, ~2.30 mm under unseen_as_free=True
    assert dt_wall[rc(0.0, 12.5)] == 0.0
    assert abs(dt_free[rc(0.0, 12.5)] - 2.30) <= 0.12

    obs = [
        FollowerObservation("c1", 0, "f1", "layer_a", x_mm=0.0, y_mm=0.0),      # clr ~2.30 mm (in at 0, 1.0, 1.7)
        FollowerObservation("c1", 1, "f1", "layer_a", x_mm=1.1, y_mm=0.0),      # clr ~1.20 mm (in at 0, 1.0; out at 1.7)
        FollowerObservation("c1", 2, "f1", "layer_a", x_mm=1.6, y_mm=0.0),      # clr ~0.70 mm (in at 0; out at 1.0, 1.7)
        FollowerObservation("c1", 3, "f2", "layer_a", x_mm=0.0, y_mm=12.5),     # UNSEEN patch
    ]
    rep_wall = audit_follower_clearance(obs, {"layer_a": cm}, radii_mm=(0.0, 1.0, 1.7, 2.5), eval_radius_mm=1.7,
                                        intrusion_threshold_mm=0.62, unseen_as_free=False)
    rep_free = audit_follower_clearance(obs, {"layer_a": cm}, radii_mm=(0.0, 1.0, 1.7, 2.5), eval_radius_mm=1.7,
                                        intrusion_threshold_mm=0.62, unseen_as_free=True)

    assert rep_wall.in_channel_by_radius["1.70"]["f1"] == 33.33
    assert rep_wall.in_channel_by_radius["1.70"]["f2"] == 0.0
    assert rep_wall.in_channel_by_radius["1.70"]["all"] == 25.0
    assert rep_free.in_channel_by_radius["1.70"]["f2"] == 100.0
    assert rep_free.in_channel_by_radius["1.70"]["all"] == 50.0
    assert rep_wall.in_channel_by_radius["2.50"]["all"] == 0.0
    # At r=1.70, intrusion > 0.62 occurs for obs #2 (clr=0.70, intr=1.00) and obs #3 (unseen=wall -> clr=0, intr=1.70)
    assert rep_wall.n_misses_above_threshold == 2
    assert rep_free.n_misses_above_threshold == 1


def test_clearance_audit_per_frame_reasons_sharpness_and_unexplained():
    """Synthetic bars (written before running):
      - local_box_sharpness drops by > 5x on a Gaussian-blurred synthetic follower image vs a sharp image.
      - On a 120-frame sequence with injected > 0.62 mm misses of known causes (blur, rim-only blur,
        occluder, motion, view_angle, low_score, and 5 genuinely clean unexplained misses):
          * exact counts_by_primary_reason recover blur=10, occluder=3, motion=5, view_angle=4, low_score=3,
            unexplained=9 (5 clean + 4 rim-only blur when judging by inner box only);
          * exact counts_by_primary_reason_with_rim recover blur_rim=4 and unexplained=5 exactly;
          * every miss row reports percentiles in [0, 100] and serializes cleanly via to_dict().
    """
    import json
    from v2s.planar import (
        CHANNEL,
        WALL,
        ChannelMap,
        FollowerObservation,
        audit_follower_clearance,
        local_box_sharpness,
    )

    # 1. Verify local_box_sharpness on sharp vs blurred synthetic image
    img_sharp = np.full((240, 240, 3), 120, dtype=np.uint8)
    cv2.circle(img_sharp, (120, 120), 28, (235, 235, 235), -1)
    cv2.circle(img_sharp, (120, 120), 28, (30, 30, 30), 3)
    cv2.line(img_sharp, (105, 120), (135, 120), (40, 40, 40), 2)
    img_blur = cv2.GaussianBlur(img_sharp, (15, 15), 4.0)
    H_scale = np.array([[5.0, 0.0, 120.0], [0.0, -5.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    sh_sharp = local_box_sharpness(img_sharp, H_scale, 0.0, 0.0, box_mm=8.0)
    sh_blur = local_box_sharpness(img_blur, H_scale, 0.0, 0.0, box_mm=8.0)
    assert sh_sharp > 5.0 * sh_blur and sh_blur > 0.0, f"sharpness drop too weak: {sh_sharp:.1f} vs {sh_blur:.1f}"

    # 2. Build a 120-frame sequence on a 4.60 mm channel (r_eval = 1.70 mm; x=1.55 -> clr=0.75, intr=0.95 > 0.62)
    mm_px = 0.1
    lbl = np.full((200, 200), WALL, dtype=np.uint8)
    ox, oy = -10.0, 10.0
    yy, xx = np.mgrid[0:200, 0:200]
    xmm = ox + xx * mm_px
    lbl[(xmm >= -2.3) & (xmm <= 2.3)] = CHANNEL
    cm = ChannelMap("layer_x", lbl, (ox, oy), mm_px)

    rng = np.random.default_rng(7)
    obs: list[FollowerObservation] = []
    # 86 clean in-channel baseline observations
    for k in range(86):
        obs.append(
            FollowerObservation(
                clip="seq", ordinal=k, follower_id="p0", layer_id="layer_x",
                x_mm=float(rng.uniform(-0.3, 0.3)), y_mm=0.0,
                score=float(rng.uniform(0.88, 0.98)),
                view_angle_deg=float(rng.uniform(2.0, 6.0)),
                sharpness_inner=float(rng.uniform(180.0, 320.0)),
                sharpness_rim=float(rng.uniform(220.0, 360.0)),
                prev_follower_disp_mm=float(rng.uniform(0.01, 0.08)),
                prev_layer_disp_mm=float(rng.uniform(0.01, 0.10)),
                occluder_frac=0.01,
            )
        )

    def _add_miss(oid: int, **kw):
        base = dict(
            clip="seq", ordinal=oid, follower_id="p0", layer_id="layer_x",
            x_mm=1.55, y_mm=0.0, score=0.94, view_angle_deg=4.0,
            sharpness_inner=260.0, sharpness_rim=300.0,
            prev_follower_disp_mm=0.04, prev_layer_disp_mm=0.05, occluder_frac=0.01,
        )
        base.update(kw)
        obs.append(FollowerObservation(**base))

    oid = 100
    for _ in range(10):  # 10 inner-box blur misses
        _add_miss(oid, sharpness_inner=45.0, sharpness_rim=55.0); oid += 1
    for _ in range(4):   # 4 specular-interior-glint rim-only blur misses
        _add_miss(oid, sharpness_inner=280.0, sharpness_rim=60.0); oid += 1
    for _ in range(3):   # 3 occluder misses
        _add_miss(oid, occluder_frac=0.22); oid += 1
    for _ in range(5):   # 5 fast-motion misses
        _add_miss(oid, prev_follower_disp_mm=0.65, prev_layer_disp_mm=1.20); oid += 1
    for _ in range(4):   # 4 oblique-view misses
        _add_miss(oid, view_angle_deg=18.5); oid += 1
    for _ in range(3):   # 3 low-score misses
        _add_miss(oid, score=0.52); oid += 1
    for _ in range(5):   # 5 genuinely clean, sharp, frontal, stationary unexplained misses
        _add_miss(oid); oid += 1

    rep = audit_follower_clearance(obs, {"layer_x": cm}, radii_mm=(0.0, 1.0, 1.7),
                                   eval_radius_mm=1.7, intrusion_threshold_mm=0.62)
    assert rep.n_total == 120
    assert rep.n_misses_above_threshold == 34
    assert rep.counts_by_primary_reason == {
        "blur": 10,
        "occluder": 3,
        "motion": 5,
        "view_angle": 4,
        "low_score": 3,
        "unexplained": 9,  # 5 clean + 4 rim-only blur
    }
    assert rep.counts_by_primary_reason_with_rim == {
        "blur": 10,
        "blur_rim": 4,
        "occluder": 3,
        "motion": 5,
        "view_angle": 4,
        "low_score": 3,
        "unexplained": 5,
    }
    assert all(m.wall_direction == "right" for m in rep.misses)
    assert all(0.0 <= m.score_pct <= 100.0 and 0.0 <= m.view_angle_pct <= 100.0 for m in rep.misses)
    # Verify JSON round-trip
    d = json.loads(json.dumps(rep.to_dict()))
    assert d["counts_by_primary_reason_with_rim"]["unexplained"] == 5
    assert len(d["misses"]) == 34
