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
    estimate_layer_depth,
    homography_at_depth,
    pinhole_K,
)
from v2s.planar.frame import CanonicalFrame, PlanarRegistrar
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
