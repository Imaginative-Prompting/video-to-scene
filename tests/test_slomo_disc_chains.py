"""Milestone 2 synthetic ground-truth tests (1920x1080, 240 fps, sensor noise + motion blur):

Bars fixed before running (from docs/briefs/track.md):
  - Disc 3D centre within 1 cm at 3 m, plane normal within 3 deg, entry velocity within 3%.
  - Circle-pose ambiguity cleanly reported when continuity and gravity cannot separate the two branches.
  - Chain motion-energy settle time (5% of peak) within 5%, robust to sensor noise and a disc crossing the chains.
  - Outcome detection ('in_tray', 'on_floor', 'elsewhere') and rest time.
  - End-to-end analyze_putt + `v2s track` CLI producing putt.json and all check pictures.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
import pytest

from tests.test_motion import look_at
from tests.test_slomo_track import FPS, H, W, _draw_flag_motion_blur, _textured_room
from v2s.cli import main as v2s_main
from v2s.motion.chains import compute_chain_motion_energy, determine_outcome, rois_from_parts
from v2s.motion.disc import (
    DEFAULT_DISC_DIAMETER_M,
    GRAVITY_MPS2,
    Ellipse2D,
    disambiguate_and_fit_disc,
    solve_circle_pose,
    track_disc,
)
from v2s.motion.putt import analyze_putt

CAM = pc.Camera(model="SIMPLE_RADIAL", width=W, height=H, params=[1420.0, W / 2.0, H / 2.0, -0.025])
DISC_BGR = np.array([185.0, 55.0, 35.0], dtype=np.float32)  # bright cobalt-blue putter


def _circle_pts_3d(center: np.ndarray, normal: np.ndarray, radius: float, k: int = 128) -> np.ndarray:
    n = normal / np.linalg.norm(normal)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    th = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    return center[None, :] + radius * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)


def _draw_disc_motion_blur(img: np.ndarray, center_fn, normal: np.ndarray, camera: pc.Camera,
                           pose: pc.Rigid3d, t: float, diameter_m: float = DEFAULT_DISC_DIAMETER_M,
                           exposure_s: float = 0.5 / FPS, n_sub: int = 7, supersample: int = 4) -> None:
    """Render an exact perspective-projected 3D circular disc with sub-pixel AA and motion blur onto float32 `img`."""
    r = 0.5 * diameter_m
    ts = t + exposure_s * ((np.arange(n_sub) + 0.5) / n_sub - 0.5)
    polys = []
    xs_all, ys_all = [], []
    for tk in ts:
        pts3 = _circle_pts_3d(center_fn(float(tk)), normal, r, k=144)
        Pc = pose * pts3
        px = camera.img_from_cam(Pc) - 0.5
        polys.append(px)
        xs_all.append(px[:, 0])
        ys_all.append(px[:, 1])
    x_min = max(0, int(np.floor(min(x.min() for x in xs_all))) - 3)
    x_max = min(W, int(np.ceil(max(x.max() for x in xs_all))) + 4)
    y_min = max(0, int(np.floor(min(y.min() for y in ys_all))) - 3)
    y_max = min(H, int(np.ceil(max(y.max() for y in ys_all))) + 4)
    if x_min >= x_max or y_min >= y_max:
        return
    bw, bh = x_max - x_min, y_max - y_min
    ss = supersample
    acc = np.zeros((bh * ss, bw * ss), dtype=np.float32)
    for px in polys:
        # Map pixel center (x, y) to supersampled grid coordinate: (x - x_min + 0.5)*ss - 0.5.
        local = np.empty_like(px)
        local[:, 0] = (px[:, 0] - x_min + 0.5) * ss - 0.5
        local[:, 1] = (px[:, 1] - y_min + 0.5) * ss - 0.5
        sub = np.zeros((bh * ss, bw * ss), dtype=np.uint8)
        cv2.fillPoly(sub, [np.round(local).astype(np.int32)], 255)
        acc += (sub > 0).astype(np.float32)
    alpha = acc.reshape(bh, ss, bw, ss).mean(axis=(1, 3)) / float(n_sub)
    patch = img[y_min:y_max, x_min:x_max]
    img[y_min:y_max, x_min:x_max] = alpha[..., None] * DISC_BGR[None, None, :] + (1.0 - alpha[..., None]) * patch


# ---------------------------------------------------------------- 1. Disc 3D pose & entry velocity bars

def test_disc_3d_pose_and_entry_velocity_1080p_240fps():
    """Bars (fixed before run):
      - Disc 3D centre RMS <= 1.0 cm at 3 m distance under noise + motion blur + lens distortion.
      - Disc plane normal RMS <= 3.0 deg.
      - Pre-contact entry velocity error <= 3.0%, disambiguated cleanly (ambiguous == False).
    """
    # Camera 3.0 m away looking toward the flight corridor around origin (z = up).
    pose = look_at(eye=[0.0, -3.0, 1.35], target=[0.0, 0.0, 1.15], up=[0.0, 0.0, 1.0])
    up = np.array([0.0, 0.0, 1.0])
    g = np.array([0.0, 0.0, -GRAVITY_MPS2])

    # Ballistic putt flying across the camera FOV (~1.8 m horizontal sweep at ~3 m distance, 0.25 s = 60 frames).
    c0 = np.array([-0.95, 0.15, 1.25])
    v0 = np.array([7.2, -0.55, 1.35])          # ~7.35 m/s realistic putter throw
    # Tilted disc attitude (mild hyzer + slight nose-up): ~25 deg off horizontal, ~40 deg to camera ray.
    n_true = np.array([-0.22, -0.34, 0.914])
    n_true /= np.linalg.norm(n_true)

    def center_fn(t: float) -> np.ndarray:
        return c0 + v0 * t + 0.5 * g * (t ** 2)

    bg = _textured_room(seed=21)
    rng = np.random.default_rng(22)
    bg_noise = rng.normal(0.0, 5.0, (H, W, 3)).astype(np.float32)

    n_frames = 60
    frames = []
    gt_centers = []
    for i in range(n_frames):
        t = i / FPS
        gt_centers.append(center_fn(t))
        img = bg.copy()
        _draw_disc_motion_blur(img, center_fn, n_true, CAM, pose, t, exposure_s=0.4 / FPS)
        img += np.roll(bg_noise, (i * 19, i * 31), axis=(0, 1))
        frames.append((i, t, np.clip(img, 0, 255).astype(np.uint8)))
    gt_centers = np.asarray(gt_centers)

    track = track_disc(frames, np.clip(bg, 0, 255).astype(np.uint8), CAM, pose,
                       diameter_m=DEFAULT_DISC_DIAMETER_M, up=up)

    assert track.ambiguous is False, track.why_ambiguous
    assert track.entry_fit is not None and track.entry_fit["ok"]
    valid_idx = [i for i, df in enumerate(track.frames) if df.valid and df.pose is not None]
    assert len(valid_idx) >= 50, f"too few disc detections: {len(valid_idx)}/{n_frames}"

    pos_errs_m = [float(np.linalg.norm(track.frames[i].pose.center_world - gt_centers[i])) for i in valid_idx]
    ang_errs_deg = [
        float(np.degrees(np.arccos(np.clip(abs(float(track.frames[i].pose.normal_world @ n_true)), 0.0, 1.0))))
        for i in valid_idx
    ]
    rms_cm = float(np.sqrt(np.mean(np.square(pos_errs_m)))) * 100.0
    rms_deg = float(np.sqrt(np.mean(np.square(ang_errs_deg))))

    assert rms_cm <= 1.0, f"disc centre RMS {rms_cm:.3f} cm > 1.0 cm bar"
    assert rms_deg <= 3.0, f"disc normal RMS {rms_deg:.3f} deg > 3.0 deg bar"

    # Check entry velocity at the last tracked pre-contact frame against exact ground truth v0 + g*t_entry.
    t_entry = track.entry_fit["t_entry_s"]
    v_true_entry = v0 + g * t_entry
    v_est = np.asarray(track.entry_fit["entry_velocity_mps"], dtype=float)
    vel_rel_err = float(np.linalg.norm(v_est - v_true_entry) / np.linalg.norm(v_true_entry))
    assert vel_rel_err <= 0.03, f"entry velocity error {vel_rel_err:.2%} > 3% bar ({v_est} vs {v_true_entry})"

    spin_est = np.asarray(track.entry_fit["spin_axis"], dtype=float)
    spin_err_deg = float(np.degrees(np.arccos(np.clip(abs(float(spin_est @ n_true)), 0.0, 1.0))))
    assert spin_err_deg <= 3.0, f"spin axis error {spin_err_deg:.2f} deg > 3.0 deg bar"


def test_disc_pose_reports_ambiguity_on_straight_along_ray_putt():
    """When a tilted disc flies straight along a constant viewing ray, continuity & gravity can't separate
    the two circle-pose solutions — track_disc MUST report ambiguous=True rather than pretending certainty."""
    pose = look_at(eye=[0.0, -3.0, 1.2], target=[0.0, 0.0, 1.2], up=[0.0, 0.0, 1.0])
    up = np.array([0.0, 0.0, 1.0])
    n_true = np.array([0.0, -0.5, 0.866])
    n_true /= np.linalg.norm(n_true)

    # Short 12-frame straight-on trajectory along the camera axis: viewing ray is essentially fixed.
    from v2s.motion.disc import DiscFrame, _plane_angle_deg
    frames_d = []
    for i in range(12):
        t = i / FPS
        c = np.array([0.0, -0.5 + 4.0 * t, 1.2])
        pts3 = _circle_pts_3d(c, n_true, 0.5 * DEFAULT_DISC_DIAMETER_M, k=72)
        px = CAM.img_from_cam(pose * pts3) - 0.5
        ell = Ellipse2D(float(px[:, 0].mean()), float(px[:, 1].mean()), 50.0, 25.0, 0.0, contour_px=px)
        sols = solve_circle_pose(CAM, pose, ell, diameter_m=DEFAULT_DISC_DIAMETER_M, refine=False)
        assert len(sols) == 2
        sep = _plane_angle_deg(sols[0].normal_world, sols[1].normal_world)
        frames_d.append(DiscFrame(i, t, True, ellipse=ell, solutions=sols, normal_separation_deg=sep))

    res = disambiguate_and_fit_disc(frames_d, up=up)
    assert res.ambiguous is True, f"expected ambiguity on straight-on putt, got {res.disambiguation}"
    assert len(res.branch_scores) == 2
    assert "not cleanly separate" in res.why_ambiguous


# ---------------------------------------------------------------- 2. Chain motion energy & settle time bar

def test_chain_motion_energy_settle_time_within_5pct_with_noise_and_disc():
    """Bar (fixed before run): settle time (5% of peak) within 5% of ground truth under sensor noise (sigma=6)
    and with a flying disc crossing directly through the chains' image region."""
    from v2s.motion.chains import _moving_average

    chains_roi = [760, 280, 1160, 760]
    bg = _textured_room(seed=51)
    bg_clean = bg.copy()
    x0, y0, x1, y1 = chains_roi
    yy, xx = np.mgrid[y0:y1, x0:x1]
    base_patch = 115.0 + 18.0 * np.sin(xx / 240.0) + 12.0 * np.cos(yy / 180.0)
    bg_clean[y0:y1, x0:x1] = np.stack([base_patch * 0.92, base_patch * 0.98, base_patch * 1.03], axis=-1)

    # 12 chains struck over a 40 ms impact window starting at t_impact = 0.25 s, starting continuously from rest
    # (dx = 0 at impact) with known damped velocities v_k(t). True kinetic energy K_true(t) = sum_k v_k(t)^2.
    n_frames = 720                      # 3.0 s at 240 fps
    t_impact = 0.25
    gamma = np.log(20.0) / (2.0 * 1.60)
    chain_xs = np.linspace(810.0, 1110.0, 12)
    chain_freqs = np.linspace(0.75, 1.15, 12)
    chain_t0 = t_impact + np.linspace(0.0, 0.04, 12)
    xs_grid = np.arange(x0, x1, dtype=np.float32)

    rng = np.random.default_rng(52)
    bg_noise = rng.normal(0.0, 6.0, (H, W, 3)).astype(np.float32)

    ts = np.arange(n_frames) / FPS
    K_true = np.zeros(n_frames, dtype=float)
    frames = []
    disc_ellipses = {}
    for i, t in enumerate(ts):
        img = bg_clean.copy()
        patch = img[310:730, x0:x1]
        chain_alpha = np.zeros(x1 - x0, dtype=np.float32)
        ke = 0.0
        for cx0, f_c, t0k in zip(chain_xs, chain_freqs, chain_t0):
            w_c = 2.0 * np.pi * f_c
            if t >= t0k:
                tau = t - t0k
                env = np.exp(-gamma * tau)
                A = 18.0 * (0.95 / f_c)
                dx = A * env * np.sin(w_c * tau)
                v = A * env * (w_c * np.cos(w_c * tau) - gamma * np.sin(w_c * tau))
                ke += v * v
            else:
                dx = 0.0
            # Smooth sub-pixel Gaussian chain cross-section (~3.5 px FWHM, realistic chain width at 3 m).
            chain_alpha = np.maximum(chain_alpha, 0.85 * np.exp(-0.5 * ((xs_grid - (cx0 + dx)) / 1.5) ** 2))
        K_true[i] = ke
        patch[:] = (1.0 - chain_alpha[None, :, None]) * patch + chain_alpha[None, :, None] * np.array([35.0, 38.0, 42.0])

        # Fly a bright disc RIGHT THROUGH the chains ROI BEFORE impact (t in [0.06, 0.22] s)!
        # Without disc masking, this creates a large false pre-impact energy spike.
        if 0.06 <= t <= 0.22:
            dcx = 760.0 + (t - 0.06) / 0.16 * 360.0
            dcy = 520.0
            cv2.ellipse(img, (int(round(dcx)), int(round(dcy))), (48, 18), 5.0, 0, 360,
                        tuple(float(v) for v in DISC_BGR), -1)
            disc_ellipses[i] = Ellipse2D(dcx, dcy, 48.0, 18.0, 5.0)

        img += np.roll(bg_noise, (i * 11, i * 17), axis=(0, 1))
        img[y0:y1, x0:x1] = (
            img[y0:y1, x0:x1]
            - np.roll(bg_noise, (i * 11, i * 17), axis=(0, 1))[y0:y1, x0:x1]
            + rng.normal(0.0, 6.0, (y1 - y0, x1 - x0, 3)).astype(np.float32)
        )
        frames.append((i, float(t), np.clip(img, 0, 255).astype(np.uint8)))

    smooth_s = 0.12
    en = compute_chain_motion_energy(frames, chains_roi=chains_roi, disc_ellipses=disc_ellipses,
                                     smooth_s=smooth_s)
    assert en.settled is True, en.why
    # Peak must occur after t_impact (proving the earlier flying disc was cleanly masked out!).
    assert en.peak_time_s >= t_impact, f"disc polluted peak_time_s={en.peak_time_s:.3f} < {t_impact}"
    # During the disc pass (well before the smoothing kernel overlaps t_impact), normalized energy must stay near 0.
    pre_disc_max = float(en.normalized[en.times < t_impact - 0.5 * smooth_s - 0.01].max())
    assert pre_disc_max < 0.02, f"disc leaked into pre-impact chain energy ({pre_disc_max:.3f})"

    # Ground-truth 5% settle time from the exact noiseless kinetic energy K_true(t).
    K_sm = _moving_average(K_true, max(1, int(round(smooth_s * FPS))))
    kp = int(np.argmax(K_sm))
    kn = K_sm / K_sm[kp]
    last_a = kp + int(np.where(kn[kp:] >= 0.05)[0][-1])
    gt_settle_t = float(ts[last_a] + (kn[last_a] - 0.05) / (kn[last_a] - kn[last_a + 1]) * (ts[last_a + 1] - ts[last_a]))
    gt_settle_dur = gt_settle_t - float(ts[kp])

    rel_t = abs(en.settle_time_s - gt_settle_t) / gt_settle_t
    rel_dur = abs(en.settle_duration_s - gt_settle_dur) / gt_settle_dur
    assert rel_t <= 0.05, f"settle time {en.settle_time_s:.3f} s vs {gt_settle_t:.3f} s ({rel_t:.2%} > 5%)"
    assert rel_dur <= 0.05, f"settle duration {en.settle_duration_s:.3f} s vs {gt_settle_dur:.3f} s ({rel_dur:.2%} > 5%)"


# ---------------------------------------------------------------- 3. Outcome detection + CLI + check pictures

@pytest.mark.parametrize("expected, rest_pos", [
    ("in_tray", (960, 810)),
    ("on_floor", (640, 990)),
    ("elsewhere", None),
])
def test_outcome_in_tray_on_floor_and_elsewhere(expected, rest_pos):
    bg = np.clip(_textured_room(seed=70), 0, 255).astype(np.uint8)
    tray_roi = [820, 740, 1100, 880]
    floor_roi = [450, 920, 1450, 1060]
    frames = []
    for i in range(120):
        t = i / FPS
        img = bg.copy()
        if rest_pos is not None:
            # Disc travels to rest_pos by frame 45 (t = 0.1875 s), then sits still until end (t = 0.50 s).
            if i < 45:
                frac = i / 45.0
                cx = int(round(300 + frac * (rest_pos[0] - 300)))
                cy = int(round(450 + frac * (rest_pos[1] - 450)))
            else:
                cx, cy = rest_pos
            cv2.ellipse(img, (cx, cy), (44, 16), 0, 0, 360, tuple(int(v) for v in DISC_BGR), -1)
        frames.append((i, t, img))

    oc = determine_outcome(frames, bg, tray_roi=tray_roi, floor_roi=floor_roi)
    assert oc.outcome == expected, oc
    if rest_pos is not None:
        assert oc.rest_time_s is not None
        assert abs(oc.rest_time_s - 45.0 / FPS) <= 0.05


def test_cli_track_and_check_pictures(tmp_path):
    """End-to-end test of `v2s track` CLI on a Stage-1 frames folder + camera JSON + parts JSON."""
    pose = look_at(eye=[0.0, -3.0, 1.35], target=[0.0, 0.0, 1.15], up=[0.0, 0.0, 1.0])
    bg = _textured_room(seed=81)
    fdir = tmp_path / "frames_putt"
    fdir.mkdir()

    # Parts.json with 3D chain and tray bounding boxes for automatic ROI projection.
    parts_doc = {
        "parts": [
            {"id": "chains_outer", "name": "outer chains", "bbox_world": [[-0.28, -0.28, 0.85], [0.28, 0.28, 1.38]]},
            {"id": "tray", "name": "basket tray", "bbox_world": [[-0.33, -0.33, 0.60], [0.33, 0.33, 0.85]]},
        ]
    }
    parts_path = tmp_path / "parts.json"
    parts_path.write_text(json.dumps(parts_doc))
    auto_rois = rois_from_parts(parts_doc, CAM, pose)
    assert "chains" in auto_rois and "tray" in auto_rois

    cam_path = tmp_path / "camera.json"
    cam_path.write_text(json.dumps({
        "camera": {"model": "SIMPLE_RADIAL", "width": W, "height": H, "params": [float(x) for x in CAM.params]},
        "cam_from_world": {"R": pose.rotation.matrix().tolist(), "t": pose.translation.tolist()},
        "up": [0.0, 0.0, 1.0],
    }))

    # Render a quick 48-frame clip (0.2 s) into Stage-1 format with flag + flying disc + resting disc in tray.
    g = np.array([0.0, 0.0, -GRAVITY_MPS2])
    c0 = np.array([-0.8, 0.0, 1.2])
    v0 = np.array([6.5, 0.0, 1.0])
    n_true = np.array([-0.15, -0.30, 0.942])
    n_true /= np.linalg.norm(n_true)

    meta_frames = []
    for i in range(48):
        t = i / FPS
        img = bg.copy()
        _draw_flag_motion_blur(img, lambda tk: (960.0 + 35.0 * np.sin(2 * np.pi * 1.0 * tk), 540.0), t,
                               exposure_s=0.4 / FPS)
        if i < 24:
            _draw_disc_motion_blur(img, lambda tk: c0 + v0 * tk + 0.5 * g * tk ** 2, n_true, CAM, pose, t,
                                   exposure_s=0.4 / FPS, n_sub=3, supersample=2)
        else:
            # Disc rests in the projected tray ROI.
            tx0, ty0, tx1, ty1 = auto_rois["tray"]
            cv2.ellipse(img, ((tx0 + tx1) // 2, (ty0 + ty1) // 2), (42, 16), 0, 0, 360,
                        tuple(float(v) for v in DISC_BGR), -1)
        fname = f"f{i:06d}.jpg"
        cv2.imwrite(str(fdir / fname), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        meta_frames.append({"ordinal": i, "pts": i * 100, "time_s": round(t, 6), "file": fname})
    (fdir / "frames.json").write_text(json.dumps({"clip": "putt1", "frames": meta_frames}))

    out_dir = tmp_path / "out_putt"
    rc = v2s_main([
        "track", str(fdir), "--out", str(out_dir),
        "--camera", str(cam_path),
        "--parts", str(parts_path),
        "--flag-color", "orange",
        "--contact-time", "0.095",
    ])
    assert rc == 0
    putt_json = json.loads((out_dir / "putt.json").read_text())
    assert putt_json["flag"]["n_valid"] >= 40
    assert putt_json["disc"]["entry"] is not None
    assert putt_json["outcome"]["outcome"] == "in_tray"
    for pic in ("flag_track.jpg", "flag_swing.png", "disc_ellipses.jpg", "chain_energy.png"):
        p = out_dir / pic
        assert p.is_file() and p.stat().st_size > 1000, f"missing or empty check picture {pic}"
