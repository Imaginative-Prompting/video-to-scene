"""Milestone 1 synthetic ground-truth tests (1920x1080, 240 fps, sensor noise + motion blur):

  - Stage 0 Slo-mo capture checks: true capture rate (constant 240 fps, Apple 1/600 quantized ticks, re-timed 30 fps
    refused, non-constant & duplicated frames refused), light & noise, 120 Hz global flicker & rolling-shutter bands,
    and tape flag visibility.
  - Sub-pixel tape flag tracker: RMS <= 0.3 px under sensor noise + motion blur (both colour-seeded and pick-seeded),
    with disc/chain occlusions explicitly reported as gaps (never filled silently).
  - Damped-pendulum swing fit: period within 1%, decay time to one third within 5%, even across an occlusion gap.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from v2s.motion.capture_check import analyze_timestamps, check_slomo_frames, detect_flicker
from v2s.motion.flag import fit_damped_swing, track_flag
from v2s.project import Project
from v2s.stages.s00_capture import stage as s00

W, H = 1920, 1080
FPS = 240.0
FLAG_BGR = np.array([25.0, 145.0, 248.0], dtype=np.float32)  # bright neon-orange painter's tape


def _textured_room(seed: int = 42) -> np.ndarray:
    """Static 1920x1080 textured indoor room background with vertical wall gradient and basket chains."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    base = 115.0 + 18.0 * np.sin(xx / 240.0) + 12.0 * np.cos(yy / 180.0)
    # Subtle textured plaster pattern (kept low-chroma grey-beige like an indoor room).
    tex = cv2.GaussianBlur(rng.normal(0, 16, (H // 4, W // 4)).astype(np.float32), (0, 0), 1.5)
    tex = cv2.resize(tex, (W, H), interpolation=cv2.INTER_LINEAR)
    bg = np.stack([base * 0.92 + tex, base * 0.98 + tex, base * 1.03 + tex], axis=-1)
    # Draw static metallic chain strands (vertical dark-silver lines) behind/around the flag.
    for cx in range(840, 1090, 28):
        cv2.line(bg, (cx, 320), (cx, 760), (95, 98, 102), 3)
    return np.clip(bg, 20, 235).astype(np.float32)


def _draw_flag_motion_blur(img: np.ndarray, pos_fn, t: float, exposure_s: float = 0.5 / FPS,
                           half_w: float = 9.0, half_h: float = 13.0, n_sub: int = 7) -> None:
    """Composite a sub-pixel anti-aliased, motion-blurred tape flag onto float32 `img` in place."""
    ts = t + exposure_s * ((np.arange(n_sub) + 0.5) / n_sub - 0.5)
    pts = [pos_fn(float(tk)) for tk in ts]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    xa = max(0, int(np.floor(min(xs) - half_w - 2)))
    xb = min(W, int(np.ceil(max(xs) + half_w + 3)))
    ya = max(0, int(np.floor(min(ys) - half_h - 2)))
    yb = min(H, int(np.ceil(max(ys) + half_h + 3)))
    if xa >= xb or ya >= yb:
        return
    yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
    alpha = np.zeros((yb - ya, xb - xa), dtype=np.float32)
    for cx, cy in pts:
        cov_x = np.clip(np.minimum(xx + 0.5, cx + half_w) - np.maximum(xx - 0.5, cx - half_w), 0.0, 1.0)
        cov_y = np.clip(np.minimum(yy + 0.5, cy + half_h) - np.maximum(yy - 0.5, cy - half_h), 0.0, 1.0)
        alpha += cov_x * cov_y
    alpha /= float(n_sub)
    patch = img[ya:yb, xa:xb]
    img[ya:yb, xa:xb] = alpha[..., None] * FLAG_BGR[None, None, :] + (1.0 - alpha[..., None]) * patch


def _write_mp4(path: Path, frames_bgr: list[np.ndarray], fps: float) -> None:
    """Encode synthetic frames into an MP4 with exact PTS via ffmpeg."""
    h, w = frames_bgr[0].shape[:2]
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames_bgr:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0


# ---------------------------------------------------------------- 1. Timestamp & flicker unit tests

def test_timestamps_accept_apple_600_timebase_and_reject_retimed_30fps():
    # Apple QuickTime 1/600 timebase at 240 fps alternates 2 and 3 ticks (average 2.5 ticks = 1/240 s).
    pts_240 = [int(round(i * 600 / 240)) for i in range(480)]
    r_ok = analyze_timestamps(pts_240, "1/600")
    assert r_ok["ok"], r_ok
    assert r_ok["true_fps"] == pytest.approx(240.0, abs=0.5)
    assert r_ok["constant_rate"] is True
    assert r_ok["retimed_30fps"] is False

    # iPhone Slo-mo shared without "All Photos Data" arrives as ~30 fps re-timed.
    pts_30 = [int(round(i * 600 / 29.97)) for i in range(120)]
    r_30 = analyze_timestamps(pts_30, "1/600")
    assert r_30["ok"] is False
    assert r_30["retimed_30fps"] is True
    assert "All Photos Data" in r_30["reason"]

    # Slo-mo ramp: 30 fps start/end with 240 fps middle -> non-constant rate rejected.
    pts_ramp = [0]
    for _ in range(30):
        pts_ramp.append(pts_ramp[-1] + 20)   # 30 fps in 1/600
    for _ in range(240):
        pts_ramp.append(pts_ramp[-1] + 2 if len(pts_ramp) % 2 else pts_ramp[-1] + 3)
    for _ in range(30):
        pts_ramp.append(pts_ramp[-1] + 20)
    r_ramp = analyze_timestamps(pts_ramp, "1/600")
    assert r_ramp["ok"] is False
    assert r_ramp["constant_rate"] is False


def test_flicker_detector_catches_120hz_global_and_rolling_bands_and_passes_steady():
    rng = np.random.default_rng(7)
    n = 240
    t = np.arange(n) / 240.0
    r_pos = np.linspace(0.0, 1.0, 32)[None, :]
    base = 120.0 + 15.0 * np.cos(np.pi * r_pos)

    # Steady light with realistic row-median noise (sigma ~ 0.6 grey levels): must NOT trigger.
    steady = base + rng.normal(0.0, 0.6, (n, 32))
    res_steady = detect_flicker(steady, t, median_luma=120.0, noise_sigma=6.0)
    assert res_steady["detected"] is False, res_steady

    # 120 Hz global bulb flicker at 8% amplitude (16% peak-to-peak), slight real-world clock drift 239.76 fps.
    t_real = np.arange(n) / 239.76
    flicker_glob = base * (1.0 + 0.08 * np.cos(2.0 * np.pi * 120.0 * t_real[:, None] + 0.4)) + rng.normal(0.0, 0.6, (n, 32))
    res_glob = detect_flicker(flicker_glob, t_real, median_luma=120.0, noise_sigma=6.0)
    assert res_glob["detected"] is True, res_glob
    assert res_glob["frequency_hz"] == pytest.approx(120.0, abs=2.0)
    assert res_glob["modulation"] == pytest.approx(0.08, rel=0.25)

    # Rolling-shutter 120 Hz bands whose global spatial average cancels out (1 full spatial cycle per frame height).
    readout_s = 1.0 / 120.0
    phase = 2.0 * np.pi * 120.0 * (t_real[:, None] + readout_s * r_pos)
    flicker_roll = base * (1.0 + 0.10 * np.cos(phase)) + rng.normal(0.0, 0.6, (n, 32))
    res_roll = detect_flicker(flicker_roll, t_real, median_luma=120.0, noise_sigma=6.0)
    assert res_roll["detected"] is True, res_roll
    assert res_roll["modulation"] >= 0.06


# ---------------------------------------------------------------- 2. Stage 0 wired integration tests

@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_stage0_slomo_clean_flicker_and_retimed_30fps(tmp_path):
    bg = _textured_room(seed=10)
    rng = np.random.default_rng(11)
    # Build 96 frames (0.4 s at 240 fps) at 1920x1080 with noise and a visible tape flag.
    # Reuse a small bank of noise frames rolled per frame for fast 1080p generation while keeping true temporal noise.
    noise_bank = rng.normal(0.0, 5.0, (8, H, W, 3)).astype(np.float32)

    def make_clip(name: str, fps: float, n_frames: int, flicker_amp: float = 0.0, show_flag: bool = True) -> Path:
        frames = []
        for i in range(n_frames):
            t = i / fps
            img = bg.copy()
            if show_flag:
                _draw_flag_motion_blur(img, lambda tk: (960.0 + 30.0 * np.sin(2 * np.pi * 0.8 * tk), 560.0), t,
                                       exposure_s=0.4 / fps)
            if flicker_amp > 0.0:
                # 120 Hz global flicker with slight rolling-shutter phase shift across rows (realistic CMOS).
                yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
                gain = 1.0 + flicker_amp * np.cos(2.0 * np.pi * 120.0 * (t + 0.004 * yy) + 0.3)
                img = img * gain
            n_img = np.roll(noise_bank[i % 8], (i * 17, i * 29), axis=(0, 1))
            frames.append(np.clip(img + n_img, 0, 255).astype(np.uint8))
        out = tmp_path / name
        _write_mp4(out, frames, fps)
        return out

    clean = make_clip("putt_clean.mp4", 240.0, 96, flicker_amp=0.0, show_flag=True)
    flicker = make_clip("putt_flicker.mp4", 240.0, 96, flicker_amp=0.10, show_flag=True)
    retimed = make_clip("putt_30fps.mp4", 30.0, 30, flicker_amp=0.0, show_flag=True)
    no_flag = make_clip("putt_noflag.mp4", 240.0, 72, flicker_amp=0.0, show_flag=False)

    capture = {
        "version": 1,
        "id": "basket-slomo-test",
        "media": [
            {"id": "putt_clean", "file": clean.name, "kind": "clip", "role": "slomo", "flag": {"color": "orange"}},
            {"id": "putt_flicker", "file": flicker.name, "kind": "clip", "role": "slomo", "flag": {"color": "orange"}},
            {"id": "putt_30fps", "file": retimed.name, "kind": "clip", "role": "slomo", "flag": {"color": "orange"}},
            {"id": "putt_noflag", "file": no_flag.name, "kind": "clip", "role": "slomo", "flag": {"color": "orange"}},
        ],
    }
    (tmp_path / "capture.json").write_text(json.dumps(capture))
    proj = Project(tmp_path)
    out_dir = tmp_path / "work" / "00-capture"
    res = s00.run(proj, out_dir, dict(s00.SETTINGS), lambda _m: None)
    checks = {c["name"]: c for c in res["gate"].checks}
    inv = json.loads((out_dir / "inventory.json").read_text())
    by_id = {m["id"]: m for m in inv["media"]}

    # Clean 240 fps clip: rate, light, flicker, flag all PASS.
    assert checks["slomo rate putt_clean"]["status"] == "PASS", checks["slomo rate putt_clean"]
    assert checks["slomo light putt_clean"]["status"] == "PASS", checks["slomo light putt_clean"]
    assert checks["slomo flicker putt_clean"]["status"] == "PASS", checks["slomo flicker putt_clean"]
    assert checks["slomo flag putt_clean"]["status"] == "PASS", checks["slomo flag putt_clean"]
    assert by_id["putt_clean"]["slomo"]["flicker"]["detected"] is False
    assert by_id["putt_clean"]["slomo"]["flag"]["found"] is True

    # 120 Hz flicker clip: flicker flagged (never PASS).
    assert checks["slomo flicker putt_flicker"]["status"] == "UNPROVEN", checks["slomo flicker putt_flicker"]
    assert by_id["putt_flicker"]["slomo"]["flicker"]["detected"] is True
    assert any("putt_flicker" in r and "flicker" in r.lower() for r in inv["reshoot"])

    # Re-timed 30 fps clip: rate FAILS and asks for All Photos Data.
    assert checks["slomo rate putt_30fps"]["status"] == "FAIL", checks["slomo rate putt_30fps"]
    assert by_id["putt_30fps"]["slomo"]["rate"]["retimed_30fps"] is True
    assert "All Photos Data" in checks["slomo rate putt_30fps"]["detail"]

    # Missing flag clip: flag check is UNPROVEN (never PASS).
    assert checks["slomo flag putt_noflag"]["status"] == "UNPROVEN", checks["slomo flag putt_noflag"]
    assert by_id["putt_noflag"]["slomo"]["flag"]["found"] is False


def test_duplicated_frames_upsampled_240fps_is_flagged():
    """A 30 fps clip upsampled to 240 fps by repeating each frame 8x must fail capture checks."""
    bg = _textured_room(seed=3)
    rng = np.random.default_rng(4)
    tb = Fraction(1, 24000)
    unique_frames = [np.clip(bg + rng.normal(0, 5, bg.shape), 0, 255).astype(np.uint8) for _ in range(8)]
    stream = []
    for i in range(64):
        stream.append((i, i * 100, tb, unique_frames[i // 8]))
    res = check_slomo_frames(stream, flag_spec={"color": "orange"})
    assert res["slomo"]["rate"]["duplicated_frames"] is True
    assert res["slomo"]["rate"]["ok"] is False


# ---------------------------------------------------------------- 3. Flag track + damped swing bars

def test_flag_track_and_damped_swing_1080p_240fps():
    """Bars (fixed before run):
      - Flag track RMS <= 0.3 px on 1920x1080 240 fps with sensor noise (sigma=6) and motion blur.
      - Occlusion gap explicitly reported as invalid frames (never filled silently).
      - Swing period within 1% of ground truth; decay time to 1/3 within 5% of ground truth.
    """
    # Known damped pendulum ground truth (3.0 s at 240 fps = 720 frames, ~2.4 full periods).
    n_frames = 720
    period_true = 1.25                       # s (0.80 Hz)
    omega_true = 2.0 * np.pi / period_true
    decay_third_true = 2.40                  # s (envelope falls to 1/3 in 2.40 s)
    gamma_true = np.log(3.0) / decay_third_true
    amp_px = 140.0                           # peak swing displacement at t=0
    phi_true = 0.35
    pivot_x, pivot_y = 960.0, 220.0
    pendulum_len_px = 420.0                  # realistic 2D pendulum arc!

    def true_xy(t: float) -> tuple[float, float]:
        theta = (amp_px / pendulum_len_px) * np.exp(-gamma_true * t) * np.cos(omega_true * t + phi_true)
        x = pivot_x + pendulum_len_px * np.sin(theta)
        y = pivot_y + pendulum_len_px * np.cos(theta)
        return float(x), float(y)

    # Full disc occlusion across frames [110, 128] (75 ms) so tracker MUST report an explicit gap and re-acquire.
    occ_start, occ_end = 110, 128
    bg = _textured_room(seed=99)
    rng = np.random.default_rng(100)
    # Pre-built background noise tile for outside ROI + fresh independent Gaussian noise inside the active 700x400 ROI.
    bg_noise = rng.normal(0.0, 6.0, (H, W, 3)).astype(np.float32)
    roi_x0, roi_y0, roi_x1, roi_y1 = 620, 460, 1300, 760

    gt_xy = np.zeros((n_frames, 2), dtype=float)
    frames_in = []
    for i in range(n_frames):
        t = i / FPS
        gx, gy = true_xy(t)
        gt_xy[i] = (gx, gy)
        img = bg.copy()
        _draw_flag_motion_blur(img, true_xy, t, exposure_s=0.5 / FPS)
        if occ_start <= i <= occ_end:
            # Dark blue putter disc passing directly across the flag, completely occluding it.
            cv2.ellipse(img, (int(round(gx)), int(round(gy))), (58, 22), -10, 0, 360, (140, 60, 35), -1)
        # Apply noise: fresh independent Gaussian noise over the entire active swing region.
        img += np.roll(bg_noise, (i * 13, i * 23), axis=(0, 1))
        img[roi_y0:roi_y1, roi_x0:roi_x1] = (
            img[roi_y0:roi_y1, roi_x0:roi_x1]
            - np.roll(bg_noise, (i * 13, i * 23), axis=(0, 1))[roi_y0:roi_y1, roi_x0:roi_x1]
            + rng.normal(0.0, 6.0, (roi_y1 - roi_y0, roi_x1 - roi_x0, 3)).astype(np.float32)
        )
        frames_in.append((i, t, np.clip(img, 0, 255).astype(np.uint8)))

    # ---- Test A: colour-seeded tracking
    track_col = track_flag(frames_in, color="orange")
    # Every completely occluded frame must be invalid (never silently interpolated).
    for i in range(occ_start, occ_end + 1):
        assert not track_col.frames[i].valid, f"occluded frame {i} was falsely reported valid"
        assert track_col.frames[i].x is None and track_col.frames[i].y is None
    assert len(track_col.gaps) == 1, track_col.gaps
    assert track_col.gaps[0]["start_ordinal"] <= occ_start and track_col.gaps[0]["end_ordinal"] >= occ_end

    # Unoccluded frames: check detection coverage and RMS <= 0.3 px bar.
    unocc = np.ones(n_frames, dtype=bool)
    unocc[occ_start:occ_end + 1] = False
    valid_unocc = track_col.valid & unocc
    assert valid_unocc.sum() >= 0.98 * unocc.sum(), f"lost too many unoccluded frames: {valid_unocc.sum()}/{unocc.sum()}"
    err_px = np.linalg.norm(track_col.xy[valid_unocc] - gt_xy[valid_unocc], axis=1)
    rms_px = float(np.sqrt(np.mean(err_px ** 2)))
    assert rms_px <= 0.30, f"flag track RMS {rms_px:.4f} px > 0.30 px bar"

    # ---- Test B: pick-seeded tracking (e.g. rough pick offset by 3 px on frame 5)
    pick_spec = {"frame": 5, "xy": [gt_xy[5, 0] + 3.0, gt_xy[5, 1] - 2.0]}
    track_pick = track_flag(frames_in[:180], pick=pick_spec)
    valid_p = track_pick.valid & unocc[:180]
    assert valid_p.sum() >= 0.96 * unocc[:180].sum()
    rms_pick = float(np.sqrt(np.mean(np.sum((track_pick.xy[valid_p] - gt_xy[:180][valid_p]) ** 2, axis=1))))
    assert rms_pick <= 0.30, f"pick-seeded flag track RMS {rms_pick:.4f} px > 0.30 px bar"

    # ---- Test C: damped-sinusoid swing period (within 1%) and decay to 1/3 (within 5%)
    swing = fit_damped_swing(track_col.times, track_col.xy, valid=track_col.valid, t_start_s=0.0)
    assert swing.ok, swing.why
    period_err = abs(swing.period_s - period_true) / period_true
    decay_err = abs(swing.decay_third_s - decay_third_true) / decay_third_true
    assert period_err <= 0.01, f"period {swing.period_s:.5f} s vs {period_true} s ({period_err:.2%} > 1%)"
    assert decay_err <= 0.05, f"decay {swing.decay_third_s:.5f} s vs {decay_third_true} s ({decay_err:.2%} > 5%)"
    assert swing.fit_rms_px <= 0.50, f"swing fit RMS {swing.fit_rms_px:.3f} px"
