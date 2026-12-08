"""Speed from footage, on synthetic frames: a six-bladed rotor seen at an angle through a lens with distortion, behind
a static cage, with noise. Known speeds in, measured speeds out."""
import numpy as np
import pycolmap as pc
import pytest

from v2s import motion

W, H = 640, 480
CAM = pc.Camera(model="SIMPLE_RADIAL", width=W, height=H, params=[520.0, 320.0, 240.0, -0.03])
NORMAL = np.array([0.0, 0.0, 1.0])


def look_at(eye, target=(0, 0, 0), up=(0, 0, 1)) -> pc.Rigid3d:
    eye, target, up = map(lambda a: np.asarray(a, float), (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return pc.Rigid3d(pc.Rotation3d(R), -R @ eye)


POSE = look_at([0.25, -0.55, 0.55])


def _plane_hits():
    """Where each pixel's ray meets the rotor's plane (z = 0), in polar coordinates about the axis."""
    yy, xx = np.mgrid[0:H, 0:W]
    px = np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], 1).astype(float)
    xy = CAM.cam_from_img(px)
    rays_c = np.concatenate([xy, np.ones((len(xy), 1))], 1)
    Rm = POSE.rotation.matrix()
    rays = rays_c @ Rm                                    # world directions (Rᵀ·ray, row-wise)
    eye = -Rm.T @ POSE.translation
    s = -eye[2] / rays[:, 2]
    P = eye + s[:, None] * rays
    return np.hypot(P[:, 0], P[:, 1]).reshape(H, W), np.degrees(np.arctan2(P[:, 1], P[:, 0])).reshape(H, W)


R_HIT, TH_HIT = _plane_hits()
RNG = np.random.default_rng(0)
BACKGROUND = (RNG.random((H, W)) * 60 + 100).astype(np.float32)
CAGE = np.zeros((H, W), bool)
for x0 in range(30, W, 70):
    CAGE[:, x0:x0 + 4] = True


def frame(phi_deg: float, marked: bool) -> np.ndarray:
    th = (TH_HIT - phi_deg) % 360
    disc = R_HIT < 0.26
    img = BACKGROUND.copy()
    img[disc] = 185
    blade = disc & (R_HIT > 0.05) & ((th % 60) < 20)
    img[blade] = 45
    if marked:
        img[blade & (R_HIT > 0.17) & (R_HIT < 0.23) & (th > 4) & (th < 16)] = 250
    img[CAGE] = 20
    img = img + RNG.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def run(phis, marked=True, fps=30.0):
    maps = motion.polar_maps(CAM, POSE, [0, 0, 0], NORMAL, 0.07, 0.24, n_theta=720, n_r=24)
    strips = np.stack([motion.strip(frame(p, marked), maps) for p in phis])
    R, sees = motion.turning(strips, maps[2])
    return motion.measure(R, sees, np.arange(len(phis)) / fps, strips=strips, inside=maps[2])


def test_marked_fast_rotor_overrides_the_smallest_turn():
    # 40° a frame with blades every 60°: the smallest look-alike is 20° a frame BACKWARDS; the mark says otherwise
    s = run([40.0 * i for i in range(45)])
    assert s.ok, s.why
    assert s.repeat == 6
    assert s.rpm == pytest.approx(40 * 30 / 6, rel=0.01)        # 200 rpm, right-handed about +z
    assert "a mark" in s.basis


@pytest.mark.parametrize("deg", [-7.0, 13.0, 3.0])
def test_slow_marked_rotor_is_confirmed(deg):
    s = run([deg * i for i in range(45)])
    assert s.ok, s.why
    assert s.rpm == pytest.approx(deg * 30 / 6, rel=0.01)


@pytest.mark.parametrize("deg", [-7.0, 13.0, 3.0, 40.0])
def test_no_mark_is_never_claimed(deg):
    s = run([deg * i for i in range(45)], marked=False)
    assert not s.ok, (s.mark, s.mark_lead, s.rpm)
    assert "assumed" in s.why
    assert any(abs(c - deg * 5) < 3 for c in s.candidates_rpm)    # the true speed is among the look-alikes


def test_spin_down():
    t = np.arange(75) / 30.0
    w0, a = 900.0, 400.0                                           # deg/s, deg/s²: 150 rpm slowing to ~133
    s = run(list(w0 * t - 0.5 * a * t ** 2))
    assert s.rpm_start == pytest.approx(w0 / 6, rel=0.03)
    assert s.rpm_end == pytest.approx((w0 - a * t[-1]) / 6, rel=0.03)
