"""Synthetic scenes with known answers: cameras looking at a circle and a floor."""
import numpy as np
import pycolmap as pc
import pytest

from v2s import geometry as geo

W, H, F = 1920, 1080, 900.0


def look_at(center, target, up=(0, 0, 1.0)):
    z = np.asarray(target, float) - center
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # camera from world: rows are the camera's axes in the world
    return R, -R @ center


def views_around(target, n=12, radius=4.0, height=0.3, spread=1.2):
    cam = pc.Camera(model="PINHOLE", width=W, height=H, params=[F, F, W / 2, H / 2])
    out = []
    for i, a in enumerate(np.linspace(-spread / 2, spread / 2, n)):
        c = np.array([radius * np.sin(a), -radius * np.cos(a), height])
        R, t = look_at(c, target)
        out.append(geo.View(f"v{i}", cam, R, t))
    return out


def test_triangulate_recovers_a_point():
    views = views_around(np.zeros(3))
    X = np.array([0.3, -0.2, 0.5])
    obs = [(v, v.project(X[None])[0][0]) for v in views]
    Xh, err = geo.triangulate(obs)
    assert np.linalg.norm(Xh - X) < 1e-6 and err.max() < 1e-3


@pytest.mark.parametrize("noise_px, outliers", [(0.0, 0), (0.5, 0), (0.5, 0.1)])
def test_circle_fit_recovers_radius(noise_px, outliers):
    rng = np.random.default_rng(1)
    center, normal, radius = np.array([0.0, 0.0, 1.3]), np.array([0.0, 1.0, 0.0]), 1.3  # a vertical wheel facing -y
    views = views_around(center, n=10, height=1.4)
    rim = geo._circle_points(center, normal, radius, 720)
    obs = []
    for v in views:
        px, front = v.project(rim[rng.choice(len(rim), 25, replace=False)])
        px = px[front] + rng.normal(0, noise_px, (front.sum(), 2)) if noise_px else px[front]
        k = int(outliers * len(px))
        if k:
            px[:k] += rng.uniform(40, 120, (k, 2))  # picks on the wrong edge
        obs.append((v, px))
    fit = geo.fit_circle_robust(obs)
    assert abs(fit["radius"] / radius - 1) < 0.005
    assert np.degrees(np.arccos(abs(fit["normal"] @ normal))) < 1.0
    assert np.linalg.norm(fit["center"] - center) < 0.01
    if outliers:
        assert fit["dropped"] >= 0.8 * int(outliers * 25) * len(views)


def test_level_plane_finds_the_floor():
    rng = np.random.default_rng(2)
    floor = np.c_[rng.uniform(-3, 3, (800, 2)), rng.normal(0, 0.003, 800)]
    wall = np.c_[rng.uniform(-3, 3, 600), np.full(600, 2.0), rng.uniform(0, 2.5, 600)]
    clutter = rng.uniform(-3, 3, (300, 3))
    tilt = np.deg2rad(12)  # the cameras' mean up is 12° off
    prior = np.array([0, np.sin(tilt), np.cos(tilt)])
    pl = geo.level_plane(np.r_[floor, wall, clutter], prior, threshold=0.015, max_tilt_deg=30)
    assert pl is not None and np.degrees(np.arccos(pl["normal"] @ [0, 0, 1])) < 0.5
    assert pl["rms"] < 0.005


def test_up_from_horizon():
    rng = np.random.default_rng(3)
    true_up = np.array([0.05, -0.02, 1.0])
    true_up /= np.linalg.norm(true_up)
    views = views_around(np.array([0.0, 0.0, 0.3]), n=4, height=0.3)  # looking almost level
    obs = []
    for v in views:
        e1 = np.cross(true_up, [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(true_up, e1)
        a = rng.uniform(0, 2 * np.pi, 400)
        far = v.center + 1e5 * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
        px, front = v.project(far)
        ok = front & (px[:, 0] > 0) & (px[:, 0] < W) & (px[:, 1] > 0) & (px[:, 1] < H)
        obs.append((v, px[ok][:2] + rng.normal(0, 0.5, (2, 2))))
    h = geo.up_from_horizon(obs, np.array([0, 0, 1.0]))
    assert np.degrees(np.arccos(h["up"] @ true_up)) < 0.3 and h["rms_deg"] < 0.1
