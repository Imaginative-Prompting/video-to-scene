"""Measuring a part in the dense cloud: around a fitted axis, by colour, by repeating pattern.

Each helper returns numbers with what they rest on (point counts, spreads), so a build script can say how a dimension
was measured.
"""
from __future__ import annotations

import cv2
import numpy as np

from v2s.parts.library import basis


def cylindrical(X: np.ndarray, center, normal, ref=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radius from the axis, offset along it, and angle (radians, from u of basis(normal, ref)) of each point."""
    u, v, n = basis(normal, ref)
    D = X - np.asarray(center, float)
    a = D @ n
    P = D - a[:, None] * n
    return np.linalg.norm(P, axis=1), a, np.arctan2(P @ v, P @ u)


def comb_phase(theta: np.ndarray, count: int) -> tuple[float, float]:
    """The phase (degrees, in [0, 360/count)) of a pattern repeating `count` times round an axis, and how strongly the
    points follow it (0: no pattern, 1: every point on a tooth)."""
    z = np.exp(1j * count * theta).mean()
    phase = (np.degrees(np.angle(z)) / count) % (360.0 / count)
    return float(phase), float(abs(z))


HSV = {  # OpenCV HSV ranges (H 0–180): broad on purpose, the geometry does the rest
    "red": [((0, 90, 60), (10, 255, 255)), ((170, 90, 60), (180, 255, 255))],
    "green": [((40, 50, 40), (95, 255, 255))],
    "white": [((0, 0, 170), (180, 45, 255))],
    "dark": [((0, 0, 0), (180, 255, 60))],
}


def colour(rgb: np.ndarray, name: str) -> np.ndarray:
    """A mask of points whose colour is roughly `name` (see HSV)."""
    hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    m = np.zeros(len(rgb), bool)
    for lo, hi in HSV[name]:
        m |= ((hsv >= lo) & (hsv <= hi)).all(1)
    return m


def spread(values: np.ndarray, lo: float = 5, hi: float = 95) -> tuple[float, float, int]:
    """The lo–hi percentile range of values, and how many there were."""
    if len(values) == 0:
        return float("nan"), float("nan"), 0
    return float(np.percentile(values, lo)), float(np.percentile(values, hi)), int(len(values))



def _circle_through(a, b, c):
    """The circle through three 3D points: centre, unit normal, radius (None if they're in a line)."""
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = float(np.dot(n, n))
    if nn < 1e-18:
        return None
    centre = a + (np.dot(ac, ac) * np.cross(n, ab) + np.dot(ab, ab) * np.cross(ac, n)) / (2 * nn)
    return centre, n / np.sqrt(nn), float(np.linalg.norm(a - centre))


def circle_distance(X: np.ndarray, centre, normal, radius: float) -> np.ndarray:
    """Distance from each point to a circle in 3D (not to its disc)."""
    d = np.asarray(X, float) - centre
    h = d @ normal
    rad = np.linalg.norm(d - np.outer(h, normal), axis=1)
    return np.hypot(rad - radius, h)


def fit_circle_3d(X: np.ndarray, tol: float = 0.01, iters: int = 4000, seed: int = 0,
                  radius_range: tuple[float, float] = (0.0, np.inf)) -> dict:
    """A circle in dense points (a rim, blade tips, a platter's edge): RANSAC on three points at a time, the circle
    with the most points within `tol` (metres) kept, then refined by least squares on those points. Returns centre,
    normal, radius, inliers (a mask), rms, and arc_deg: how much of the circle the inliers cover. On a partial arc,
    radius and centre trade off against each other: the sample's rim (202°, thinly covered at the ends) came out
    2.4 cm larger and 5 cm off centre against stage 2's circle, while its axis agreed to 0.9°. Trust the axis; fix the
    radius or centre from elsewhere. The normal's sign is arbitrary: orient it from the scene."""
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        i = rng.choice(len(X), 3, replace=False)
        c = _circle_through(*X[i])
        if c is None or not radius_range[0] <= c[2] <= radius_range[1]:
            continue
        k = int((circle_distance(X, *c) < tol).sum())
        if k > best_n:
            best, best_n = c, k
    if best is None:
        raise ValueError("no circle found")
    from scipy.optimize import least_squares

    centre, normal, radius = best
    inl = circle_distance(X, centre, normal, radius) < tol
    P = X[inl]

    def resid(q):
        th, ph = q[3], q[4]
        nv = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        return circle_distance(P, q[:3], nv, q[5])

    th0, ph0 = np.arccos(np.clip(normal[2], -1, 1)), np.arctan2(normal[1], normal[0])
    sol = least_squares(resid, np.r_[centre, th0, ph0, radius], loss="soft_l1", f_scale=tol)
    q = sol.x
    nv = np.array([np.sin(q[3]) * np.cos(q[4]), np.sin(q[3]) * np.sin(q[4]), np.cos(q[3])])
    d = circle_distance(X, q[:3], nv, q[5])
    inl = d < tol
    _, _, th_in = cylindrical(X[inl], q[:3], nv) if inl.any() else (None, None, np.zeros(0))
    if len(th_in) > 1:
        a = np.sort(np.degrees(th_in) % 360)
        gaps = np.diff(np.r_[a, a[0] + 360])
        arc = float(360 - gaps.max())
    else:
        arc = 0.0
    return dict(centre=q[:3], normal=nv, radius=float(q[5]), inliers=inl, arc_deg=arc,
                rms=float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else float("nan"))
