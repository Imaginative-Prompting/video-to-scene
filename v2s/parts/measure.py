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

