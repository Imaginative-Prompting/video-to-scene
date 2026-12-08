"""The model's silhouette against a photo's edges: an oriented chamfer distance.

Used twice, on purpose with the same measure: stage 4 fits part sizes to the silhouettes in the solved frames, and
stage 9 judges the finished model on held-out photos it never saw.

For each silhouette pixel, the distance to the nearest photo edge (Canny) whose direction is within one bin (22.5°)
of the silhouette's own there. Texture (thatch, grass, wood grain) has edges in every direction, so a plain distance
to the nearest edge flatters any outline; a true contour has an edge running its way close by.
"""
from __future__ import annotations

import cv2
import numpy as np

BINS = 8


def _bins(gx: np.ndarray, gy: np.ndarray, bins: int = BINS) -> np.ndarray:
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    return np.minimum((ang / np.pi * bins).astype(np.int32), bins - 1)


class EdgeField:
    """A photo's edges, as one distance map per edge direction (each counting its two neighbouring directions too)."""

    def __init__(self, photo: np.ndarray, bins: int = BINS, blur: float = 1.5):
        """Edges in colour, not grey: at each pixel the Lab channel that changes most gives the gradient (a green part
        on a green-grey background can have no edge at all in grey). Canny thresholds from that gradient's own
        spread: high at its 90th percentile, low at half of that."""
        img = photo if photo.ndim == 3 else cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), blur), cv2.COLOR_BGR2Lab)
        dx = np.stack([cv2.Sobel(lab[..., c], cv2.CV_16S, 1, 0, ksize=3) for c in range(3)])
        dy = np.stack([cv2.Sobel(lab[..., c], cv2.CV_16S, 0, 1, ksize=3) for c in range(3)])
        mag = np.abs(dx.astype(np.int32)) + np.abs(dy.astype(np.int32))
        pick = np.argmax(mag, axis=0)[None]
        gx = np.take_along_axis(dx, pick, 0)[0]
        gy = np.take_along_axis(dy, pick, 0)[0]
        m = np.take_along_axis(mag, pick, 0)[0]
        high = max(40.0, float(np.percentile(m, 90)))
        self.edges = cv2.Canny(np.ascontiguousarray(gx), np.ascontiguousarray(gy), high / 2, high) > 0
        eb = _bins(gx.astype(np.float32), gy.astype(np.float32), bins)
        dist = []
        for b in range(bins):
            near_b = self.edges & ((eb == b) | (eb == (b + 1) % bins) | (eb == (b - 1) % bins))
            dist.append(cv2.distanceTransform((~near_b).astype(np.uint8), cv2.DIST_L2, 5))
        self.dist = np.stack(dist)
        self.shape = m.shape

    def chamfer(self, ys: np.ndarray, xs: np.ndarray, ob: np.ndarray, shift: int = 0) -> np.ndarray:
        """Distances at (possibly fractional) positions, read bilinearly from each point's direction map."""
        h, w = self.shape
        y = np.clip(np.asarray(ys, float) + shift, 0, h - 1.001)
        x = np.clip(np.asarray(xs, float) + shift, 0, w - 1.001)
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = y - y0, x - x0
        d = self.dist
        return ((1 - fy) * ((1 - fx) * d[ob, y0, x0] + fx * d[ob, y0, x0 + 1])
                + fy * ((1 - fx) * d[ob, y0 + 1, x0] + fx * d[ob, y0 + 1, x0 + 1]))


def silhouette(ids: np.ndarray, border: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The model's silhouette (where it meets the background), as (ys, xs, direction bin, mask). Each point sits on
    the step itself: the inside boundary pixel moved half a pixel outward along the outline's normal, so an edge
    pixel the photo marks on either side of the step is equally far (measuring from the inside pixels made every
    fitted size about a pixel a side too big). Internal part boundaries are left out: without materials, the photo
    has no reason to show an edge there."""
    mask = (ids >= 0).astype(np.uint8)
    sil = (cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & (mask > 0)
    sil[:border, :] = sil[-border:, :] = False
    sil[:, :border] = sil[:, -border:] = False
    ys, xs = np.nonzero(sil)
    mf = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(mf, cv2.CV_32F, 1, 0, ksize=3)[ys, xs], cv2.Sobel(mf, cv2.CV_32F, 0, 1, ksize=3)[ys, xs]
    ob = _bins(gx, gy)
    norm = np.hypot(gx, gy) + 1e-9
    return ys - 0.5 * gy / norm, xs - 0.5 * gx / norm, ob, sil   # the mask's gradient points inward
