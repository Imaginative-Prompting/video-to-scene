"""Draw a model from a solved camera, to lay over the frame that camera filmed.

A small software rasterizer: every triangle is projected through the solved camera (its lens distortion included, at
the vertices), and filled far to near (painter's order by triangle depth), writing the part's index per pixel. Enough to
judge placement against the footage, which is all it's for; the viewer and the video renders use real renderers.
"""
from __future__ import annotations

import cv2
import numpy as np

from v2s.geometry import View

# Okabe–Ito, BGR, for parts in overlays (cycled)
PALETTE = [(0, 159, 230), (233, 180, 86), (115, 158, 0), (66, 228, 240), (178, 114, 0), (0, 94, 213),
           (167, 121, 204)]


def part_ids(view: View, meshes: list, size: tuple[int, int], scale: float = 1.0,
             near: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: the index of the nearest part's triangle (−1 for none), and its depth in metres (inf for none)."""
    w, h = int(round(size[0] * scale)), int(round(size[1] * scale))
    tris, depth, owner = [], [], []
    for i, m in enumerate(meshes):
        V = np.asarray(m.vertices, float)
        Xc = V @ view.R.T + view.t
        ok_v = Xc[:, 2] > near
        px, _ = view.project(V)
        F = np.asarray(m.faces)
        ok = ok_v[F].all(1)
        if not ok.any():
            continue
        F = F[ok]
        P = (px[F] - 0.5) * scale                 # faces × 3 × 2; COLMAP's pixel centres (+0.5) to OpenCV's
        inside = ((P[..., 0] > -w) & (P[..., 0] < 2 * w) & (P[..., 1] > -h) & (P[..., 1] < 2 * h)).all(1)
        F, P = F[inside], P[inside]
        tris.append(P)
        depth.append(Xc[F, 2].mean(1))
        owner.append(np.full(len(F), i))
    ids = np.full((h, w), -1, np.int32)
    zbuf = np.full((h, w), np.inf, np.float32)
    if not tris:
        return ids, zbuf
    P, D, O = np.concatenate(tris), np.concatenate(depth), np.concatenate(owner)
    order = np.argsort(-D)
    for k in order:  # far to near: the nearest triangle is drawn last
        poly = np.round(P[k] * 16).astype(np.int32)
        cv2.fillConvexPoly(ids, poly, int(O[k]), lineType=cv2.LINE_8, shift=4)
        cv2.fillConvexPoly(zbuf, poly, float(D[k]), lineType=cv2.LINE_8, shift=4)
    return ids, zbuf


def overlay(frame: np.ndarray, ids: np.ndarray, alpha: float = 0.45, colors=None) -> np.ndarray:
    """The frame with each part tinted and outlined in its colour."""
    if ids.shape[:2] != frame.shape[:2]:
        frame = cv2.resize(frame, (ids.shape[1], ids.shape[0]), interpolation=cv2.INTER_AREA)
    out = frame.copy()
    n = int(ids.max()) + 1
    for i in range(n):
        mask = ids == i
        if not mask.any():
            continue
        c = np.array((colors[i] if colors else PALETTE[i % len(PALETTE)]), float)
        out[mask] = (out[mask] * (1 - alpha) + c * alpha).astype(np.uint8)
    edges = np.zeros(ids.shape, bool)
    edges[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edges[1:, :] |= ids[1:, :] != ids[:-1, :]
    edges = cv2.dilate(edges.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    out[edges] = (255, 255, 255)
    return out


def side_by_side(frame: np.ndarray, ids: np.ndarray, label: str, colors=None) -> np.ndarray:
    """The frame alone | the frame with the model over it."""
    if ids.shape[:2] != frame.shape[:2]:
        frame = cv2.resize(frame, (ids.shape[1], ids.shape[0]), interpolation=cv2.INTER_AREA)
    a, b = frame.copy(), overlay(frame, ids, colors=colors)
    for img, text in ((a, f"{label}: the frame"), (b, "the model drawn from its solved camera")):
        cv2.putText(img, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([a, np.full((a.shape[0], 6, 3), 60, np.uint8), b])
