"""How this sample's scale picks were made: points on the OUTER edge of the winding wheel's red rim, at native resolution.

Not part of the pipeline (picks are data, made by a person or an agent and checked on an overlay); kept so the sample's
picks can be reproduced and audited. Pixel thresholds were tuned on the 4K original and scale with the frame's height. For each frame: decode the native frame, mask the rim's red, fit an ellipse to the
largest red arc, then walk outward along the ellipse's normals to the last red pixel: that is the rim's outer edge, which is
what the 2.60 m diameter was measured on. Writes picks.json and one overlay per frame for a person to check.

  python rim_picks.py <clip> <out dir> <ordinal> [<ordinal> …]
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def native_frame(clip, ordinal):
    out = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(clip), "-map", "0:v:0", "-fps_mode", "passthrough",
                          "-vf", f"select=eq(n\\,{ordinal})", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                         check=True, capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)


def red_mask(img, k):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((h <= 8) | (h >= 172)) & (s >= 110) & (v >= 70)).astype(np.uint8) * 255
    size = max(3, int(round(5 * k)) | 1)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))


def rim_ellipse(mask, k):
    """RANSAC over the edge pixels of ALL red in the frame (the rim is broken by handles and spokes, so no single red
    piece is the whole rim). The ellipse with the most edge pixels within 4 px, at least a third of the frame tall,
    is the rim (one of its two edges); the outer edge is found from it below."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cnts = [c.reshape(-1, 2) for c in cnts if len(c) >= max(10, 20 * k)]
    if not cnts:
        return None, mask > 0
    pts = np.concatenate(cnts).astype(np.float32)
    tol = max(2.0, 4 * k)
    rng = np.random.default_rng(0)
    sub = pts[rng.choice(len(pts), min(len(pts), 20000), replace=False)]
    H, W = mask.shape
    best_e, best_in = None, -1
    for _ in range(4000):
        try:
            e = cv2.fitEllipse(sub[rng.choice(len(sub), 5, replace=False)])
        except cv2.error:
            continue
        (cx, cy), (a, b), ang = e
        if not np.isfinite([cx, cy, a, b]).all() or min(a, b) < 0.33 * H or max(a, b) > 4 * W:
            continue
        n_in = int((ellipse_dist(sub, e) < tol).sum())
        if n_in > best_in:
            best_e, best_in = e, n_in
    if best_e is None:
        return None, mask > 0
    for t in (tol, 0.75 * tol):  # refine on its own inliers
        inl = sub[ellipse_dist(sub, best_e) < t]
        if len(inl) < 5:
            break
        best_e = cv2.fitEllipse(inl)
    return best_e, mask > 0


def ellipse_dist(pts, e):
    (cx, cy), (a, b), ang = e
    t = np.deg2rad(ang)
    c, s = np.cos(t), np.sin(t)
    x, y = pts[:, 0] - cx, pts[:, 1] - cy
    u, v = c * x + s * y, -s * x + c * y
    r = np.hypot(u / (a / 2), v / (b / 2))
    return np.abs(r - 1) * min(a, b) / 2


def outer_edge(mask, e, k, n=36):
    (cx, cy), (a, b), ang = e
    t0 = np.deg2rad(ang)
    H, W = mask.shape
    picks = []
    for phi in np.linspace(0, 2 * np.pi, n, endpoint=False):
        u, v = a / 2 * np.cos(phi), b / 2 * np.sin(phi)
        x = cx + u * np.cos(t0) - v * np.sin(t0)
        y = cy + u * np.sin(t0) + v * np.cos(t0)
        nx, ny = x - cx, y - cy
        nn = np.hypot(nx, ny)
        nx, ny = nx / nn, ny / nn
        last = None
        seen = False
        for step in np.arange(-45 * k, 45 * k, max(0.25, 0.5 * k)):  # from inside the band outward: where the red band ends is the outer edge
            px, py = x + nx * step, y + ny * step
            ix, iy = int(round(px)), int(round(py))
            if not (0 <= ix < W and 0 <= iy < H):
                last = None
                break
            if mask[iy, ix]:
                seen, last = True, (px, py)
            elif seen and step > 0:
                break
        m = 20 * k
        if last and m < last[0] < W - m and m < last[1] < H - m:
            picks.append([round(last[0], 1), round(last[1], 1)])
    return picks


def main():
    clip, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    picks = {}
    for o in [int(a) for arg in sys.argv[3:] for a in arg.split()]:
        img = native_frame(clip, o)
        k = img.shape[0] / 2160  # thresholds were tuned at 2160 px tall
        mask = red_mask(img, k)
        e, comp = rim_ellipse(mask, k)
        if e is None:
            picks[str(o)] = []
            print(o, "no rim found")
            continue
        pts = outer_edge((comp * 255).astype(np.uint8), e, k)
        picks[str(o)] = pts
        ov = img.copy()
        cv2.ellipse(ov, e, (255, 255, 0), 2)
        for x, y in pts:
            cv2.circle(ov, (int(round(x)), int(round(y))), 9, (0, 255, 255), 3)
        cv2.imwrite(str(out / f"rim-{o:06d}.jpg"), cv2.resize(ov, (1920, round(1920 * ov.shape[0] / ov.shape[1]))))
        print(o, img.shape[1], "x", img.shape[0], len(pts), "picks")
    (out / "picks.json").write_text(json.dumps(picks, indent=1))


if __name__ == "__main__":
    main()
