"""Picking points on frames for capture.json: tape dots for SCALE and CHECK lengths, or any small dark mark.

Picks are data a person (or an agent) makes and checks; this makes both quick and exact.

    python tools/picks.py grid <clip> <ordinal> <out.jpg> [--roi x0,y0,x1,y1] [--step 100]
        One native frame (or a region of it, enlarged) with a labelled pixel grid, to read rough positions off.

    python tools/picks.py dots <clip> <picks.json> <name> <ordinal>:<x>,<y> [<ordinal>:<x>,<y> …] [--radius 40]
        Each rough position (native pixels) refined to the centre of the most dot-like dark blob near it (a pen dot on
        a tab of tape), sub-pixel; written into picks.json as {name: {ordinal: [[x, y]]}} beside any picks already there,
        with a check crop per pick (<picks.json minus .json>-<name>-<ordinal>.jpg): + the rough position, o the pick.

capture.json then names the points of a distance length, e.g.
    {"id": "scale", "role": "scale", "kind": "distance", "length_m": 1.003, "sigma_m": 0.002,
     "points": {"a": <picks of a>, "b": <picks of b>}, "source": "tape measure, dot to dot"}
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def native_frame(clip: Path, ordinal: int) -> np.ndarray:
    """Frame `ordinal` (in decode order, every frame counted) at the clip's own resolution."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(clip), "-map", "0:v:0", "-fps_mode",
                          "passthrough", "-vf", f"select=eq(n\\,{ordinal})", "-frames:v", "1", "-f", "image2pipe",
                          "-vcodec", "png", "-"], check=True, capture_output=True).stdout
    img = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"{clip}: no frame {ordinal}")
    return img


def grid(img: np.ndarray, roi=None, step: int = 100, width: int = 1800) -> np.ndarray:
    x0, y0, x1, y1 = roi or (0, 0, img.shape[1], img.shape[0])
    crop = img[y0:y1, x0:x1]
    s = width / crop.shape[1]
    out = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    fine = step // 5 if s >= 3 else 0
    for v in range((x0 // step) * step, x1 + 1, fine or step):
        if v < x0:
            continue
        X = int((v - x0) * s)
        major = v % step == 0
        cv2.line(out, (X, 0), (X, out.shape[0]), (0, 200, 255) if major else (0, 120, 160), 1)
        if major:
            cv2.putText(out, str(v), (X + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 2, cv2.LINE_AA)
    for v in range((y0 // step) * step, y1 + 1, fine or step):
        if v < y0:
            continue
        Y = int((v - y0) * s)
        major = v % step == 0
        cv2.line(out, (0, Y), (out.shape[1], Y), (0, 200, 255) if major else (0, 120, 160), 1)
        if major:
            cv2.putText(out, str(v), (3, Y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 2, cv2.LINE_AA)
    return out


def refine_dot(img: np.ndarray, x: float, y: float, radius: int = 40, size: float | None = None) -> tuple[float, float, dict]:
    """The most dot-like dark blob within `radius` of (x, y): the peak of the scale-normalised determinant of the
    Hessian over a few sizes (it answers to a round dark spot against its surround, not to darkness, lines or
    edges), sub-pixel; then checked to be clearly darker than the ring around it."""
    sigmas = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0) if not size else tuple(size / 2.8 * f for f in (0.7, 0.85, 1.0, 1.2, 1.4))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    pad = radius + int(4 * max(sigmas)) + 2
    xa, xb = max(0, int(x) - pad), min(w, int(x) + pad + 1)
    ya, yb = max(0, int(y) - pad), min(h, int(y) + pad + 1)
    win = g[ya:yb, xa:xb]
    yy, xx = np.mgrid[ya:yb, xa:xb]
    dist = np.hypot(xx - x, yy - y)
    near = dist <= radius
    prefer = np.exp(-0.5 * (dist / max(radius / 2, 1)) ** 2)    # of two dot-like spots, the one nearer the guess
    best = None
    for sg in sigmas:
        b = cv2.GaussianBlur(win, (0, 0), sg)
        ixx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3)
        iyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
        ixy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
        # determinant of the Hessian: large only where the surface curves up both ways (a dark dot); a dark line
        # or edge curves one way only and scores near zero
        resp = sg ** 4 * (ixx * iyy - ixy * ixy)
        resp[(ixx <= 0) | (iyy <= 0)] = 0
        r = np.where(near, resp * prefer, -np.inf)
        i = np.unravel_index(int(np.argmax(r)), r.shape)
        if best is None or r[i] > best[0]:
            best = (float(r[i]), sg, i, resp)
    val, sg, (iy, ix), resp = best
    d = np.hypot(xx - (xa + ix), yy - (ya + iy))
    inner, ring = win[d <= 1.2 * sg + 0.5], win[(d >= 2.0 * sg + 1) & (d <= 3.0 * sg + 2)]
    contrast = float(np.median(ring) - np.median(inner)) if len(inner) and len(ring) else 0.0
    if contrast < 15:
        return x, y, dict(ok=False, why=f"nothing dot-like here (the best blob is {contrast:.0f} grey levels darker "
                                        "than its surround; a pen dot on tape is 15+)")
    dx = dy = 0.0
    if 0 < ix < resp.shape[1] - 1:
        a_, b_, c_ = resp[iy, ix - 1], resp[iy, ix], resp[iy, ix + 1]
        dx = 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) if (a_ - 2 * b_ + c_) != 0 else 0.0
    if 0 < iy < resp.shape[0] - 1:
        a_, b_, c_ = resp[iy - 1, ix], resp[iy, ix], resp[iy + 1, ix]
        dy = 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) if (a_ - 2 * b_ + c_) != 0 else 0.0
    cx, cy = xa + ix + float(np.clip(dx, -0.5, 0.5)), ya + iy + float(np.clip(dy, -0.5, 0.5))
    return cx, cy, dict(ok=True, moved_px=round(float(np.hypot(cx - x, cy - y)), 2),
                        size_px=round(2.8 * sg, 1), contrast=round(contrast, 1))


def check_crop(img, guess, pick, radius) -> np.ndarray:
    x, y = pick
    r = int(radius * 1.5)
    xa, ya = max(0, int(x) - r), max(0, int(y) - r)
    crop = img[ya:int(y) + r, xa:int(x) + r].copy()
    s = 8
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    gx, gy = (guess[0] - xa) * s, (guess[1] - ya) * s
    cv2.drawMarker(crop, (int(gx), int(gy)), (0, 159, 230), cv2.MARKER_CROSS, 40, 2)
    cv2.circle(crop, (int((x - xa + 0.5) * s), int((y - ya + 0.5) * s)), 12, (233, 180, 86), 2, cv2.LINE_AA)
    return crop


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("clip", type=Path)
    g.add_argument("ordinal", type=int)
    g.add_argument("out", type=Path)
    g.add_argument("--roi", default=None)
    g.add_argument("--step", type=int, default=100)
    d = sub.add_parser("dots")
    d.add_argument("clip", type=Path)
    d.add_argument("picks", type=Path)
    d.add_argument("name")
    d.add_argument("at", nargs="+", help="<ordinal>:<x>,<y> in native pixels")
    d.add_argument("--radius", type=int, default=40, help="how far from the rough position to look (px)")
    d.add_argument("--size", type=float, default=None, help="the dot's rough diameter in px (narrows the search)")
    a = ap.parse_args()
    if a.cmd == "grid":
        img = native_frame(a.clip, a.ordinal)
        roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None
        cv2.imwrite(str(a.out), grid(img, roi, a.step), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{a.out}: frame {a.ordinal}, {img.shape[1]}×{img.shape[0]}" + (f", region {roi}" if roi else ""))
        return 0
    data = json.loads(a.picks.read_text()) if a.picks.exists() else {}
    mine = data.setdefault(a.name, {})
    bad = 0
    for spec in a.at:
        o, xy = spec.split(":")
        x, y = (float(v) for v in xy.split(","))
        img = native_frame(a.clip, int(o))
        cx, cy, info = refine_dot(img, x, y, a.radius, a.size)
        crop = a.picks.with_name(f"{a.picks.stem}-{a.name}-{o}-{int(x)}-{int(y)}.jpg")
        cv2.imwrite(str(crop), check_crop(img, (x, y), (cx, cy), a.radius), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if info["ok"]:
            mine[str(int(o))] = [[round(cx, 2), round(cy, 2)]]
            print(f"{a.name} frame {o}: ({cx:.2f}, {cy:.2f}), moved {info['moved_px']} px, a ~{info['size_px']} px dot, "
                  f"{info['contrast']} grey levels darker than around it → {crop.name}")
        else:
            bad += 1
            print(f"{a.name} frame {o}: NOT PICKED ({info['why']}) → {crop.name}")
    a.picks.write_text(json.dumps(data, indent=1) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
