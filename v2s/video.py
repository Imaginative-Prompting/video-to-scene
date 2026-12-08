"""Reading phone video exactly: every frame in presentation order, with its own PTS, upright as the phone displayed it.

Phone clips are variable frame rate, so a frame is named by its zero-based presentation ordinal and its exact PTS, never
by a time alone (the windmill's rule, after times drifted against frames). Decoding runs the ffmpeg program (FFmpeg 5.1 or
later on PATH): each frame passes through ffmpeg's `showinfo` filter, which logs its PTS, so every frame we keep is tied to
the exact PTS ffmpeg decoded, and the list is checked against ffprobe's.
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

GPS_KEYS = ("location", "iso6709", "gps")
DEVICE_KEYS = ("make", "model", "software", "serial", "lens")
_SHOWINFO = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\b")


def _ffprobe(path: Path, *args: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-of", "json", *args, str(path)], check=True, capture_output=True)
    return json.loads(out.stdout)


def probe(path: Path) -> dict:
    """What the container says. Privacy fields are booleans only: GPS positions and device names are never copied."""
    d = _ffprobe(path, "-show_format", "-show_streams")
    vids = [s for s in d["streams"] if s.get("codec_type") == "video"]
    if not vids:
        raise ValueError(f"{path.name}: no video stream")
    v = vids[0]
    rotation = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(round(float(sd["rotation"])))
    w, h = int(v["width"]), int(v["height"])
    disp = (h, w) if round(rotation / 90) % 2 else (w, h)
    tags = {k.lower(): val for k, val in {**d["format"].get("tags", {}), **v.get("tags", {})}.items()}
    num, den = (int(x) for x in v.get("avg_frame_rate", "0/1").split("/"))
    dur = v.get("duration") or d["format"].get("duration")
    return dict(
        codec=v.get("codec_name"), stored_size=[w, h], display_size=list(disp), rotation_deg=rotation,
        time_base=v["time_base"], declared_frames=int(v["nb_frames"]) if v.get("nb_frames") else None,
        nominal_fps=num / den if den and num else None, duration_s=float(dur) if dur else None,
        color_transfer=v.get("color_transfer"), pix_fmt=v.get("pix_fmt"),
        hdr=v.get("color_transfer") in ("arib-std-b67", "smpte2084"),   # HLG or PQ: decoded without tone mapping
        has_gps=any(any(g in k for g in GPS_KEYS) for k in tags),
        has_device_tags=any(any(t in k.split(".")[-1] for t in DEVICE_KEYS) for k in tags),
    )


def presentation_pts(path: Path) -> list[int]:
    """Every video frame's PTS in presentation order, as ffprobe decodes them."""
    d = _ffprobe(path, "-select_streams", "v:0", "-show_entries", "frame=pts,best_effort_timestamp")
    pts = [f.get("pts", f.get("best_effort_timestamp")) for f in d["frames"]]
    if any(p is None for p in pts):
        raise ValueError(f"{path.name}: decoded frames without a timestamp")
    return [int(p) for p in pts]


def proxy_size(display_size, max_size: int) -> tuple[int, int]:
    w, h = display_size
    r = min(1.0, max_size / max(w, h))
    return max(2, 2 * round(w * r / 2)), max(2, 2 * round(h * r / 2))


def frames(path: Path, max_size: int = 1920, threads: int = 0):
    """Yield (ordinal, pts, time_base, upright BGR frame at most max_size) in presentation order.

    Refuses a stream whose PTS don't strictly increase (an ordinal must name exactly one exposure), and checks the PTS
    ffmpeg logged for each frame against ffprobe's list, so a dropped or duplicated frame can't pass silently."""
    info = probe(path)
    expected = presentation_pts(path)
    if any(b <= a for a, b in zip(expected, expected[1:])):
        raise ValueError(f"{path.name}: PTS do not strictly increase")
    w, h = proxy_size(info["display_size"], max_size)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-threads", str(threads), "-i", str(path),
           "-map", "0:v:0", "-fps_mode", "passthrough", "-vf", f"scale={w}:{h}:flags=area,showinfo",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    logged: list[int] = []
    err_tail: list[str] = []

    def read_log():
        for raw in proc.stderr:
            line = raw.decode(errors="replace")
            m = _SHOWINFO.search(line) if "showinfo" in line else None
            if m:
                logged.append(int(m.group(2)))
            else:
                err_tail.append(line)
                del err_tail[:-20]

    reader = threading.Thread(target=read_log, daemon=True)
    reader.start()
    size = w * h * 3
    tb = Fraction(info["time_base"])
    i = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if not buf:
                break
            if len(buf) != size:
                raise ValueError(f"{path.name}: short frame {i}")
            if i >= len(expected):
                raise ValueError(f"{path.name}: ffmpeg gave more frames than ffprobe lists ({len(expected)})")
            yield i, expected[i], tb, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        proc.stdout.close()
        code = proc.wait()
        reader.join(timeout=10)
    if code != 0:
        raise ValueError(f"{path.name}: ffmpeg exited {code}: {''.join(err_tail)[-500:]}")
    if i != len(expected):
        raise ValueError(f"{path.name}: ffmpeg gave {i} frames, ffprobe lists {len(expected)}")
    offset = expected[0] - logged[0] if logged else 0  # showinfo counts from the stream's start time
    if [p + offset for p in logged] != expected:
        raise ValueError(f"{path.name}: the PTS ffmpeg decoded differ from ffprobe's list")


def sharpness(bgr: np.ndarray, width: int = 960) -> float:
    """Variance of the Laplacian on the centre two-thirds, at a fixed width so clips of any size compare."""
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA) if w != width else bgr
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hh, ww = g.shape
    crop = g[hh // 6: hh - hh // 6, ww // 6: ww - ww // 6]
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def mean_luma(bgr: np.ndarray) -> float:
    small = cv2.resize(bgr, (160, max(1, round(bgr.shape[0] * 160 / bgr.shape[1]))), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
