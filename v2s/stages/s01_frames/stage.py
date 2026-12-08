"""Stage 1: every frame of every clip, upright, at most 1920 px, named by presentation ordinal with its exact PTS.

No frame is dropped for blur here: the camera solve picks its keyframes, and later stages (speeds, the side by side)
need the full rate. JPEGs are written by OpenCV, so no EXIF, GPS or device tag from the original reaches them.
"""
from __future__ import annotations

import cv2

from v2s import video
from v2s.gate import Gate
from v2s.project import Project, read_json, sha256_file, write_json

SETTINGS = dict(max_size=1920, jpeg_quality=95, threads=0, decoder="ffmpeg-showinfo-1")


def decode_clip(path, item, sha, out, settings, log) -> dict:
    folder = out / "frames" / item["id"]
    index = folder / "frames.json"
    if index.is_file():  # reuse a complete decode of the same file with the same settings
        old = read_json(index)
        if (old.get("source_sha256") == sha and old.get("settings") == settings
                and all((folder / r["file"]).is_file() for r in old["frames"])):
            log(f"   {item['id']}: reusing {len(old['frames'])} decoded frames")
            return old
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("f*.jpg"):
        stale.unlink()
    info = video.probe(path)
    rows, pts0, size = [], None, None
    for i, pts, tb, small in video.frames(path, settings["max_size"], settings["threads"]):
        size = (small.shape[1], small.shape[0])
        name = f"f{i:06d}.jpg"
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, settings["jpeg_quality"]])
        if not ok:
            raise IOError(f"could not encode {name}")
        (folder / name).write_bytes(buf.tobytes())
        pts0 = pts if pts0 is None else pts0
        rows.append(dict(ordinal=i, pts=int(pts), time_s=round(float((pts - pts0) * tb), 6), file=name,
                         sharpness=round(video.sharpness(small), 2)))
        if i and i % 300 == 0:
            log(f"   {item['id']}: {i} frames")
    meta = dict(clip=item["id"], source_sha256=sha, settings=settings, time_base=info["time_base"],
                display_size=info["display_size"], proxy_size=list(size), proxy_scale=size[0] / info["display_size"][0],
                declared_frames=info["declared_frames"], frames=rows)
    write_json(index, meta)
    return meta


def run(project: Project, out, settings, log) -> dict:
    gate = Gate()
    outputs, summary = [], []
    for item in project.media("clip"):
        path = project.media_path(item)
        sha = sha256_file(path)
        meta = decode_clip(path, item, sha, out, settings, log)
        n, declared = len(meta["frames"]), meta["declared_frames"]
        name = f"decode {item['id']}"
        if declared and n != declared:
            gate.failed(name, f"{n} frames decoded, {declared} declared")
        else:
            gate.passed(name, f"{n} frames, PTS strictly increasing, {meta['proxy_size'][0]}×{meta['proxy_size'][1]}")
        sample = out / "frames" / item["id"] / meta["frames"][0]["file"]
        if b"Exif" in sample.read_bytes()[:4096]:
            gate.failed(f"metadata {item['id']}", "a frame carries EXIF")
        outputs.append(f"frames/{item['id']}/frames.json")
        summary.append(f"{item['id']}: {n} frames → frames/{item['id']}/")
    if not outputs:
        gate.failed("clips", "no clips in capture.json")
    return dict(gate=gate, outputs=outputs, summary=summary)
