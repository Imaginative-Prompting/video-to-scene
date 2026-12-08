"""Make a synthetic "running" clip from a project's own walk and model, to test stage 6 end to end.

It takes one frame of the walk and its solved camera, turns the model's joint at a known speed, draws the turning parts
over the frame (flat colours from parts.json; the real, still machine shows through the gaps, like a fan's cage), and
encodes the frames as an mp4. Stage 6 should then register the clip into the walk's solve and measure that speed, or,
with no mark on a repeating part, refuse to claim one.

    python tools/synthetic_running.py <project> --frame 40 --rpm 30 --seconds 3 --out media/running.mp4 \
        [--mark-part spoke-01] [--clip wheel] [--joint wheel]

Needs stages 2 and 4 done for the project. Writes only the --out file (relative to the project) and a temp folder.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2s import geometry as geo  # noqa: E402
from v2s.render import part_ids  # noqa: E402

GLTF_TO_WORLD = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)


def rotation_about(point, axis, deg) -> np.ndarray:
    T = trimesh.transformations.rotation_matrix(np.radians(deg), axis, point)
    return T


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("project", type=Path)
    ap.add_argument("--clip", default=None, help="the walk clip (default: the first)")
    ap.add_argument("--joint", default=None, help="the joint to turn (default: the first)")
    ap.add_argument("--frame", type=int, required=True, help="the walk frame (ordinal) to film from; must be solved")
    ap.add_argument("--rpm", type=float, required=True, help="+ is right-handed about the joint's axis")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--mark-part", default=None, help="paint this part a contrasting colour (a tape tab)")
    ap.add_argument("--noise", type=float, default=2.0)
    ap.add_argument("--out", required=True, help="the mp4 to write, relative to the project")
    a = ap.parse_args()

    root = a.project.resolve()
    cap = json.loads((root / "capture.json").read_text())
    clip = a.clip or next(m["id"] for m in cap["media"] if m["kind"] == "clip" and m.get("role", "walk") == "walk")
    work = root / "work"
    mech = json.loads((work / "04-parts" / clip / "mechanism.json").read_text())
    parts = {p["id"]: p for p in json.loads((work / "04-parts" / clip / "parts.json").read_text())["parts"]}
    j = next(x for x in mech["joints"] if a.joint in (None, x["id"]))
    point, axis = np.array(j["point_world"]), np.array(j["axis_world"])
    moving = set(j["parts"])

    # one colour per kind of part (spoke-01, spoke-02 … → spoke): real paint is uniform, and stage 4's colour per
    # part, sampled from the footage, would make identical spokes look different and mark every one of them
    kind = lambda pid: pid.rsplit("-", 1)[0] if pid.rsplit("-", 1)[-1].isdigit() else pid
    by_kind: dict[str, list] = {}
    for pid, p in parts.items():
        by_kind.setdefault(kind(pid), []).append(p.get("color") or [200, 200, 200])
    kind_color = {k: np.median(np.array(v, float), axis=0) for k, v in by_kind.items()}
    scene = trimesh.load(work / "04-parts" / clip / "scene.glb", force="scene")
    meshes, colors, turns = [], [], []
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        pid = node.split(":", 1)[1] if node.startswith("part:") else node
        if pid not in parts:
            continue
        m = scene.geometry[gname].copy()
        m.apply_transform(GLTF_TO_WORLD @ T)
        meshes.append(m)
        col = kind_color[kind(pid)]
        if pid == a.mark_part:
            col = [20, 60, 200]
        colors.append(np.array(col[:3]).astype(np.uint8)[::-1])  # BGR
        turns.append(pid in moving)

    rec = pc.Reconstruction(str(work / "02-cameras" / clip / "sparse"))
    views = geo.views_from_reconstruction(rec)
    name = f"f{a.frame:06d}.jpg"
    if name not in views:
        raise SystemExit(f"frame {a.frame} isn't a solved keyframe of {clip}; solved: {sorted(views)[:8]}…")
    view = views[name]
    base = cv2.imread(str(work / "01-frames" / "frames" / clip / name))
    h, w = base.shape[:2]
    rng = np.random.default_rng(0)
    n = int(round(a.seconds * a.fps))
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n):
            deg = a.rpm * 6.0 * i / a.fps
            R = rotation_about(point, axis, deg)
            ms = [m.copy().apply_transform(R) if t else m for m, t in zip(meshes, turns)]
            ids, _ = part_ids(view, ms, (w, h))
            img = base.copy()
            hit = ids >= 0
            img[hit] = np.stack(colors)[ids[hit]]
            img = np.clip(img.astype(np.float32) + rng.normal(0, a.noise, img.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(str(Path(tmp) / f"{i:05d}.png"), img)
        out = root / a.out
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(a.fps), "-i", str(Path(tmp) / "%05d.png"),
                        "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                        "-color_trc", "bt709", "-colorspace", "bt709", "-map_metadata", "-1", str(out)], check=True)
    print(f"{out}: {n} frames at {a.fps:g} fps, joint {j['id']} at {a.rpm:+g} rpm from {clip} frame {a.frame}"
          + (f", {a.mark_part} marked" if a.mark_part else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
