"""Stage 4: the machine as named, true-size parts.

The modelling is the project's own build script (`capture.json` → `"build": "model/build.py"`), written for this
machine by an agent or a person from the measurements: it defines `build(ctx) -> Model`, using the part library
(`v2s.parts.library`) and the measuring helpers on `ctx` (picks triangulated or fitted as circles in the solved world,
the dense cloud, stage 2's world and stage 3's dimensions). This stage runs it, then:

1. colours each part that has none from the footage: the median colour of the dense points on its surface;
2. checks each part against the dense cloud where stereo saw it: the median distance from the dense points it
   explains (those within `near_m` of it and nearer to it than to any other part) to its surface; a part stereo
   barely saw is UNPROVEN, named, with how it was placed;
3. writes `scene.glb` (`part:*` nodes, moving parts under `joint:*`), `parts.json`, `mechanism.json` (speeds come in
   stage 6), the model drawn over frames from their solved cameras, and a thinned dense cloud for the viewer's context.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from v2s import geometry as geo
from v2s import render
from v2s.gate import Gate
from v2s.parts.model import Model, Z_UP_TO_Y_UP
from v2s.plyio import read_ply, write_ply, xyz_rgb
from v2s.project import Project, read_json, write_json

SETTINGS = dict(
    clip="",                  # the clip the model is built and checked on (default: the first)
    near_m=0.05,              # a dense point within this of a part's surface counts as that part's
    max_part_median_cm=3.0,   # the windmill's rule: each part within 3 cm of measured surfaces where seen
    min_part_points=150,      # fewer dense points than this on a part: stereo didn't see it (UNPROVEN, named)
    samples_per_m2=40000,     # surface samples per square metre for the distance checks (≈5 mm apart)
    context_voxel_m=0.01,     # the viewer's context cloud: one point per voxel this size ...
    context_max_points=600000,  # ... and at most this many
    overlay_views=6,
)


class BuildContext:
    """What a build script measures with. Pixels in capture.json and pick files are native; the context converts."""

    def __init__(self, project: Project, clip: str):
        self.project = project
        self.clip = clip
        self.world = read_json(project.work / "02-cameras" / clip / "world.json")
        dims_path = project.work / "03-reconstruction" / clip / "dimensions.json"
        self.dimensions = {r["id"]: r for r in read_json(dims_path)["rows"]} if dims_path.exists() else {}
        self.frames_meta = read_json(project.work / "01-frames" / "frames" / clip / "frames.json")
        self.k = self.frames_meta["proxy_scale"]
        self.by_ord = {r["ordinal"]: r for r in self.frames_meta["frames"]}
        import pycolmap as pc
        self.rec = pc.Reconstruction(str(project.work / "02-cameras" / clip / "sparse"))
        self.views = geo.views_from_reconstruction(self.rec)
        self._dense = None

    @property
    def dense(self) -> tuple[np.ndarray, np.ndarray]:
        if self._dense is None:
            X, rgb = xyz_rgb(read_ply(self.project.work / "03-reconstruction" / self.clip / "dense.ply"))
            self._dense = (X, rgb)
        return self._dense

    def _obs(self, picks: dict) -> list[tuple[geo.View, np.ndarray]]:
        obs = []
        for o, p in picks.items():
            row = self.by_ord.get(int(o))
            if row and row["file"] in self.views and len(p):
                # native OpenCV pixels → the solve's (COLMAP, proxy) pixels, as stage 2's _obs
                obs.append((self.views[row["file"]], (np.asarray(p, float).reshape(-1, 2) + 0.5) * self.k))
        return obs

    def point(self, picks: dict) -> np.ndarray:
        """A point picked on two or more frames ({ordinal: [x, y]} in native pixels), triangulated in metres."""
        X, err = geo.triangulate([(v, p[0]) for v, p in self._obs(picks)])
        return X

    def circle(self, picks: dict) -> dict:
        """A 3D circle fitted to rim picks ({ordinal: [[x, y], …]}) across frames: center, normal, radius (metres)."""
        X = np.array([p.xyz for p in self.rec.points3D.values()])
        return geo.fit_circle_robust(self._obs(picks), points=X)

    def picks(self, rel: str) -> dict:
        return read_json(self.project.root / rel)

    def silhouette_fit(self, make, start: dict, ranges: dict, frames: int = 16, **kw):
        """Fit sizes to the silhouettes in `frames` solved frames spread over the clip (v2s.parts.fit): `make(params)`
        returns the meshes to draw, `start` the sizes measured in the dense points, `ranges` {key: (lo, hi)}."""
        from v2s.parts.fit import SilhouetteFit

        if getattr(self, "_sil", None) is None or len(self._sil.items) != frames:
            names = sorted(self.views)
            pick = [names[i] for i in np.unique(np.linspace(0, len(names) - 1, frames).round().astype(int))]
            fdir = self.project.work / "01-frames" / "frames" / self.clip
            self._sil = SilhouetteFit([(self.views[n], cv2.imread(str(fdir / n))) for n in pick])
        return self._sil.fit(make, start, ranges, **kw)

    def near(self, center, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """Dense points (and colours) within radius of a point."""
        X, rgb = self.dense
        m = np.linalg.norm(X - np.asarray(center, float), axis=1) < radius
        return X[m], rgb[m]


def _load_build(path: Path):
    spec = importlib.util.spec_from_file_location(f"v2s_build_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    if not hasattr(mod, "build"):
        raise ValueError(f"{path} defines no build(ctx)")
    return mod


def _samples(mesh: trimesh.Trimesh, per_m2: float) -> np.ndarray:
    n = int(np.clip(mesh.area * per_m2, 500, 200000))
    pts, _ = trimesh.sample.sample_surface_even(mesh, n, seed=0)
    if len(pts) < 100:
        pts, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
    return np.asarray(pts)


def check_parts(model: Model, X: np.ndarray, rgb: np.ndarray, settings: dict) -> list[dict]:
    """For each part: the dense points it explains, their median distance to it, and their median colour."""
    S, owner = [], []
    for i, p in enumerate(model.parts):
        s = _samples(p.mesh, settings["samples_per_m2"])
        S.append(s)
        owner.append(np.full(len(s), i))
    S, owner = np.concatenate(S), np.concatenate(owner)
    lo, hi = S.min(0) - settings["near_m"], S.max(0) + settings["near_m"]
    box = (X >= lo).all(1) & (X <= hi).all(1)
    Xb, Cb = X[box], rgb[box]
    d, j = cKDTree(S).query(Xb, k=1, distance_upper_bound=settings["near_m"], workers=-1)
    hit = np.isfinite(d)
    rows = []
    for i, p in enumerate(model.parts):
        mine = hit & (owner[np.minimum(j, len(owner) - 1)] == i)
        n = int(mine.sum())
        rows.append(dict(id=p.id, points=n, median_cm=float(np.median(d[mine]) * 100) if n else None,
                         p90_cm=float(np.percentile(d[mine], 90) * 100) if n else None,
                         color=tuple(int(c) for c in np.median(Cb[mine], 0)) if n >= 20 else None))
    return rows


def context_cloud(X: np.ndarray, rgb: np.ndarray, voxel: float, cap: int, path: Path) -> int:
    """The dense cloud thinned to one point per voxel, in glTF's frame (+Y up), for the viewer."""
    key = np.floor(X / voxel).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    first = np.sort(first)
    if len(first) > cap:
        first = np.sort(np.random.default_rng(0).choice(first, cap, replace=False))
    Y = X[first] @ Z_UP_TO_Y_UP[:3, :3].T
    write_ply(path, Y, rgb[first])
    return len(first)


def run(project: Project, out, settings, log) -> dict:
    gate = Gate()
    outputs, summary = [], []
    build_rel = project.config.get("build")
    if not build_rel:
        gate.failed("build script", 'capture.json names no "build" script: stage 4 is where the model is written, '
                                    "part by part, from the measurements (see this stage's README)")
        return dict(gate=gate, outputs=outputs, summary=summary)
    clips = [m["id"] for m in project.clips("walk")]
    clip = settings["clip"] or clips[0]
    ctx = BuildContext(project, clip)
    mod = _load_build(project.root / build_rel)
    model = mod.build(ctx)
    if not isinstance(model, Model) or not model.parts:
        gate.failed("build script", "build(ctx) returned no parts")
        return dict(gate=gate, outputs=outputs, summary=summary)
    log(f"   {clip}: {len(model.parts)} parts, {len(model.joints)} joints from {build_rel}")
    for note in model.notes:
        gate.info("build", note)
    for p in model.parts:
        if not p.mesh.is_volume:
            gate.info(f"part {p.id} mesh", "not a closed volume (fine to draw, not for clash checks)")

    X, rgb = ctx.dense
    rows = check_parts(model, X, rgb, settings)
    seen, unseen = [], []
    for p, r in zip(model.parts, rows):
        if p.color is None:
            p.color = r["color"] or (190, 190, 190)
        if r["points"] < settings["min_part_points"]:
            unseen.append(p)
            continue
        seen.append(p)
        gate.limit(f"part {p.id}", r["median_cm"], settings["max_part_median_cm"],
                   f"{r['points']:,} dense points on it, 90% within {r['p90_cm']:.1f} cm; median distance", unit=" cm")
    if unseen:
        gate.unproven("parts stereo didn't see",
                      f"{len(unseen)} of {len(model.parts)} parts have under {settings['min_part_points']} dense "
                      "points on them, so the dense cloud can't check them; how each was placed: "
                      + "; ".join(f"{p.id}: {p.how}" for p in unseen[:12]) + (" …" if len(unseen) > 12 else ""))

    cdir = out / clip
    if cdir.exists():
        shutil.rmtree(cdir)
    exported = model.export(cdir)
    n_ctx = context_cloud(X, rgb, settings["context_voxel_m"], settings["context_max_points"],
                          cdir / "context-points.ply")
    write_json(cdir / "part-checks.json", dict(clip=clip, settings={k: settings[k] for k in (
        "near_m", "max_part_median_cm", "min_part_points")}, parts=rows))

    # ---- the model over the footage, from the solved cameras
    names = sorted(ctx.views)
    pick = [names[i] for i in np.unique(np.linspace(0, len(names) - 1, settings["overlay_views"]).round()
                                         .astype(int))]
    cam = next(iter(ctx.rec.cameras.values()))
    meshes = [p.mesh for p in model.parts]
    colors = [tuple(int(c) for c in p.color[::-1]) for p in model.parts]  # BGR
    sheet = []
    for n in pick:
        frame = cv2.imread(str(project.work / "01-frames" / "frames" / clip / n))
        ids, _ = render.part_ids(ctx.views[n], meshes, (cam.width, cam.height), scale=0.5)
        sheet.append(render.side_by_side(frame, ids, n, colors=colors))
    cv2.imwrite(str(cdir / "overlay.jpg"), np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 88])

    lines = [f"# Stage 4 · {model.title}", "", f"Verdict: **{gate.verdict}**", "", "```", *gate.lines(), "```", "",
             "| part | how it was made | dense points on it | median distance |", "|---|---|---|---|"]
    for p, r in zip(model.parts, rows):
        lines.append(f"| {p.id} | {p.how} | {r['points']:,} | "
                     + (f"{r['median_cm']:.1f} cm |" if r["median_cm"] is not None else "— |"))
    lines += ["", "The model drawn from the cameras that filmed it:", "", "![overlay](overlay.jpg)", ""]
    (cdir / "report.md").write_text("\n".join(lines))
    outputs += [f"{clip}/{p}" for p in ("scene.glb", "parts.json", "mechanism.json", "part-checks.json",
                                        "context-points.ply", "overlay.jpg", "report.md")]
    summary.append(f"{clip}: {len(model.parts)} parts ({len(seen)} checked against stereo), {len(model.joints)} "
                   f"joints, context cloud {n_ctx:,} points → {clip}/report.md")
    return dict(gate=gate, outputs=outputs, summary=summary)
