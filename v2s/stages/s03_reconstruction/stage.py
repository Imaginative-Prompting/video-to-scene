"""Stage 3: measure the surfaces, in the world stage 2 set up (metres, +Z up).

1. Views: the registered keyframes of each clip, spread evenly, at most `max_views`.
2. Dense stereo: OpenMVS (AGPL-3.0, run as a separate program, never bundled) on an undistorted COLMAP workspace of
   those views, trimmed to them. The cloud comes back in the same world, so it's already in metres.
3. Checks: the solve's own points (seen in 3+ frames) must sit on the dense cloud; the dense cloud near z = 0 must be
   level in stage 2's up when stage 2 stood the world on a level surface (an independent check of up).
4. dimensions.json: every number measured so far (stage 2's lengths and circles, the floor, the cloud's extent), each
   with its method and source. Machine-specific shapes are fitted in stage 4, by the part that needs them.

Method from the windmill's tools/recon/prep.py (MIT): trim the model to the keyframes before undistorting, OpenMVS's
DensifyPointCloud settings, the sparse-to-dense check (0.89 cm median on the windmill's drive floor).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

from v2s import geometry as geo
from v2s.gate import Gate
from v2s.plyio import read_ply, write_ply, xyz_rgb
from v2s.project import Project, read_json, write_json

SETTINGS = dict(
    openmvs_bin="",               # folder holding InterfaceCOLMAP and DensifyPointCloud; else $V2S_OPENMVS_BIN, else PATH
    max_views=150,                # registered keyframes handed to stereo, spread evenly over the clip
    max_image_size=1920,
    number_views=9,               # neighbour views per depth map (OpenMVS --number-views)
    threads=0,                    # 0: all cores
    near_share=0.02,              # solved points nearer a view than this share of its median depth stay out of stereo
    max_sparse_to_dense_cm=1.5,   # median distance from the solve's points (seen in 3+ frames) to the dense cloud
    min_dense_per_sparse=10,      # the dense cloud must hold at least this many points per solved point
    floor_band_m=0.05,            # the floor check: dense points within this of z = 0 ...
    floor_threshold_m=0.01,       # ... fitted with this RANSAC threshold ...
    max_floor_tilt_deg=1.0,       # ... must be level in stage 2's up within this
)

OKABE = dict(blue=(178, 114, 0), orange=(0, 159, 230), sky=(233, 180, 86), vermillion=(0, 94, 213))


def find_openmvs(settings: dict) -> Path | None:
    for d in (settings["openmvs_bin"], os.environ.get("V2S_OPENMVS_BIN", "")):
        if d and (Path(d) / "DensifyPointCloud").exists() and (Path(d) / "InterfaceCOLMAP").exists():
            return Path(d)
    w = shutil.which("DensifyPointCloud")
    return Path(w).parent if w and (Path(w).parent / "InterfaceCOLMAP").exists() else None


def pick_views(rec, max_views: int) -> list[str]:
    names = sorted(im.name for im in rec.images.values() if im.has_pose)
    if len(names) <= max_views:
        return names
    idx = np.unique(np.linspace(0, len(names) - 1, max_views).round().astype(int))
    return [names[i] for i in idx]


def near_points(rec, near_share: float) -> set[int]:
    """Solved points nearer to a view that sees them than `near_share` of that view's median depth. A phone a metre
    or more from what it films sees nothing real at a few centimetres; such points are bad triangulations, and
    OpenMVS takes each view's depth range from them: a point at the camera (depth ~0) made it allocate 119 GB."""
    bad = set()
    for im in rec.images.values():
        if not im.has_pose:
            continue
        ids = [p.point3D_id for p in im.points2D if p.has_point3D() and p.point3D_id in rec.points3D]
        if not ids:
            continue
        T = im.cam_from_world()
        z = (np.array([rec.points3D[i].xyz for i in ids]) @ T.rotation.matrix().T + T.translation)[:, 2]
        bad.update(i for i, d in zip(ids, z) if d < near_share * float(np.median(z)))
    return bad


def workspace(sparse: Path, frames: Path, names: list[str], ws: Path, settings: dict) -> int:
    """An undistorted COLMAP workspace (images/, sparse/, stereo/) of just these views. Returns how many solved
    points were left out as too near a camera (near_points)."""
    rec = pc.Reconstruction(str(sparse))
    keep = set(names)
    for im in list(rec.images.values()):
        if im.has_pose and im.name not in keep:
            rec.deregister_frame(im.frame_id)
    for pid in list(rec.point3D_ids()):
        if rec.points3D[pid].track.length() < 2:
            rec.delete_point3D(pid)
    near = near_points(rec, settings["near_share"])
    for pid in near:
        rec.delete_point3D(pid)
    trimmed = ws.parent / "sparse-trimmed"
    if trimmed.exists():
        shutil.rmtree(trimmed)
    trimmed.mkdir(parents=True)
    rec.write(str(trimmed))
    opts = pc.UndistortCameraOptions()
    opts.max_image_size = settings["max_image_size"]
    pc.undistort_images(str(ws), str(trimmed), str(frames), image_names=names, undistort_options=opts,
                        num_threads=settings["threads"] or -1)
    shutil.rmtree(trimmed)
    return len(near)


def densify(bin_dir: Path, ws: Path, settings: dict, log) -> Path:
    threads = settings["threads"] or os.cpu_count() or 4
    steps = [
        ("interface", [str(bin_dir / "InterfaceCOLMAP"), "-i", ".", "-o", "scene.mvs", "--image-folder", "images",
                       "-w", "."]),
        ("densify", [str(bin_dir / "DensifyPointCloud"), "scene.mvs", "-o", "dense.mvs", "-w", ".",
                     "--resolution-level", "0", "--max-resolution", str(settings["max_image_size"]),
                     "--number-views", str(settings["number_views"]), "--estimate-roi", "0", "--crop-to-roi", "0",
                     "--tower-mode", "0", "--max-threads", str(threads)]),
    ]
    for label, argv in steps:
        t0 = time.time()
        with open(ws / f"{label}.log", "wb") as logf:
            p = subprocess.run(argv, cwd=ws, stdout=logf, stderr=subprocess.STDOUT)
        log(f"   {label}: {time.time() - t0:.0f} s")
        if p.returncode != 0:
            raise RuntimeError(f"OpenMVS {label} exited {p.returncode}; see {ws / (label + '.log')}")
    for f in ws.glob("depth*.dmap"):
        f.unlink()
    out = ws / "dense.ply"
    if not out.exists():
        raise RuntimeError(f"OpenMVS wrote no dense.ply; see {ws / 'densify.log'}")
    return out


def render_points(view: geo.View, X: np.ndarray, rgb: np.ndarray, size: tuple[int, int], scale: float = 0.5):
    """The cloud drawn from a solved camera: nearest point wins per pixel (a z-buffer), points 2 px across."""
    w, h = int(size[0] * scale), int(size[1] * scale)
    px, front = view.project(X)
    ok = front & np.isfinite(px).all(1)
    px, depth, col = px[ok] * scale, (X[ok] @ view.R.T + view.t)[:, 2], rgb[ok]
    order = np.argsort(-depth)  # far first, so near points overwrite them
    img = np.full((h, w, 3), 24, np.uint8)
    for dx in (0, 1):
        for dy in (0, 1):
            x = (px[order, 0] + dx).astype(int)
            y = (px[order, 1] + dy).astype(int)
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            img[y[inside], x[inside]] = col[order][inside][:, ::-1]
    return img


def views_sheet(views: dict, names: list[str], frames: Path, X, rgb, size, path: Path) -> None:
    """Four solved frames, each beside the dense cloud drawn from the same camera."""
    pick = [names[i] for i in np.unique(np.linspace(0, len(names) - 1, 4).round().astype(int))]
    rows = []
    for n in pick:
        frame = cv2.imread(str(frames / n))
        frame = cv2.resize(frame, (int(size[0] * 0.5), int(size[1] * 0.5)), interpolation=cv2.INTER_AREA)
        cloud = render_points(views[n], X, rgb, size)
        for img, label in ((frame, f"{n}: the frame"), (cloud, "the dense cloud from its solved camera")):
            cv2.putText(img, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(np.hstack([frame, np.full((frame.shape[0], 6, 3), 60, np.uint8), cloud]))
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def panels(X, rgb, cams, path: Path) -> None:
    """From above and from the side, in metres, with the camera path."""
    out = []
    for axes, title in (((0, 1), "from above (x right, y ahead)"), ((0, 2), "from the side (x right, z up)")):
        P = X[:, axes]
        lo, hi = np.percentile(P, 1, 0), np.percentile(P, 99, 0)
        C = cams[:, axes]
        lo, hi = np.minimum(lo, C.min(0)), np.maximum(hi, C.max(0))
        span = float((hi - lo).max()) * 1.08 or 1.0
        mid = (lo + hi) / 2
        s = 880 / span
        img = np.full((900, 900, 3), 28, np.uint8)
        q = ((P - mid) * [s, -s] + 450).astype(int)
        order = np.argsort(X[:, 2] if axes == (0, 1) else -X[:, 1])
        q, col = q[order], rgb[order]
        ok = (q >= 0).all(1) & (q < 900).all(1)
        img[q[ok, 1], q[ok, 0]] = col[ok][:, ::-1]
        qc = ((C - mid) * [s, -s] + 450).astype(int)
        for a, b in zip(qc[:-1], qc[1:]):
            cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), OKABE["blue"], 2, cv2.LINE_AA)
        bar = 1.0 if span > 1.5 else 0.1
        cv2.line(img, (20, 870), (20 + int(bar * s), 870), (235, 235, 235), 3)
        cv2.putText(img, f"{bar:g} m", (26 + int(bar * s), 876), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1,
                    cv2.LINE_AA)
        cv2.putText(img, title, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
        out.append(img)
    cv2.imwrite(str(path), np.hstack([out[0], np.full((900, 6, 3), 60, np.uint8), out[1]]))


def dimensions(world: dict, clip: str, extent: dict, floor: dict | None) -> list[dict]:
    """Every number measured so far, with how and from what."""
    rows = []
    for s in world["scale"].get("source", []):
        rows.append(dict(id=f"{clip}:{s['id']}", what=f"{s['id']} ({s['kind']})", value=s.get("true_m"), unit="m",
                         method="the scale anchor: taped or from records, fitted across frames to set the scale",
                         source=s.get("source"), confidence="record" if s.get("from_records") else "measured"))
    for c in world.get("checks", []):
        rows.append(dict(id=f"{clip}:{c['id']}", what=f"{c['id']} ({c['kind']}, held out)", value=c["measured_m"],
                         unit="m", method="measured in the solved world, never used to fit it", source=c.get("source"),
                         taped_m=c["true_m"], error_m=c["error_m"], allowed_m=c["allowed_m"], confidence="measured"))
    for c in world.get("circles", []):
        rows.append(dict(id=f"{clip}:{c['id']}:axis-elevation", what=f"{c['id']}: its axis from level",
                         value=c.get("axis_elevation_deg"), unit="deg",
                         method="3D circle fitted to rim picks across frames", source="stage 2", confidence="measured"))
    if floor:
        rows.append(dict(id=f"{clip}:floor-tilt", what="the dense floor's tilt from stage 2's up",
                         value=round(floor["tilt_deg"], 3), unit="deg", method="RANSAC plane on dense points near z=0",
                         source="stage 3 dense cloud", confidence="measured"))
    rows.append(dict(id=f"{clip}:extent", what="the dense cloud's extent (1st–99th percentile)",
                     value=extent, unit="m", method="percentiles of the dense cloud", source="stage 3 dense cloud",
                     confidence="measured"))
    return rows


def run(project: Project, out, settings, log) -> dict:
    gate = Gate()
    frames_dir = project.work / "01-frames" / "frames"
    cams_dir = project.work / "02-cameras"
    outputs, summary = [], []
    bin_dir = find_openmvs(settings)
    if bin_dir is None:
        gate.failed("dense stereo", "OpenMVS not found: build it (github.com/cdcseacave/openMVS, AGPL-3.0) and set "
                                    "$V2S_OPENMVS_BIN or the stage's openmvs_bin to the folder holding "
                                    "DensifyPointCloud")
        return dict(gate=gate, outputs=outputs, summary=summary)
    for item in project.clips("walk"):
        clip = item["id"]
        sparse = cams_dir / clip / "sparse"
        if not sparse.exists():
            gate.failed(f"dense {clip}", "stage 2 solved nothing for this clip")
            continue
        world = read_json(cams_dir / clip / "world.json")
        cdir = out / clip
        if cdir.exists():
            shutil.rmtree(cdir)
        cdir.mkdir(parents=True)
        rec = pc.Reconstruction(str(sparse))
        names = pick_views(rec, settings["max_views"])
        log(f"   {clip}: {len(names)} views to stereo, at most {settings['max_image_size']} px")
        ws = cdir / "ws"
        n_near = workspace(sparse, frames_dir / clip, names, ws, settings)
        gate.info(f"near points {clip}", f"{n_near} solved points left out of stereo: nearer a camera that sees them "
                                         f"than {100 * settings['near_share']:g}% of its median depth")
        try:
            ply = densify(bin_dir, ws, settings, log)
        except RuntimeError as exc:
            gate.failed(f"dense {clip}", str(exc))
            continue
        X, rgb = xyz_rgb(read_ply(ply))
        if rgb is None:
            rgb = np.full((len(X), 3), 200, np.uint8)
        write_ply(cdir / "dense.ply", X, rgb)
        shutil.rmtree(ws / "images")  # the undistorted frames: rebuilt from stage 1 on a re-run

        # ---- the solve's own points against the dense cloud
        sp = np.array([p.xyz for p in rec.points3D.values() if p.track.length() >= 3])
        tree = cKDTree(X)
        d, _ = tree.query(sp, k=1, workers=-1)
        med_cm = float(np.median(d) * 100)
        n_sparse = rec.num_points3D()
        gate.limit(f"dense size {clip}", len(X) / max(n_sparse, 1), settings["min_dense_per_sparse"],
                   f"{len(X):,} dense points for {n_sparse:,} solved ones: dense per solved point", below=False)
        gate.limit(f"sparse to dense {clip}", med_cm, settings["max_sparse_to_dense_cm"],
                   f"median distance from the solve's {len(sp):,} points seen in 3+ frames to the dense cloud "
                   f"(90% within {np.percentile(d, 90) * 100:.1f} cm)", unit=" cm")

        # ---- the floor, as an independent check of up
        floor = None
        if "on the level surface" in world.get("axes", ""):
            band = X[np.abs(X[:, 2]) < settings["floor_band_m"]]
            pl = geo.level_plane(band, np.array([0.0, 0.0, 1.0]), settings["floor_threshold_m"], 10.0) \
                if len(band) >= 100 else None
            if pl is None:
                gate.unproven(f"floor {clip}", f"no plane among the {len(band):,} dense points near z = 0")
            else:
                tilt = float(np.degrees(np.arccos(min(1.0, abs(pl["normal"][2])))))
                floor = dict(tilt_deg=tilt, offset_cm=float(pl["point"][2] * 100), inliers=pl["inliers"],
                             rms_cm=pl["rms"] * 100)
                gate.limit(f"floor {clip}", tilt, settings["max_floor_tilt_deg"],
                           f"the dense floor ({pl['inliers']:,} points, RMS {pl['rms'] * 100:.1f} cm, "
                           f"{floor['offset_cm']:+.1f} cm from z = 0): its tilt from stage 2's up", unit="°")
        else:
            gate.info(f"floor {clip}", "stage 2 took up from the horizon or a fallback, not a level surface: no floor "
                                       "to check it against here")

        # ---- dimensions, drawings, report
        lo, hi = np.percentile(X, 1, 0), np.percentile(X, 99, 0)
        extent = dict(x=round(float(hi[0] - lo[0]), 3), y=round(float(hi[1] - lo[1]), 3),
                      z=round(float(hi[2] - lo[2]), 3))
        write_json(cdir / "dimensions.json", dict(clip=clip, units="m", rows=dimensions(world, clip, extent, floor)))
        write_json(cdir / "structure.json", dict(clip=clip, floor=floor, views=names,
                                                 note="machine-specific shapes are fitted in stage 4"))
        views = geo.views_from_reconstruction(rec)
        cams = np.array([views[n].center for n in sorted(views)])
        panels(X, rgb, cams, cdir / "panels.png")
        cam = next(iter(rec.cameras.values()))
        views_sheet(views, names, frames_dir / clip, X, rgb, (cam.width, cam.height), cdir / "views.jpg")
        lines = [f"# Stage 3 · {clip}", "", f"Verdict: **{gate.verdict}**", "", "```", *gate.lines(), "```", "",
                 f"{len(X):,} dense points from {len(names)} views (OpenMVS DensifyPointCloud, at most "
                 f"{settings['max_image_size']} px). Extent {extent['x']} × {extent['y']} × {extent['z']} m.", "",
                 "![panels](panels.png)", "", "Each frame beside the dense cloud drawn from the same solved camera: "
                 "the cloud should sit exactly on what the frame shows.", "", "![views](views.jpg)", ""]
        (cdir / "report.md").write_text("\n".join(lines))
        outputs += [f"{clip}/{p}" for p in ("dense.ply", "dimensions.json", "structure.json", "panels.png",
                                            "views.jpg", "report.md")]
        summary.append(f"{clip}: {len(X):,} dense points from {len(names)} views, sparse-to-dense median "
                       f"{med_cm:.2f} cm → {clip}/report.md")
    if not outputs:
        gate.failed("clips", "nothing reconstructed")
    return dict(gate=gate, outputs=outputs, summary=summary)
