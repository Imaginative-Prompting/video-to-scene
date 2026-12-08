"""Stage 9: the model against what it never saw.

- CHECK lengths: stage 2 measured them after the solve was scaled; collected here with their limits.
- PART checks: a length measured on the real machine (capture.json part_checks) against the dimension the build
  script declared for it (Model.dimension). The build never reads these numbers.
- Held-out photos (role "heldout"): registered into the walk's solve (their own lens: the media entry's focal_35mm,
  else EXIF, else the walk's; refined), the model drawn from that camera beside the photo, and scored by how close its
  silhouette sits to the photo's edges that run the same way, with a control (the same silhouette moved 8 px) so a
  cluttered photo can't flatter it.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
import trimesh
from PIL import Image

from v2s import geometry as geo
from v2s.gate import Gate
from v2s.project import Project, read_json, write_json, write_text
from v2s.register import PointIndex, register
from v2s.render import part_ids

SETTINGS = dict(
    clip="",                    # the walk to score against (default: the first)
    photo_max_size=1920,        # photos are registered and drawn at this long side
    min_inliers=40,
    max_error_px=2.0,
    edge_within_px=3.0,         # outline: share of the model's outline within this of a photo edge
    max_outline_median_px=3.0,  # outline: median distance to the nearest photo edge
    control_shift_px=8,
    control_margin_px=1.0,      # ... and the outline must beat the moved one by at least this (median px)
    part_rel_tol=0.02,          # PART: within 2σ (theirs and the build's) or 2% of the length, whichever is larger
)

GLTF_TO_WORLD = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)


def load_photo(path: Path) -> np.ndarray:
    """A photo as BGR: JPEG/PNG directly; HEIC/HEIF through pillow-heif if installed, else macOS sips, else FFmpeg."""
    if path.suffix.lower() not in (".heic", ".heif"):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"{path.name}: can't read it as an image")
        return img
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
        return cv2.cvtColor(np.asarray(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    except ImportError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "photo.png"
        for cmd in (["sips", "-s", "format", "png", str(path), "--out", str(out)],
                    ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-frames:v", "1", str(out)]):
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                img = cv2.imread(str(out), cv2.IMREAD_COLOR)
                if img is not None:
                    return img
            except (OSError, subprocess.CalledProcessError):
                continue
    raise ValueError(f"{path.name}: HEIC needs pillow-heif (pip install pillow-heif), macOS sips, or an FFmpeg "
                     "built with HEIF")


def focal_35mm(path: Path) -> float | None:
    """FocalLengthIn35mmFilm from the photo's EXIF (tag 0xA405), if it carries one."""
    try:
        if path.suffix.lower() in (".heic", ".heif"):
            import pillow_heif  # type: ignore

            pillow_heif.register_heif_opener()
        ex = Image.open(path).getexif()
        v = ex.get_ifd(0x8769).get(0xA405) or ex.get(0xA405)
        return float(v) if v else None
    except Exception:
        return None


def _orientation_bins(gx: np.ndarray, gy: np.ndarray, bins: int) -> np.ndarray:
    """Edge direction (mod 180°) of each pixel, in `bins` bins."""
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    return np.minimum((ang / np.pi * bins).astype(np.int32), bins - 1)


def outline_score(ids: np.ndarray, photo: np.ndarray, within: float, shift: int, bins: int = 8) -> dict:
    """How close the model's silhouette sits to edges in the photo that run the same way (oriented chamfer): for each
    silhouette pixel, the distance to the nearest photo edge (Canny) whose direction is within one bin (22.5°) of the
    silhouette's own. Texture (thatch, grass, wood grain) has edges in every direction; a true contour has the right
    one nearby. The same silhouette moved by `shift` px is the control. Internal part boundaries are left out: without
    materials, the photo has no reason to show an edge there."""
    g = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    med = float(np.median(g))
    edges = cv2.Canny(g, max(10, 0.5 * med), max(30, med)) > 0
    gx, gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1,
                                                                                  ksize=3)
    eb = _orientation_bins(gx, gy, bins)
    dist = []
    for b in range(bins):
        near_b = edges & ((eb == b) | (eb == (b + 1) % bins) | (eb == (b - 1) % bins))
        dist.append(cv2.distanceTransform((~near_b).astype(np.uint8), cv2.DIST_L2, 5))
    dist = np.stack(dist)                                  # bins × h × w
    mask = (ids >= 0).astype(np.uint8)
    sil = (cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & (mask > 0)
    sil[:3, :] = sil[-3:, :] = False
    sil[:, :3] = sil[:, -3:] = False
    ys, xs = np.nonzero(sil)
    if len(xs) < 50:
        return dict(ok=False, outline_px=int(len(xs)), edges=edges)
    mf = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    mb = _orientation_bins(cv2.Sobel(mf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(mf, cv2.CV_32F, 0, 1, ksize=3), bins)
    ob = mb[ys, xs]
    h, w = ids.shape
    d = dist[ob, ys, xs]
    dc = dist[ob, np.clip(ys + shift, 0, h - 1), np.clip(xs + shift, 0, w - 1)]
    return dict(ok=True, outline_px=int(len(xs)), median_px=round(float(np.median(d)), 2),
                p90_px=round(float(np.percentile(d, 90)), 2), within=round(float((d <= within).mean()), 3),
                control_median_px=round(float(np.median(dc)), 2), control_within=round(float((dc <= within).mean()), 3),
                edges=edges, silhouette=sil)


def drawing(photo: np.ndarray, ids: np.ndarray, sil: np.ndarray | None) -> np.ndarray:
    """The photo, dimmed, with the model's part boundaries in white and its silhouette in Okabe-Ito orange."""
    out = (photo * 0.6).astype(np.uint8)
    inner = np.zeros(ids.shape, bool)
    inner[:, 1:] |= (ids[:, 1:] != ids[:, :-1]) & (ids[:, 1:] >= 0) & (ids[:, :-1] >= 0)
    inner[1:, :] |= (ids[1:, :] != ids[:-1, :]) & (ids[1:, :] >= 0) & (ids[:-1, :] >= 0)
    out[inner] = (255, 255, 255)
    if sil is not None:
        out[cv2.dilate(sil.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 159, 230)
    return out


def _label(im: np.ndarray, text: str) -> None:
    for colour, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(im, text, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, thick, cv2.LINE_AA)


def load_meshes(parts_dir: Path) -> tuple[list, list]:
    """The model's parts as world-frame meshes (scene.glb is glTF, +Y up), and their ids, in parts.json order."""
    parts = read_json(parts_dir / "parts.json")["parts"]
    scene = trimesh.load(parts_dir / "scene.glb", force="scene")
    by_id = {}
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        if node.startswith("part:"):
            m = scene.geometry[gname].copy()
            m.apply_transform(GLTF_TO_WORLD @ T)
            by_id[node[5:]] = m
    ids = [p["id"] for p in parts if p["id"] in by_id]
    return [by_id[i] for i in ids], ids


def run(project: Project, out, settings, log) -> dict:
    gate = Gate()
    outputs, summary = [], []
    walks = [m["id"] for m in project.clips("walk")]
    clip = settings["clip"] or walks[0]
    world = read_json(project.work / "02-cameras" / clip / "world.json")
    parts_dir = project.work / "04-parts" / clip
    qa: dict = dict(clip=clip, checks=[], parts=[], heldout=[])

    # ---- CHECK lengths (stage 2 measured them)
    checks = world.get("checks") or []
    if not checks:
        gate.unproven("check lengths", "no held-out check length in capture.json: nothing independent confirms the "
                                       "scale")
    for c in checks:
        qa["checks"].append(c)
        text = (f"{c['measured_m'] * 100:.2f} cm measured for {c['true_m'] * 100:.2f} cm: off by "
                f"{c['error_m'] * 1000:+.1f} mm ({100 * c['error_m'] / c['true_m']:+.2f}%), allowed ±"
                f"{c['allowed_m'] * 1000:.1f} mm")
        (gate.passed if abs(c["error_m"]) <= c["allowed_m"] else gate.failed)(f"check {c['id']}", text)

    # ---- PART checks
    dims = read_json(parts_dir / "parts.json").get("dimensions", {}) if (parts_dir / "parts.json").exists() else {}
    pcs = project.config.get("part_checks") or []
    if not pcs:
        gate.unproven("part checks", "no part measured on the machine in capture.json (part_checks)")
    for pcx in pcs:
        d = dims.get(pcx["dimension"])
        if d is None:
            gate.unproven(f"part {pcx['id']}", f"the build declares no dimension {pcx['dimension']!r} "
                                               f"(Model.dimension); it has {sorted(dims)}")
            continue
        err = d["value_m"] - pcx["length_m"]
        allowed = max(2 * pcx["sigma_m"], settings["part_rel_tol"] * pcx["length_m"])
        qa["parts"].append(dict(id=pcx["id"], dimension=pcx["dimension"], true_m=pcx["length_m"],
                                model_m=d["value_m"], error_m=round(err, 5), allowed_m=round(allowed, 5),
                                how=d["how"], source=pcx["source"]))
        text = (f"the model's {pcx['dimension']} is {d['value_m'] * 100:.2f} cm, measured {pcx['length_m'] * 100:.2f}"
                f" cm on the machine: off by {err * 1000:+.1f} mm ({100 * err / pcx['length_m']:+.2f}%), allowed ±"
                f"{allowed * 1000:.1f} mm")
        (gate.passed if abs(err) <= allowed else gate.failed)(f"part {pcx['id']}", text)

    # ---- held-out photos
    held = project.photos("heldout")
    if not held:
        gate.unproven("held-out photos", "none in capture.json (photos with role \"heldout\")")
    if held:
        rec = pc.Reconstruction(str(project.work / "02-cameras" / clip / "sparse"))
        index = PointIndex.build(rec, project.work / "02-cameras" / clip / "solve" / "database.db")
        walk_cam = rec.cameras[next(iter(rec.images.values())).camera_id]
        meshes, ids_order = load_meshes(parts_dir) if (parts_dir / "scene.glb").exists() else ([], [])
        for item in held:
            path = project.media_path(item)
            photo = load_photo(path)
            h0, w0 = photo.shape[:2]
            s = min(1.0, settings["photo_max_size"] / max(h0, w0))
            if s < 1:
                photo = cv2.resize(photo, (int(round(w0 * s)), int(round(h0 * s))), interpolation=cv2.INTER_AREA)
            h, w = photo.shape[:2]
            f35 = item.get("focal_35mm") or focal_35mm(path)   # capture.json first: stripping removes the EXIF
            # a 35 mm-equivalent focal as phones record it (EXIF) is by the diagonal: 43.27 mm on full frame
            f = f35 / 43.27 * np.hypot(w, h) if f35 else walk_cam.params[0] * max(w, h) / max(walk_cam.width,
                                                                                          walk_cam.height)
            cam = pc.Camera(model="SIMPLE_RADIAL", width=w, height=h, params=[f, w / 2, h / 2, 0.0])
            r = register(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), index, cam, min_inliers=settings["min_inliers"],
                         refine_focal=True)
            rec_h = dict(id=item["id"], file=Path(item["file"]).name, size=[w, h], focal_35mm_exif=f35,
                         registered=r.ok, matches=r.matches, inliers=r.inliers,
                         error_px=None if not r.ok else round(r.error_px, 3), why=r.why)
            name = f"held-out {item['id']}"
            if not r.ok or r.error_px > settings["max_error_px"]:
                why = r.why or f"reprojection {r.error_px:.2f} px"
                gate.unproven(name, f"didn't register into {clip}'s solve ({why}; {r.matches} matches): the model "
                                    "can't be drawn from its camera")
                qa["heldout"].append(rec_h)
                continue
            R = r.cam_from_world.rotation.matrix()
            view = geo.View(name=item["id"], camera=r.camera, R=R, t=np.asarray(r.cam_from_world.translation))
            f_px = float(r.camera.params[0])
            rec_h.update(focal_px=round(f_px, 1), focal_35mm=round(f_px * 43.27 / float(np.hypot(w, h)), 2),
                         center_m=[round(float(x), 4) for x in r.center])
            ids, _ = part_ids(view, meshes, (w, h))
            sc = outline_score(ids, photo, settings["edge_within_px"], settings["control_shift_px"])
            sc.pop("edges", None)
            sil = sc.pop("silhouette", None)
            rec_h["outline"] = sc
            qa["heldout"].append(rec_h)
            a, b = photo.copy(), drawing(photo, ids, sil)
            _label(a, f"{item['id']}: the photo (held out)")
            _label(b, "the model from the camera solved for it (outline orange)")
            cv2.imwrite(str(out / f"heldout-{item['id']}.jpg"), np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 88])
            outputs.append(f"heldout-{item['id']}.jpg")
            if not sc["ok"]:
                gate.unproven(name, "the model is barely in this photo's view")
                continue
            text = (f"registered ({r.inliers} inliers, {r.error_px:.2f} px, lens {rec_h['focal_35mm']} mm-equiv"
                    + (f", EXIF {f35:g}" if f35 else "") + f"); the model's silhouette sits a median {sc['median_px']} px "
                    f"from photo edges running its way, {100 * sc['within']:.0f}% within {settings['edge_within_px']:g} px "
                    f"(moved {settings['control_shift_px']} px: {sc['control_median_px']} px, "
                    f"{100 * sc['control_within']:.0f}%)")
            good = (sc["median_px"] <= settings["max_outline_median_px"]
                    and sc["median_px"] + settings["control_margin_px"] <= sc["control_median_px"])
            (gate.passed if good else gate.failed)(name, text)

    write_json(out / "qa.json", qa)
    outputs.append("qa.json")
    write_text(out / "report.md", _report(qa, gate, outputs))
    outputs.append("report.md")
    summary.append(f"{clip}: {len(qa['checks'])} check lengths, {len(qa['parts'])} part checks, "
                   f"{sum(h['registered'] for h in qa['heldout'])}/{len(qa['heldout'])} held-out photos registered")
    return dict(gate=gate, outputs=outputs, summary=summary)


def _report(qa, gate, outputs) -> str:
    lines = ["# Stage 9 · QA", "", "```", *gate.lines(), "```", "", "## The numbers, for anyone quoting them", ""]
    for c in qa["checks"]:
        lines.append(f"- CHECK {c['id']}: {c['measured_m'] * 100:.2f} cm measured, {c['true_m'] * 100:.2f} cm on the "
                     f"tape: {c['error_m'] * 1000:+.1f} mm.")
    for p in qa["parts"]:
        lines.append(f"- PART {p['id']}: the model {p['model_m'] * 100:.2f} cm, the machine {p['true_m'] * 100:.2f} "
                     f"cm: {p['error_m'] * 1000:+.1f} mm ({p['how']}).")
    for h in qa["heldout"]:
        if h.get("outline"):
            o = h["outline"]
            lines.append(f"- Held-out photo {h['id']}: the model's outline a median {o['median_px']} px from the "
                         f"photo's edges ({100 * o['within']:.0f}% within 3 px; moved 8 px as a control: "
                         f"{o['control_median_px']} px).")
        else:
            lines.append(f"- Held-out photo {h['id']}: not registered ({h['why']}).")
    lines.append("")
    for o in outputs:
        if o.endswith(".jpg"):
            lines.append(f"![{o}]({o})")
    return "\n".join(lines) + "\n"
