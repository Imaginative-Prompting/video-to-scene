"""Stage 8: self-contained three.js viewer app packaged into work/08-app/<id>/.

Copies the vendored three.js studio viewer, the deterministic XPBD engine (`sim/src/`),
`scene.glb`, `parts.json`, `mechanism.json`, and optional `camera_path.json` / `points.ply`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import trimesh

from v2s.gate import Gate
from v2s.project import Project, read_json, write_json, write_text

SETTINGS = dict(
    default_duration_s=10.0,
    include_points=False,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
VIEWER_SRC = REPO_ROOT / "viewer"
SIM_SRC = REPO_ROOT / "sim" / "src"


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def package_app(
    app_dir: str | Path,
    *,
    scene_glb: str | Path | None = None,
    parts_json: str | Path | None = None,
    mechanism_json: str | Path | None = None,
    camera_path_json: str | Path | None = None,
    sequence_json: str | Path | None = None,
    points_ply: str | Path | None = None,
    title: str | None = None,
) -> dict:
    """Package a self-contained static viewer bundle into `app_dir`.

    Returns a dictionary describing copied files and structural gate checks.
    """
    out = Path(app_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Copy viewer static files (index.html, style.css, app.js, cameraPath.js, vendor/three/)
    for item in VIEWER_SRC.iterdir():
        dst = out / item.name
        if item.is_dir():
            _copy_tree(item, dst)
        else:
            shutil.copy2(item, dst)

    # Copy deterministic XPBD engine (sim/src/) so tracks & live physics run identically in-browser
    sim_dst = out / "sim" / "src"
    sim_dst.parent.mkdir(parents=True, exist_ok=True)
    _copy_tree(SIM_SRC, sim_dst)

    copied = ["index.html", "style.css", "app.js", "cameraPath.js", "sequence.js", "vendor/three", "sim/src"]

    if scene_glb and Path(scene_glb).is_file():
        shutil.copy2(scene_glb, out / "scene.glb")
        copied.append("scene.glb")
    if parts_json and Path(parts_json).is_file():
        shutil.copy2(parts_json, out / "parts.json")
        copied.append("parts.json")
    if mechanism_json and Path(mechanism_json).is_file():
        shutil.copy2(mechanism_json, out / "mechanism.json")
        copied.append("mechanism.json")
    if camera_path_json and Path(camera_path_json).is_file():
        shutil.copy2(camera_path_json, out / "camera_path.json")
        copied.append("camera_path.json")
    if sequence_json and Path(sequence_json).is_file():
        shutil.copy2(sequence_json, out / "sequence.json")
        copied.append("sequence.json")
    if points_ply and Path(points_ply).is_file():
        shutil.copy2(points_ply, out / "points.ply")
        copied.append("points.ply")

    # Structural check: every part in parts.json exists as `part:<id>` in scene.glb
    parts_in_json: list[str] = []
    parts_in_glb: list[str] = []
    missing_parts: list[str] = []

    if (out / "parts.json").is_file():
        pdoc = read_json(out / "parts.json")
        parts_in_json = [p["id"] for p in pdoc.get("parts", [])]
    if (out / "scene.glb").is_file():
        sc = trimesh.load(out / "scene.glb")
        if isinstance(sc, trimesh.Scene):
            parts_in_glb = sorted(n[5:] for n in sc.graph.nodes if isinstance(n, str) and n.startswith("part:"))
        glb_set = set(parts_in_glb)
        missing_parts = [pid for pid in parts_in_json if pid not in glb_set]

    manifest = {
        "title": title or (read_json(out / "parts.json").get("title") if (out / "parts.json").is_file() else out.name),
        "files": copied,
        "parts_in_json": len(parts_in_json),
        "parts_in_glb": len(parts_in_glb),
        "missing_parts": missing_parts,
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def _find_stage4_assets(project: Project) -> tuple[Path | None, Path | None, Path | None]:
    """Locate (scene.glb, parts.json, mechanism.json) produced by stages 4 and 6."""
    s4 = project.work / "04-parts"
    s6 = project.work / "06-mechanism"

    glb = None
    parts = None
    if (s4 / "scene.glb").is_file():
        glb = s4 / "scene.glb"
        parts = s4 / "parts.json" if (s4 / "parts.json").is_file() else None
    elif s4.is_dir():
        for sub in sorted(s4.iterdir()):
            if sub.is_dir() and (sub / "scene.glb").is_file():
                glb = sub / "scene.glb"
                parts = sub / "parts.json" if (sub / "parts.json").is_file() else None
                break

    mech = None
    if (s6 / "mechanism.json").is_file():
        mech = s6 / "mechanism.json"
    elif glb is not None and (glb.parent / "mechanism.json").is_file():
        mech = glb.parent / "mechanism.json"

    return glb, parts, mech


def run(project: Project, out: Path, settings: dict, log=print) -> dict:
    gate = Gate()
    outputs: list[str] = []
    summary: list[str] = []

    glb, parts, mech = _find_stage4_assets(project)
    if glb is None and mech is None:
        gate.failed("inputs", "no scene.glb (stage 4) or mechanism.json (stage 6) found")
        return dict(gate=gate, outputs=outputs, summary=["missing stage 4/6 outputs"])

    cam_path = None
    for cand in (project.root / "camera_path.json", out / "camera_path.json"):
        if cand.is_file():
            cam_path = cand
            break

    seq_path = None
    for cand in (project.root / "sequence.json", out / "sequence.json"):
        if cand.is_file():
            seq_path = cand
            break

    points_ply = None
    if settings.get("include_points"):
        for cand in (project.work / "03-reconstruction" / "points.ply", project.work / "02-cameras" / "points.ply"):
            if cand.is_file():
                points_ply = cand
                break

    app_id = project.config.get("id", project.root.name)
    app_dir = out / app_id
    manifest = package_app(
        app_dir,
        scene_glb=glb,
        parts_json=parts,
        mechanism_json=mech,
        camera_path_json=cam_path,
        sequence_json=seq_path,
        points_ply=points_ply,
        title=project.config.get("title", app_id),
    )

    outputs.append(f"{app_id}/index.html")
    outputs.append(f"{app_id}/manifest.json")
    if (app_dir / "scene.glb").is_file():
        outputs.append(f"{app_id}/scene.glb")

    if manifest["missing_parts"]:
        gate.failed("parts in scene.glb", f"missing {len(manifest['missing_parts'])} parts: {manifest['missing_parts'][:5]}")
    elif manifest["parts_in_json"] > 0:
        gate.passed("parts in scene.glb", f"all {manifest['parts_in_json']} parts in parts.json present in scene.glb")
    else:
        gate.passed("scene packaged", f"packaged into {app_id}/")

    # Check if a deterministic capture already ran alongside this build
    cap_meta = app_dir / "capture.json"
    if cap_meta.is_file():
        cm = read_json(cap_meta)
        if cm.get("ok"):
            gate.passed(
                "browser check",
                f"0 console errors, {cm.get('partsInScene', 0)}/{cm.get('partsInJson', 0)} parts, "
                f"deterministic={cm.get('determinismMatch')}",
            )
            mp4_name = cm.get("mp4")
            mp4_ok = bool(
                cm.get("frames", 0) >= 300
                and cm.get("mp4Bytes", 0) > 1000
                and mp4_name
                and (app_dir / str(mp4_name)).is_file()
            )
            if mp4_ok:
                gate.passed(
                    "10s capture",
                    f"{cm['width']}x{cm['height']} @ {cm['fps']} fps, {cm['frames']} frames ({mp4_name})",
                )
            else:
                gate.unproven(
                    "10s capture",
                    "check-only or short capture found; run full 10 s 30 fps capture.mjs through gpu.py",
                )
        else:
            gate.failed("browser capture", f"capture.json reported failure: {cm.get('error', 'see capture.json')}")
    else:
        gate.unproven(
            "browser capture",
            "run capture.mjs through quiet-browser & gpu.py to verify console errors, determinism, and 10 s 30 fps mp4",
        )

    summary.append(f"app packaged at {app_dir} (serve with: v2s serve {project.root})")
    report = "\n".join([
        "# Stage 8 · app",
        "",
        "```",
        *gate.lines(),
        "```",
        "",
        f"- App directory: `{app_id}/`",
        f"- Parts in `parts.json`: {manifest['parts_in_json']} (in `scene.glb`: {manifest['parts_in_glb']})",
        f"- Serve locally: `v2s serve {project.root.name} --port 7441` (binds 127.0.0.1 only)",
        "",
    ])
    write_text(out / "report.md", report)
    outputs.append("report.md")
    return dict(gate=gate, outputs=outputs, summary=summary)
