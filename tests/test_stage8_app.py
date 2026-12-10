"""Tests for stage 8 three.js studio viewer, packager, localhost server, and camera paths."""
from __future__ import annotations

import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from v2s.project import Project
from v2s.parts.plies import PlyStack
from v2s.stages.s08_app import server as s08_server
from v2s.stages.s08_app import stage as s08_stage


def _build_tiny_ply_stack(out_dir: Path) -> dict:
    stack = PlyStack("Mini Lock", normal=(0, 0, 1))
    stack.add_joint("slide_a", "prismatic", [0.02, 0.02, 0.004], [0, -1, 0], limits=(0.0, 0.015))
    plate = np.array([[0, 0], [0.04, 0], [0.04, 0.04], [0, 0.04]], dtype=float)
    slot = np.array([[0.01, 0.015], [0.01, 0.025], [0.03, 0.025], [0.03, 0.015]], dtype=float)
    stack.add_ply("back", "Back plate", thickness=0.003, regions=[(plate, [])], color=(40, 42, 46))
    stack.add_ply(
        "slider", "Slider", thickness=0.003, gap_before=0.0005,
        regions=[(plate, [slot])], color=(225, 208, 176), joint="slide_a",
    )
    stack.add_ply(
        "front", "Front frame", thickness=0.003, gap_before=0.0005,
        regions=[(plate, [slot])], color=(160, 52, 44),
    )
    return stack.export(out_dir, explode_spacing=0.018)


def test_package_app_copies_vendored_three_and_sim_and_verifies_parts(tmp_path):
    parts_dir = tmp_path / "s4"
    _build_tiny_ply_stack(parts_dir)

    app_dir = tmp_path / "app"
    manifest = s08_stage.package_app(
        app_dir,
        scene_glb=parts_dir / "scene.glb",
        parts_json=parts_dir / "parts.json",
        mechanism_json=parts_dir / "mechanism.json",
        title="Mini Lock Viewer",
    )

    assert manifest["parts_in_json"] == 3
    assert manifest["parts_in_glb"] == 3
    assert manifest["missing_parts"] == []
    assert (app_dir / "index.html").is_file()
    assert (app_dir / "app.js").is_file()
    assert (app_dir / "cameraPath.js").is_file()
    assert (app_dir / "vendor" / "three" / "three.module.js").is_file()
    assert (app_dir / "vendor" / "three" / "jsm" / "loaders" / "GLTFLoader.js").is_file()
    assert (app_dir / "vendor" / "three" / "jsm" / "controls" / "OrbitControls.js").is_file()
    assert (app_dir / "vendor" / "three" / "jsm" / "environments" / "RoomEnvironment.js").is_file()
    assert (app_dir / "sim" / "src" / "world.js").is_file()
    assert (app_dir / "sim" / "src" / "tracks.js").is_file()
    assert (app_dir / "manifest.json").is_file()

    # Zero external runtime fetches in HTML or JS
    html = (app_dir / "index.html").read_text(encoding="utf-8")
    app_js = (app_dir / "app.js").read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "http://" not in app_js and "https://" not in app_js

    # Negative control: missing part in scene.glb MUST be caught
    bad_parts = json.loads((parts_dir / "parts.json").read_text(encoding="utf-8"))
    bad_parts["parts"].append({"id": "ghost_part", "name": "Ghost"})
    bad_parts_path = tmp_path / "bad_parts.json"
    bad_parts_path.write_text(json.dumps(bad_parts), encoding="utf-8")
    bad_manifest = s08_stage.package_app(
        tmp_path / "bad_app",
        scene_glb=parts_dir / "scene.glb",
        parts_json=bad_parts_path,
    )
    assert bad_manifest["missing_parts"] == ["ghost_part"]


def test_localhost_server_binds_loopback_and_serves_mime_types(tmp_path):
    parts_dir = tmp_path / "s4"
    _build_tiny_ply_stack(parts_dir)
    app_dir = tmp_path / "app"
    s08_stage.package_app(
        app_dir,
        scene_glb=parts_dir / "scene.glb",
        parts_json=parts_dir / "parts.json",
        mechanism_json=parts_dir / "mechanism.json",
    )

    httpd = s08_server.serve_directory(app_dir, port=0, quiet=True)
    host, port = httpd.server_address
    assert host == "127.0.0.1"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        checks = [
            ("/", "text/html"),
            ("/app.js", "application/javascript"),
            ("/vendor/three/three.module.js", "application/javascript"),
            ("/sim/src/tracks.js", "application/javascript"),
            ("/manifest.json", "application/json"),
            ("/scene.glb", "model/gltf-binary"),
        ]
        for path, expected_mime in checks:
            with urllib.request.urlopen(base + path, timeout=5) as resp:
                assert resp.status == 200
                ctype = resp.headers.get("Content-Type", "")
                assert expected_mime in ctype, f"{path}: got {ctype!r}, expected {expected_mime!r}"
                assert len(resp.read()) > 0

        # Unknown path returns 404
        try:
            urllib.request.urlopen(base + "/nonexistent.bin", timeout=5)
            raise AssertionError("Expected 404 for nonexistent file")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_camera_path_js_evaluation():
    repo_root = Path(__file__).resolve().parents[1]
    cam_js = (repo_root / "viewer" / "cameraPath.js").as_uri()
    script = f"""
import {{ evaluateCameraPath, buildDefaultCameraPath }} from {json.dumps(cam_js)};

const path = {{
  interpolation: "smoothstep",
  keyframes: [
    {{ t: 0, pos: [0, 1, 2], target: [0, 0, 0], fov: 35 }},
    {{ t: 2, pos: [2, 1, 0], target: [0, 0.5, 0], fov: 45 }},
  ],
}};

const p0 = evaluateCameraPath(path, -1);
const pMid = evaluateCameraPath(path, 1);
const pEnd = evaluateCameraPath(path, 5);
if (p0.pos[0] !== 0 || p0.fov !== 35) throw new Error("clamp start failed");
if (Math.abs(pMid.pos[0] - 1) > 1e-9 || Math.abs(pMid.fov - 40) > 1e-9) throw new Error("midpoint failed");
if (pEnd.pos[0] !== 2 || pEnd.fov !== 45) throw new Error("clamp end failed");

const cr = evaluateCameraPath({{ ...path, interpolation: "catmullrom" }}, 1);
if (!Number.isFinite(cr.pos[0]) || !Number.isFinite(cr.target[1])) throw new Error("catmullrom NaN");

const defPath = buildDefaultCameraPath([0, 0.1, 0], 0.25, 10);
if (defPath.keyframes.length < 3) throw new Error("default path too short");
const d0 = evaluateCameraPath(defPath, 0);
const d1 = evaluateCameraPath(defPath, 10);
if (Math.hypot(d0.pos[0] - d1.pos[0], d0.pos[2] - d1.pos[2]) < 1e-3) {{
  throw new Error("default camera path did not orbit");
}}
console.log("OK");
"""
    res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_stage8_run_on_synthetic_project(tmp_path):
    proj_root = tmp_path / "mini_proj"
    proj_root.mkdir()
    clip = proj_root / "clip.mp4"
    clip.write_bytes(b"")
    (proj_root / "capture.json").write_text(
        json.dumps({
            "version": 1,
            "id": "mini-lock",
            "title": "Mini Lock",
            "media": [{"id": "walk", "kind": "clip", "role": "walk", "file": "clip.mp4"}],
        }),
        encoding="utf-8",
    )
    s4_dir = proj_root / "work" / "04-parts" / "lock"
    _build_tiny_ply_stack(s4_dir)

    project = Project(proj_root)
    out = project.work / "08-app"
    out.mkdir(parents=True)

    # First run without browser capture -> parts check passes, overall verdict is UNPROVEN
    res1 = s08_stage.run(project, out, dict(s08_stage.SETTINGS), log=lambda *_: None)
    assert res1["gate"].verdict == "UNPROVEN"
    assert (out / "mini-lock" / "index.html").is_file()
    assert (out / "report.md").is_file()
    assert s08_server.resolve_app_dir(proj_root) == (out / "mini-lock").resolve()

    # Check-only capture (0 frames) -> browser check passes, 10s capture stays UNPROVEN
    app_dir = out / "mini-lock"
    (app_dir / "capture.json").write_text(
        json.dumps({
            "ok": True, "width": 3840, "height": 2160, "fps": 30, "duration": 10,
            "frames": 0, "partsInJson": 3, "partsInScene": 3, "missingParts": [],
            "consoleErrors": [], "determinismMatch": True, "mp4": None, "mp4Bytes": 0,
        }),
        encoding="utf-8",
    )
    res2 = s08_stage.run(project, out, dict(s08_stage.SETTINGS), log=lambda *_: None)
    assert res2["gate"].verdict == "UNPROVEN"

    # Full 10s 30fps capture (300 frames + mp4) -> PASS
    (app_dir / "capture.mp4").write_bytes(b"\x00" * 2048)
    (app_dir / "capture.json").write_text(
        json.dumps({
            "ok": True, "width": 3840, "height": 2160, "fps": 30, "duration": 10,
            "frames": 300, "partsInJson": 3, "partsInScene": 3, "missingParts": [],
            "consoleErrors": [], "determinismMatch": True, "mp4": "capture.mp4", "mp4Bytes": 2048,
        }),
        encoding="utf-8",
    )
    res3 = s08_stage.run(project, out, dict(s08_stage.SETTINGS), log=lambda *_: None)
    assert res3["gate"].verdict == "PASS"


def test_color_gate_ciede2000_reference_and_bar(tmp_path):
    """Verify exact CIEDE2000 against Sharma-Wu-Dalal (2005) reference pairs and enforce ΔE2000 <= 10 bar."""
    import cv2
    from v2s.stages.s08_app.color_gate import (
        DEFAULT_MAX_DE2000,
        delta_e_2000,
        delta_e_2000_lab,
        evaluate_color_gate,
    )

    assert DEFAULT_MAX_DE2000 == 10.0

    # Published Sharma, Wu, Dalal (2005) CIEDE2000 test pairs (exact to 4 decimal places)
    assert abs(delta_e_2000_lab((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485)) - 2.0425) < 1e-4
    assert abs(delta_e_2000_lab((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485)) - 2.8615) < 1e-4
    assert abs(delta_e_2000_lab((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485)) - 3.4412) < 1e-4
    assert abs(delta_e_2000_lab((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485)) - 1.0000) < 1e-4
    assert delta_e_2000((111, 28, 24), (111, 28, 24)) == 0.0
    # Dusty rose [168,102,98] vs deep maroon [111,28,24] MUST fail the <= 10 bar!
    assert delta_e_2000((168, 102, 98), (111, 28, 24)) > DEFAULT_MAX_DE2000

    # Synthetic render + ID pass test: good maroon passes, dusty rose fails!
    parts_path = tmp_path / "parts.json"
    parts_path.write_text(json.dumps({
        "parts": [
            {"id": "front", "name": "Front", "color": [111, 28, 24], "material": "painted_wood"},
            {"id": "birch", "name": "Birch", "color": [209, 180, 150], "material": "birch_ply"},
        ]
    }))
    id_img = np.zeros((40, 80, 3), dtype=np.uint8)
    id_img[:, :40] = (255, 0, 1)  # BGR -> R=1 (front), G=0, B=255 (lit)
    id_img[:, 40:] = (255, 0, 2)  # BGR -> R=2 (birch), G=0, B=255 (lit)
    id_path = tmp_path / "id.png"
    cv2.imwrite(str(id_path), id_img)

    # Passing render (within bar)
    ren_ok = np.zeros((40, 80, 3), dtype=np.uint8)
    ren_ok[:, :40] = (26, 30, 114)    # BGR for RGB (114, 30, 26)
    ren_ok[:, 40:] = (148, 178, 206)  # BGR for RGB (206, 178, 148)
    ok_path = tmp_path / "ok.png"
    cv2.imwrite(str(ok_path), ren_ok)
    rep_ok = evaluate_color_gate(ok_path, id_path, parts_path, ["front", "birch"])
    assert rep_ok["ok"] is True
    assert rep_ok["max_de2000_nonmetal"] <= DEFAULT_MAX_DE2000

    # Failing render (dusty rose front -> must fail!)
    ren_bad = ren_ok.copy()
    ren_bad[:, :40] = (98, 102, 168)  # BGR for RGB (168, 102, 98)
    bad_path = tmp_path / "bad.png"
    cv2.imwrite(str(bad_path), ren_bad)
    rep_bad = evaluate_color_gate(bad_path, id_path, parts_path, ["front", "birch"])
    assert rep_bad["ok"] is False
    assert rep_bad["failed_parts"] == ["front"]

