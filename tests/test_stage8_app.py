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
    """Verify CIEDE2000 + LCh hue bar (ΔE <= 10, ΔH <= 5 deg), 2 px erosion, shadow mask, and <500 px rule."""
    import cv2
    from v2s.stages.s08_app.color_gate import (
        DEFAULT_MAX_DE2000,
        DEFAULT_MAX_DH_DEG,
        DEFAULT_MIN_PIXELS,
        delta_e_2000,
        delta_e_2000_lab,
        delta_h_deg,
        evaluate_color_gate,
    )

    assert DEFAULT_MAX_DE2000 == 10.0
    assert DEFAULT_MAX_DH_DEG == 5.0
    assert DEFAULT_MIN_PIXELS == 500

    # Published Sharma, Wu, Dalal (2005) CIEDE2000 test pairs (exact to 4 decimal places)
    assert abs(delta_e_2000_lab((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485)) - 2.0425) < 1e-4
    assert abs(delta_e_2000_lab((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485)) - 2.8615) < 1e-4
    assert abs(delta_e_2000_lab((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485)) - 3.4412) < 1e-4
    assert abs(delta_e_2000_lab((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485)) - 1.0000) < 1e-4
    assert delta_e_2000((111, 28, 24), (111, 28, 24)) == 0.0
    # Dusty rose fails ΔE bar; orange-red [131,18,7] fails ΔH hue bar!
    assert delta_e_2000((168, 102, 98), (111, 28, 24)) > DEFAULT_MAX_DE2000
    assert delta_h_deg((131, 18, 7), (111, 28, 24)) > DEFAULT_MAX_DH_DEG

    parts_path = tmp_path / "parts.json"
    parts_path.write_text(json.dumps({
        "parts": [
            {"id": "front", "name": "Front", "color": [111, 28, 24], "material": "painted_wood"},
            {"id": "birch", "name": "Birch", "color": [209, 180, 150], "material": "birch_ply"},
            {"id": "tiny", "name": "Tiny", "color": [3, 103, 91], "material": "painted_wood"},
        ]
    }))
    # 60x140 image: front (60x60 -> >500 px after 2px erode), birch (60x60), tiny (12x12 -> <500 px)
    id_img = np.zeros((60, 140, 3), dtype=np.uint8)
    id_img[:, 0:60] = (200, 0, 1)    # BGR -> R=1 (front), G=0, B=200 (N·L = 0.78)
    id_img[:, 60:120] = (200, 0, 2)  # BGR -> R=2 (birch)
    id_img[0:12, 120:132] = (200, 0, 3)  # tiny part
    id_path = tmp_path / "id.png"
    cv2.imwrite(str(id_path), id_img)

    # Shadow mask: bottom half of birch in cast shadow (value 0), top half lit (value 230)
    sh_img = np.full((60, 140), 230, dtype=np.uint8)
    sh_img[30:60, 60:120] = 0
    sh_path = tmp_path / "shadow.png"
    cv2.imwrite(str(sh_path), sh_img)

    ren_ok = np.zeros((60, 140, 3), dtype=np.uint8)
    ren_ok[:, 0:60] = (25, 29, 113)        # true maroon RGB (113, 29, 25)
    ren_ok[0:30, 60:120] = (149, 179, 207) # lit birch RGB (207, 179, 149)
    ren_ok[30:60, 60:120] = (40, 50, 60)   # dark cast-shadow birch -> MUST be excluded by shadow_png!
    ren_ok[0:12, 120:132] = (100, 100, 100)  # tiny -> reported too_few_pixels, not fail
    ok_path = tmp_path / "ok.png"
    cv2.imwrite(str(ok_path), ren_ok)
    rep_ok = evaluate_color_gate(ok_path, id_path, parts_path, ["front", "birch", "tiny"], shadow_png=sh_path)
    assert rep_ok["ok"] is True
    assert rep_ok["max_de2000_nonmetal"] <= DEFAULT_MAX_DE2000
    assert rep_ok["max_dh_deg_nonmetal"] <= DEFAULT_MAX_DH_DEG
    assert "tiny" in rep_ok["too_few_parts"]

    # Orange-red front [131,18,7] MUST fail the ΔH <= 5.0° hue bar even when ΔE <= 10!
    ren_orange = ren_ok.copy()
    ren_orange[:, 0:60] = (7, 18, 131)  # BGR for RGB (131, 18, 7)
    orange_path = tmp_path / "orange.png"
    cv2.imwrite(str(orange_path), ren_orange)
    rep_orange = evaluate_color_gate(orange_path, id_path, parts_path, ["front", "birch", "tiny"], shadow_png=sh_path)
    assert rep_orange["ok"] is False
    assert rep_orange["failed_parts"] == ["front"]


def test_sequence_js_module_and_oneshot_builder(tmp_path):
    """Verify viewer/sequence.js evaluation, build_oneshot_sequence smoothness, and packaging."""
    from v2s.mechanism.tracks import build_oneshot_sequence

    seq = build_oneshot_sequence(
        center_gltf=[0.0, 0.01, 0.0],
        box_size_gltf=[0.09, 0.018, 0.11],
        duration=24.0,
        fps=30,
    )
    assert seq["id"] == "oneshot"
    assert seq["duration"] == 24.0
    assert len(seq["segments"]) == 5
    assert seq["segments"][0]["start"] == 0.0
    assert seq["segments"][-1]["end"] == 24.0
    assert seq["camera"]["interpolation"] == "catmullrom"
    assert len(seq["camera"]["keyframes"]) >= 17

    # Package with sequence.json and verify manifest includes sequence.json & sequence.js
    s4_dir = tmp_path / "s4"
    _build_tiny_ply_stack(s4_dir)
    seq_path = tmp_path / "sequence.json"
    seq_path.write_text(json.dumps(seq), encoding="utf-8")
    app_dir = tmp_path / "app"
    manifest = s08_stage.package_app(
        app_dir,
        scene_glb=s4_dir / "scene.glb",
        parts_json=s4_dir / "parts.json",
        mechanism_json=s4_dir / "mechanism.json",
        sequence_json=seq_path,
    )
    assert "sequence.json" in manifest["files"]
    assert "sequence.js" in manifest["files"]
    assert (app_dir / "sequence.json").is_file()
    assert (app_dir / "sequence.js").is_file()

    # Exercise viewer/sequence.js in Node ESM: segment mapping, reverse, ease, continuous camera velocity
    seq_js = (s08_stage.VIEWER_SRC / "sequence.js").resolve().as_uri()
    script = f"""
import {{ evaluateSequence, sequenceDuration }} from {json.dumps(seq_js)};
const seq = {json.dumps(seq)};
if (Math.abs(sequenceDuration(seq) - 24.0) > 1e-6) throw new Error("bad duration");

const durs = {{ explode: 6.0, solve: 8.0, release: 3.0, reverse_to_locked: 4.0 }};
const getDur = (id) => durs[id] ?? 0;

// Beat 1: locked (track null)
const e1 = evaluateSequence(seq, getDur, 1.5);
if (e1.trackId !== null || e1.segmentIndex !== 0) throw new Error("beat 1 mismatch");

// Beat 2: explode (linear, t=6.0 -> localTime=3.0)
const e2 = evaluateSequence(seq, getDur, 6.0);
if (e2.trackId !== "explode" || Math.abs(e2.localTime - 3.0) > 1e-6) throw new Error("beat 2 mismatch");

// Beat 3: solve (smoothstep, midpoint t=13.0 -> localTime=4.0)
const e3 = evaluateSequence(seq, getDur, 13.0);
if (e3.trackId !== "solve" || Math.abs(e3.localTime - 4.0) > 1e-6) throw new Error("beat 3 mismatch");

// Beat 4: release
const e4 = evaluateSequence(seq, getDur, 18.5);
if (e4.trackId !== "release" || Math.abs(e4.localTime - 1.5) > 1e-6) throw new Error("beat 4 mismatch");

// Beat 5: reverse_to_locked
const e5 = evaluateSequence(seq, getDur, 22.0);
if (e5.trackId !== "reverse_to_locked" || Math.abs(e5.localTime - 2.0) > 1e-6) throw new Error("beat 5 mismatch");

// Reverse flag in segment reverses localTime cleanly
const revSeq = {{
  id: "rev_test",
  duration: 4.0,
  segments: [{{ start: 0, end: 4, track: "solve", reverse: true, ease: "linear" }}],
}};
const er = evaluateSequence(revSeq, getDur, 1.0);
if (Math.abs(er.localTime - 6.0) > 1e-6) throw new Error("reverse localTime mismatch: " + er.localTime);

// Continuous camera check at 30 fps: no cuts (step jumps) and smooth velocity
let prev = evaluateSequence(seq, getDur, 0).camera;
let maxStep = 0;
for (let f = 1; f <= 720; f++) {{
  const cur = evaluateSequence(seq, getDur, f / 30).camera;
  const step = Math.hypot(cur.pos[0] - prev.pos[0], cur.pos[1] - prev.pos[1], cur.pos[2] - prev.pos[2]);
  if (step > maxStep) maxStep = step;
  prev = cur;
}}
if (!(maxStep > 1e-4 && maxStep < 0.02)) {{
  throw new Error("camera step out of smooth range: " + maxStep);
}}
console.log("OK");
"""
    res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_nested_joint_parent_in_ply_stack_glb(tmp_path):
    """Verify PlyStack / Model exports nested joint:<child> parented under joint:<parent> in scene.glb."""
    import trimesh

    plate = np.array([[-0.04, -0.04], [0.04, -0.04], [0.04, 0.04], [-0.04, 0.04]], dtype=float)
    arm = np.array([[-0.015, -0.008], [0.015, -0.008], [0.015, 0.008], [-0.015, 0.008]], dtype=float)
    stack = PlyStack("Nested", normal=(0, 0, 1))
    stack.add_joint("slide", "prismatic", [0.0, 0.0, 0.0055], [0.0, 1.0, 0.0], limits=(0.0, 0.02))
    stack.add_joint("swing", "revolute", [0.01, 0.01, 0.0095], [0.0, 0.0, 1.0], limits=(0.0, 1.2), parent="slide")
    stack.add_ply("base", "Base", thickness=0.003, regions=[(plate, [])])
    stack.add_ply("slider", "Slider", thickness=0.003, gap_before=0.001, regions=[(plate * 0.5, [])], joint="slide")
    stack.add_ply("arm", "Arm", thickness=0.003, gap_before=0.001, regions=[(arm, [])], joint="swing")

    stack.to_model().export(tmp_path)
    sc = trimesh.load(tmp_path / "scene.glb")
    assert isinstance(sc, trimesh.Scene)
    assert sc.graph.transforms.parents.get("joint:swing") == "joint:slide"
    assert sc.graph.transforms.parents.get("part:arm") == "joint:swing"
    assert sc.graph.transforms.parents.get("part:slider") == "joint:slide"


