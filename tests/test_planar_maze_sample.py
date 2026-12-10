"""Tests for the public synthetic 3x5 planar-maze sample (`samples/planar-maze-synthetic/`).

Regenerates all sample outputs once into a temporary directory (module-scoped fixture),
proves byte-identical determinism against the committed `sample.json` SHA-256 checksums,
and verifies raster state-space search, watertight GLB + Stage-8 packaging, and the Node
sequence test against those freshly generated files.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import trimesh

from v2s.stages.s08_app.stage import package_app

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "samples" / "planar-maze-synthetic"


def _load_generator():
    spec = importlib.util.spec_from_file_location("planar_maze_gen", SAMPLE_DIR / "generate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def generated_sample(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """Generate the entire synthetic sample once into a clean tmp directory."""
    out_dir = tmp_path_factory.mktemp("planar_maze_synthetic")
    gen = _load_generator()
    doc = gen.generate_sample(out_dir)
    return out_dir, doc


def test_regenerated_files_match_sample_json_sha256s(generated_sample: tuple[Path, dict]):
    out_dir, doc = generated_sample
    committed = json.loads((SAMPLE_DIR / "sample.json").read_text())

    assert committed["id"] == "planar-maze-synthetic"
    assert committed["license_assets"] == "CC-BY-4.0"
    assert committed["license_code"] == "MIT"
    assert committed["grid"] == {"rows": 5, "cols": 3, "pitch_mm": 10.0, "channel_width_mm": 5.0}
    assert committed["solve"]["moves"] == 12
    assert committed["solve"]["reachable_states"] == 68
    assert committed["all_watertight"] is True
    assert committed["explode_no_intersection"] is True
    assert doc["solve"] == committed["solve"]

    for entry in committed["files"]:
        p = out_dir / entry["file"]
        assert p.is_file(), f"Missing regenerated file: {entry['file']}"
        assert p.stat().st_size == entry["bytes"], f"Byte-size mismatch for {entry['file']}"
        assert _sha256(p) == entry["sha256"], f"SHA-256 mismatch for {entry['file']}"

    for entry in committed["media"]:
        p = out_dir / entry["file"]
        assert p.is_file(), f"Missing regenerated media: {entry['file']}"
        assert _sha256(p) == entry["sha256"]


def test_raster_state_space_search_solves_in_exact_12_moves(generated_sample: tuple[Path, dict]):
    out_dir, _ = generated_sample
    gen = _load_generator()
    gl = json.loads((out_dir / "maps" / "maze_left_grid.json").read_text())
    gr = json.loads((out_dir / "maps" / "maze_right_grid.json").read_text())

    mech = gen.build_search_mechanism(
        out_dir / "maps" / "maze_left_labels.png",
        gl["raster"],
        out_dir / "maps" / "maze_right_labels.png",
        gr["raster"],
    )
    res = gen.solve_synthetic_maze(mech)
    assert res["found"] is True
    assert res["moves"] == gen.EXPECTED_MOVES == 12
    assert res["reachable_states"] == gen.EXPECTED_REACHABLE == 68
    assert res["start_grid"] == [2, 2, 0, 0]
    assert res["goal_grid"] == [0, 0, 2, 2]
    assert res["path_grid"][0] == [2, 2, 0, 0]
    assert res["path_grid"][-1] == [0, 0, 2, 2]

    saved = json.loads((out_dir / "model" / "search_result.json").read_text())
    assert saved["moves"] == res["moves"]
    assert saved["path_grid"] == res["path_grid"]


def test_glb_parts_and_stage8_viewer_packaging(generated_sample: tuple[Path, dict], tmp_path: Path):
    out_dir, _ = generated_sample
    model_dir = out_dir / "model"
    parts_doc = json.loads((model_dir / "parts.json").read_text())
    mech_doc = json.loads((model_dir / "mechanism.json").read_text())
    seq_doc = json.loads((model_dir / "sequence.json").read_text())

    assert len(parts_doc["parts"]) == 13
    track_ids = {tr["id"] for tr in mech_doc["tracks"]}
    assert {"explode", "solve", "release", "reverse_to_locked"}.issubset(track_ids)
    assert seq_doc["id"] == "oneshot"
    assert seq_doc["camera"]["loop"] is True

    # Verify every regenerated GLB mesh is watertight
    scene = trimesh.load(str(model_dir / "scene.glb"))
    assert isinstance(scene, trimesh.Scene)
    assert len(scene.geometry) >= 13
    for name, geom in scene.geometry.items():
        assert geom.is_watertight, f"Mesh {name} is not watertight"

    # Package Stage-8 viewer cleanly and confirm zero missing parts
    app_dir = tmp_path / "app"
    manifest = package_app(
        app_dir,
        scene_glb=model_dir / "scene.glb",
        parts_json=model_dir / "parts.json",
        mechanism_json=model_dir / "mechanism.json",
        sequence_json=model_dir / "sequence.json",
        title="Synthetic 3x5 Twin-Slider Planar Maze",
    )
    assert manifest["parts_in_json"] == 13
    assert manifest["parts_in_glb"] == 13
    assert manifest["missing_parts"] == []


def test_node_sequence_suite_on_regenerated_model(generated_sample: tuple[Path, dict]):
    if not shutil.which("node"):
        pytest.skip("node not available")
    out_dir, _ = generated_sample
    env = dict(os.environ)
    env["PLANAR_MAZE_MODEL_DIR"] = str(out_dir / "model")
    proc = subprocess.run(
        ["node", "--test", str(REPO_ROOT / "sim" / "test" / "planarMazeSample.test.js")],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Node sequence test failed:\n{proc.stdout}\n{proc.stderr}"
