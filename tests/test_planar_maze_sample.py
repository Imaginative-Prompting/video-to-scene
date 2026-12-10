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

import cv2
import numpy as np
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


def test_raster_channel_and_wall_run_lengths_exact_no_inflation(generated_sample: tuple[Path, dict]):
    """Verify pixel-centre rasterization has zero boundary inflation: every 5.0 mm channel is
    exact 25 px (0.2 mm/px) and every 5.0 mm wall is exact 25 px in both X and Y."""
    out_dir, _ = generated_sample

    def _runs(arr: np.ndarray) -> list[tuple[int, int]]:
        chg = np.where(np.diff(arr) != 0)[0] + 1
        starts = np.concatenate([[0], chg])
        ends = np.concatenate([chg, [len(arr)]])
        return [(int(arr[s]), int(e - s)) for s, e in zip(starts, ends)]

    def _run_len_at(arr: np.ndarray, idx: int) -> tuple[int, int]:
        val = int(arr[idx])
        lo = idx
        while lo > 0 and int(arr[lo - 1]) == val:
            lo -= 1
        hi = idx
        while hi + 1 < len(arr) and int(arr[hi + 1]) == val:
            hi += 1
        return val, hi - lo + 1

    for side in ("left", "right"):
        g = json.loads((out_dir / "maps" / f"maze_{side}_grid.json").read_text())
        lbl = cv2.imread(str(out_dir / "maps" / f"maze_{side}_labels.png"), cv2.IMREAD_GRAYSCALE)
        assert lbl is not None
        rm = g["raster"]
        ox, oy = float(rm["origin_mm"][0]), float(rm["origin_mm"][1])
        px = float(rm["pixel_size_mm"])
        h, w = lbl.shape
        y_max = oy + h * px
        geom = g["geometry"]
        n_rows, n_cols = int(geom["n_rows"]), int(geom["n_cols"])
        gx0, gy0 = float(geom["origin_x_mm"]), float(geom["origin_y_mm"])
        pitch_x, pitch_y = float(geom["pitch_x_mm"]), float(geom["pitch_y_mm"])

        def col_px(x_mm: float) -> int:
            return int(round((x_mm - ox) / px - 0.5))

        def row_px(y_mm: float) -> int:
            return int(round((y_max - y_mm) / px - 0.5))

        # 1. Horizontal slices through all 5 cell rows: every wall run == 25 px; channel runs in {25, 75, 125}
        for r in range(n_rows):
            ry = row_px(gy0 - r * pitch_y)
            inner = _runs(lbl[ry, :])[1:-1]  # strip outer background channel on left & right
            for val, ln in inner:
                if val == 0:
                    assert ln == 25, f"{side} row {r}: expected 25 px wall, got {ln} px"
                else:
                    assert ln in (25, 75, 125), f"{side} row {r}: unexpected channel run {ln} px"

        # 2. Vertical slices through all 3 cell columns: every interior wall == 25 px; channel runs in {25, 75, 125, 225}
        for c in range(n_cols):
            cx = col_px(gx0 + c * pitch_x)
            inner = _runs(lbl[:, cx])[1:-1]  # strip outer background top & bottom
            assert inner[0][0] == 0 and inner[-1][0] == 0
            for val, ln in inner[1:-1]:
                if val == 0:
                    assert ln == 25, f"{side} col {c}: expected 25 px interior wall, got {ln} px"
                else:
                    assert ln in (25, 75, 125, 225), f"{side} col {c}: unexpected channel run {ln} px"

        # 3. Every h_edge midpoint: open channel is exact 25 px tall vertically; closed wall is exact 25 px wide horizontally
        for e in g["h_edges"]:
            mx = col_px(gx0 + (int(e["c"]) + 0.5) * pitch_x)
            my = row_px(gy0 - int(e["r"]) * pitch_y)
            if e["state"] == "channel":
                val, ln = _run_len_at(lbl[:, mx], my)
                assert (val, ln) == (1, 25), f"{side} open h_edge ({e['r']},{e['c']}): got {(val, ln)}"
            else:
                val, ln = _run_len_at(lbl[my, :], mx)
                assert (val, ln) == (0, 25), f"{side} closed h_edge ({e['r']},{e['c']}): got {(val, ln)}"

        # 4. Every v_edge midpoint: open channel is exact 25 px wide horizontally; closed wall is exact 25 px tall vertically
        for e in g["v_edges"]:
            mx = col_px(gx0 + int(e["c"]) * pitch_x)
            my = row_px(gy0 - (int(e["r"]) + 0.5) * pitch_y)
            if e["state"] == "channel":
                val, ln = _run_len_at(lbl[my, :], mx)
                assert (val, ln) == (1, 25), f"{side} open v_edge ({e['r']},{e['c']}): got {(val, ln)}"
            else:
                val, ln = _run_len_at(lbl[:, mx], my)
                assert (val, ln) == (0, 25), f"{side} closed v_edge ({e['r']},{e['c']}): got {(val, ln)}"

