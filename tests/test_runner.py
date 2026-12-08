import json

from v2s import stages
from v2s.project import Project


def project(tmp_path):
    (tmp_path / "capture.json").write_text(json.dumps(
        {"version": 1, "id": "t", "media": [{"id": "c", "file": "media/c.mp4", "kind": "clip"}]}))
    return Project(tmp_path)


def test_an_unbuilt_stage_alone_runs_nothing_and_writes_nothing(tmp_path):
    p = project(tmp_path)
    lines = []
    first_unbuilt = next(st.number for st in stages.STAGES if not st.built)
    assert stages.run(p, first=first_unbuilt, last=first_unbuilt, log=lines.append) == 3
    assert any("not built yet" in ln for ln in lines)
    assert not (tmp_path / "work").exists()


def test_a_missing_file_fails_stage_0(tmp_path):
    p = project(tmp_path)
    assert stages.run(p, first=0, last=0, log=lambda *_: None) == 1
    state = json.loads((tmp_path / "work" / "00-capture" / "stage.json").read_text())
    assert state["verdict"] == "FAIL"
    assert any(c["status"] == "FAIL" and "not found" in c["detail"] for c in state["checks"])


def test_every_stage_has_a_contract():
    for st in stages.STAGES:
        assert (st.module_dir / "README.md").is_file(), st.folder
