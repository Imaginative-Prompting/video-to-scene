import json

import pytest

from v2s.project import Project, ProjectError, validate_capture

GOOD = {
    "version": 1,
    "id": "t",
    "media": [{"id": "walk", "file": "media/walk.mov", "kind": "clip"}],
    "lengths": [
        {"id": "tape", "role": "scale", "kind": "distance", "length_m": 1.0, "sigma_m": 0.002, "source": "tape",
         "points": {"a": {"0": [[1, 2]], "5": [[3, 4]]}, "b": {"0": [[5, 6]], "5": [[7, 8]]}}},
        {"id": "rim", "role": "check", "kind": "circle", "diameter_m": 0.5, "sigma_m": 0.003, "source": "tape",
         "picks": "anchors/rim.json", "axis": "horizontal"},
    ],
    "up": {"method": "plane-region", "regions": [{"frame": 0, "polygon": [[0, 0], [10, 0], [10, 10]]}]},
}


def test_good_capture_has_no_errors():
    assert validate_capture(GOOD) == []


@pytest.mark.parametrize("change, words", [
    (lambda c: c.update(version=2), "version"),
    (lambda c: c.update(media=[]), "media"),
    (lambda c: c["media"].append(dict(c["media"][0])), "repeated"),
    (lambda c: c["lengths"][0].update(sigma_m=0), "sigma_m"),
    (lambda c: c["lengths"][0].update(points={"a": {}}), "exactly two points"),
    (lambda c: c["lengths"][0].pop("source"), "source"),
    (lambda c: c["lengths"][1].update(axis="diagonal"), "axis"),
    (lambda c: c["up"].update(method="guess"), "plane-region"),
    (lambda c: c["up"]["regions"][0].update(polygon=[[0, 0], [1, 1]]), "polygon"),
])
def test_bad_capture_says_why(change, words):
    cfg = json.loads(json.dumps(GOOD))
    change(cfg)
    errs = validate_capture(cfg)
    assert any(words in e for e in errs), errs


def test_project_reads_pick_files(tmp_path):
    (tmp_path / "anchors").mkdir()
    (tmp_path / "anchors" / "rim.json").write_text(json.dumps({"3": [[10, 20], [30, 40]]}))
    (tmp_path / "capture.json").write_text(json.dumps(GOOD))
    p = Project(tmp_path)
    rim = p.lengths("check")[0]
    assert rim["picks"] == {"3": [[10, 20], [30, 40]]} and rim["picks_file"] == "anchors/rim.json"
    assert p.config["lengths"][1]["picks"] == "anchors/rim.json"  # the config itself is untouched


def test_project_refuses_a_bad_capture(tmp_path):
    (tmp_path / "capture.json").write_text(json.dumps({"version": 1}))
    with pytest.raises(ProjectError):
        Project(tmp_path)


def test_settings_must_map_stage_numbers(tmp_path):
    from v2s.project import validate_capture
    good = {"version": 1, "id": "x", "media": [], "settings": {"2": {"max_keyframes": 400}}}
    bad = dict(good, settings={"cameras": {"max_keyframes": 400}})
    assert not any("settings" in e for e in validate_capture(good))
    assert any("settings" in e for e in validate_capture(bad))


def test_notes_are_checked_and_cited_by_id(tmp_path):
    import json as _json
    from v2s.project import Project, ProjectError, validate_capture

    base = {"version": 1, "id": "p", "title": "t", "media": [{"id": "c", "file": "c.mov", "kind": "clip"}],
            "lengths": []}
    ok = dict(base, notes=[{"id": "link", "text": "the top pins move together", "said": "9 Dec"}])
    assert validate_capture(ok) == []
    assert any("used twice" in e for e in validate_capture(dict(base, notes=[{"id": "a", "text": "x"}] * 2)))
    assert any("needs the text" in e for e in validate_capture(dict(base, notes=[{"id": "a", "text": " "}])))
    assert any("needs an id" in e for e in validate_capture(dict(base, notes=[{"text": "x"}])))
    (tmp_path / "capture.json").write_text(_json.dumps(ok))
    pr = Project(tmp_path)
    assert pr.note("link")["text"] == "the top pins move together"
    try:
        pr.note("missing")
    except ProjectError as e:
        assert "has: link" in str(e)
    else:
        raise AssertionError("a missing note must raise")
