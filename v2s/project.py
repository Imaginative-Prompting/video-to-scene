"""A scene project: one folder with a capture.json; every stage writes its own folder under <project>/work/."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

CAPTURE = "capture.json"
MEDIA_KINDS = ("clip", "photo")
CLIP_ROLES = ("walk", "running", "slomo")  # walk: solved; running: turning part; slomo: high-speed motion clip
PHOTO_ROLES = ("photo", "heldout")    # heldout: kept out of everything but the scoring (stage 9)
LENGTH_ROLES = ("scale", "check")
LENGTH_KINDS = ("distance", "circle")


class ProjectError(Exception):
    """The project or its capture.json can't be used as it is."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def _plain(o):
    """numpy scalars and arrays as plain JSON."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"not JSON: {type(o).__name__}")


def write_json(path: Path, obj) -> None:
    """Atomic: a reader never sees half a file, and an interrupted write leaves the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=1, sort_keys=False, default=_plain)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def validate_capture(cfg: dict) -> list[str]:
    """Every problem with a capture.json, in words. An empty list means it can be used."""
    errs = []
    if cfg.get("version") != 1:
        errs.append("version must be 1")
    if not isinstance(cfg.get("id"), str) or not cfg["id"]:
        errs.append("id must be a non-empty string")
    media = cfg.get("media")
    if not isinstance(media, list) or not media:
        errs.append("media must list at least one clip or photo")
        media = []
    seen = set()
    for i, m in enumerate(media):
        where = f"media[{i}]"
        if not isinstance(m, dict):
            errs.append(f"{where} must be an object")
            continue
        if not m.get("id") or m["id"] in seen:
            errs.append(f"{where}: id missing or repeated")
        seen.add(m.get("id"))
        if not m.get("file"):
            errs.append(f"{where}: file missing")
        if m.get("kind") not in MEDIA_KINDS:
            errs.append(f"{where}: kind must be one of {MEDIA_KINDS}")
        role = m.get("role")
        if m.get("kind") == "clip" and role not in (None,) + CLIP_ROLES:
            errs.append(f"{where}: a clip's role is one of {CLIP_ROLES}")
        if m.get("kind") == "photo" and role not in (None,) + PHOTO_ROLES:
            errs.append(f"{where}: a photo's role is one of {PHOTO_ROLES}")
        if "focal_35mm" in m and (not isinstance(m["focal_35mm"], (int, float)) or m["focal_35mm"] <= 0):
            errs.append(f"{where}: focal_35mm (the 35 mm-equivalent focal the phone recorded, by the diagonal) "
                        "must be positive")
        if role == "running":
            walks = [x.get("id") for x in media if x.get("kind") == "clip" and x.get("role", "walk") == "walk"]
            if m.get("register_to") not in walks:
                errs.append(f"{where}: a running clip names the walk it registers into (register_to: one of {walks})")
            if not isinstance(m.get("joint"), str) or not m["joint"]:
                errs.append(f"{where}: a running clip names the joint it measures (joint: an id from the build)")
            band = m.get("band_m")
            if band is not None and not (isinstance(band, list) and len(band) == 2 and 0 <= band[0] < band[1]):
                errs.append(f"{where}: band_m, if given, is [inner, outer] radius in metres")
        if role == "slomo":
            walks = [x.get("id") for x in media if x.get("kind") == "clip" and x.get("role", "walk") == "walk"]
            if m.get("register_to") is not None and m.get("register_to") not in walks:
                errs.append(f"{where}: a slomo clip's register_to must name a walk clip (one of {walks})")
            flag_cfg = m.get("flag")
            if flag_cfg is not None and not isinstance(flag_cfg, dict):
                errs.append(f"{where}: flag must be an object (e.g. {{\"color\": \"orange\"}} or {{\"pick\": ...}})")
        ref = m.get("lens_reference")
        if ref is not None and not (isinstance(ref.get("focal_36mm_eq"), (int, float)) and ref["focal_36mm_eq"] > 0
                                    and isinstance(ref.get("sigma_mm"), (int, float)) and ref["sigma_mm"] > 0
                                    and ref.get("source")):
            errs.append(f"{where}: lens_reference needs focal_36mm_eq, sigma_mm (both positive) and a source")
    if cfg.get("build") is not None and not (isinstance(cfg["build"], str) and cfg["build"].endswith(".py")):
        errs.append('build must name the project\'s model script, e.g. "model/build.py"')
    st = cfg.get("settings")
    if st is not None and not (isinstance(st, dict) and all(k.isdigit() and isinstance(v, dict) for k, v in st.items())):
        errs.append('settings must map stage numbers to settings, e.g. {"2": {"max_keyframes": 400}}')
    for i, ln in enumerate(cfg.get("lengths", [])):
        where = f"lengths[{i}]"
        if ln.get("role") not in LENGTH_ROLES:
            errs.append(f"{where}: role must be one of {LENGTH_ROLES}")
        if ln.get("kind") not in LENGTH_KINDS:
            errs.append(f"{where}: kind must be one of {LENGTH_KINDS}")
        if ln.get("kind") == "distance":
            if not isinstance(ln.get("length_m"), (int, float)) or ln["length_m"] <= 0:
                errs.append(f"{where}: length_m must be positive")
            if len(ln.get("points") or {}) != 2:
                errs.append(f"{where}: a distance names exactly two points")
        if ln.get("kind") == "circle":
            if not isinstance(ln.get("diameter_m"), (int, float)) or ln["diameter_m"] <= 0:
                errs.append(f"{where}: diameter_m must be positive")
            if not ln.get("picks"):
                errs.append(f"{where}: a circle needs rim picks")
        if not isinstance(ln.get("sigma_m"), (int, float)) or ln["sigma_m"] <= 0:
            errs.append(f"{where}: sigma_m (its 1-sigma uncertainty) must be positive")
        if not ln.get("source"):
            errs.append(f"{where}: source missing (who measured it, how)")
        if not ln.get("id"):
            errs.append(f"{where}: id missing")
        if ln.get("kind") == "circle" and ln.get("axis") not in (None, "horizontal", "vertical"):
            errs.append(f"{where}: axis, if given, is horizontal or vertical")
    for i, pc_ in enumerate(cfg.get("part_checks", [])):
        where = f"part_checks[{i}]"
        if not pc_.get("id") or not pc_.get("dimension"):
            errs.append(f"{where}: id and dimension (the key the build script declares) are needed")
        if not isinstance(pc_.get("length_m"), (int, float)) or pc_["length_m"] <= 0:
            errs.append(f"{where}: length_m must be positive")
        if not isinstance(pc_.get("sigma_m"), (int, float)) or pc_["sigma_m"] <= 0:
            errs.append(f"{where}: sigma_m (its 1-sigma uncertainty) must be positive")
        if not pc_.get("source"):
            errs.append(f"{where}: source missing (who measured it, how)")
    up = cfg.get("up")
    if up is not None:
        if up.get("method") == "plane-region":
            regions = up.get("regions") or []
            if not regions:
                errs.append("up.regions must outline the level surface on at least one frame")
            for i, reg in enumerate(regions):
                if not isinstance(reg.get("frame"), int) or reg["frame"] < 0:
                    errs.append(f"up.regions[{i}]: frame must be a frame ordinal (0, 1, 2 ...)")
                poly = reg.get("polygon")
                if not isinstance(poly, list) or len(poly) < 3 or any(not isinstance(q, list) or len(q) != 2
                                                                      for q in poly):
                    errs.append(f"up.regions[{i}]: polygon must list at least three [x, y] pixel corners")
        elif up.get("method") == "horizon":
            lines = up.get("lines") or []
            if not lines:
                errs.append("up.lines must pick the horizon on at least one frame")
            for i, ln in enumerate(lines):
                if not isinstance(ln.get("frame"), int) or ln["frame"] < 0:
                    errs.append(f"up.lines[{i}]: frame must be a frame ordinal (0, 1, 2 ...)")
                pts = ln.get("points")
                if not isinstance(pts, list) or len(pts) < 2 or any(not isinstance(q, list) or len(q) != 2
                                                                     for q in pts):
                    errs.append(f"up.lines[{i}]: points must list at least two [x, y] pixels on the horizon")
        else:
            errs.append("up.method must be plane-region (a level surface outlined on frames) or horizon (points on "
                        "the far horizon)")
    notes = cfg.get("notes", [])
    if not isinstance(notes, list):
        errs.append("notes must be a list of {id, text, said}: what the person filming says the video doesn't show")
        notes = []
    seen_ids = set()
    for i, n in enumerate(notes):
        where = f"notes[{i}]"
        if not isinstance(n, dict) or not isinstance(n.get("id"), str) or not n["id"]:
            errs.append(f"{where}: needs an id (facts that come from it cite it as notes:<id>)")
            continue
        if n["id"] in seen_ids:
            errs.append(f"{where}: id {n['id']} is used twice")
        seen_ids.add(n["id"])
        if not isinstance(n.get("text"), str) or not n["text"].strip():
            errs.append(f"{where}: needs the text, in the person's own words")
        if "said" in n and not isinstance(n["said"], str):
            errs.append(f"{where}: said is when it was said, as text")
    return errs


class Project:
    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.config_path = self.root / CAPTURE
        if not self.config_path.is_file():
            raise ProjectError(f"no {CAPTURE} in {self.root}")
        self.config = read_json(self.config_path)
        errs = validate_capture(self.config)
        for ln in self.config.get("lengths", []):
            if isinstance(ln.get("picks"), str) and not (self.root / ln["picks"]).is_file():
                errs.append(f"lengths {ln.get('id')}: its picks file {ln['picks']} is missing")
        if errs:
            raise ProjectError(f"{self.config_path}:\n  " + "\n  ".join(errs))
        self.work = self.root / "work"

    @property
    def id(self) -> str:
        return self.config["id"]

    def notes(self) -> dict[str, dict]:
        """The person's notes, by id: what they say the video doesn't show. A fact taken from one is cited as
        notes:<id> wherever it's used (the model, QA, the write-up), so every fact says whether it came from the
        footage or from what they said."""
        return {n["id"]: n for n in self.config.get("notes", [])}

    def note(self, note_id: str) -> dict:
        notes = self.notes()
        if note_id not in notes:
            raise ProjectError(f"no note {note_id!r} in {self.config_path} (has: {', '.join(notes) or 'none'})")
        return notes[note_id]

    def media(self, kind: str | None = None) -> list[dict]:
        return [m for m in self.config["media"] if kind is None or m["kind"] == kind]

    def clips(self, role: str = "walk") -> list[dict]:
        """Clips of one role: "walk" (the default role: solved for cameras) or "running"."""
        return [m for m in self.media("clip") if m.get("role", "walk") == role]

    def photos(self, role: str = "photo") -> list[dict]:
        return [m for m in self.media("photo") if m.get("role", "photo") == role]

    def media_path(self, item: dict) -> Path:
        return (self.root / item["file"]).resolve()

    def lengths(self, role: str | None = None) -> list[dict]:
        """Measured lengths, with picks given as a file (relative to the project) read in place."""
        out = []
        for ln in self.config.get("lengths", []):
            if role is not None and ln["role"] != role:
                continue
            ln = dict(ln)
            if isinstance(ln.get("picks"), str):
                ln["picks_file"] = ln["picks"]
                ln["picks"] = read_json(self.root / ln["picks"])
            out.append(ln)
        return out

    def stage_dir(self, stage) -> Path:
        return self.work / stage.folder

    def stage_state(self, stage) -> dict | None:
        path = self.stage_dir(stage) / "stage.json"
        return read_json(path) if path.is_file() else None
