"""The ten stages, in order, and the runner that walks them.

A stage lives in its own folder, v2s/stages/sNN_<slug>/, with a README.md (its contract: inputs, outputs, gate, tools,
where an agent drives and where a person checks) and, once built, a stage.py with:

    SETTINGS = {...}                          # the defaults that change its output (part of its digest)
    def run(project, stage_dir, settings, log) -> dict   # returns {"gate": Gate, "outputs": [...], "summary": [...]}

A stage that isn't built yet says so and stops the run. It never writes placeholder output.
"""
from __future__ import annotations

import importlib
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from v2s import __version__
from v2s.gate import FAIL, PASS, UNPROVEN, Gate
from v2s.project import Project, sha256_file, sha256_json, write_json, write_text


@dataclass(frozen=True)
class Stage:
    number: int
    slug: str
    title: str
    built: bool
    summary: str

    @property
    def folder(self) -> str:
        return f"{self.number:02d}-{self.slug}"

    @property
    def module_dir(self) -> Path:
        return Path(__file__).parent / f"s{self.number:02d}_{self.slug.replace('-', '_')}"

    def readme(self) -> str:
        return (self.module_dir / "README.md").read_text()


STAGES = [
    Stage(0, "capture", "Capture guide and capture score", True,
          "check every file, its hash, frame rate, sharpness and exposure; say what to re-shoot"),
    Stage(1, "frames", "Frames", True,
          "decode every frame, named by presentation ordinal and exact PTS; sharpness; no metadata copied"),
    Stage(2, "cameras", "Cameras, scale and orientation", True,
          "camera solve (COLMAP 4), true metres from measured lengths, up from a level plane, held-out checks"),
    Stage(3, "reconstruction", "Reconstruction (measure)", True,
          "dense stereo (OpenMVS), checked against the solve and the floor; the first dimensions.json"),
    Stage(4, "parts", "Parts (build)", True,
          "the project's build script makes named, true-size parts from the measurements; each checked on the dense "
          "cloud and drawn over the footage"),
    Stage(5, "materials-light", "Materials and lighting", False,
          "footage projected onto the model, tileable patches, baked light from real sources"),
    Stage(6, "mechanism", "Mechanism and rig", True,
          "joints, axes, tooth-count ratios, speeds measured from the video"),
    Stage(7, "scene", "Scene and environment", False,
          "ground, surroundings, water and sky"),
    Stage(8, "app", "App and exporters", True,
          "a studio three.js viewer (vendored three.js, tracks + live XPBD, deterministic 4K capture)"),
    Stage(9, "qa", "QA", True,
          "the model against what it never saw: check lengths, a part measured on the machine, held-out photos with "
          "the model drawn from their solved cameras"),
]


def stage_by_number(n: int) -> Stage:
    for s in STAGES:
        if s.number == n:
            return s
    raise KeyError(n)


def load(stage: Stage):
    return importlib.import_module(f"v2s.stages.s{stage.number:02d}_{stage.slug.replace('-', '_')}.stage")


def code_digest(stage: Stage) -> str:
    """The stage's own code and the shared modules it uses: editing either re-runs the stage."""
    root = Path(__file__).resolve().parent.parent
    # the stage's own code and every shared module (cli.py and the runner aside): a change anywhere it could reach
    # runs it again
    shared = [f for f in sorted(root.glob("*.py")) if f.name not in ("cli.py", "__main__.py")]
    files = sorted(stage.module_dir.glob("*.py")) + shared + sorted((root / "parts").glob("*.py"))
    return sha256_json({str(f.relative_to(root)): sha256_file(f) for f in files if f.is_file()})


def digest(project: Project, stage: Stage, settings: dict) -> str:
    """What this stage's output depends on: the capture (with any pick files it names, read in), its settings, its
    code, and the stage before it."""
    upstream = None
    before = [st for st in STAGES if st.number < stage.number and st.built]
    if before:  # the nearest built stage before it (unbuilt ones are passed over)
        prev = project.stage_state(before[-1])
        upstream = prev and prev.get("digest")
    capture = {**project.config, "lengths": project.lengths()}
    build = None
    if stage.number >= 4 and project.config.get("build"):  # the project's model script and what sits beside it
        folder = (project.root / project.config["build"]).parent
        build = {str(f.relative_to(folder)): sha256_file(f) for f in sorted(folder.rglob("*"))
                 if f.is_file() and "__pycache__" not in f.parts}
    return sha256_json(dict(v2s=__version__, capture=capture, settings=settings, code=code_digest(stage),
                            upstream=upstream, build=build))


def run(project: Project, first: int = 0, last: int = 9, force: bool = False, overrides: dict | None = None,
        log=print) -> int:
    """Walk the stages from first to last. Returns a process exit code: 0 if every stage ran and nothing failed."""
    overrides = overrides or {}
    unproven_so_far: list[str] = []
    ran = 0
    for stage in STAGES:
        if not first <= stage.number <= last:
            continue
        log(f"\n== {stage.folder}: {stage.title}")
        if not stage.built:
            log(f"   not built yet: {stage.summary}.")
            log(f"   Its contract: v2s/stages/{stage.module_dir.name}/README.md. Passed over; later stages run "
                "without it.")
            unproven_so_far.append(f"{stage.folder}: not built")
            continue
        ran += 1
        mod = load(stage)
        from_capture = (project.config.get("settings") or {}).get(str(stage.number), {})
        unknown = sorted(set(from_capture) - set(mod.SETTINGS))
        if unknown:
            log(f"   capture.json settings for stage {stage.number}: unknown {unknown}; it has {sorted(mod.SETTINGS)}")
            return 2
        settings = {**mod.SETTINGS, **from_capture, **overrides.get(stage.number, {})}
        key = digest(project, stage, settings)
        state = project.stage_state(stage)
        out_dir = project.stage_dir(stage)
        if (not force and state and state.get("digest") == key and state.get("verdict") != FAIL
                and all((out_dir / p).exists() for p in state.get("outputs", []))):
            log(f"   up to date ({state['verdict']}); skipped. --force runs it again.")
            unproven_so_far += [f"{stage.folder}: {c['name']}" for c in state["checks"] if c["status"] == UNPROVEN]
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        try:
            result = mod.run(project, out_dir, settings, log)
            gate: Gate = result["gate"]
        except Exception as exc:  # the stage broke: record it as a failed gate, with the trace
            gate = Gate()
            gate.failed("stage ran", f"{type(exc).__name__}: {exc}")
            result = dict(outputs=[], summary=[], error=traceback.format_exc())
            log(result["error"])
        state = dict(
            stage=stage.folder, title=stage.title, v2s=__version__, digest=key, settings=settings,
            started=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
            elapsed_s=round(time.time() - started, 2), verdict=gate.verdict, checks=gate.checks,
            outputs=result.get("outputs", []), summary=result.get("summary", []),
            unproven_upstream=list(unproven_so_far),
        )
        write_json(out_dir / "stage.json", state)
        write_text(out_dir / "gate.txt", "\n".join([f"{stage.folder}: {gate.verdict}", *gate.lines()]) + "\n")
        for line in result.get("summary", []):
            log(f"   {line}")
        for line in gate.lines():
            log(f"   {line}")
        log(f"   gate: {gate.verdict}   ({state['elapsed_s']} s; {out_dir / 'gate.txt'})")
        if gate.verdict == FAIL:
            return 1
        unproven_so_far += [f"{stage.folder}: {c['name']}" for c in gate.checks if c["status"] == UNPROVEN]
    if unproven_so_far:
        log("\nStill UNPROVEN (not passes):\n  " + "\n  ".join(unproven_so_far))
    return 0 if ran else 3


def status(project: Project, log=print) -> None:
    for stage in STAGES:
        state = project.stage_state(stage)
        if state:
            log(f"{stage.folder:22} {state['verdict']:9} {state['started']}  {state['elapsed_s']} s")
        else:
            log(f"{stage.folder:22} {'—' if stage.built else 'not built'}")


__all__ = ["STAGES", "Stage", "run", "status", "stage_by_number", "load", "PASS", "FAIL", "UNPROVEN"]
