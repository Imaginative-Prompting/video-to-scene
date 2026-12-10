"""The v2s command.

  v2s stages                         the ten stages and which are built
  v2s run <project> [--from N] [--to N] [--force] [--threads N]
  v2s status <project>               each stage's last verdict
  v2s serve <project> [--port 7441]  serve stage 8 viewer on 127.0.0.1 only
  v2s sample verify <sample dir>     check a sample's media against its sha256 manifest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from v2s import __version__
from v2s.motion.putt import add_cli_subparser as add_track_subparser
from v2s.project import Project, ProjectError, read_json, sha256_file
from v2s import stages as st


def cmd_stages(_args) -> int:
    for s in st.STAGES:
        print(f"{s.number}  {s.slug:16} {'built  ' if s.built else 'planned'}  {s.summary}")
    print("\nEach stage's contract: v2s/stages/sNN_<slug>/README.md")
    return 0


def cmd_run(args) -> int:
    project = Project(args.project)
    overrides = {}
    if args.threads:
        overrides = {n: {"threads": args.threads} for n in (1, 2, 3)}
    return st.run(project, first=args.first, last=args.last, force=args.force, overrides=overrides)


def cmd_status(args) -> int:
    st.status(Project(args.project))
    return 0


def cmd_serve(args) -> int:
    from v2s.stages.s08_app.server import run_server
    return run_server(args.project, port=args.port)


def cmd_sample_verify(args) -> int:
    root = Path(args.sample).resolve()
    manifest = read_json(root / "sample.json")
    bad = 0
    for item in manifest["media"]:
        path = root / item["file"]
        if not path.is_file():
            print(f"MISSING  {item['file']}  (get it from: {manifest.get('get', 'see README.md')})")
            bad += 1
            continue
        ok = sha256_file(path) == item["sha256"]
        print(f"{'ok      ' if ok else 'MISMATCH'} {item['file']}")
        bad += not ok
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="v2s", description="video-to-scene: phone video in, a true-size working scene out.")
    ap.add_argument("--version", action="version", version=f"v2s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stages", help="list the stages").set_defaults(fn=cmd_stages)
    r = sub.add_parser("run", help="walk the stages on a project folder (one with a capture.json)")
    r.add_argument("project")
    r.add_argument("--from", dest="first", type=int, default=0)
    r.add_argument("--to", dest="last", type=int, default=9)
    r.add_argument("--force", action="store_true", help="run stages again even if their inputs haven't changed")
    r.add_argument("--threads", type=int, help="CPU threads for decoding and the solve")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("status", help="each stage's last verdict")
    s.add_argument("project")
    s.set_defaults(fn=cmd_status)
    sv = sub.add_parser("serve", help="serve a project's stage 8 viewer on 127.0.0.1 only")
    sv.add_argument("project", help="project folder or packaged stage 8 app directory")
    sv.add_argument("--port", type=int, default=7441, help="localhost port (default 7441)")
    sv.set_defaults(fn=cmd_serve)
    sm = sub.add_parser("sample", help="sample data")
    smsub = sm.add_subparsers(dest="sample_cmd", required=True)
    v = smsub.add_parser("verify", help="check a sample's media against its manifest")
    v.add_argument("sample")
    v.set_defaults(fn=cmd_sample_verify)
    add_track_subparser(sub)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except ProjectError as exc:
        print(f"v2s: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
