"""Before anything is published: look for what must never go public.

  python tools/privacy_check.py [--extra words.txt]

1. Every file git would publish (tracked or staged, and untracked files not ignored), for: home-folder paths, email
   addresses, private keys and common token formats, and any word listed in --extra (one per line: names, hostnames,
   account ids; keep that file outside the repo).
2. Every sample's media file, if present, with exiftool: no location, device, lens or owner tags may remain.

Exit code 1 if anything is found. It reports the file and line, never the matched secret itself.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = {
    "home-folder path": re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/|[A-Z]:\\\\Users\\\\", re.I),
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[A-Za-z]{2,}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "token": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}"
                        r"|AIza[0-9A-Za-z_-]{30,})"),
}
ALLOWED_EMAILS = {"noreply@anthropic.com"}  # commit trailers
MEDIA_TAGS = re.compile(r"gps|location|make|model|lens|serial|owner|author|artist|software|content identifier", re.I)


def published_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return [ROOT / f for f in out if f]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", type=Path, help="a file of extra words to refuse, one per line (keep it outside the repo)")
    args = ap.parse_args()
    extra = [w.strip() for w in args.extra.read_text().splitlines() if w.strip()] if args.extra else []
    found = 0
    files = published_files()
    for f in files:
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for what, rx in PATTERNS.items():
                for m in rx.finditer(line):
                    if what == "email address" and m.group(0).lower() in ALLOWED_EMAILS:
                        continue
                    print(f"{f.relative_to(ROOT)}:{n}: {what}")
                    found += 1
            for i, w in enumerate(extra):
                if w.lower() in line.lower():
                    print(f"{f.relative_to(ROOT)}:{n}: extra word #{i + 1}")
                    found += 1
    media = []
    for manifest in ROOT.glob("samples/*/sample.json"):
        for item in json.loads(manifest.read_text())["media"]:
            p = manifest.parent / item["file"]
            if p.is_file():
                media.append(p)
    if media and not shutil.which("exiftool"):
        print("exiftool not found: sample media NOT checked")
        found += 1
    for p in media:
        tags = subprocess.run(["exiftool", "-a", "-G1", "-s", str(p)], capture_output=True, text=True).stdout
        bad = [ln.split(":")[0].strip() for ln in tags.splitlines()
               if MEDIA_TAGS.search(ln.split(":")[0]) and not ln.startswith(("[ExifTool]", "[System]", "[File]", "[ICC"))
               and "Handler" not in ln and "Compressor" not in ln]
        for tag in bad:
            print(f"{p.relative_to(ROOT)}: tag {tag}")
            found += 1
        if not bad:
            print(f"{p.relative_to(ROOT)}: no location, device or owner tags")
    print(f"{len(files)} files scanned, {len(media)} media checked: {found} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
