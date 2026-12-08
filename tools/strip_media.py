"""Strip location, device, lens, owner and date tags from clips and photos before they go anywhere, and check it.

    python tools/strip_media.py <in> <out> [--keep-audio]

- A clip is remuxed, not re-encoded (every frame kept, bit for bit): only its video track (a phone's extra tracks can
  carry timed location and motion data; audio only with --keep-audio: a room's sound can carry voices), with every
  container and stream metadata tag dropped. Its rotation (display matrix) is kept.
- A photo is re-saved by exiftool with every tag removed but its orientation and colour profile; without exiftool,
  the pixels are rotated upright and saved with no metadata at all.

Then the result is read back with exiftool (if installed) and any remaining location, device, lens, owner or date tag
is an error (exit 1). Works on copies: never on the original.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

VIDEO = {".mov", ".mp4", ".m4v"}
LEFT = re.compile(r"gps|location|make\b|model|software|lens|serial|owner|author|artist|creator|creationdate|"
                  r"datetimeoriginal|contentidentifier|host|user", re.I)
DATE = re.compile(r"date", re.I)


def strip_clip(src: Path, dst: Path, keep_audio: bool) -> None:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-map", "0:v:0"]
    if keep_audio:
        cmd += ["-map", "0:a:0?"]
    cmd += ["-c", "copy", "-map_metadata", "-1", "-map_metadata:s:v", "-1", "-map_chapters", "-1", "-fflags",
            "+bitexact", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)


def strip_photo(src: Path, dst: Path) -> None:
    if shutil.which("exiftool"):
        shutil.copyfile(src, dst)
        subprocess.run(["exiftool", "-q", "-q", "-overwrite_original", "-all=", "-tagsFromFile", "@", "-Orientation",
                        "-ICC_Profile", str(dst)], check=True)
        return
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(src))
    im.save(dst, quality=95) if dst.suffix.lower() in (".jpg", ".jpeg") else im.save(dst)


def leftovers(path: Path) -> list[str]:
    if not shutil.which("exiftool"):
        return []
    tags = subprocess.run(["exiftool", "-a", "-G1", "-s", str(path)], capture_output=True, text=True).stdout
    bad = []
    for ln in tags.splitlines():
        # the colour profile (ICC) is kept on purpose: a standard profile (e.g. Display P3) whose header names its
        # maker and date, never the phone, the owner or the place
        if ln.startswith(("[ExifTool]", "[System]", "[File]", "[Composite]", "[ICC")) or ":" not in ln:
            continue
        name, value = ln.split(":", 1)[0].strip(), ln.split(":", 1)[1].strip()
        if "Handler" in name or "Compressor" in name:
            continue
        if LEFT.search(name) or (DATE.search(name) and not value.startswith("0000:00:00")):
            bad.append(f"{name}: {value[:40]}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--keep-audio", action="store_true")
    a = ap.parse_args()
    if a.src.resolve() == a.dst.resolve():
        raise SystemExit("writes a copy: give a different output path")
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    (strip_clip(a.src, a.dst, a.keep_audio) if a.src.suffix.lower() in VIDEO else strip_photo(a.src, a.dst))
    bad = leftovers(a.dst)
    if not shutil.which("exiftool"):
        print(f"{a.dst}: written; exiftool not installed, so NOT verified")
        return 1
    if bad:
        print(f"{a.dst}: still carries " + "; ".join(bad))
        return 1
    print(f"{a.dst}: no location, device, lens, owner or date tags left")
    return 0


if __name__ == "__main__":
    sys.exit(main())
