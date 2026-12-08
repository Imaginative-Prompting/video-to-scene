"""Take a capture in: strip every original into a project's media/, and show what arrived.

    python tools/intake.py <folder of originals> <project dir>

For each clip and photo in the folder (originals are only read, never changed):

- a stripped copy in <project>/media/ (tools/strip_media.py: no location, device, lens, owner or date tags; clips
  remuxed, every frame kept);
- one line: size, frame rate, duration, frame count, Slo-mo (a capture rate over 60 fps), and the 35 mm-equivalent
  focal the phone recorded (read from the original, kept only in the intake record, which stays local);
- a contact sheet of 12 frames per clip, and one of all the photos, in <project>/intake/: look at them for people,
  screens, addresses and photos of people before anything goes further.

Writes <project>/intake/intake.json. Exit code 1 if any copy still carries a tag strip_media flags.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strip_media import VIDEO, leftovers, strip_clip, strip_photo  # noqa: E402

PHOTO = {".jpg", ".jpeg", ".heic", ".heif", ".png"}


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,codec_name:stream_side_data="
                          "rotation:format=duration", "-of", "json", str(path)], capture_output=True, text=True)
    j = json.loads(out.stdout or "{}")
    s = (j.get("streams") or [{}])[0]
    num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
    rot = next((sd.get("rotation") for sd in s.get("side_data_list", []) if "rotation" in sd), 0)
    return dict(width=s.get("width"), height=s.get("height"), fps=round(float(num) / float(den or 1), 3),
                frames=int(s["nb_frames"]) if s.get("nb_frames", "").isdigit() else None, codec=s.get("codec_name"),
                rotation=rot, duration_s=round(float(j.get("format", {}).get("duration", 0)), 2))


def tags(path: Path, names: list[str]) -> dict:
    if not shutil.which("exiftool"):
        return {}
    out = subprocess.run(["exiftool", "-j", "-n", *[f"-{n}" for n in names], str(path)], capture_output=True,
                         text=True).stdout
    try:
        return {k: v for k, v in json.loads(out)[0].items() if k in names}
    except (ValueError, IndexError):
        return {}


def sheet(frames: list[np.ndarray], labels: list[str], out: Path, cols: int = 4, w: int = 480) -> None:
    tiles = []
    for f, lab in zip(frames, labels):
        t = cv2.resize(f, (w, int(round(f.shape[0] * w / f.shape[1]))), interpolation=cv2.INTER_AREA)
        cv2.putText(t, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(t, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def clip_frames(path: Path, duration: float, n: int = 12) -> tuple[list, list]:
    frames, labels = [], []
    for i in range(n):
        t = duration * (i + 0.5) / n
        p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                            "-vf", "scale=960:-2", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        img = cv2.imdecode(np.frombuffer(p.stdout, np.uint8), cv2.IMREAD_COLOR) if p.stdout else None
        if img is not None:
            frames.append(img)
            labels.append(f"{t:.1f} s")
    return frames, labels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("project", type=Path)
    a = ap.parse_args()
    media, intake = a.project / "media", a.project / "intake"
    media.mkdir(parents=True, exist_ok=True)
    intake.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in a.src.iterdir() if p.suffix.lower() in VIDEO | PHOTO and not p.name.startswith("."))
    if not files:
        raise SystemExit(f"no clips or photos in {a.src}")
    record, bad, photos = [], 0, []
    for p in files:
        dst = media / p.name
        if dst.resolve() == p.resolve():
            raise SystemExit("the originals folder can't be the project's media/")
        is_clip = p.suffix.lower() in VIDEO
        (strip_clip(p, dst, keep_audio=False) if is_clip else strip_photo(p, dst))
        left = leftovers(dst)
        bad += bool(left)
        row = dict(file=p.name, kind="clip" if is_clip else "photo", stripped=f"media/{dst.name}", left_tags=left)
        if is_clip:
            row.update(probe(dst))
            t = tags(p, ["CaptureFrameRate", "FocalLengthIn35mmFormat", "LensModel", "VideoFrameRate"])
            row["capture_fps"] = t.get("CaptureFrameRate") or t.get("VideoFrameRate")
            row["slo_mo"] = bool(row["capture_fps"] and float(row["capture_fps"]) > 60) or row["fps"] > 60
            row["focal_35mm_recorded"] = t.get("FocalLengthIn35mmFormat")
            row["lens_recorded"] = t.get("LensModel")
            fr, lab = clip_frames(dst, row["duration_s"])
            if fr:
                sheet(fr, lab, intake / f"{dst.stem}-sheet.jpg")
                row["sheet"] = f"intake/{dst.stem}-sheet.jpg"
            print(f"{p.name}: clip {row['width']}×{row['height']} (rotation {row['rotation']}), {row['fps']} fps, "
                  f"{row['duration_s']} s, {row['frames']} frames, {row['codec']}"
                  + (f", Slo-mo (captured at {row['capture_fps']} fps)" if row["slo_mo"] else "")
                  + (f", lens {row['focal_35mm_recorded']} mm-equiv" if row["focal_35mm_recorded"] else "")
                  + (f"; STILL CARRIES {left}" if left else ""))
        else:
            t = tags(p, ["FocalLengthIn35mmFormat", "ImageWidth", "ImageHeight", "LensModel"])
            row.update(width=t.get("ImageWidth"), height=t.get("ImageHeight"),
                       focal_35mm_recorded=t.get("FocalLengthIn35mmFormat"), lens_recorded=t.get("LensModel"))
            img = cv2.imread(str(dst), cv2.IMREAD_REDUCED_COLOR_4)
            if img is None and p.suffix.lower() in (".heic", ".heif"):
                tmp = intake / f".{dst.stem}.png"
                subprocess.run(["sips", "-s", "format", "png", "-Z", "1200", str(dst), "--out", str(tmp)],
                               capture_output=True)
                img = cv2.imread(str(tmp))
                tmp.unlink(missing_ok=True)
            if img is not None:
                photos.append((img, p.stem))
            print(f"{p.name}: photo {row['width']}×{row['height']}"
                  + (f", lens {row['focal_35mm_recorded']} mm-equiv" if row["focal_35mm_recorded"] else "")
                  + (f"; STILL CARRIES {left}" if left else ""))
        record.append(row)
    if photos:
        sheet([i for i, _ in photos], [n for _, n in photos], intake / "photos-sheet.jpg")
    (intake / "intake.json").write_text(json.dumps(dict(source_folder_name=a.src.name, files=record), indent=1) + "\n")
    print(f"{len(files)} files into {media}; sheets and intake.json in {intake}"
          + (f"; {bad} still carry tags" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
