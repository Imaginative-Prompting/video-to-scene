"""Decoding by presentation order, on clips FFmpeg makes on the spot (one with a variable frame rate)."""
import shutil
import subprocess

import pytest

from v2s import video

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def make(path, extra=()):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=1",
                    *extra, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)


def test_constant_rate_clip(tmp_path):
    clip = tmp_path / "cfr.mp4"
    make(clip)
    info = video.probe(clip)
    assert tuple(info["display_size"]) == (320, 180)
    rows = list(video.frames(clip, max_size=160))
    assert [r[0] for r in rows] == list(range(30))
    assert rows[0][3].shape[:2] == (90, 160)
    assert [r[1] for r in rows] == video.presentation_pts(clip)


def test_variable_rate_clip_keeps_every_timestamp(tmp_path):
    clip = tmp_path / "vfr.mp4"
    # drop every third frame: the timestamps jump, as a phone's do when the light changes
    make(clip, ["-vf", "select='not(eq(mod(n\\,3)\\,2))'", "-fps_mode", "vfr"])
    pts = video.presentation_pts(clip)
    steps = {b - a for a, b in zip(pts, pts[1:])}
    assert len(steps) > 1, "the clip should have uneven frame steps"
    rows = list(video.frames(clip, max_size=320))
    assert [r[1] for r in rows] == pts
    assert [r[0] for r in rows] == list(range(len(pts)))
