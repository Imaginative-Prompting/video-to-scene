"""An HDR (HLG) phone clip is recognised: it decodes without tone mapping, so stage 0 must say so."""
import shutil
import subprocess

import pytest

from v2s import video


def _encoders() -> str:
    if not shutil.which("ffmpeg"):
        return ""
    return subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout


@pytest.mark.skipif("libx265" not in _encoders(), reason="needs ffmpeg with libx265")
def test_hlg_clip_is_flagged_and_sdr_is_not(tmp_path):
    hlg, sdr = tmp_path / "hlg.mov", tmp_path / "sdr.mp4"
    src = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30", "-t", "0.5"]
    subprocess.run(src + ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params",
                          "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:log-level=error",
                          "-tag:v", "hvc1", str(hlg)], check=True)
    subprocess.run(src + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(sdr)], check=True)
    assert video.probe(hlg)["hdr"] is True
    assert video.probe(sdr)["hdr"] is False
