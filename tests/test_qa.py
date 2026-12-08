"""Stage 9's pieces: the outline score and its control, and reading a photo's 35 mm focal from EXIF."""
import cv2
import numpy as np
from PIL import Image

from v2s.stages.s09_qa.stage import focal_35mm, outline_score


def test_outline_on_the_edges_beats_the_moved_control():
    photo = np.full((200, 300, 3), 200, np.uint8)
    photo[60:140, 100:220] = 40                       # a dark box: its edges are the photo's edges
    ids = np.full((200, 300), -1, np.int32)
    ids[60:140, 100:220] = 0                          # the model's part exactly on it
    s = outline_score(ids, photo, within=3.0, shift=8)
    assert s["ok"] and s["median_px"] <= 1.0 and s["within"] > 0.95
    assert s["control_median_px"] >= 5


def test_texture_doesnt_pass_for_a_contour():
    rng = np.random.default_rng(0)
    photo = np.full((200, 300, 3), 160, np.uint8)
    for _ in range(400):                              # short strokes in every direction, like thatch
        x, y, a = rng.integers(0, 300), rng.integers(0, 200), rng.uniform(0, np.pi)
        cv2.line(photo, (int(x), int(y)), (int(x + 6 * np.cos(a)), int(y + 6 * np.sin(a))), (60, 60, 60), 1)
    ids = np.full((200, 300), -1, np.int32)
    cv2.circle(ids, (150, 100), 60, 0, -1)          # a model disc with no contour in the photo
    s = outline_score(ids, photo, within=3.0, shift=8)
    assert s["ok"] and s["median_px"] > 1.0


def test_focal_35mm_from_exif(tmp_path):
    p = tmp_path / "x.jpg"
    img = Image.new("RGB", (64, 48))
    ex = Image.Exif()
    ex.get_ifd(0x8769)[0xA405] = 24
    img.save(p, exif=ex)
    assert focal_35mm(p) == 24
    q = tmp_path / "y.jpg"
    Image.new("RGB", (64, 48)).save(q)
    assert focal_35mm(q) is None
