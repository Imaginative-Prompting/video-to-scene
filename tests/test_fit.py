"""Sizes fitted to silhouettes: a bar drawn into frames at a known width is recovered from a wrong start."""
import cv2
import numpy as np
import pycolmap as pc
import pytest

from v2s import geometry as geo
from v2s.parts import library as L
from v2s.parts.fit import SilhouetteFit
from v2s.render import part_ids
from tests.test_motion import look_at

W, H = 640, 480
CAM = pc.Camera(model="SIMPLE_RADIAL", width=W, height=H, params=[520.0, 320.0, 240.0, 0.0])


def view(eye):
    T = look_at(eye)
    return geo.View(name=str(eye), camera=CAM, R=T.rotation.matrix(), t=np.asarray(T.translation))


def make(p):
    return [L.bar([-0.4, 0, 0], [0.4, 0, 0], p["w"], p["d"], depth_dir=[0, 0, 1])]


@pytest.mark.parametrize("paint,background,scale", [((40, 150, 60), (90, 140), 1.0), ((40, 150, 60), (90, 140), 0.5),
                                                    ((230, 230, 225), (20, 60), 1.0)])
def test_fit_recovers_a_bar_width_from_a_wrong_start(paint, background, scale):
    true = dict(w=0.05, d=0.04)
    rng = np.random.default_rng(3)
    frames = []
    for eye in ([0.1, -1.2, 0.6], [-0.3, -1.0, 0.9], [0.4, -1.1, 0.3]):
        v = view(eye)
        ids, _ = part_ids(v, make(true), (W, H))
        img = rng.integers(*background, (H, W, 3)).astype(np.uint8)      # a textured background
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        img[ids >= 0] = paint                                             # the bar, painted
        frames.append((v, img))
    fit = SilhouetteFit(frames, scale=scale).fit(make, dict(w=0.09, d=0.04), dict(w=(0.02, 0.10)))
    assert abs(fit.params["w"] - 0.05) <= 0.005
    assert fit.score_px < fit.score_start_px
