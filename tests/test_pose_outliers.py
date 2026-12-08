"""A camera that jumps off its neighbours' path is taken out; a smooth walk keeps every camera."""
from types import SimpleNamespace

import numpy as np

from v2s.stages.s02_cameras.stage import SETTINGS, pose_outliers


def fake_rec(centres):
    images = {i: SimpleNamespace(name=f"f{i:06d}.jpg", has_pose=True, frame_id=i, image_id=i,
                                 projection_center=lambda c=c: np.asarray(c, float))
              for i, c in enumerate(centres)}
    pts = np.random.default_rng(0).uniform(-1, 1, (500, 3)) + [0, 4, 0]  # the scene, ~4 m ahead
    return SimpleNamespace(images=images, points3D={i: SimpleNamespace(xyz=p) for i, p in enumerate(pts)})


def by_file(n):
    return {f"f{i:06d}.jpg": {"ordinal": i} for i in range(n)}


def test_smooth_walk_keeps_everyone():
    centres = [[0.05 * i, 0.01 * np.sin(i), 1.5] for i in range(30)]
    assert pose_outliers(fake_rec(centres), by_file(30), SETTINGS) == []


def test_a_jump_is_named():
    centres = [[0.05 * i, 0.0, 1.5] for i in range(30)]
    centres[17] = [0.85, 0.0, -3.5]  # 5 m below its neighbours
    out = pose_outliers(fake_rec(centres), by_file(30), SETTINGS)
    assert [d["ordinal"] for d in out] == [17]
