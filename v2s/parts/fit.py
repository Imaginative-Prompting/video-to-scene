"""Part sizes fitted to the silhouettes in the solved frames.

Dense points measure where a part is well, and its size badly: points bunch on the faces the camera saw and stereo
noise widens every spread (on the sample, a percentile spread read the spokes 7.5 cm wide, and a half-maximum width
read them 2.5 cm; the frames show neither). So a build script measures where things are and a starting size in the
dense cloud, then lets this fit each size to the frames: the model is drawn from a set of solved cameras and every
size is moved, one at a time, to where the model's silhouette sits closest to the photo edges running its way
(v2s.edges). These are the frames the model is built from; the held-out photos stay out of it, for stage 9 to judge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from v2s.edges import EdgeField, silhouette
from v2s.render import part_ids


@dataclass
class FitResult:
    params: dict
    start: dict
    score_start_px: float
    score_px: float
    frames: int
    scale: float
    history: list = field(default_factory=list)

    def how(self, key: str, unit: float = 100.0, suffix: str = " cm") -> str:
        """One line for a part's `how`: the fitted value and where it started."""
        return (f"fitted to the silhouettes in {self.frames} solved frames: {self.params[key] * unit:.1f}{suffix} "
                f"(from {self.start[key] * unit:.1f}{suffix} in the dense points)")


class SilhouetteFit:
    def __init__(self, views_frames: list, scale: float = 0.5, min_outline_px: int = 200):
        """views_frames: (View, image) pairs, the image at the View's camera size (the proxy frames)."""
        self.items = []
        for view, img in views_frames:
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            self.items.append((view, EdgeField(small), (view.camera.width, view.camera.height)))
        self.scale = scale
        self.min_outline_px = min_outline_px

    def score(self, meshes: list, truncate_px: float = 10.0) -> float:
        """Mean over frames of the mean distance (px at this fit's scale, each capped at `truncate_px` so a part out
        in the clutter can't dominate) from the silhouette to edges running its way; a median would plateau over
        neighbouring sizes. Frames where the model is barely in view are left out."""
        per = []
        for view, fld, size in self.items:
            ids, _ = part_ids(view, meshes, size, scale=self.scale)
            ys, xs, ob, _ = silhouette(ids)
            if len(xs) >= self.min_outline_px:
                per.append(float(np.minimum(fld.chamfer(ys, xs, ob), truncate_px).mean()))
        return float(np.mean(per)) if per else float("inf")

    def fit(self, make: Callable[[dict], list], start: dict, ranges: dict, steps: int = 9,
            rounds: int = 2) -> FitResult:
        """Coordinate descent: each size in `ranges` ({key: (lo, hi)}) tried at `steps` values with the others held,
        the best kept; the second round searches a narrower range round each best. `make(params)` returns meshes."""
        p = dict(start)
        s0 = best = self.score(make(p))
        hist = []
        span = {k: (float(lo), float(hi)) for k, (lo, hi) in ranges.items()}
        for rnd in range(rounds):
            for k, (lo, hi) in span.items():
                for v in np.linspace(lo, hi, steps):
                    q = dict(p, **{k: float(v)})
                    s = self.score(make(q))
                    if s < best - 1e-6:
                        best, p = s, q
                hist.append((rnd, k, p[k], best))
            step = {k: (hi - lo) / (steps - 1) for k, (lo, hi) in span.items()}
            span = {k: (max(span[k][0], p[k] - step[k]), min(span[k][1], p[k] + step[k])) for k in span}
        return FitResult(params=p, start=dict(start), score_start_px=s0, score_px=best, frames=len(self.items),
                         scale=self.scale, history=hist)
