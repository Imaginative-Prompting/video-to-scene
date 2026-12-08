"""Registering new images (a running clip's frames, held-out photos) into a solved reconstruction.

One descriptor per 3D point (the mean of its observations' SIFT descriptors), each new image's SIFT matched to those
with a ratio test, then COLMAP's LO-RANSAC absolute pose and refinement. A moving part's features fall out as
outliers, so a running machine registers on everything around it.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc


def _unit(D: np.ndarray) -> np.ndarray:
    D = D.astype(np.float32)
    return D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)


@dataclass
class PointIndex:
    ids: np.ndarray          # point3D ids
    xyz: np.ndarray          # [n, 3], the reconstruction's frame
    desc: np.ndarray         # [n, 128], unit length
    matcher: cv2.FlannBasedMatcher

    @classmethod
    def build(cls, rec: pc.Reconstruction, database: Path, min_track: int = 2) -> "PointIndex":
        db = pc.Database.open(str(database))
        try:
            per_image = {iid: _unit(np.asarray(db.read_descriptors(iid).data)) for iid in rec.images}
        finally:
            db.close()
        ids, xyz, desc = [], [], []
        for pid, p in rec.points3D.items():
            els = p.track.elements
            if len(els) < min_track:
                continue
            d = np.mean([per_image[e.image_id][e.point2D_idx] for e in els], axis=0)
            ids.append(pid)
            xyz.append(p.xyz)
            desc.append(d)
        desc = _unit(np.array(desc))
        m = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
        m.add([desc])
        m.train()
        return cls(np.array(ids), np.array(xyz), desc, m)


_EXTRACTORS: dict = {}


def sift(gray: np.ndarray, max_size: int, max_features: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """SIFT keypoints (x, y in pixels, COLMAP's convention: pixel centres at +0.5) and unit descriptors."""
    key = (max_size, max_features)
    if key not in _EXTRACTORS:
        opts = pc.FeatureExtractionOptions(max_image_size=max_size, num_threads=4, use_gpu=False)
        opts.sift.max_num_features = max_features
        with warnings.catch_warnings():  # pc.Sift takes an array; its successor wants a Bitmap (pycolmap is pinned)
            warnings.simplefilter("ignore", DeprecationWarning)
            _EXTRACTORS[key] = pc.Sift(opts)
    kp, d = _EXTRACTORS[key].extract(np.ascontiguousarray(gray))
    return np.asarray(kp)[:, :2].astype(np.float64), _unit(np.asarray(d))


@dataclass
class Registration:
    ok: bool
    matches: int
    inliers: int
    cam_from_world: pc.Rigid3d | None
    camera: pc.Camera
    error_px: float          # median reprojection error of the inliers
    why: str = ""

    @property
    def center(self) -> np.ndarray | None:
        return None if self.cam_from_world is None else self.cam_from_world.inverse().translation


def register(gray: np.ndarray, index: PointIndex, camera: pc.Camera, ratio: float = 0.8, max_error_px: float = 4.0,
             min_inliers: int = 40, refine_focal: bool = False) -> Registration:
    """One image's pose in the reconstruction's frame. `camera` sets the intrinsics (refined only with refine_focal)."""
    cam = pc.Camera(model=camera.model, width=gray.shape[1], height=gray.shape[0], params=camera.params)
    pts, d = sift(gray, max(gray.shape))
    if len(d) < 8:
        return Registration(False, 0, 0, None, cam, float("nan"), "no features")
    knn = index.matcher.knnMatch(d, k=2)
    good = [(m[0].queryIdx, m[0].trainIdx) for m in knn if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if len(good) < min_inliers:
        return Registration(False, len(good), 0, None, cam, float("nan"), f"{len(good)} matches")
    q, t = np.array(good).T
    p2, p3 = pts[q], index.xyz[t]
    est = pc.AbsolutePoseEstimationOptions()
    est.ransac.max_error = max_error_px
    est.ransac.random_seed = 0
    est.estimate_focal_length = refine_focal
    ref = pc.AbsolutePoseRefinementOptions()
    ref.refine_focal_length = refine_focal
    ref.refine_extra_params = False
    out = pc.estimate_and_refine_absolute_pose(p2, p3, cam, est, ref)
    if out is None:
        return Registration(False, len(good), 0, None, cam, float("nan"), "no pose")
    mask = np.asarray(out["inlier_mask"]).ravel().astype(bool)
    pose = out["cam_from_world"]
    proj = cam.img_from_cam((pose * p3[mask]))
    err = float(np.median(np.linalg.norm(proj - p2[mask], axis=1))) if mask.any() else float("nan")
    ok = int(mask.sum()) >= min_inliers
    return Registration(ok, len(good), int(mask.sum()), pose, cam, err,
                        "" if ok else f"{int(mask.sum())} inliers of {len(good)} matches")
