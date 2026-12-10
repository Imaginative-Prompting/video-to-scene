"""Per-observation follower clearance audit against channel maps eroded by follower radius.

Evaluates observed follower positions against metric channel rasters (``WALL`` / ``CHANNEL`` /
``UNSEEN``) at one or more erosion radii, and assigns transparent, distribution-calibrated
per-frame diagnostic reasons to every miss exceeding a stated intrusion threshold:

- ``blur``: local sharpness in a physical box around the follower below the clip's lower quantile
- ``blur_rim``: sharpness in a wider rim-enclosing box below the clip's lower quantile
- ``occluder``: occluder/hand coverage fraction around the follower above threshold
- ``motion``: frame-to-frame follower or sliding-layer displacement above the clip's upper quantile
- ``view_angle``: viewing obliquity above the clip's upper quantile
- ``low_score``: detector confidence below the clip's lower quantile
- ``unexplained``: any miss without a supported per-frame reason (always explicitly counted)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from v2s.planar.stitch import CHANNEL, UNSEEN


@dataclass(frozen=True)
class ChannelMap:
    """Metric 2D label raster for one sliding layer (``WALL=1``, ``CHANNEL=2``, ``UNSEEN=0``)."""

    layer_id: str
    labels: np.ndarray
    origin_mm: tuple[float, float]  # (x_min_mm, y_max_mm) top-left corner in layer coords
    mm_per_px: float


@dataclass(frozen=True)
class FollowerObservation:
    """One observed follower state in a single frame, in the sliding layer's metric coordinates."""

    clip: str
    ordinal: int
    follower_id: str
    layer_id: str
    x_mm: float
    y_mm: float
    score: float = 1.0
    view_angle_deg: float = 0.0
    sharpness_inner: float | None = None
    sharpness_rim: float | None = None
    prev_follower_disp_mm: float = 0.0
    prev_layer_disp_mm: float = 0.0
    occluder_frac: float = 0.0
    reg_rms_px: float | None = None
    cell: tuple[int, int] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChannelAuditThresholds:
    """Distribution-calibrated thresholds used to tag per-frame miss reasons."""

    sharpness_inner_max: float | None = None
    sharpness_rim_max: float | None = None
    view_angle_min_deg: float = 12.0
    score_max: float = 0.60
    follower_disp_min_mm: float = 0.30
    layer_disp_min_mm: float = 0.80
    occluder_frac_min: float = 0.08

    def to_dict(self) -> dict[str, Any]:
        return {
            "sharpness_inner_max": None if self.sharpness_inner_max is None else round(float(self.sharpness_inner_max), 2),
            "sharpness_rim_max": None if self.sharpness_rim_max is None else round(float(self.sharpness_rim_max), 2),
            "view_angle_min_deg": round(float(self.view_angle_min_deg), 2),
            "score_max": round(float(self.score_max), 3),
            "follower_disp_min_mm": round(float(self.follower_disp_min_mm), 3),
            "layer_disp_min_mm": round(float(self.layer_disp_min_mm), 3),
            "occluder_frac_min": round(float(self.occluder_frac_min), 3),
        }


@dataclass(frozen=True)
class MissAuditRow:
    """Diagnostic record for one observation whose intrusion exceeds the audit threshold."""

    clip: str
    ordinal: int
    follower_id: str
    layer_id: str
    x_mm: float
    y_mm: float
    clearance_mm: float
    intrusion_mm: float
    wall_direction: str
    score: float
    score_pct: float
    view_angle_deg: float
    view_angle_pct: float
    sharpness_inner: float | None
    sharpness_inner_pct: float | None
    sharpness_rim: float | None
    sharpness_rim_pct: float | None
    prev_follower_disp_mm: float
    prev_layer_disp_mm: float
    occluder_frac: float
    reg_rms_px: float | None
    cell: tuple[int, int] | None
    reasons: list[str]
    primary_reason: str
    reasons_with_rim: list[str]
    primary_reason_with_rim: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip": self.clip,
            "ordinal": int(self.ordinal),
            "follower_id": self.follower_id,
            "layer_id": self.layer_id,
            "x_mm": round(float(self.x_mm), 3),
            "y_mm": round(float(self.y_mm), 3),
            "clearance_mm": round(float(self.clearance_mm), 3),
            "intrusion_mm": round(float(self.intrusion_mm), 3),
            "wall_direction": self.wall_direction,
            "score": round(float(self.score), 3),
            "score_pct": round(float(self.score_pct), 1),
            "view_angle_deg": round(float(self.view_angle_deg), 2),
            "view_angle_pct": round(float(self.view_angle_pct), 1),
            "sharpness_inner": None if self.sharpness_inner is None else round(float(self.sharpness_inner), 1),
            "sharpness_inner_pct": None if self.sharpness_inner_pct is None else round(float(self.sharpness_inner_pct), 1),
            "sharpness_rim": None if self.sharpness_rim is None else round(float(self.sharpness_rim), 1),
            "sharpness_rim_pct": None if self.sharpness_rim_pct is None else round(float(self.sharpness_rim_pct), 1),
            "prev_follower_disp_mm": round(float(self.prev_follower_disp_mm), 3),
            "prev_layer_disp_mm": round(float(self.prev_layer_disp_mm), 3),
            "occluder_frac": round(float(self.occluder_frac), 3),
            "reg_rms_px": None if self.reg_rms_px is None else round(float(self.reg_rms_px), 3),
            "cell": None if self.cell is None else [int(self.cell[0]), int(self.cell[1])],
            "reasons": list(self.reasons),
            "primary_reason": self.primary_reason,
            "reasons_with_rim": list(self.reasons_with_rim),
            "primary_reason_with_rim": self.primary_reason_with_rim,
        }


@dataclass(frozen=True)
class ClearanceAuditReport:
    """Full clearance & miss-reason audit result across followers and erosion radii."""

    radii_mm: list[float]
    eval_radius_mm: float
    intrusion_threshold_mm: float
    unseen_as_free: bool
    n_total: int
    in_channel_by_radius: dict[str, dict[str, float]]
    thresholds: ChannelAuditThresholds
    n_misses_above_threshold: int
    counts_by_primary_reason: dict[str, int]
    counts_by_primary_reason_with_rim: dict[str, int]
    counts_any_flag: dict[str, int]
    misses: list[MissAuditRow]

    def to_dict(self) -> dict[str, Any]:
        return {
            "radii_mm": [round(float(r), 3) for r in self.radii_mm],
            "eval_radius_mm": round(float(self.eval_radius_mm), 3),
            "intrusion_threshold_mm": round(float(self.intrusion_threshold_mm), 3),
            "unseen_as_free": bool(self.unseen_as_free),
            "n_total": int(self.n_total),
            "in_channel_by_radius": self.in_channel_by_radius,
            "thresholds": self.thresholds.to_dict(),
            "n_misses_above_threshold": int(self.n_misses_above_threshold),
            "counts_by_primary_reason": dict(self.counts_by_primary_reason),
            "counts_by_primary_reason_with_rim": dict(self.counts_by_primary_reason_with_rim),
            "counts_any_flag": dict(self.counts_any_flag),
            "misses": [m.to_dict() for m in self.misses],
        }


def local_box_sharpness(
    image_bgr: np.ndarray,
    H_img_from_mm: np.ndarray,
    x_mm: float,
    y_mm: float,
    box_mm: float = 6.0,
) -> float:
    """Compute Laplacian variance inside a physical ``box_mm x box_mm`` box around ``(x_mm, y_mm)``
    in the original unwarped camera frame (projected via ``H_img_from_mm``)."""
    p_c = H_img_from_mm @ np.array([float(x_mm), float(y_mm), 1.0], dtype=np.float64)
    p_x = H_img_from_mm @ np.array([float(x_mm) + 0.5 * float(box_mm), float(y_mm), 1.0], dtype=np.float64)
    if abs(p_c[2]) < 1e-12 or abs(p_x[2]) < 1e-12:
        return 0.0
    cx, cy = p_c[0] / p_c[2], p_c[1] / p_c[2]
    half_px = max(6, int(round(float(np.linalg.norm(p_x[:2] / p_x[2] - p_c[:2] / p_c[2])))))
    h, w = image_bgr.shape[:2]
    x0, x1 = max(0, int(round(cx)) - half_px), min(w, int(round(cx)) + half_px + 1)
    y0, y1 = max(0, int(round(cy)) - half_px), min(h, int(round(cy)) + half_px + 1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return 0.0
    patch = image_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def channel_clearance_edt(labels: np.ndarray, mm_per_px: float, unseen_as_free: bool = False) -> np.ndarray:
    """Euclidean distance transform (in mm) to the nearest non-free pixel in a metric label raster."""
    free = (labels == CHANNEL) | ((labels == UNSEEN) if unseen_as_free else False)
    return cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64) * float(mm_per_px)


def wall_direction_from_edt(dt_mm: np.ndarray, row: int, col: int) -> str:
    """Identify the direction toward the nearest wall from the local EDT gradient."""
    h, w = dt_mm.shape
    if not (2 <= row < h - 2 and 2 <= col < w - 2):
        return "border"
    # EDT decreases toward the nearest wall -> negative gradient points toward the wall.
    gx = float(dt_mm[row, col + 2] - dt_mm[row, col - 2])  # >0 means wall is LEFT; <0 means wall is RIGHT
    gy = float(dt_mm[row + 2, col] - dt_mm[row - 2, col])  # >0 means wall is TOP (smaller row); <0 means BOTTOM
    ax, ay = abs(gx), abs(gy)
    if ax < 1e-6 and ay < 1e-6:
        return "interior"
    horiz = "left" if gx > 0 else "right"
    vert = "top" if gy > 0 else "bottom"
    if ax > 2.0 * ay:
        return horiz
    if ay > 2.0 * ax:
        return vert
    return f"corner_{vert}_{horiz}"


def thresholds_from_observations(
    observations: Sequence[FollowerObservation],
    *,
    sharpness_pct: float = 25.0,
    view_angle_pct: float = 90.0,
    score_pct: float = 10.0,
    motion_pct: float = 95.0,
    min_follower_disp_mm: float = 0.30,
    min_layer_disp_mm: float = 0.50,
    occluder_frac_min: float = 0.08,
) -> ChannelAuditThresholds:
    """Derive clip-calibrated diagnostic thresholds directly from the observation distribution."""
    if not observations:
        return ChannelAuditThresholds()
    sh_in = np.array([o.sharpness_inner for o in observations if o.sharpness_inner is not None], dtype=np.float64)
    sh_rm = np.array([o.sharpness_rim for o in observations if o.sharpness_rim is not None], dtype=np.float64)
    angs = np.array([o.view_angle_deg for o in observations], dtype=np.float64)
    scs = np.array([o.score for o in observations], dtype=np.float64)
    vps = np.array([o.prev_follower_disp_mm for o in observations], dtype=np.float64)
    vms = np.array([o.prev_layer_disp_mm for o in observations], dtype=np.float64)
    return ChannelAuditThresholds(
        sharpness_inner_max=float(np.percentile(sh_in, sharpness_pct)) if len(sh_in) else None,
        sharpness_rim_max=float(np.percentile(sh_rm, sharpness_pct)) if len(sh_rm) else None,
        view_angle_min_deg=float(np.percentile(angs, view_angle_pct)),
        score_max=float(np.percentile(scs, score_pct)),
        follower_disp_min_mm=max(float(min_follower_disp_mm), float(np.percentile(vps, motion_pct))),
        layer_disp_min_mm=max(float(min_layer_disp_mm), float(np.percentile(vms, motion_pct))),
        occluder_frac_min=float(occluder_frac_min),
    )


def _pct_rank(val: float, arr: np.ndarray) -> float:
    return float(100.0 * np.mean(arr <= val)) if len(arr) else 0.0


def audit_follower_clearance(
    observations: Sequence[FollowerObservation],
    channel_maps: Mapping[str, ChannelMap],
    radii_mm: Sequence[float] = (0.0, 1.0, 1.5),
    *,
    eval_radius_mm: float | None = None,
    intrusion_threshold_mm: float = 0.62,
    unseen_as_free: bool = False,
    thresholds: ChannelAuditThresholds | None = None,
) -> ClearanceAuditReport:
    """Audit observed follower positions against metric channel maps eroded by follower radius.

    Parameters
    ----------
    observations:
        Per-frame follower observations in each sliding layer's metric coordinates.
    channel_maps:
        Mapping from ``layer_id`` to ``ChannelMap``.
    radii_mm:
        Erosion radii (mm) at which to report in-channel fractions per follower and pooled.
    eval_radius_mm:
        Radius (mm) used to compute intrusions and build the per-frame miss table (defaults to
        ``max(radii_mm)``).
    intrusion_threshold_mm:
        Minimum intrusion ``max(0, eval_radius_mm - clearance_mm)`` to emit a miss row.
    unseen_as_free:
        If True, ``UNSEEN`` pixels are treated as free space; if False (default), as wall.
    thresholds:
        Optional explicit ``ChannelAuditThresholds``; otherwise computed from ``observations``.
    """
    radii = [float(r) for r in radii_mm]
    r_eval = float(eval_radius_mm) if eval_radius_mm is not None else (max(radii) if radii else 0.0)
    thr = thresholds if thresholds is not None else thresholds_from_observations(observations)

    dts = {
        lid: channel_clearance_edt(cm.labels, cm.mm_per_px, unseen_as_free=unseen_as_free)
        for lid, cm in channel_maps.items()
    }

    sh_in_arr = np.array([o.sharpness_inner for o in observations if o.sharpness_inner is not None], dtype=np.float64)
    sh_rm_arr = np.array([o.sharpness_rim for o in observations if o.sharpness_rim is not None], dtype=np.float64)
    ang_arr = np.array([o.view_angle_deg for o in observations], dtype=np.float64)
    sc_arr = np.array([o.score for o in observations], dtype=np.float64)

    # Evaluate clearance for every valid in-bounds observation
    eval_records: list[tuple[FollowerObservation, float, str]] = []
    for o in observations:
        cm = channel_maps.get(o.layer_id)
        if cm is None:
            continue
        dt = dts[o.layer_id]
        col = int(round((o.x_mm - cm.origin_mm[0]) / cm.mm_per_px))
        row = int(round((cm.origin_mm[1] - o.y_mm) / cm.mm_per_px))
        if not (0 <= row < dt.shape[0] and 0 <= col < dt.shape[1]):
            clr = 0.0
            wdir = "border"
        else:
            clr = float(dt[row, col])
            wdir = wall_direction_from_edt(dt, row, col)
        eval_records.append((o, clr, wdir))

    # In-channel share per follower and overall at every requested radius
    followers = sorted({o.follower_id for o, _, _ in eval_records})
    in_channel_by_radius: dict[str, dict[str, float]] = {}
    for r in radii:
        rk = f"{r:.2f}"
        per_f: dict[str, float] = {}
        for fid in followers:
            sub = [clr for o, clr, _ in eval_records if o.follower_id == fid]
            per_f[fid] = round(100.0 * sum(1 for c in sub if c >= r - 1e-9) / max(len(sub), 1), 2)
        all_c = [clr for _, clr, _ in eval_records]
        per_f["all"] = round(100.0 * sum(1 for c in all_c if c >= r - 1e-9) / max(len(all_c), 1), 2)
        in_channel_by_radius[rk] = per_f

    # Per-frame diagnostic reasons for every miss exceeding intrusion_threshold_mm at r_eval
    misses: list[MissAuditRow] = []
    counts_primary: dict[str, int] = {}
    counts_primary_rim: dict[str, int] = {}
    counts_any: dict[str, int] = {
        "blur": 0,
        "blur_rim": 0,
        "occluder": 0,
        "motion": 0,
        "view_angle": 0,
        "low_score": 0,
        "unexplained": 0,
        "unexplained_with_rim": 0,
    }

    for o, clr, wdir in eval_records:
        intr = max(0.0, r_eval - clr)
        if intr <= intrusion_threshold_mm + 1e-9:
            continue
        reasons_inner: list[str] = []
        reasons_rim: list[str] = []

        if o.sharpness_inner is not None and thr.sharpness_inner_max is not None and o.sharpness_inner < thr.sharpness_inner_max:
            reasons_inner.append("blur")
            reasons_rim.append("blur")
            counts_any["blur"] += 1
        elif o.sharpness_rim is not None and thr.sharpness_rim_max is not None and o.sharpness_rim < thr.sharpness_rim_max:
            reasons_rim.append("blur_rim")
        if o.sharpness_rim is not None and thr.sharpness_rim_max is not None and o.sharpness_rim < thr.sharpness_rim_max:
            counts_any["blur_rim"] += 1

        if o.occluder_frac >= thr.occluder_frac_min:
            reasons_inner.append("occluder")
            reasons_rim.append("occluder")
            counts_any["occluder"] += 1

        if o.prev_follower_disp_mm >= thr.follower_disp_min_mm or o.prev_layer_disp_mm >= thr.layer_disp_min_mm:
            reasons_inner.append("motion")
            reasons_rim.append("motion")
            counts_any["motion"] += 1

        if o.view_angle_deg >= thr.view_angle_min_deg:
            reasons_inner.append("view_angle")
            reasons_rim.append("view_angle")
            counts_any["view_angle"] += 1

        if o.score <= thr.score_max:
            reasons_inner.append("low_score")
            reasons_rim.append("low_score")
            counts_any["low_score"] += 1

        if not reasons_inner:
            reasons_inner = ["unexplained"]
            counts_any["unexplained"] += 1
        if not reasons_rim:
            reasons_rim = ["unexplained"]
            counts_any["unexplained_with_rim"] += 1

        counts_primary[reasons_inner[0]] = counts_primary.get(reasons_inner[0], 0) + 1
        counts_primary_rim[reasons_rim[0]] = counts_primary_rim.get(reasons_rim[0], 0) + 1

        misses.append(
            MissAuditRow(
                clip=o.clip,
                ordinal=o.ordinal,
                follower_id=o.follower_id,
                layer_id=o.layer_id,
                x_mm=o.x_mm,
                y_mm=o.y_mm,
                clearance_mm=clr,
                intrusion_mm=intr,
                wall_direction=wdir,
                score=o.score,
                score_pct=_pct_rank(o.score, sc_arr),
                view_angle_deg=o.view_angle_deg,
                view_angle_pct=_pct_rank(o.view_angle_deg, ang_arr),
                sharpness_inner=o.sharpness_inner,
                sharpness_inner_pct=None if o.sharpness_inner is None else _pct_rank(o.sharpness_inner, sh_in_arr),
                sharpness_rim=o.sharpness_rim,
                sharpness_rim_pct=None if o.sharpness_rim is None else _pct_rank(o.sharpness_rim, sh_rm_arr),
                prev_follower_disp_mm=o.prev_follower_disp_mm,
                prev_layer_disp_mm=o.prev_layer_disp_mm,
                occluder_frac=o.occluder_frac,
                reg_rms_px=o.reg_rms_px,
                cell=o.cell,
                reasons=reasons_inner,
                primary_reason=reasons_inner[0],
                reasons_with_rim=reasons_rim,
                primary_reason_with_rim=reasons_rim[0],
            )
        )

    misses.sort(key=lambda m: (-m.intrusion_mm, m.clip, m.ordinal, m.follower_id))
    return ClearanceAuditReport(
        radii_mm=radii,
        eval_radius_mm=r_eval,
        intrusion_threshold_mm=float(intrusion_threshold_mm),
        unseen_as_free=bool(unseen_as_free),
        n_total=len(eval_records),
        in_channel_by_radius=in_channel_by_radius,
        thresholds=thr,
        n_misses_above_threshold=len(misses),
        counts_by_primary_reason=counts_primary,
        counts_by_primary_reason_with_rim=counts_primary_rim,
        counts_any_flag=counts_any,
        misses=misses,
    )
