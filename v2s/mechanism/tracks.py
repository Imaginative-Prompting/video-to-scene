"""Export state-space paths and exploded views into `mechanism.json` v2 keyframed tracks."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .model import Mechanism


def path_to_track(
    mechanism: Mechanism,
    path: Sequence[Sequence[float] | np.ndarray],
    *,
    track_id: str = "solve",
    speed: float = 0.05,
    min_segment_dt: float = 0.02,
    interpolation: str = "linear",
    hold_start: float = 0.0,
    hold_end: float = 0.0,
    round_digits: int = 6,
) -> dict:
    """Convert a continuous DOF path into a `mechanism.json` v2 keyframed track.

    Populates every joint (both independent and coupled) at each keyframe so the JS engine
    and viewer can play it directly without needing separate coupling evaluation.
    """
    if len(path) == 0:
        raise ValueError("path must contain at least one state")
    if speed <= 0:
        raise ValueError("speed must be > 0")

    def joints_dict(q: Sequence[float] | np.ndarray) -> dict[str, float]:
        expanded = mechanism.expand_joints(q)
        return {k: round(float(v), round_digits) for k, v in expanded.items()}

    keyframes: list[dict] = []
    t = 0.0
    keyframes.append({"t": round(t, 6), "joints": joints_dict(path[0])})
    if hold_start > 0:
        t += hold_start
        keyframes.append({"t": round(t, 6), "joints": joints_dict(path[0])})

    for i in range(1, len(path)):
        prev = np.asarray(path[i - 1], dtype=np.float64)
        cur = np.asarray(path[i], dtype=np.float64)
        dist = float(np.linalg.norm(cur - prev))
        dt = max(dist / speed, min_segment_dt) if dist > 1e-12 else min_segment_dt
        t += dt
        keyframes.append({"t": round(t, 6), "joints": joints_dict(cur)})

    if hold_end > 0:
        t += hold_end
        keyframes.append({"t": round(t, 6), "joints": joints_dict(path[-1])})

    return {
        "id": track_id,
        "interpolation": interpolation,
        "duration": round(t, 6),
        "keyframes": keyframes,
    }


def reverse_track(track: Mapping, *, track_id: str | None = None) -> dict:
    """Return an exact time-reversed copy of a keyframed track (e.g. solved -> locked)."""
    kfs = track["keyframes"]
    if not kfs:
        raise ValueError("track has no keyframes")
    total = float(kfs[-1]["t"])
    rev_kfs = []
    for kf in reversed(kfs):
        entry = {"t": round(total - float(kf["t"]), 6)}
        if "joints" in kf:
            entry["joints"] = dict(kf["joints"])
        if "bodies" in kf:
            entry["bodies"] = {bid: dict(val) for bid, val in kf["bodies"].items()}
        rev_kfs.append(entry)
    return {
        "id": track_id or f"{track['id']}_reverse",
        "interpolation": track.get("interpolation", "linear"),
        "duration": round(total, 6),
        "keyframes": rev_kfs,
    }


def concat_tracks(
    tracks: Sequence[Mapping],
    *,
    track_id: str = "sequence",
    pause_between: float = 0.0,
) -> dict:
    """Concatenate multiple keyframed tracks sequentially into one deterministic track."""
    if not tracks:
        raise ValueError("tracks must be non-empty")
    out_kfs: list[dict] = []
    t_offset = 0.0
    for idx, tr in enumerate(tracks):
        kfs = tr["keyframes"]
        if not kfs:
            continue
        if idx > 0 and pause_between > 0:
            t_offset += pause_between
        for j, kf in enumerate(kfs):
            t = round(t_offset + float(kf["t"]), 6)
            entry = {"t": t}
            if "joints" in kf:
                entry["joints"] = dict(kf["joints"])
            if "bodies" in kf:
                entry["bodies"] = {bid: dict(val) for bid, val in kf["bodies"].items()}
            # Avoid duplicate timestamp at seam unless pause_between > 0
            if out_kfs and j == 0 and abs(t - out_kfs[-1]["t"]) < 1e-9:
                out_kfs[-1] = entry
            else:
                out_kfs.append(entry)
        t_offset += float(kfs[-1]["t"])
    return {
        "id": track_id,
        "interpolation": tracks[0].get("interpolation", "linear"),
        "duration": out_kfs[-1]["t"] if out_kfs else 0.0,
        "keyframes": out_kfs,
    }


def explode_track(
    assembled_poses: Mapping[str, Sequence[float]],
    exploded_poses: Mapping[str, Sequence[float]],
    *,
    track_id: str = "explode",
    duration: float = 1.5,
    hold_exploded: float = 1.0,
    reassemble: bool = False,
    interpolation: str = "smoothstep",
) -> dict:
    """Build a keyframed body-pose track for an exploded view (and optional reassembly)."""
    b0 = {bid: {"pos": [round(float(x), 6) for x in pos]} for bid, pos in assembled_poses.items()}
    b1 = {bid: {"pos": [round(float(x), 6) for x in pos]} for bid, pos in exploded_poses.items()}
    kfs = [
        {"t": 0.0, "bodies": b0},
        {"t": round(duration, 6), "bodies": b1},
    ]
    t = duration
    if hold_exploded > 0:
        t += hold_exploded
        kfs.append({"t": round(t, 6), "bodies": b1})
    if reassemble:
        t += duration
        kfs.append({"t": round(t, 6), "bodies": b0})
    return {
        "id": track_id,
        "interpolation": interpolation,
        "duration": round(t, 6),
        "keyframes": kfs,
    }
