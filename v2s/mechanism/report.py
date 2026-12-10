"""Diagnostics, footage-state validation, and OpenCV check-plot rendering for mechanism searches."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from .channels import RasterChannel
from .model import Mechanism, StateCheck
from .search import SearchResult


def validate_measured_states(
    mechanism: Mechanism,
    measured_states: Sequence[Mapping[str, float] | Sequence[float] | np.ndarray],
    *,
    frame_ids: Sequence[int | str] | None = None,
) -> dict:
    """Validate every measured state from footage against `mechanism`.

    Returns a JSON-serializable report listing total frames, allowed/blocked counts,
    worst clearance, and every blocked frame with exact pin, wall, and local position.
    """
    n = len(measured_states)
    blocked: list[dict] = []
    unseen_frames: list[dict] = []
    min_clearance = float("inf")

    for i, raw_q in enumerate(measured_states):
        fid = frame_ids[i] if frame_ids is not None else i
        q = mechanism.state_from_dict(raw_q) if isinstance(raw_q, Mapping) else np.asarray(raw_q, dtype=np.float64)
        chk: StateCheck = mechanism.check_state(q)
        if chk.in_unseen:
            unseen_frames.append({"frame": fid, "pairs": [list(p) for p in chk.in_unseen]})
        if not chk.allowed:
            v_list = []
            for v in chk.violations:
                if v.clearance < min_clearance:
                    min_clearance = v.clearance
                v_list.append(
                    {
                        "follower": v.follower_id,
                        "channel": v.channel_id,
                        "wall": v.wall_name,
                        "reason": v.reason,
                        "clearance": round(float(v.clearance), 5),
                        "local_uv": [round(float(v.local_pos[0]), 4), round(float(v.local_pos[1]), 4)],
                        "message": v.describe(),
                    }
                )
            blocked.append(
                {
                    "frame": fid,
                    "state": {k: round(float(val), 5) for k, val in mechanism.expand_joints(q).items()},
                    "violations": v_list,
                }
            )

    return {
        "total_frames": n,
        "allowed_frames": n - len(blocked),
        "blocked_frames": len(blocked),
        "all_allowed": len(blocked) == 0,
        "worst_violation_clearance": None if min_clearance == float("inf") else round(min_clearance, 5),
        "unseen_frame_count": len(unseen_frames),
        "blocked": blocked,
        "unseen_frames": unseen_frames,
    }


def render_channel_check(
    mechanism: Mechanism,
    channel_id: str,
    out_path: str | Path,
    *,
    path: Sequence[np.ndarray] | None = None,
    measured_states: Sequence[np.ndarray] | None = None,
    scale: int = 2,
) -> Path:
    """Render a raster channel with eroded free-space contour, measured states (green=ok, red=blocked),
    and found solve path (blue/orange per follower) into a PNG check image.
    """
    cb = mechanism.channels[channel_id]
    ch = cb.channel
    if not isinstance(ch, RasterChannel):
        raise TypeError(f"render_channel_check currently requires a RasterChannel, got {type(ch).__name__}")

    h, w = ch.height, ch.width
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Wall = dark grey, free = off-white, unseen = amber-tint
    img[ch.mask == 0] = (45, 45, 50)
    img[ch.mask == 1] = (235, 235, 230)
    img[ch.mask == 2] = (140, 175, 210)

    # Identify followers bound to this channel
    followers = [f for f in mechanism.followers.values() if channel_id in f.channels]
    if followers:
        r_ref = followers[0].radius
        eroded = ch.sdf >= r_ref - 1e-9
        # Highlight eroded safe corridor softly in light mint
        img[eroded] = (210, 245, 220)

    if scale > 1:
        img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    def uv_to_px(u: float, v: float) -> tuple[int, int]:
        fx, fy = ch._to_pixel_coords(u, v)
        return int(round((fx + 0.5) * scale)), int(round((fy + 0.5) * scale))

    # Draw measured states
    if measured_states:
        for q in measured_states:
            poses = mechanism.body_poses(q)
            chk = mechanism.check_state(q)
            bad_followers = {v.follower_id for v in chk.violations if v.channel_id == channel_id}
            for f in followers:
                u, v = mechanism.follower_local_uv(poses, f, cb)
                px = uv_to_px(u, v)
                col = (40, 40, 230) if f.id in bad_followers else (40, 170, 50)
                cv2.circle(img, px, max(2, scale), col, -1, cv2.LINE_AA)

    # Draw found solve path per follower
    palette = [(210, 110, 0), (0, 130, 230), (170, 60, 190), (0, 170, 170)]
    if path and len(path) >= 2:
        for fi, f in enumerate(followers):
            col = palette[fi % len(palette)]
            pts = []
            for q in path:
                poses = mechanism.body_poses(q)
                u, v = mechanism.follower_local_uv(poses, f, cb)
                pts.append(uv_to_px(u, v))
            arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [arr], False, col, max(2, scale), cv2.LINE_AA)
            cv2.circle(img, pts[0], max(4, 2 * scale), (0, 180, 0), -1, cv2.LINE_AA)
            cv2.circle(img, pts[-1], max(4, 2 * scale), (0, 0, 230), -1, cv2.LINE_AA)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


def summarize_search(result: SearchResult, validation: dict | None = None) -> dict:
    """Create a concise machine-readable summary dictionary for a search + optional footage validation."""
    out = {
        "found": result.found,
        "grid_shape": list(result.grid_shape),
        "total_grid_states": result.total_grid_states,
        "reachable_count": result.reachable_count,
        "path_waypoints": len(result.path),
        "path_length": None if not result.found else round(float(result.path_length), 5),
        "visited_unseen": result.visited_unseen,
        "dof_bounds_reached": {
            k: [round(float(lo), 5), round(float(hi), 5)] for k, (lo, hi) in result.dof_bounds_reached.items()
        },
        "start_allowed": result.start_check.allowed,
        "start_violations": [v.describe() for v in result.start_check.violations],
    }
    if validation is not None:
        out["footage_validation"] = validation
    return out
