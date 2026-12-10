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


def _smootherstep(x: float) -> float:
    c = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
    return c * c * c * (c * (c * 6.0 - 15.0) + 10.0)


def _pulse(t: float, t_in0: float, t_in1: float, t_out0: float, t_out1: float) -> float:
    """Smooth 0 -> 1 -> 0 envelope with quintic C2 ease-in and ease-out."""
    if t <= t_in0 or t >= t_out1:
        return 0.0
    if t < t_in1:
        return _smootherstep((t - t_in0) / max(t_in1 - t_in0, 1e-9))
    if t <= t_out0:
        return 1.0
    return 1.0 - _smootherstep((t - t_out0) / max(t_out1 - t_out0, 1e-9))


def _solve_box_fit_distance(
    box_size: Sequence[float],
    direction: Sequence[float],
    fov_deg: float,
    aspect: float,
    fill_h: float,
    fill_w: float,
) -> float:
    hx = max(float(box_size[0]) * 0.5, 1e-4)
    hy = max(float(box_size[1]) * 0.5, 1e-4)
    hz = max(float(box_size[2]) * 0.5, 1e-4)
    dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
    rx, ry, rz = dz, 0.0, -dx
    r_len = float(np.hypot(rx, rz))
    if r_len > 1e-9:
        rx /= r_len
        rz /= r_len
    else:
        rx, ry, rz = 1.0, 0.0, 0.0
    ux = dy * rz - dz * ry
    uy = dz * rx - dx * rz
    uz = dx * ry - dy * rx

    proj_r = abs(rx) * hx + abs(ry) * hy + abs(rz) * hz
    proj_u = abs(ux) * hx + abs(uy) * hy + abs(uz) * hz
    proj_d = abs(dx) * hx + abs(dy) * hy + abs(dz) * hz

    tan_v = float(np.tan(np.deg2rad(fov_deg) * 0.5))
    tan_h = tan_v * aspect
    dist_v = proj_u / (fill_h * tan_v) + proj_d * 0.45
    dist_h = proj_r / (fill_w * tan_h) + proj_d * 0.45
    return max(dist_v, dist_h)


def build_oneshot_sequence(
    center_gltf: Sequence[float],
    box_size_gltf: Sequence[float],
    *,
    sequence_id: str = "oneshot",
    name: str = "One-Shot Sequence",
    explode_track: str = "explode",
    solve_track: str = "solve",
    release_track: str = "release",
    reverse_track: str = "reverse_to_locked",
    explode_height: float | None = None,
    release_reach: float | None = None,
    duration: float = 24.0,
    fps: int = 30,
    fov: float = 34.0,
    aspect: float = 16.0 / 9.0,
    beats: Sequence[float] = (3.0, 6.0, 8.0, 3.0, 4.0),
) -> dict:
    """Build a general 5-beat named sequence JSON timeline with one continuous smooth camera path.

    Beats (default 24 s total):
      1. Assembled & locked, slow 3/4 orbit (~3 s)
      2. Explode along stack normal (+Y in glTF), hold, reassemble (~6 s)
      3. Found solve: camera glides close and frontal so channels & pins read clearly (~8 s)
      4. Release: check layer / back plate lift, shackle rises & swings out (~3 s)
      5. Reverse back to locked, faster (~4 s)

    `center_gltf` and `box_size_gltf` are the assembled model's bounding box in glTF (+Y up)
    meters, so any planar lock or ply stack drops straight in as data.
    """
    if len(beats) != 5 or any(b <= 0 for b in beats):
        raise ValueError("beats must contain 5 positive durations")
    b_sum = float(sum(beats))
    scale = float(duration) / b_sum
    b = [float(x) * scale for x in beats]
    t0 = 0.0
    t1 = t0 + b[0]
    t2 = t1 + b[1]
    t3 = t2 + b[2]
    t4 = t3 + b[3]
    t5 = float(duration)

    cx, cy, cz = float(center_gltf[0]), float(center_gltf[1]), float(center_gltf[2])
    sx, sy, sz = (
        max(float(box_size_gltf[0]), 1e-4),
        max(float(box_size_gltf[1]), 1e-4),
        max(float(box_size_gltf[2]), 1e-4),
    )
    horiz = max(sx, sz)
    exp_h = float(explode_height) if explode_height is not None else max(sy * 3.5, horiz * 0.55)
    rel_r = float(release_reach) if release_reach is not None else horiz * 0.36

    # Uniformly spaced camera keyframes every 0.75 s for smooth C1/C2 Catmull-Rom motion
    n_steps = max(16, int(round(t5 / 0.75)))
    t_exp_mid = 0.5 * (t1 + t2)
    t_exp_in1 = t1 + 0.34 * b[1]
    t_exp_out0 = t1 + 0.66 * b[1]

    # Smooth monotone-piecewise azimuth curve:
    #   [0, t_exp_mid]:  -36 -> +34 deg (3/4 hero orbit into 3/4 explode profile, zero vel at ends)
    #   [t_exp_mid, t5]: +34 -> -36 deg in ONE continuous return (arrives near frontal by t2,
    #                    drifts gently across frontal +7 -> -7 during solve, opens to -26 for
    #                    release, settles gently to -36 at t5 — zero sudden reversals!)
    def _az_deg_at(t_val: float) -> float:
        if t_val <= t_exp_mid:
            return -36.0 + 70.0 * _smootherstep(t_val / max(t_exp_mid, 1e-9))
        # Blend two monotone C2 transitions so we reach +8 deg around t2+0.5 and hold gentle drift across solve
        t_solve_a = t2 + 0.08 * b[2]
        t_solve_b = t3 - 0.06 * b[2]
        if t_val <= t_solve_a:
            u = (t_val - t_exp_mid) / max(t_solve_a - t_exp_mid, 1e-9)
            # Smoothstep with zero slope at t_exp_mid, gentle slope matching solve drift at t_solve_a
            return 34.0 - 26.0 * (u * u * (3.0 - 2.0 * u))
        if t_val <= t_solve_b:
            u = (t_val - t_solve_a) / max(t_solve_b - t_solve_a, 1e-9)
            return 8.0 - 16.0 * u
        u = (t_val - t_solve_b) / max(t5 - t_solve_b, 1e-9)
        return -8.0 - 28.0 * (u * u * (3.0 - 2.0 * u))

    keyframes: list[dict] = []
    for i in range(n_steps + 1):
        t = t5 * (i / n_steps)
        az_deg = _az_deg_at(t)

        # Smooth beat envelopes
        env_exp = _pulse(t, t1 - 0.3, t_exp_in1 + 0.2, t_exp_out0 - 0.2, t2 + 0.3)
        env_solve = _pulse(t, t2 - 0.8, t2 + 1.1, t3 - 0.8, t3 + 0.7)
        env_rel = _pulse(t, t3 - 0.5, t3 + 1.0, t4 + 0.3, t5 - 0.4)

        # Elevation (deg): 36 hero -> 22 low 3/4 explode -> 70 close frontal solve -> 40 release -> 36 hero
        el_deg = 36.0 - 14.0 * env_exp + 34.0 * env_solve + 4.0 * env_rel

        # Dynamic bounding box & target follow the active beat cleanly (~62-76% viewport fill)
        cur_box = [
            sx + 0.14 * rel_r * env_rel,
            sy + exp_h * env_exp,
            sz + rel_r * env_rel,
        ]
        fill_h = 0.72 + 0.08 * env_solve + 0.02 * env_exp + 0.02 * env_rel
        fill_w = 0.80 + 0.04 * env_solve

        az = float(np.deg2rad(az_deg))
        el = float(np.deg2rad(el_deg))
        cos_el = float(np.cos(el))
        direction = [float(np.sin(az) * cos_el), float(np.sin(el)), float(np.cos(az) * cos_el)]
        dist = _solve_box_fit_distance(cur_box, direction, fov, aspect, fill_h, fill_w)

        tx = cx
        ty = cy + 0.42 * exp_h * env_exp
        tz = cz - 0.32 * rel_r * env_rel

        keyframes.append({
            "t": round(t, 4),
            "pos": [
                round(tx + direction[0] * dist, 6),
                round(ty + direction[1] * dist, 6),
                round(tz + direction[2] * dist, 6),
            ],
            "target": [round(tx, 6), round(ty, 6), round(tz, 6)],
            "fov": round(float(fov), 3),
        })

    return {
        "id": sequence_id,
        "name": name,
        "duration": round(t5, 4),
        "fps": int(fps),
        "aspect": round(float(aspect), 6),
        "segments": [
            {"start": round(t0, 4), "end": round(t1, 4), "track": None, "label": "Assembled & locked"},
            {"start": round(t1, 4), "end": round(t2, 4), "track": explode_track, "ease": "linear", "label": "Explode, hold & reassemble"},
            {"start": round(t2, 4), "end": round(t3, 4), "track": solve_track, "ease": "smoothstep", "label": "Found solve"},
            {"start": round(t3, 4), "end": round(t4, 4), "track": release_track, "ease": "smoothstep", "label": "Release & shackle swing"},
            {"start": round(t4, 4), "end": round(t5, 4), "track": reverse_track, "ease": "smoothstep", "label": "Reverse to locked"},
        ],
        "camera": {
            "duration": round(t5, 4),
            "interpolation": "catmullrom",
            "keyframes": keyframes,
        },
    }
