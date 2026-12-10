"""End-to-end Slo-mo putt measurement, check pictures, and CLI.

Runs all motion measurements on one braced Slo-mo clip (from a video file, a Stage 1 frames folder, or in-memory
frames):
  1. Tape flag sub-pixel track (with explicit occlusion gaps),
  2. Disc outline ellipses, 3D circle pose (2 branches -> disambiguated by continuity & gravity), and entry velocity /
     spin axis before first contact,
  3. Chain region motion-energy curve (noise-floor subtracted and disc-excluded) and 5% settle time,
  4. Post-stop damped-sinusoid swing fit (period and decay time to 1/3),
  5. Outcome (in_tray / on_floor / elsewhere) and rest time.

Writes `putt.json` (every value with uncertainty) and check pictures (`flag_track.jpg`, `flag_swing.png`,
`disc_ellipses.jpg`, `chain_energy.png`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pycolmap as pc

from v2s import video
from v2s.motion.chains import (
    ChainEnergy,
    PuttOutcome,
    compute_chain_motion_energy,
    determine_outcome,
    rois_from_parts,
)
from v2s.motion.disc import DEFAULT_DISC_DIAMETER_M, DiscTrack, track_disc
from v2s.motion.flag import FlagTrack, SwingFit, fit_damped_swing, track_flag
from v2s.project import read_json, write_json

# Okabe-Ito colorblind-safe RGB palette (converted to BGR via [::-1] for OpenCV).
OKABE_RGB = [
    (230, 159, 0),    # 0 orange
    (86, 180, 233),   # 1 sky blue
    (0, 158, 115),    # 2 bluish green
    (240, 228, 66),   # 3 yellow
    (0, 114, 178),    # 4 blue
    (213, 94, 0),     # 5 vermilion
    (204, 121, 167),  # 6 reddish purple
]


def _bgr(idx: int) -> tuple[int, int, int]:
    r, g, b = OKABE_RGB[idx % len(OKABE_RGB)]
    return (b, g, r)


# ---------------------------------------------------------------- check pictures

def draw_flag_track(ref_bgr: np.ndarray, track: FlagTrack, swing: SwingFit | None = None,
                    roi: Sequence[int] | None = None) -> np.ndarray:
    """Draw the flag's 2D trajectory over a reference frame, marking gaps explicitly."""
    img = ref_bgr.copy()
    if roi is not None:
        cv2.rectangle(img, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), _bgr(1), 2, cv2.LINE_AA)

    pts = []
    for f in track.frames:
        if f.valid and f.x is not None and f.y is not None:
            pts.append((f.ordinal, int(round(f.x)), int(round(f.y))))
        else:
            pts.append((f.ordinal, None, None))

    # Draw contiguous valid segments in sky-blue -> orange progression; mark gap endpoints in vermilion.
    n = max(len(pts), 1)
    prev = None
    in_gap = False
    for i, (_, x, y) in enumerate(pts):
        if x is None or y is None:
            if prev is not None and not in_gap:
                cv2.drawMarker(img, prev, _bgr(5), cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
            in_gap = True
            continue
        cur = (x, y)
        if prev is not None and not in_gap:
            frac = i / n
            col = tuple(int(round((1 - frac) * _bgr(1)[c] + frac * _bgr(0)[c])) for c in range(3))
            cv2.line(img, prev, cur, col, 2, cv2.LINE_AA)
        elif prev is not None and in_gap:
            # Dashed-style marker at re-acquisition after gap.
            cv2.drawMarker(img, cur, _bgr(5), cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
        prev = cur
        in_gap = False

    if track.model is not None:
        sx, sy = int(round(track.model.seed_xy[0])), int(round(track.model.seed_xy[1]))
        cv2.circle(img, (sx, sy), 10, _bgr(2), 2, cv2.LINE_AA)

    n_valid = sum(f.valid for f in track.frames)
    header = f"Flag track: {n_valid}/{len(track.frames)} valid, {len(track.gaps)} gap(s)"
    if swing is not None and swing.ok and swing.period_s is not None and swing.decay_third_s is not None:
        header += f" | T={swing.period_s:.3f}s, decay(1/3)={swing.decay_third_s:.2f}s"
    cv2.rectangle(img, (12, 12), (min(img.shape[1] - 12, 12 + 13 * len(header) + 20), 54), (20, 20, 20), -1)
    cv2.putText(img, header, (22, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
    return img


def draw_flag_swing(track: FlagTrack, swing: SwingFit) -> np.ndarray:
    """Plot the flag displacement along the swing axis and its damped-sinusoid fit."""
    W, H, m = 1200, 520, 75
    img = np.full((H, W, 3), 250, np.uint8)
    cv2.rectangle(img, (m, m), (W - m, H - m), (180, 180, 180), 1)
    if len(swing.fit_times) < 2:
        cv2.putText(img, f"No swing fit: {swing.why}", (m + 20, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, _bgr(5), 2, cv2.LINE_AA)
        return img

    t = swing.fit_times
    obs = swing.observed_values
    fit = swing.fit_values
    t0, t1 = float(t[0]), float(t[-1])
    y_all = np.concatenate([obs, fit])
    lo, hi = float(y_all.min()), float(y_all.max())
    pad = max(1.0, 0.1 * (hi - lo))
    lo, hi = lo - pad, hi + pad

    X = lambda tv: int(round(m + (tv - t0) / max(t1 - t0, 1e-6) * (W - 2 * m)))
    Y = lambda yv: int(round(H - m - (yv - lo) / max(hi - lo, 1e-6) * (H - 2 * m)))

    # Shade occlusion gaps within the swing window.
    for g in track.gaps:
        gx0 = max(t0, float(g["start_time_s"]))
        gx1 = min(t1, float(g["end_time_s"]))
        if gx1 > gx0:
            cv2.rectangle(img, (X(gx0), m + 1), (X(gx1), H - m - 1), (225, 225, 238), -1)

    for tv, yv in zip(t, obs):
        cv2.circle(img, (X(tv), Y(yv)), 2, _bgr(4), -1)
    pts_fit = np.array([[X(tv), Y(yv)] for tv, yv in zip(t, fit)], dtype=np.int32)
    cv2.polylines(img, [pts_fit], False, _bgr(0), 2, cv2.LINE_AA)

    title = (
        f"Damped swing: T={swing.period_s:.4f} +/- {swing.period_sigma_s or 0:.4f} s, "
        f"decay(1/3)={swing.decay_third_s:.3f} +/- {swing.decay_third_sigma_s or 0:.3f} s, "
        f"RMS={swing.fit_rms_px:.2f} px (R^2={swing.r_squared:.4f})"
        if swing.ok else f"Damped swing (UNFIT): {swing.why}"
    )
    cv2.putText(img, title, (m, m - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(img, f"time (s): {t0:.2f} to {t1:.2f}", (W - m - 280, H - m + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)
    return img


def draw_disc_ellipses(ref_bgr: np.ndarray, disc: DiscTrack, camera=None, cam_from_world=None,
                       max_drawn: int = 24) -> np.ndarray:
    """Draw detected disc ellipses (and projected 3D normals if camera given) onto a reference frame."""
    img = ref_bgr.copy()
    valid = [f for f in disc.frames if f.valid and f.ellipse is not None]
    if valid:
        step = max(1, len(valid) // max_drawn)
        drawn = valid[::step]
        if valid[-1] is not drawn[-1]:
            drawn.append(valid[-1])
        t_entry = disc.entry_fit["t_entry_s"] if disc.entry_fit else None
        for f in drawn:
            e = f.ellipse
            assert e is not None
            pre = t_entry is None or f.time_s <= t_entry + 1e-6
            col = _bgr(2) if pre else _bgr(1)
            cv2.ellipse(img, (int(round(e.cx)), int(round(e.cy))),
                        (max(1, int(round(e.a))), max(1, int(round(e.b)))),
                        float(e.angle_deg), 0, 360, col, 2, cv2.LINE_AA)
            cv2.circle(img, (int(round(e.cx)), int(round(e.cy))), 3, col, -1)
            if camera is not None and cam_from_world is not None and f.pose is not None:
                p0 = f.pose.center_world
                p1 = p0 + 0.14 * f.pose.normal_world
                Pc = cam_from_world * np.vstack([p0, p1])
                if Pc[0, 2] > 1e-3 and Pc[1, 2] > 1e-3:
                    q = camera.img_from_cam(Pc) - 0.5
                    cv2.arrowedLine(img, (int(round(q[0, 0])), int(round(q[0, 1]))),
                                    (int(round(q[1, 0])), int(round(q[1, 1]))), _bgr(0), 2, cv2.LINE_AA, tipLength=0.25)

    header = f"Disc: {len(valid)} ellipses"
    if disc.entry_fit:
        header += f" | v_entry={disc.entry_fit['entry_speed_mps']:.2f} m/s"
    if disc.ambiguous:
        header += " [AMBIGUOUS]"
    cv2.rectangle(img, (12, 12), (min(img.shape[1] - 12, 12 + 13 * len(header) + 20), 54), (20, 20, 20), -1)
    cv2.putText(img, header, (22, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
    return img


def draw_chain_energy(energy: ChainEnergy) -> np.ndarray:
    """Plot the normalized chain motion-energy curve with 5% settle threshold and markers."""
    W, H, m = 1200, 520, 75
    img = np.full((H, W, 3), 250, np.uint8)
    cv2.rectangle(img, (m, m), (W - m, H - m), (180, 180, 180), 1)
    if len(energy.times) < 2:
        cv2.putText(img, f"No chain energy: {energy.why}", (m + 20, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, _bgr(5), 2, cv2.LINE_AA)
        return img

    t = energy.times
    y = energy.normalized
    t0, t1 = float(t[0]), float(t[-1])
    X = lambda tv: int(round(m + (tv - t0) / max(t1 - t0, 1e-6) * (W - 2 * m)))
    Y = lambda yv: int(round(H - m - np.clip(yv, 0.0, 1.05) / 1.05 * (H - 2 * m)))

    # 5% threshold line.
    yth = Y(energy.threshold_share)
    cv2.line(img, (m, yth), (W - m, yth), _bgr(5), 1, cv2.LINE_AA)
    cv2.putText(img, f"{energy.threshold_share * 100:.0f}% peak", (m + 8, yth - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, _bgr(5), 1, cv2.LINE_AA)

    pts = np.array([[X(tv), Y(yv)] for tv, yv in zip(t, y)], dtype=np.int32)
    cv2.polylines(img, [pts], False, _bgr(4), 2, cv2.LINE_AA)

    # Peak & settle vertical lines.
    xp = X(energy.peak_time_s)
    cv2.line(img, (xp, m), (xp, H - m), _bgr(0), 1, cv2.LINE_AA)
    if energy.settled and energy.settle_time_s is not None:
        xs = X(energy.settle_time_s)
        cv2.line(img, (xs, m), (xs, H - m), _bgr(2), 2, cv2.LINE_AA)
        title = (
            f"Chain motion energy: peak at {energy.peak_time_s:.2f} s, "
            f"settled at {energy.settle_time_s:.2f} s (duration {energy.settle_duration_s:.2f} s)"
        )
    else:
        title = f"Chain motion energy: peak at {energy.peak_time_s:.2f} s (not settled: {energy.why})"
    cv2.putText(img, title, (m, m - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(img, f"time (s): {t0:.2f} to {t1:.2f}", (W - m - 280, H - m + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- orchestrator

def _static_background(frames: Sequence[tuple[int, float, np.ndarray]], n_samples: int = 15) -> np.ndarray:
    """Estimate static background image from the earliest frames (before the disc arrives) or clip-wide median."""
    n = len(frames)
    if n == 0:
        raise ValueError("empty frame list")
    # Prefer median of the first few quiet frames when clip has a still lead-in, combined with evenly spaced frames.
    k = min(n_samples, n)
    idx = np.unique(np.linspace(0, n - 1, k, dtype=int))
    stack = np.stack([frames[int(i)][2] for i in idx], axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def _pre_background(frames: Sequence[tuple[int, float, np.ndarray]], n_lead: int = 12) -> np.ndarray:
    """Median of the first `n_lead` frames (pre-putt empty basket)."""
    k = min(n_lead, len(frames))
    stack = np.stack([frames[i][2] for i in range(k)], axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def analyze_putt(
    frames: Sequence[tuple[int, float, np.ndarray]],
    out_dir: Path | str | None = None,
    camera=None,
    cam_from_world=None,
    up: Sequence[float] = (0.0, 0.0, 1.0),
    flag_color: str = "auto",
    flag_pick=None,
    flag_roi: Sequence[int] | None = None,
    disc_diameter_m: float = DEFAULT_DISC_DIAMETER_M,
    disc_bgr: np.ndarray | None = None,
    disc_roi: Sequence[int] | None = None,
    chains_roi: Sequence[int] | None = None,
    tray_roi: Sequence[int] | None = None,
    floor_roi: Sequence[int] | None = None,
    tray_bbox_world: tuple[Sequence[float], Sequence[float]] | None = None,
    floor_z_m: float | None = None,
    parts_doc: dict | None = None,
    contact_time_s: float | None = None,
    swing_start_s: float | None = None,
    bg_pre: np.ndarray | None = None,
) -> dict:
    """Run all putt motion measurements on `frames` (sequence of `(ordinal, time_s, bgr)`).

    Returns a JSON-serializable dict with values and uncertainties, and if `out_dir` is given, writes
    `putt.json` plus check pictures (`flag_track.jpg`, `flag_swing.png`, `disc_ellipses.jpg`, `chain_energy.png`).
    """
    if not frames:
        raise ValueError("analyze_putt needs at least one frame")

    # Derive image ROIs from parts.json if provided and explicit ROIs were omitted.
    if parts_doc is not None and camera is not None and cam_from_world is not None:
        auto_rois = rois_from_parts(parts_doc, camera, cam_from_world)
        chains_roi = chains_roi or auto_rois.get("chains")
        tray_roi = tray_roi or auto_rois.get("tray")
        flag_roi = flag_roi or auto_rois.get("chains")

    bg_static = _static_background(frames)
    bg_start = bg_pre if bg_pre is not None else _pre_background(frames)

    # 1. Track tape flag.
    f_track = track_flag(frames, color=flag_color, pick=flag_pick, roi=flag_roi)

    # 2. Track disc (if calibrated camera + pose provided, solve full 3D pose; otherwise 2D ellipses only).
    disc_track: DiscTrack | None = None
    ell_map: dict[int, object] = {}
    if camera is not None and cam_from_world is not None:
        disc_track = track_disc(
            frames, bg_static, camera, cam_from_world,
            diameter_m=disc_diameter_m, up=up, contact_time_s=contact_time_s,
            roi=disc_roi, disc_bgr=disc_bgr,
        )
        ell_map = {df.ordinal: df.ellipse for df in disc_track.frames if df.valid and df.ellipse is not None}

    # 3. Chain motion energy & settle time (disc pixels excluded).
    c_energy = compute_chain_motion_energy(frames, chains_roi=chains_roi, disc_ellipses=ell_map)

    # If contact_time_s wasn't given and we have both chain onset and disc track, re-fit entry before chain onset.
    if contact_time_s is None and disc_track is not None and c_energy.onset_time_s is not None:
        pre_count = sum(1 for df in disc_track.frames if df.valid and not df.edge_on and df.time_s <= c_energy.onset_time_s)
        if pre_count >= 3:
            from v2s.motion.disc import disambiguate_and_fit_disc
            disc_track = disambiguate_and_fit_disc(
                disc_track.frames, up=up, contact_time_s=c_energy.onset_time_s, diameter_m=disc_diameter_m,
            )

    # 4. Outcome & rest time.
    outcome = determine_outcome(
        frames, bg_start, disc_track=disc_track,
        tray_roi=tray_roi, floor_roi=floor_roi,
        tray_bbox_world=tray_bbox_world, floor_z_m=floor_z_m,
        disc_bgr=disc_bgr,
    )

    # 5. Post-stop flag damped swing fit (starts after disc rests, or after chain peak if rest time unknown).
    t_sw_start = swing_start_s
    if t_sw_start is None:
        if outcome.rest_time_s is not None:
            t_sw_start = outcome.rest_time_s
        elif c_energy.peak_time_s > 0:
            t_sw_start = c_energy.peak_time_s
    swing = fit_damped_swing(f_track.times, f_track.xy, valid=f_track.valid, t_start_s=t_sw_start)

    result = dict(
        n_frames=len(frames),
        duration_s=round(float(frames[-1][1] - frames[0][1]), 5),
        fps_hz=None if f_track.fps_hz is None else round(float(f_track.fps_hz), 2),
        rois=dict(
            flag=list(flag_roi) if flag_roi is not None else None,
            chains=list(chains_roi) if chains_roi is not None else None,
            tray=list(tray_roi) if tray_roi is not None else None,
            floor=list(floor_roi) if floor_roi is not None else None,
        ),
        flag=f_track.to_dict(),
        swing=swing.to_dict(),
        disc=None if disc_track is None else disc_track.to_dict(),
        chains=c_energy.to_dict(),
        outcome=outcome.to_dict(),
    )

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "putt.json", result)
        ref = frames[0][2]
        cv2.imwrite(str(out / "flag_track.jpg"), draw_flag_track(ref, f_track, swing=swing, roi=flag_roi),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out / "flag_swing.png"), draw_flag_swing(f_track, swing))
        if disc_track is not None:
            cv2.imwrite(str(out / "disc_ellipses.jpg"),
                        draw_disc_ellipses(ref, disc_track, camera=camera, cam_from_world=cam_from_world),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out / "chain_energy.png"), draw_chain_energy(c_energy))
        result["check_pictures"] = [
            p for p in ("flag_track.jpg", "flag_swing.png", "disc_ellipses.jpg", "chain_energy.png")
            if (out / p).is_file()
        ]
        write_json(out / "putt.json", result)

    return result


# ---------------------------------------------------------------- CLI loading helpers & entry point

def _load_camera_json(path: Path) -> tuple[pc.Camera, pc.Rigid3d, np.ndarray]:
    """Load camera intrinsics, cam_from_world pose, and optional up vector from JSON."""
    d = read_json(path)
    cam_d = d.get("camera", d)
    model_str = str(cam_d["model"]).split(".")[-1]
    cam = pc.Camera(model=model_str, width=int(cam_d["width"]), height=int(cam_d["height"]),
                    params=[float(x) for x in cam_d["params"]])
    cfw_d = d.get("cam_from_world", d)
    if "R" in cfw_d and "t" in cfw_d:
        R = np.asarray(cfw_d["R"], dtype=float)
        t = np.asarray(cfw_d["t"], dtype=float)
        cfw = pc.Rigid3d(pc.Rotation3d(R), t)
    elif "quat" in cfw_d and "translation" in cfw_d:
        cfw = pc.Rigid3d(pc.Rotation3d(np.asarray(cfw_d["quat"], float)), np.asarray(cfw_d["translation"], float))
    else:
        raise ValueError(f"{path}: cam_from_world needs (R, t) or (quat, translation)")
    up = np.asarray(d.get("up", [0.0, 0.0, 1.0]), dtype=float)
    return cam, cfw, up


def _parse_roi(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    parts = [int(v.strip()) for v in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"ROI must be x0,y0,x1,y1 (got {spec!r})")
    return parts


def _parse_pick_arg(spec: str | None) -> dict | None:
    if not spec:
        return None
    p = Path(spec)
    if p.is_file():
        return read_json(p)
    frame_s, xy_s = spec.split(":")
    x_s, y_s = xy_s.split(",")
    return {"frame": int(frame_s), "xy": [float(x_s), float(y_s)]}


def _load_frames_from_source(source: Path, max_size: int = 1920,
                             start_s: float | None = None, end_s: float | None = None) -> list[tuple[int, float, np.ndarray]]:
    """Load `(ordinal, time_s, bgr)` frames from either a video clip or a Stage 1 `frames.json` folder."""
    if source.is_dir():
        meta_path = source / "frames.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"no frames.json in {source}")
        meta = read_json(meta_path)
        out = []
        for row in meta["frames"]:
            t = float(row["time_s"])
            if start_s is not None and t < start_s:
                continue
            if end_s is not None and t > end_s:
                break
            img = cv2.imread(str(source / row["file"]), cv2.IMREAD_COLOR)
            if img is None:
                raise IOError(f"could not read {source / row['file']}")
            out.append((int(row["ordinal"]), t, img))
        return out

    out = []
    pts0 = None
    for i, pts, tb, bgr in video.frames(source, max_size=max_size):
        pts0 = pts if pts0 is None else pts0
        t = float((pts - pts0) * tb)
        if start_s is not None and t < start_s:
            continue
        if end_s is not None and t > end_s:
            break
        out.append((int(i), t, bgr.copy()))
    return out


def add_cli_subparser(subparsers) -> None:
    p = subparsers.add_parser("track", help="measure flag swing, disc 3D path, chain energy & outcome on a Slo-mo clip")
    p.add_argument("source", help="Slo-mo video file or Stage 1 frames folder (containing frames.json)")
    p.add_argument("--out", required=True, help="output directory for putt.json and check pictures")
    p.add_argument("--camera", help="camera JSON (intrinsics + cam_from_world pose)")
    p.add_argument("--parts", help="optional stage-4 parts.json for automatic basket/chains/tray ROIs")
    p.add_argument("--flag-color", default="auto", help="tape flag colour (orange, lime, yellow, pink, ..., or auto)")
    p.add_argument("--flag-pick", help="seed pick as '<frame>:<x>,<y>' or path to a picks JSON")
    p.add_argument("--flag-roi", help="x0,y0,x1,y1 pixel ROI for flag search")
    p.add_argument("--chains-roi", help="x0,y0,x1,y1 pixel ROI for chain motion energy")
    p.add_argument("--tray-roi", help="x0,y0,x1,y1 pixel ROI for basket tray outcome")
    p.add_argument("--floor-roi", help="x0,y0,x1,y1 pixel ROI for floor outcome")
    p.add_argument("--disc-diameter", type=float, default=DEFAULT_DISC_DIAMETER_M, help="disc diameter in metres (default 0.211)")
    p.add_argument("--contact-time", type=float, default=None, help="explicit first-contact time (s) for pre-contact fit")
    p.add_argument("--swing-start", type=float, default=None, help="explicit start time (s) for damped-swing fit")
    p.add_argument("--start", type=float, default=None, help="start time window (s)")
    p.add_argument("--end", type=float, default=None, help="end time window (s)")
    p.add_argument("--max-size", type=int, default=1920, help="max frame dimension when decoding video (default 1920)")
    p.set_defaults(fn=run_cli)


def run_cli(args) -> int:
    source = Path(args.source).resolve()
    frames = _load_frames_from_source(source, max_size=args.max_size, start_s=args.start, end_s=args.end)
    camera, cfw, up = (None, None, np.array([0.0, 0.0, 1.0]))
    if args.camera:
        camera, cfw, up = _load_camera_json(Path(args.camera))
    parts_doc = read_json(Path(args.parts)) if args.parts else None
    res = analyze_putt(
        frames,
        out_dir=Path(args.out),
        camera=camera,
        cam_from_world=cfw,
        up=up,
        flag_color=args.flag_color,
        flag_pick=_parse_pick_arg(args.flag_pick),
        flag_roi=_parse_roi(args.flag_roi),
        disc_diameter_m=args.disc_diameter,
        chains_roi=_parse_roi(args.chains_roi),
        tray_roi=_parse_roi(args.tray_roi),
        floor_roi=_parse_roi(args.floor_roi),
        parts_doc=parts_doc,
        contact_time_s=args.contact_time,
        swing_start_s=args.swing_start,
    )
    sw = res["swing"]
    ch = res["chains"]
    oc = res["outcome"]
    print(f"Wrote {Path(args.out) / 'putt.json'} ({res['n_frames']} frames, {res['duration_s']:.2f} s)")
    print(f"  flag   : {res['flag']['n_valid']}/{res['flag']['n_frames']} valid, {res['flag']['n_gaps']} gap(s)")
    if sw["ok"]:
        print(f"  swing  : T={sw['period_s']:.4f} s, decay(1/3)={sw['decay_third_s']:.3f} s, RMS={sw['fit_rms_px']:.2f} px")
    else:
        print(f"  swing  : UNPROVEN ({sw['why']})")
    if res["disc"] and res["disc"].get("entry"):
        en = res["disc"]["entry"]
        amb = " [AMBIGUOUS]" if res["disc"]["ambiguous"] else ""
        print(f"  disc   : v_entry={en['entry_speed_mps']:.2f} +/- {en['entry_speed_sigma_mps']:.2f} m/s{amb}")
    print(f"  chains : peak at {ch['peak_time_s']:.2f} s, settle={ch['settle_time_s']} s ({'settled' if ch['settled'] else ch['why']})")
    print(f"  outcome: {oc['outcome']} (conf {oc['confidence']:.2f}, rest={oc['rest_time_s']} s)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="v2s-track", description="Measure motion in a Slo-mo putt clip.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_cli_subparser(sub)
    args = ap.parse_args(["track", *(argv if argv is not None else [])])
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
