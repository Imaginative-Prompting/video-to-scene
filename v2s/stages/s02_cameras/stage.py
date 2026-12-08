"""Stage 2: where the phone was for every keyframe, in true metres, with +Z up.

1. Solve: COLMAP 4 (pycolmap), one shared camera per clip, focal measured by the solve (incremental mapper by default:
   it needs no focal prior; the global mapper needs one).
2. Pose outliers: a keyframe whose camera jumps away from its neighbours' path is taken out (and named).
3. Scale: from the capture's measured lengths with role "scale": a distance between two picked points, or a circle of
   known diameter fitted to rim picks across frames. Lengths with role "check" are measured afterwards, never fitted.
4. Up, named in capture.json: a level surface outlined on frames (a plane is fitted to the solved points inside each
   outline, and must cover an area), or points picked on the far horizon (up is the direction most perpendicular to
   their rays). Without either, up is the largest near-level plane, and the result is UNPROVEN.
5. Origin: the first scale anchor's centre, dropped onto the level surface when there is one. Heading: +Y is the
   cameras' mean horizontal view direction, unless a later stage aligns it to a map.

Clips are solved one at a time; joining clips through shared structure is the next step (the windmill's tool/world.py).
Derived in method from the windmill's tool/ (MIT): frames by presentation ordinal, focal measured per clip, scale from
measured lengths with their sources, a held-out check, nothing aligned to the model under test.
"""
from __future__ import annotations

import shutil

import cv2
import numpy as np
import pycolmap as pc

from v2s import geometry as geo
from v2s.gate import Gate
from v2s.project import Project, read_json, write_json
from v2s.stages.s02_cameras import report
from v2s.stages.s02_cameras.solve import pick_keyframes, solve

SETTINGS = dict(
    target_fps=10.0,              # keyframes per second offered to the solve (the sharpest in each window) ...
    max_keyframes=300,            # ... lowered for a long clip so it offers at most this many (a 90 s walk: ~3.3/s)
    blur_ratio=0.35,              # a keyframe under this share of the clip's median sharpness is left out
    mapper="incremental",         # "incremental" (measures focal from scratch) or "global" (GLOMAP; wants a focal prior)
    camera_model="SIMPLE_RADIAL",  # one distortion term: phones correct their lenses in camera, and a second term
                                   # let repeated solves wander (De Kat sample: RADIAL 15.66/15.77/20.35 mm over three
                                   # runs, SIMPLE_RADIAL 15.64 mm all three)
    focal_start_sweep=(0.45, 0.75, 1.2),  # without a lens reference: one mapper run from each start (× the long side;
    #                                       about 16, 27 and 43 mm: a phone's ultra-wide, its main lens, COLMAP's default)
    sift_max_features=8192,
    exhaustive_up_to=300,         # keyframes; above this, sequential. A 92 s walk at 257: 250 in one piece (116 sequential)
    sequential_overlap=20,
    seed=17,
    mapper_runs=3,                # with a lens reference: runs from it (seeds seed, seed+1, …); the best run is kept
    max_focal_spread=0.02,        # every way: the runs must agree on the focal within this share, or it's UNPROVEN
    threads=0,
    min_registered_share=0.6,     # of offered keyframes, in the largest piece
    max_mean_reprojection_px=1.0,
    pose_jump_factor=10.0,        # a camera this many times further from its neighbours' path than the median ...
    pose_jump_depth_share=0.1,    # ... and further than this share of the median viewing distance is an outlier
    max_pose_outlier_share=0.1,
    max_anchor_median_px=3.0,
    pick_outlier_px=4.0,          # picks further than this (and 5× the median) from the circle are left out, once
    max_scale_sigma=0.05,         # relative, 1-sigma
    level_threshold_m=0.015,
    level_max_tilt_deg=45.0,      # from the cameras' mean up
    max_level_disagreement_deg=2.0,
    min_level_inliers=30,         # points on an outlined surface's plane ...
    min_level_spread_m=0.15,      # ... spread over an area at least this wide (not a line of points along an edge)
    max_horizon_rms_deg=0.3,      # horizon picks: RMS elevation from one level plane
    axis_tolerance_deg=3.0,
)


def _obs(views: dict, by_ord: dict, picks: dict, k: float):
    """(ordinal, view, proxy-pixel picks) for every picked frame that was solved, and the picked frames that weren't.
    Picks are in the native frame's pixels with the top-left pixel's centre at (0, 0) (OpenCV, numpy); the solve's
    cameras put it at (0.5, 0.5) (COLMAP), on the proxy frames: so (pick + 0.5) · k."""
    out, missing = [], []
    for o in sorted(int(x) for x in picks):
        pts = np.asarray(picks.get(str(o), picks.get(o)), float)
        row = by_ord.get(o)
        v = views.get(row["file"]) if row else None
        if v is None:
            if len(pts):
                missing.append(o)
        elif len(pts):
            out.append((o, v, (pts + 0.5) * k))
    return out, missing


def measure_circle(ln: dict, views: dict, by_ord: dict, k: float, settings: dict, points=None) -> dict:
    obs, missing = _obs(views, by_ord, ln["picks"], k)
    if len(obs) < 2:
        raise ValueError(f"{ln['id']}: rim picks on {len(obs)} solved frames; a circle needs two or more")
    fit = geo.fit_circle_robust([(v, p) for _, v, p in obs], cut_px=settings["pick_outlier_px"], points=points)
    cut = max(settings["pick_outlier_px"], 5 * fit["start_median_px"])
    init = (fit["center"], fit["normal"], fit["radius"])
    halves = {}
    for label, part in (("even frames", obs[0::2]), ("odd frames", obs[1::2])):
        kept = []
        for _, v, p in part:
            r = geo.circle_residuals([(v, p)], *init)
            if (r <= cut).any():
                kept.append((v, p[r <= cut]))
        try:
            halves[label] = geo.fit_circle(kept, init=init)["radius"] / fit["radius"] if len(kept) >= 2 else None
        except ValueError:
            halves[label] = None
    return dict(kind="circle", model_value=2 * fit["radius"], model_sigma=2 * fit["radius_sigma"],
                residuals_px=fit["residuals_px"], frames=len(obs), picks=int(sum(len(p) for _, _, p in obs)),
                dropped=fit["dropped"], cut_px=cut, missing_frames=missing, center=fit["center"],
                normal=fit["normal"], radius=fit["radius"], halves=halves, start=fit["start"], starts=fit["starts"])


def measure_distance(ln: dict, views: dict, by_ord: dict, k: float) -> dict:
    pts, resid, missing = {}, [], []
    for pid, picks in ln["points"].items():
        obs, miss = _obs(views, by_ord, picks, k)
        missing += miss
        if len(obs) < 2:
            raise ValueError(f"{ln['id']}: point {pid} is picked on {len(obs)} solved frames; it needs two or more")
        X, err = geo.triangulate([(v, p[0]) for _, v, p in obs])
        pts[pid] = X
        resid.extend(err.tolist())
    a, b = list(pts.values())
    return dict(kind="distance", model_value=float(np.linalg.norm(a - b)), model_sigma=0.0,
                residuals_px=np.asarray(resid), frames=None, picks=len(resid), dropped=0, cut_px=None,
                missing_frames=missing, center=(a + b) / 2, points=pts)


def measure(ln, views, by_ord, k, settings, points=None):
    return measure_circle(ln, views, by_ord, k, settings, points) if ln["kind"] == "circle" else \
        measure_distance(ln, views, by_ord, k)


def pose_outliers(rec, by_file: dict, settings: dict) -> list[dict]:
    """Keyframes whose camera sits far off the path its neighbours (two each side, in time) describe."""
    regs = sorted(((by_file[im.name]["ordinal"], im) for im in rec.images.values() if im.has_pose),
                  key=lambda t: t[0])
    if len(regs) < 5:
        return []
    C = np.array([im.projection_center() for _, im in regs])
    dev = np.zeros(len(C))
    for i in range(len(C)):
        nb = [j for j in range(i - 2, i + 3) if j != i and 0 <= j < len(C)]
        dev[i] = np.linalg.norm(C[i] - np.median(C[nb], 0))
    X = np.array([p.xyz for p in rec.points3D.values()])
    if len(X) > 20000:
        X = X[np.random.default_rng(0).choice(len(X), 20000, replace=False)]
    depth = float(np.median(np.linalg.norm(X[:, None, :] - C[None, ::max(1, len(C) // 20), :], axis=2)))
    limit = max(settings["pose_jump_factor"] * float(np.median(dev)), settings["pose_jump_depth_share"] * depth)
    return [dict(ordinal=o, file=im.name, frame_id=int(im.frame_id), off_path_share_of_depth=round(d / depth, 3))
            for (o, im), d in zip(regs, dev) if d > limit]


def level_from_regions(up_cfg: dict, rec, views: dict, by_ord: dict, k: float, scale: float, up_prior: np.ndarray,
                       settings: dict) -> list[dict]:
    """A plane per outlined region, from every solved point that lands inside the outline (in front of the camera),
    in metres. A plane counts only with enough inliers spread over an area: points along one edge (a rim crossing
    the outline, a rail) make a line, not a floor."""
    X = np.array([p.xyz for p in rec.points3D.values()])
    out = []
    for reg in up_cfg["regions"]:
        row = by_ord.get(int(reg["frame"]))
        if row is None or row["file"] not in views:
            out.append(dict(frame=reg["frame"], error="frame not solved"))
            continue
        px, front = views[row["file"]].project(X)
        poly = (np.asarray(reg["polygon"], np.float32) * k).reshape(-1, 1, 2)
        inside = np.array([f and cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0
                           for (x, y), f in zip(np.nan_to_num(px), front)], bool)
        pl = geo.level_plane(X[inside] * scale, up_prior, settings["level_threshold_m"],
                             settings["level_max_tilt_deg"]) if inside.sum() >= 10 else None
        why = None
        if pl is None:
            why = f"no plane among the {int(inside.sum())} points inside the outline"
        elif pl["inliers"] < settings["min_level_inliers"]:
            why = f"only {pl['inliers']} points on its plane (needs {settings['min_level_inliers']})"
        elif pl["spread"] < settings["min_level_spread_m"]:
            why = f"its {pl['inliers']} points lie along a line ({pl['spread'] * 100:.0f} cm across), not over an area"
        out.append(dict(frame=reg["frame"], points=int(inside.sum()), plane=None if why else pl, error=why))
    return out


def run(project: Project, out, settings, log) -> dict:
    gate = Gate()
    frames_dir = project.work / "01-frames" / "frames"
    outputs, summary = [], []
    up_cfg = project.config.get("up")
    for item in project.clips("walk"):
        clip = item["id"]
        meta = read_json(frames_dir / clip / "frames.json")
        rows = meta["frames"]
        by_ord = {r["ordinal"]: r for r in rows}
        by_file = {r["file"]: r for r in rows}
        k = meta["proxy_scale"]
        cdir = out / clip
        if cdir.exists():
            shutil.rmtree(cdir)
        cdir.mkdir(parents=True)
        lengths = [ln for ln in project.lengths() if ln.get("clip", clip) == clip]
        regions_here = up_cfg if up_cfg and up_cfg.get("clip", clip) == clip else None

        # ---- solve
        fps = (len(rows) - 1) / max(rows[-1]["time_s"] - rows[0]["time_s"], 1e-6) if len(rows) > 1 else 30.0
        duration = len(rows) / fps
        kf_fps = min(settings["target_fps"], settings["max_keyframes"] / duration)
        if kf_fps < settings["target_fps"]:
            log(f"   {clip}: {duration:.0f} s, so {kf_fps:.2f} keyframes a second (at most {settings['max_keyframes']})")
        wanted = {r["ordinal"] for r in pick_keyframes(rows, fps, kf_fps, settings["blur_ratio"])}
        for ln in lengths:  # frames with picks or outlines are always offered
            for picks in ([ln["picks"]] if ln["kind"] == "circle" else list(ln["points"].values())):
                wanted |= {int(o) for o, p in picks.items() if len(p)}
        if regions_here:  # frames with level outlines or horizon picks
            wanted |= {int(r["frame"]) for r in regions_here.get("regions", []) + regions_here.get("lines", [])}
        names = [by_ord[o]["file"] for o in sorted(wanted) if o in by_ord]
        ref = item.get("lens_reference")
        long_side = max(meta["proxy_size"])
        rec, comps, ran = solve(frames_dir / clip, names, tuple(meta["proxy_size"]), cdir / "solve", settings, log,
                                start_focal_px=ref["focal_36mm_eq"] / 36 * long_side if ref else None,
                                start_source=f"the lens reference ({ref['focal_36mm_eq']:.2f} mm)" if ref else None)
        if rec is None:
            gate.failed(f"solve {clip}", f"no reconstruction from {len(names)} keyframes")
            continue
        dropped = pose_outliers(rec, by_file, settings)
        for d in dropped:
            rec.deregister_frame(d["frame_id"])
        rec.update_point_3d_errors()
        n_reg = sum(1 for im in rec.images.values() if im.has_pose)
        reproj = float(rec.compute_mean_reprojection_error())
        gate.limit(f"registered {clip}", n_reg / len(names), settings["min_registered_share"],
                   f"{n_reg} of {len(names)} keyframes in the largest piece"
                   + (f" (pieces: {', '.join(str(cp['registered']) for cp in comps)})" if len(comps) > 1 else ""),
                   below=False)
        gate.limit(f"pose outliers {clip}", len(dropped) / max(1, n_reg + len(dropped)),
                   settings["max_pose_outlier_share"],
                   "share of keyframes taken out for jumping off the camera path"
                   + (": " + ", ".join(f"frame {d['ordinal']}" for d in dropped) if dropped else ": none"))
        gate.limit(f"reprojection {clip}", reproj, settings["max_mean_reprojection_px"], "mean reprojection error",
                   unit=" px")
        cam = next(iter(rec.cameras.values()))
        f36 = 36 * cam.focal_length / max(cam.width, cam.height)
        gate.info(f"focal {clip}", f"measured {cam.focal_length:.1f} px on a {max(cam.width, cam.height)} px long side "
                                   f"= {f36:.2f} mm (36 mm-equivalent); refined freely from "
                                   + (ran["start_source"] if ref else "a sweep of starts"))
        runs = ran["runs"]
        mm = lambda f: 36 * f / max(cam.width, cam.height)  # noqa: E731
        if len(runs) > 1:
            f_kept = float(cam.focal_length)
            agree = [r for r in runs if r["focal_px"] and abs(r["focal_px"] / f_kept - 1) <= settings["max_focal_spread"]]
            listing = "; ".join((f"seed {r['seed']}" if ref else f"from {mm(r['start_focal_px']):.0f} mm") + ": "
                                + (f"{mm(r['focal_px']):.2f} mm, {r['registered']} keyframes, "
                                   f"{r['mean_reprojection_px']:.2f} px" if r["focal_px"] else "nothing")
                                for r in runs)
            # seeds from a reference: the kept run and a majority; a sweep of starts: every start must end on the
            # same lens before the clip counts as measuring its own (on the sample, 2 of 3 starts agreeing still hid
            # one that ended 13% off)
            need = max(2, (len(runs) + 2) // 2) if ref else len(runs)
            spread = f"within {settings['max_focal_spread'] * 100:.0f}%"
            if len(agree) >= need:
                gate.passed(f"solve repeatable {clip}",
                            (f"{len(agree)} of {len(runs)} mapper runs from the lens reference, with different seeds, "
                             f"agree with the kept one on the lens {spread}" if ref else
                             f"{len(agree)} of {len(runs)} mapper runs started from different focals end on the same "
                             f"lens {spread}: the clip measures its own lens") + f" ({listing})")
            else:
                gate.unproven(f"solve repeatable {clip}",
                              (f"only {len(agree)} of {len(runs)} mapper runs from the lens reference agree on the lens"
                               if ref else
                               f"{len(agree)} of {len(runs)} mapper runs started from different focals end on the "
                               f"same lens, not all: this clip doesn't measure its own lens (filmed from one spot?); add a "
                               f"lens_reference from a walked clip with the same phone and lens") + f" ({listing})")
        else:
            gate.unproven(f"solve repeatable {clip}", "one mapper run: whether another run agrees is not tested")
        if ref:
            err = f36 - ref["focal_36mm_eq"]
            tol = max(3 * ref["sigma_mm"], 0.02 * ref["focal_36mm_eq"])
            gate.add(f"lens {clip}", "PASS" if abs(err) <= tol else "FAIL",
                     f"started from {ref['focal_36mm_eq']:.2f} mm ({ref['source']}) and refined freely to {f36:.2f} mm: "
                     f"{err:+.2f} mm (allowed ±{tol:.2f}; further means the reference doesn't fit this clip: another "
                     f"lens, or zoom)")
        views = geo.views_from_reconstruction(rec)
        cams = list(views.values())
        up_prior = np.mean([v.R.T @ np.array([0.0, -1.0, 0.0]) for v in cams], 0)
        up_prior /= np.linalg.norm(up_prior)

        # ---- scale
        measured = {}
        for ln in lengths:
            if ln["role"] != "scale":
                continue
            log(f"   anchor {ln['id']}: fitting")
            try:
                measured[ln["id"]] = measure(ln, views, by_ord, k, settings,
                                             np.array([p.xyz for p in rec.points3D.values()]))
            except ValueError as exc:
                gate.failed(f"anchor {ln['id']}", str(exc))
        scales = []
        for ln in [ln for ln in lengths if ln["id"] in measured]:
            m = measured[ln["id"]]
            true = ln["diameter_m"] if ln["kind"] == "circle" else ln["length_m"]
            rel = float(np.hypot(ln["sigma_m"] / true, m["model_sigma"] / m["model_value"]))
            scales.append((true / m["model_value"], rel, ln, m))
            gate.limit(f"anchor {ln['id']}", float(np.median(m["residuals_px"])), settings["max_anchor_median_px"],
                       f"median pick residual, {len(m['residuals_px'])} picks on {m['frames'] or 2} frames"
                       + (f" ({m['dropped']} left out, over {m['cut_px']:.1f} px)" if m["dropped"] else ""), unit=" px")
            if m.get("start"):
                gate.info(f"anchor {ln['id']} start", f"fit started from {m['start']} (starts tried, median px over all "
                                                      f"picks: " + ", ".join(f"{a} {b:g}" for a, b in m["starts"][:4])
                                                      + ")")
            if m.get("halves"):
                spread = ", ".join(f"{h} {'failed' if r is None else f'{(r - 1) * 100:+.2f}%'}"
                                   for h, r in m["halves"].items())
                gate.info(f"anchor {ln['id']} halves", f"radius refitted on half the frames: {spread}")
            if m.get("missing_frames"):
                gate.info(f"anchor {ln['id']} unsolved", f"picks on frames not solved, unused: {m['missing_frames']}")
        if scales:
            w = np.array([1 / r ** 2 for _, r, _, _ in scales])
            scale = float(np.sum(w * np.array([s for s, _, _, _ in scales])) / w.sum())
            scale_rel = float(1 / np.sqrt(w.sum()))
            gate.limit(f"scale {clip}", scale_rel, settings["max_scale_sigma"],
                       "relative 1σ of the scale: the length's own uncertainty with the fit's")
            for _, _, ln, _ in scales:
                if ln.get("from_records"):
                    gate.info(f"scale source {ln['id']}", f"from records, not a tape on the day: {ln['source']}")
        else:
            scale, scale_rel = 1.0, None
            gate.unproven(f"scale {clip}", "no scale length in capture.json: the solve stays in its own units")

        # ---- up
        levels, up_method, horizon = [], None, None
        method = regions_here.get("method") if regions_here else None
        if method == "plane-region":
            levels = level_from_regions(regions_here, rec, views, by_ord, k, scale, up_prior, settings)
            good = [lv for lv in levels if lv.get("plane")]
            what = regions_here.get("what", "the level surface")
            for lv in levels:
                if lv.get("error"):
                    gate.info(f"level outline frame {lv['frame']}", f"not used: {lv['error']}")
            if good:
                normals = [lv["plane"]["normal"] * np.sign(lv["plane"]["normal"] @ up_prior) for lv in good]
                up = np.mean(normals, 0)
                up /= np.linalg.norm(up)
                gate.passed(f"level {clip}", f"{what}: {len(good)} of {len(levels)} outlines, "
                                             f"{sum(lv['plane']['inliers'] for lv in good)} points, "
                                             f"RMS ≤ {max(lv['plane']['rms'] for lv in good) * 100:.1f} cm")
                if len(good) > 1:
                    angs = [np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
                            for i, a in enumerate(normals) for b in normals[i + 1:]]
                    gate.limit(f"level agreement {clip}", float(max(angs)), settings["max_level_disagreement_deg"],
                               "largest angle between the outlines' planes", unit="°")
                up_method = f"plane fitted to {what}, outlined on frames {[lv['frame'] for lv in good]}"
            else:
                gate.failed(f"level {clip}", f"no usable plane inside the outlines of {what}")
        elif method == "horizon":
            obs = []
            for ln in regions_here["lines"]:
                row = by_ord.get(int(ln["frame"]))
                if row and row["file"] in views:
                    obs.append((views[row["file"]], (np.asarray(ln["points"], float) + 0.5) * k))  # see _obs
                else:
                    gate.info(f"horizon frame {ln['frame']}", "not solved: its picks are unused")
            if obs:
                horizon = geo.up_from_horizon(obs, up_prior)
                up = horizon["up"]
                gate.limit(f"horizon {clip}", horizon["rms_deg"], settings["max_horizon_rms_deg"],
                           f"{len(horizon['elevation_deg'])} picks on {len(obs)} frames, spanning "
                           f"{horizon['span_deg']:.0f}°: RMS distance from one level plane", unit="°")
                gate.info(f"horizon bias {clip}", "picks on the far ground line sit below the true horizon by the "
                                                  "camera's height over the distance (8 m over 1 km: 0.5°)")
                up_method = f"the horizon, picked on frames {[ln['frame'] for ln in regions_here['lines']]}"
            else:
                gate.failed(f"horizon {clip}", "none of the horizon frames was solved")
        if up_method is None:
            X = np.array([p.xyz for p in rec.points3D.values()]) * scale
            pl = geo.level_plane(X, up_prior, settings["level_threshold_m"], settings["level_max_tilt_deg"])
            levels = [dict(frame=None, points=len(X), plane=pl)]
            up = pl["normal"] if pl else up_prior
            up_method = "the largest near-level plane (not named)" if pl else "the cameras' mean up (no plane found)"
            if not regions_here:
                gate.unproven(f"level {clip}", f"no level surface or horizon in capture.json: up is {up_method}")
        if up @ up_prior < 0:
            up = -up
        right = np.array([v.R.T @ np.array([1.0, 0.0, 0.0]) for v in cams])
        roll = np.degrees(np.arcsin(np.clip(right @ up, -1, 1)))
        gate.info(f"camera hold {clip}", f"roll against level: median {np.median(roll):+.1f}°, 90% within "
                                         f"±{np.percentile(np.abs(roll), 90):.1f}° (a phone held level reads near 0)")

        # ---- the one transform: world = scale · R · (x − origin)
        first = scales[0][3] if scales else None
        c = first["center"] if first is not None else np.mean([v.center for v in cams], 0)
        plane = next((lv["plane"] for lv in levels if lv.get("plane")), None) if up_method and "plane" in up_method \
            else None
        if plane is not None:
            c = c - (((c * scale - plane["point"]) @ up) / scale) * up  # dropped onto the level surface
            origin_text = "on the level surface under the first scale anchor's centre"
        else:
            origin_text = ("at the first scale anchor's centre (no level surface to stand it on)" if first is not None
                           else "at the cameras' mean position")
        fwd = np.mean([v.R.T @ np.array([0.0, 0.0, 1.0]) for v in cams], 0)
        fwd -= (fwd @ up) * up
        fwd /= np.linalg.norm(fwd)
        R = np.stack([np.cross(fwd, up), fwd, up])  # rows: the world's x, y, z in solve coordinates
        rec.transform(pc.Sim3d(scale, pc.Rotation3d(R), -scale * (R @ c)))
        views = geo.views_from_reconstruction(rec)
        up_w = np.array([0.0, 0.0, 1.0])

        def to_world(x):
            return scale * (R @ (np.asarray(x) - c))

        # ---- circles in the world, and any declared axis
        circles = []
        for ln in lengths:
            m = measured.get(ln["id"])
            if m is None or m["kind"] != "circle":
                continue
            cw, nw = to_world(m["center"]), R @ m["normal"]
            elev = float(np.degrees(np.arcsin(np.clip(abs(nw @ up_w), 0, 1))))
            m["fit_world"] = dict(center=cw, normal=nw, radius=m["radius"] * scale)
            circles.append(dict(id=ln["id"], role=ln["role"], center_m=report._r(cw), normal=report._r(nw),
                                diameter_m=round(2 * m["radius"] * scale, 4),
                                center_height_m=round(float(cw[2]), 4), axis_elevation_deg=round(elev, 2)))
            gate.info(f"circle {ln['id']}", (f"centre {cw[2]:.3f} m above the level surface; " if plane is not None
                                             else "") + f"its axis is {elev:.1f}° from level")
            if ln.get("axis") in ("horizontal", "vertical"):
                dev = elev if ln["axis"] == "horizontal" else 90 - elev
                gate.limit(f"axis {ln['id']}", dev, settings["axis_tolerance_deg"],
                           f"declared {ln['axis']}; measured off by", unit="°")

        # ---- held-out checks, measured in metres after the transform (never used above)
        checks = [ln for ln in lengths if ln["role"] == "check"]
        for ln in checks:
            try:
                m = measure(ln, views, by_ord, k, settings, np.array([p.xyz for p in rec.points3D.values()]))
            except ValueError as exc:
                gate.failed(f"check {ln['id']}", str(exc))
                continue
            measured[ln["id"]] = m
            true = ln["diameter_m"] if ln["kind"] == "circle" else ln["length_m"]
            err = m["model_value"] - true
            tol = float(max(0.005, 2 * np.hypot(ln["sigma_m"], (scale_rel or 0) * true)))
            gate.add(f"check {ln['id']}", "PASS" if abs(err) <= tol else "FAIL",
                     f"measured {m['model_value']:.3f} m, taped {true:.3f} m: {err * 100:+.1f} cm "
                     f"(allowed ±{tol * 100:.1f} cm, 2σ)")
            m.update(check_error_m=float(err), check_true_m=float(true), check_allowed_m=tol)
        if not checks:
            gate.unproven(f"check {clip}", "no held-out check length: nothing independent confirms the scale")

        # ---- write
        (cdir / "sparse").mkdir()
        rec.write_binary(str(cdir / "sparse"))
        rec.export_PLY(str(cdir / "points.ply"))
        write_json(cdir / "cameras.json", report.cameras_json(rec, views, rows, meta, clip, names, dropped, up_w))
        world = dict(
            clip=clip, units="m" if scales else "solve units",
            axes=f"+Z up; +Y the cameras' mean horizontal view; right-handed; origin {origin_text}",
            solve=dict(offered=len(names), registered=n_reg, points=rec.num_points3D(), mean_reprojection_px=reproj,
                       pieces=[dict(registered=cp["registered"], points=cp["points"]) for cp in comps],
                       dropped_as_pose_outliers=[d["ordinal"] for d in dropped], **ran,
                       settings={k2: settings[k2] for k2 in ("mapper", "camera_model", "target_fps", "max_keyframes",
                                                             "sift_max_features", "seed")}),
            camera=dict(focal_px=float(cam.focal_length), focal_36mm_eq=round(f36, 3), width=cam.width,
                        height=cam.height),
            scale=dict(m_per_unit=scale, relative_sigma=scale_rel,
                       source=[dict(id=ln["id"], kind=ln["kind"], true_m=ln.get("diameter_m", ln.get("length_m")),
                                    sigma_m=ln["sigma_m"], from_records=bool(ln.get("from_records")),
                                    source=ln["source"], m_per_unit=s, relative_sigma=r,
                                    median_residual_px=round(float(np.median(m["residuals_px"])), 3),
                                    picks=len(m["residuals_px"]), dropped=m["dropped"])
                               for s, r, ln, m in scales]),
            up=dict(method=up_method,
                    horizon=None if horizon is None else dict(rms_deg=round(horizon["rms_deg"], 3),
                                                              span_deg=round(horizon["span_deg"], 1),
                                                              elevation_deg=[round(float(e), 3)
                                                                             for e in horizon["elevation_deg"]]),
                    levels=[dict(frame=lv.get("frame"), points=lv.get("points"), error=lv.get("error"),
                                 inliers=lv["plane"]["inliers"] if lv.get("plane") else None,
                                 rms_m=round(lv["plane"]["rms"], 4) if lv.get("plane") else None) for lv in levels],
                    roll_median_deg=round(float(np.median(roll)), 2),
                    roll_p90_abs_deg=round(float(np.percentile(np.abs(roll), 90)), 2)),
            solve_to_world=dict(scale=scale, R=[report._r(r, 8) for r in R], origin_in_solve=report._r(c, 8),
                                formula="world = scale · R · (x − origin_in_solve)"),
            circles=circles,
            checks=[dict(id=ln["id"], kind=ln["kind"], true_m=measured[ln["id"]]["check_true_m"],
                         measured_m=round(float(measured[ln["id"]]["model_value"]), 5),
                         error_m=round(measured[ln["id"]]["check_error_m"], 5),
                         allowed_m=round(measured[ln["id"]]["check_allowed_m"], 5), source=ln.get("source"))
                    for ln in checks if ln["id"] in measured],
            verdict=gate.verdict)
        write_json(cdir / "world.json", world)
        report.draw_plan(rec, views, [measured[cc["id"]]["fit_world"] for cc in circles], cdir / "plan.png",
                         unscaled=not scales, z0_label="level surface" if plane is not None
                         else "the scale anchor's centre")
        sheets = report.anchor_sheets(views, lengths, measured, by_ord, frames_dir / clip, k, cdir, up_w)
        report.write_md(cdir / "report.md", clip, world, gate, sheets)
        outputs += [f"{clip}/{p}" for p in ("cameras.json", "world.json", "points.ply", "plan.png", "report.md",
                                            "sparse")] + [f"{clip}/{p}" for p in sheets]
        summary.append(f"{clip}: {n_reg}/{len(names)} keyframes, {rec.num_points3D()} points, "
                       + (f"{scale:.5f} m per unit ±{scale_rel * 100:.1f}%" if scales else "unscaled")
                       + f" → {clip}/report.md")
    if not outputs:
        gate.failed("clips", "nothing solved")
    return dict(gate=gate, outputs=outputs, summary=summary)
