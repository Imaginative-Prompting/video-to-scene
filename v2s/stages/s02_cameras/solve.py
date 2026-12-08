"""The camera solve: COLMAP 4 through pycolmap, CPU only, one shared camera per clip.

Derived from the De Kat windmill's capture tool (tool/solve.py) and its first probe (tools/probe_solve.py): sharpest
frame per window, one shared camera, sequential or exhaustive matching, the global mapper (GLOMAP, part of COLMAP 4).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pycolmap as pc


def pick_keyframes(rows: list[dict], nominal_fps: float, target_fps: float, blur_ratio: float) -> list[dict]:
    """The sharpest frame in each window of 1/target_fps seconds; a pick far blurrier than the clip's median is
    dropped rather than offered to the solve."""
    win = max(1, round(nominal_fps / target_fps))
    med = float(np.median([r["sharpness"] for r in rows]))
    picks = []
    for i in range(0, len(rows), win):
        best = max(rows[i:i + win], key=lambda r: r["sharpness"])
        if best["sharpness"] >= blur_ratio * med:
            picks.append(best)
    return picks


def solve(images: Path, names: list[str], size: tuple[int, int], out: Path, settings: dict, log,
          start_focal_px: float | None = None, start_source: str | None = None
          ) -> tuple[pc.Reconstruction | None, list[dict], dict]:
    """Returns the largest reconstruction, a report row per component, and the solve's settings as run.

    The focal is always refined by the solve; only its starting value changes. Given a start (a lens reference), the
    mapper runs `mapper_runs` times from it with different seeds. Without one, it runs once from each start in
    `focal_start_sweep` (× the long side): if they end on the same focal, the clip measures its own lens. A weak clip
    (filmed from one spot) lands somewhere different from each start, which is how the stage tells."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    w, h = size
    threads = settings["threads"] or -1
    long_side = max(w, h)
    if start_focal_px:
        starts = [(float(start_focal_px), start_source or "a given focal")] * max(1, int(settings["mapper_runs"]))
    else:
        starts = [(fac * long_side, f"{fac} × long side ({36 * fac:.0f} mm)") for fac in settings["focal_start_sweep"]]
    f0 = starts[0][0]
    db = out / "database.db"
    start = {"SIMPLE_RADIAL": f"{f0},{w / 2},{h / 2},0", "RADIAL": f"{f0},{w / 2},{h / 2},0,0",
             "SIMPLE_PINHOLE": f"{f0},{w / 2},{h / 2}"}
    reader = pc.ImageReaderOptions(camera_model=settings["camera_model"],
                                   camera_params=start.get(settings["camera_model"], ""))
    ext = pc.FeatureExtractionOptions(max_image_size=max(w, h), num_threads=threads, use_gpu=False)
    ext.sift.max_num_features = settings["sift_max_features"]
    log(f"   features: {len(names)} keyframes, SIFT ≤{settings['sift_max_features']} each")
    pc.extract_features(database_path=db, image_path=images, image_names=names, camera_mode=pc.CameraMode.SINGLE,
                        reader_options=reader, extraction_options=ext, device=pc.Device.cpu)
    pc.set_random_seed(settings["seed"])
    match = pc.FeatureMatchingOptions(num_threads=threads, use_gpu=False)
    verify = pc.TwoViewGeometryOptions(compute_relative_pose=True)
    verify.ransac.random_seed = settings["seed"]  # COLMAP's default (-1) draws a new seed every run: the verified
    #                                               matches, and so the whole solve, would change from run to run
    if len(names) <= settings["exhaustive_up_to"]:
        log("   matching: exhaustive")
        pc.match_exhaustive(db, matching_options=match, verification_options=verify, device=pc.Device.cpu)
        how = "exhaustive"
    else:
        log(f"   matching: sequential, overlap {settings['sequential_overlap']}, quadratic")
        pairs = pc.SequentialPairingOptions(overlap=settings["sequential_overlap"], quadratic_overlap=True)
        pc.match_sequential(db, matching_options=match, pairing_options=pairs, verification_options=verify,
                            device=pc.Device.cpu)
        how = "sequential"
    models_dir = out / "models"
    models_dir.mkdir()
    runs = []
    for k, (f_start, f_source) in enumerate(starts):
        seed = settings["seed"] + k
        run_dir = models_dir / f"run{k}"
        run_dir.mkdir()
        log(f"   mapping: {settings['mapper']}, run {k + 1} of {len(starts)} (seed {seed}, focal starts at "
            f"{36 * f_start / long_side:.1f} mm)")
        _set_start_focal(db, f_start)
        pc.set_random_seed(seed)
        if settings["mapper"] == "global":
            opts = pc.GlobalPipelineOptions(num_threads=threads, random_seed=seed)
            opts.mapper.global_positioning.use_gpu = False
            opts.mapper.bundle_adjustment.ceres.use_gpu = False
            models = pc.global_mapping(database_path=db, image_path=images, output_path=run_dir, options=opts)
        else:
            opts = pc.IncrementalPipelineOptions(num_threads=threads, random_seed=seed)
            models = pc.incremental_mapping(database_path=db, image_path=images, output_path=run_dir, options=opts)
        comps = []
        for key, rec in models.items():
            rec.update_point_3d_errors()
            regs = sorted(im.name for im in rec.images.values() if im.has_pose)
            cam = next(iter(rec.cameras.values()))
            comps.append(dict(model=int(key), registered=len(regs), names=regs, points=rec.num_points3D(),
                              mean_reprojection_px=float(rec.compute_mean_reprojection_error()),
                              camera_model=cam.model.name, params=[float(p) for p in cam.params],
                              focal_px=float(cam.focal_length)))
        comps.sort(key=lambda c: (-c["registered"], c["mean_reprojection_px"]))
        runs.append(dict(seed=seed, start_focal_px=f_start, start_source=f_source, comps=comps, models=models))
    # the best run: the most keyframes in its largest piece, then the lowest reprojection error
    usable = [r for r in runs if r["comps"]]
    best_run = min(usable, key=lambda r: (-r["comps"][0]["registered"], r["comps"][0]["mean_reprojection_px"])) \
        if usable else None
    comps = best_run["comps"] if best_run else []
    best = best_run["models"][comps[0]["model"]] if comps else None
    ran = dict(pycolmap=pc.__version__, matching=how,
               start="one start, several seeds" if start_focal_px else "a sweep of starts",
               start_source=start_source if start_focal_px else None,
               chosen_seed=best_run["seed"] if best_run else None,
               runs=[dict(seed=r["seed"], start_focal_px=r["start_focal_px"], start_source=r["start_source"],
                          registered=r["comps"][0]["registered"] if r["comps"] else 0,
                          points=r["comps"][0]["points"] if r["comps"] else 0,
                          mean_reprojection_px=r["comps"][0]["mean_reprojection_px"] if r["comps"] else None,
                          focal_px=r["comps"][0]["focal_px"] if r["comps"] else None,
                          params=r["comps"][0]["params"] if r["comps"] else None) for r in runs])
    return best, comps, ran


def _set_start_focal(db: Path, focal_px: float) -> None:
    """Every camera in the database starts the next mapper run at this focal (other parameters as extracted)."""
    d = pc.Database.open(db)
    try:
        for cam in d.read_all_cameras():
            params = list(cam.params)
            params[0] = focal_px
            cam.params = params
            cam.has_prior_focal_length = True
            d.update_camera(cam)
    finally:
        d.close()
