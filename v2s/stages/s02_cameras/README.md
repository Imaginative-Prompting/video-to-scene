# Stage 2 · cameras, scale and up

Where the phone was for every keyframe, what its lens is, and the world in true metres with +Z up.

**Reads:** `work/01-frames`, and from `capture.json`: the measured `lengths` (with their picks), `up`, and each clip's
optional `lens_reference`.

**Writes** (in `work/02-cameras/<clip>/`):

| File | What |
|---|---|
| `world.json` | the one transform from the solve to the world (`world = scale · R · (x − origin)`) with the scale's uncertainty, how up was found, the camera hold (roll), every anchor's fit, held-out check errors, fitted circles in world metres |
| `cameras.json` | the lens (model, parameters, focal in px and in 36 mm-equivalent on the long side) and every registered keyframe: ordinal, PTS, time, centre in metres, `cam_from_world`, pitch and roll; keyframes not registered; keyframes taken out as pose outliers |
| `points.ply` | the sparse points, in metres |
| `sparse/` | the reconstruction in COLMAP's binary format, in world metres |
| `plan.png` | the points, cameras and fitted circles from above and from the side, with a 1 m bar |
| `anchor-<id>.jpg` | each circle anchor drawn back onto six of its frames: picks used, picks left out |
| `horizon.jpg` | the horizon the level surface predicts, drawn on four frames |
| `report.md` | the gate and the numbers, for a person |
| `solve/` | the COLMAP database and every model it made (pieces) |

**How:**

1. **Keyframes.** The sharpest frame in each 1/`target_fps` window, leaving out frames under `blur_ratio` of the median
   sharpness. Frames with picks or level outlines are always added.
2. **Solve.** COLMAP 4 through pycolmap: SIFT features, exhaustive matching (sequential above `exhaustive_up_to`), one
   shared SIMPLE_RADIAL camera per clip (one focal, one distortion term: phones correct their lenses in camera), the
   incremental mapper. RANSAC and the mapper are seeded. The focal is always refined by the solve; what changes is
   where it starts:
   - with the clip's `lens_reference` (a focal measured on another clip from the same phone and lens): `mapper_runs`
     (3) runs from it, with different seeds;
   - without one: one run from each of `focal_start_sweep` (about 16, 27 and 43 mm). If they end on the same focal,
     the clip measures its own lens; if not, the clip can't (it was filmed from one spot), and the stage says so.
   The run with the most keyframes, then the lowest error, is kept, and the runs must agree on the focal within
   `max_focal_spread` (2%). The largest piece is kept; the others are listed. (On the De Kat sample, starting at
   COLMAP's default of 43 mm, the 0.5× lens came out anywhere from 15.6 to 17.3 mm run to run; from the reference,
   15.83–15.86 mm every time.)
3. **Pose outliers.** A keyframe whose camera sits more than `pose_jump_factor` times the median distance off its
   neighbours' path, and more than `pose_jump_depth_share` of the viewing distance, is taken out and named.
4. **Scale.** Each length with role `scale`:
   - `distance`: two points, each picked on two or more frames, triangulated; the scale is the taped length over the
     solved one.
   - `circle`: picks anywhere on a rim (a wheel, a round table), on several frames; a 3D circle is fitted to all of them
     (its centre, axis and radius), starting from the subset of frames that explains the most picks, then once more
     without picks further than `pick_outlier_px` (or 5× the median) from it. The scale is the diameter over the fitted
     one. The fit is repeated on the even and the odd frames as a consistency check.
   Several scale lengths are combined, weighted by their uncertainty.
5. **Up**, one of two ways, named in `capture.json`:
   - `"method": "plane-region"`: `regions` outline a level surface (a floor, a deck, a table) on one or more frames, in
     native pixels. For each, every solved point that lands inside the outline gets a plane (RANSAC within
     `level_threshold_m`, then a least-squares refit). An outline counts only with at least `min_level_inliers` points
     on its plane, spread at least `min_level_spread_m` across (points along one edge, a rim crossing the outline, make
     a line, not a floor). Several outlines must agree within `max_level_disagreement_deg`.
   - `"method": "horizon"`: `lines` pick two or more points on the far horizon on one or more frames. Their rays lie in
     the level plane through the camera, so up is the direction most perpendicular to all of them; the picks must fit
     one plane within `max_horizon_rms_deg`. For outdoor clips where the ground near the camera isn't reconstructed.
     Picks on a distant ground line sit a little below the true horizon (camera height over distance: 8 m at 1 km is
     0.5°).
   Without either, the largest near-level plane is used and the result is UNPROVEN.
6. **The transform.** Origin on the level surface under the first scale anchor's centre (at the anchor's centre when
   up came from the horizon); +Z up; +Y the cameras' mean horizontal view direction. Applied once, to everything.
7. **Checks.** Lengths with role `check` are measured after the transform, never fitted: PASS within 2σ (the tape's
   and the scale's), at least ±5 mm.

**Picks** are `{ "<frame ordinal>": [[x, y], …] }` in pixels of the original video (stage 1's `proxy_scale` converts
them), inline in `capture.json` or in a JSON file it names. `samples/de-kat-winding-wheel/tools/rim_picks.py` makes rim
picks for a red rim automatically.

**Gate:**

| Check | Limit |
|---|---|
| registered | ≥ `min_registered_share` (0.6) of the keyframes offered, in the largest piece |
| solve repeatable | the mapper runs agree with the kept one on the focal within `max_focal_spread` (2%): a majority of the seeded runs from a reference, or every run of a sweep of starts; UNPROVEN otherwise, saying whether the clip can measure its own lens |
| lens | if the clip gives a `lens_reference`: the focal, refined freely from it, stays within 3σ or 2% of it (further means another lens, or zoom) |
| pose outliers | ≤ `max_pose_outlier_share` (0.1) of keyframes taken out |
| reprojection | mean ≤ `max_mean_reprojection_px` (1.0 px) |
| anchor `<id>` | median pick residual ≤ `max_anchor_median_px` (3 px) |
| scale | relative 1σ ≤ `max_scale_sigma` (5%); UNPROVEN without a scale length |
| level | a usable plane in the outlines (≥ 30 points over ≥ 15 cm); outlines agree within 2° |
| horizon | the picks fit one level plane within 0.3° RMS |
| axis `<id>` | if a circle declares `"axis": "horizontal"` or `"vertical"`, within `axis_tolerance_deg` (3°) |
| check `<id>` | within 2σ; UNPROVEN without a check length |
| info | the focal measured, the camera hold (roll against the level: a phone held level reads near 0°), each circle's height and axis, records used as sources |

**A person:** looks at `anchor-*.jpg` (do the picks sit on the right edge of the right object?) and `horizon.jpg` (does
the line run along the real horizon, or just above a hazy one?).
