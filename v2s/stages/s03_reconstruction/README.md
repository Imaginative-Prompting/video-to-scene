# Stage 3 · reconstruction (measure)

The reconstruction is a measuring instrument, not the model. It measures surfaces so stage 4 can build true-size parts
and check them.

**Reads:** `work/02-cameras` (cameras and world in metres), `work/01-frames`.

**Writes**, per clip:

| File | What |
|---|---|
| `dense.ply` | dense points in metres, in stage 2's world (multi-view stereo) |
| `dimensions.json` | every number measured so far: value, unit, method, source, confidence (`measured`, `record`) |
| `structure.json` | the views used and, where stage 2 stood the world on a level surface, the dense floor |
| `panels.png` | the cloud from above and from the side, with the camera path |
| `views.jpg` | four frames, each beside the cloud drawn from its solved camera |
| `report.md` | the gate and the drawings |

**How:**

1. **Views.** The registered keyframes, spread evenly, at most `max_views` (150).
2. **Dense stereo.** OpenMVS (AGPL-3.0, run as a separate program, never bundled: build it from
   github.com/cdcseacave/openMVS and point `$V2S_OPENMVS_BIN` or `openmvs_bin` at the folder with
   `DensifyPointCloud`) on an undistorted COLMAP workspace trimmed to those views, at most 1920 px, 9 neighbour views
   per depth map. The cloud comes back in stage 2's world, already in metres.
3. **Checks.** The solve's own points seen in 3+ frames must sit on the dense cloud; and when stage 2 took up from a
   level surface, the dense points near z = 0 must make a level plane (an independent check of up).

On the sample: 550k points from 39 views in about 5 minutes on 8 CPU threads (Apple M5 Ultra), the solve's points a median 0.81 cm
from the dense cloud (the windmill measured 0.89 cm on its drive floor). A 92 s walk through the mill (150 views): 3.3M
points in 19 minutes at low priority beside other work, peak memory 2.6 GB, its solve's points a median 1.20 cm away.

**Not yet:** a gaussian splat for look and depth checks (Brush, Apache-2.0), COLMAP patch-match as a second stereo
(CUDA), per-view depth maps kept for stage 9.

**Gate:**

| Check | Passes when |
|---|---|
| dense size | at least `min_dense_per_sparse` (10) dense points per solved point |
| sparse to dense | the median distance from the solve's points to the dense cloud ≤ `max_sparse_to_dense_cm` (1.5 cm) |
| floor | the dense floor is level in stage 2's up within `max_floor_tilt_deg` (1°); INFO when up came from the horizon |

**A person:** nothing routinely; `views.jpg` shows at a glance whether the cloud sits on the footage.
