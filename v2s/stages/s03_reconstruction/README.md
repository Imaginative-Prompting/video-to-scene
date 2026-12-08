# Stage 3 · reconstruction (measure) — planned

Not built yet: `v2s run` stops before it and says so. This is its contract.

The reconstruction is a measuring instrument, not the model. It measures surfaces, edges and axes so stage 4 can build
true-size parts.

**Reads:** `work/02-cameras` (cameras and world in metres), frames, masks.

**Will write:**

| File | What |
|---|---|
| `dense.ply` | dense points in metres (multi-view stereo), with per-view depth maps |
| `splat.ply` | a gaussian splat, for look and depth checks only, never on moving parts |
| `structure.json` | fitted planes, octagons, cylinders and axes, each with its inliers and residual |
| `dimensions.json` | every measured number: value, unit, method, source frames, confidence (`measured`, `record`, `estimated`) |

**Tools:** COLMAP patch-match stereo (BSD-3, needs CUDA) or OpenMVS (AGPL-3.0, called as a separate program, never
bundled); Brush (Apache-2.0, any GPU) or gsplat (Apache-2.0, CUDA); fitting in NumPy/SciPy; Open3D (MIT) for checks.

**Gate:** stereo and splat agree on a surface before it counts; every dimension has a method and a source; a structure
fit reports its residual in centimetres.

**A person:** nothing routinely.
