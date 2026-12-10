# Stage 8 · app and capture

Self-contained three.js studio viewer and deterministic 4K capture.

**Reads:** stage 4's `scene.glb` and `parts.json`, stage 6's `mechanism.json` (v1 `rpm` joints or v2 `tracks` + dynamic XPBD simulation), optional `camera_path.json`, optional `points.ply`.

**Writes:** `work/08-app/<id>/`: a self-contained static viewer (`index.html`, `style.css`, `app.js`, `cameraPath.js`, vendored `three.js` 0.187.0 MIT, `sim/src/`, `scene.glb`, `parts.json`, `mechanism.json`, `manifest.json`), served on **127.0.0.1 only** via:

```sh
v2s serve <project> [--port 7441]
```

**Playback & Capture:**
- Plays named keyframed tracks deterministically (`solve`, reverse to locked, `explode`), constant-RPM joints (v1), and live XPBD physics (`strands`, rigid `bodies`, `disc`) from `sim/src/`.
- Keyframed camera path (`camera_path.json`, or an auto-fitted calm studio orbit).
- `?t=<s>&capture=1` renders the exact frame at time `t` with HUD hidden.
- `v2s/stages/s08_app/capture.mjs` renders PNG frames at 3840×2160 (or custom resolution) through `quiet-browser.mjs` and encodes `capture.mp4` via `ffmpeg`.

**Gate:**
- Zero console/page errors on load.
- Every part in `parts.json` is present as `part:<id>` in the loaded scene.
- Determinism: the same `t` yields byte-identical PNGs across `seek(t)` and a fresh `?t=<s>&capture=1` load.
- Timed callouts: timing, anchor binding, and screen-space leader projection are verified deterministically on `samples/planar-maze-synthetic` (`sim/test/planarMazeSample.test.js`); live headless capture via `capture.mjs` requires a browser and remains a manual check.
- A 10 s, 30 fps mp4 capture exists when capture is run.
