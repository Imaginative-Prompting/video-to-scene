# Stage 4 · parts (build) — planned

Not built yet: `v2s run` stops before it and says so. This is its contract.

**Reads:** `dimensions.json`, `structure.json`, the frames, records an agent finds (with citations).

**Will write:**

| File | What |
|---|---|
| `parts.json` | every part: id, name, type, parameters, the dimensions it uses, the frames that show it, parent, confidence |
| `model.blend` | the model, built by scripts from the part library |
| `scene.glb` | glTF 2.0 with one `part:<id>` node per part and its numbers in `extras` |

**How:** two independent inventory passes over contact sheets and native crops, reconciled; each part identified and
researched; then built from parametric generators (walls and shells, boards, beams, posts, stairs, octagons, wheels and
gears with true tooth counts, shafts, sails, barrels), fitted to the measurements and placed from picks on the footage.

**Tools:** Blender 5.x (GPL; the scripts that run inside it are MIT), Python.

**Gate:** each part within 3 cm of the measured surfaces where they were seen (unseen parts listed as UNPROVEN, never
passed); placement picked blind on the footage; no part passes through another, at rest or in motion.

**A person:** settles inventory disagreements and confirms what a part is.
