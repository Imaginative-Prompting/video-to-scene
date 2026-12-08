# Stage 9 · QA: the model against what it never saw

**Reads:** stage 2's `world.json` (its check lengths), stage 4's `parts.json` and `scene.glb`, the walk's solve
(`02-cameras/<clip>/sparse` and its feature database), and from `capture.json`: the held-out photos
(`"kind": "photo", "role": "heldout"`) and the part checks.

**What it checks:**

- **Check lengths.** A taped length that stage 2 measured after the solve was scaled, but never used to set the scale.
  Its error against the tape, and the limit (the scale's own uncertainty, combined with the tape's).
- **Part checks.** A length measured on the real machine with a tape (`part_checks`), against the dimension the build
  script declared for it with `Model.dimension(key, value_m, how)`. The build never reads these numbers. Allowed: twice
  the tape's sigma, or 2% of the length, whichever is larger.

  ```json
  "part_checks": [{"id": "blade-span", "dimension": "blade-span", "length_m": 0.412, "sigma_m": 0.002,
                   "source": "tape across the blade tips, read to 2 mm"}]
  ```

- **Held-out photos.** Each is registered into the walk's solve with its own lens (the media entry's `focal_35mm`,
  which `tools/intake.py` records before stripping removes the EXIF; else the photo's EXIF; else the walk's; then
  refined): SIFT matched to the solve's 3D points, a RANSAC pose.
  The model is drawn from that camera and its silhouette (where it meets the background) is compared with the photo's
  edges (`v2s/edges.py`: Canny on colour, not grey): for each silhouette point, the distance to the nearest edge running
  the same way (within 22.5°), so texture can't pass for a contour. Reported as the median in pixels, in millimetres at
  the silhouette's distance, and the share within 3 px. A control moves the same silhouette 8 px: a score only means
  something when it beats its control (by at least 1 px). A motion-blurred photo scores worse than the model is.

**Writes:** `qa.json` (every number), `report.md`, and `heldout-<id>.jpg` (the photo beside the model drawn from its
camera: its outline in white, the photo's edges in sky blue).

**Gate:** a check length past its limit, a part check past its limit, or a registered held-out photo whose outline
sits more than 3 px (median) from the photo's edges, or fewer than 1 px nearer than its control: FAIL. Missing check
lengths, part checks or held-out photos, or a photo that doesn't register: UNPROVEN, never a pass.

**Not here yet:** comparing every solved camera's frame with the model (they were used to build it, so they can't
judge it alone), clash and load checks.

**A person:** the final call: does it look like what was filmed?
