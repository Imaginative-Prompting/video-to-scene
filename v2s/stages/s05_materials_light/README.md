# Stage 5 · materials and light — planned

Not built yet: `v2s run` stops before it and says so. This is its contract.

**Reads:** the model, cameras, frames.

**Will write:** textures per part; `materials.json` (where each look came from: a projected frame, a patch of footage,
or a CC0 scan for fine grain); baked lightmaps and light probes; phone and desktop texture sets.

**How:** project the footage onto the true-size model where a surface is well covered; elsewhere, tileable materials
cut from frame patches (rectified, de-lit, seamless). Light only from sources the footage shows, sky from the day of
the capture, baked.

**Tools:** Blender Cycles, OpenCV, KTX-Software (Apache-2.0).

**Gate:** side by side with the footage from the solved camera, tone and colour within tolerance; a bake is stamped
with the model's hash and refused on a mismatch.

**A person:** approves projected surfaces (no people, no ghosts) and the light (every bright pool matches a real window
or lamp).
