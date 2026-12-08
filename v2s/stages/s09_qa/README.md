# Stage 9 · QA against the footage — planned

Not built yet: `v2s run` stops before it and says so. This is its contract. It is the next stage to be built, before 3:
gates first.

**Reads:** everything, plus the held-out photos and check lengths from stage 0.

**Will write:** `qa/report.html`: for every solved camera, the original frame, the splat and the model from that camera,
and the difference; the geometry gate; error maps; clash; load; the list of known failures, which may only shrink.

**Gate:** the release gate is every stage's gate together.

**A person:** the final call: does it look like what was filmed?
