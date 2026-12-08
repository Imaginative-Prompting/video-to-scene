# Stage 6 · mechanism — planned

Not built yet: `v2s run` stops before it and says so. This is its contract.

**Reads:** parts, and the frames of the clip filmed with the machine running.

**Will write:** `mechanism.json`: bodies, joints, axes from fitted cylinders, ratios from counted teeth, drivers, and
speeds measured from the video; one pure function from time (or simulation state) to every part's pose.

**How:** speeds from angle tracking on the running footage; ratios from tooth counts (counted on the footage or from
records); a deterministic simulation where the machine needs one.

**Gate:** ratios equal the tooth counts exactly; phase and speed match the footage side by side; no part passes through
another across the whole cycle.

**A person:** confirms the motion against the footage.
