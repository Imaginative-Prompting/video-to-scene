# Stage 4 · parts (build)

The machine as named, true-size parts, each checked against what stereo measured and drawn over the footage.

**Reads:** `work/02-cameras`, `work/03-reconstruction`, the frames, and the project's **build script**
(`capture.json` → `"build": "model/build.py"`).

**The build script** is where the modelling happens, written for this machine by an agent or a person: it defines
`build(ctx) -> Model` using the part library (`v2s/parts/library.py`: tubes, bars, rings, discs, tori, boxes, spokes,
lofts, fan blades with pitch and twist, turned solids, gears and other star-shaped plates, extruded outlines),
the measuring helpers (`v2s/parts/measure.py`: cylindrical coordinates round a fitted axis, the phase of a repeating
pattern, colour masks, robust spreads) and `ctx` (stage 2's world, stage 3's dense cloud and dimensions, picks
triangulated or fitted as circles in metres). Each part records how it was made. The sample's
[`model/build.py`](../../../samples/de-kat-winding-wheel/model/build.py) is the worked example.

**Place from the points, size from the frames.** Dense points say where a part is well and how big it is badly: stereo
noise widens every spread and points bunch on the faces the camera saw (on the sample, the spokes read 7.5 cm wide as
a percentile spread and 2.5 cm as a width at half maximum). So a build measures positions and a starting size in the
dense cloud, then calls `ctx.silhouette_fit(make, start, ranges)` (`v2s/parts/fit.py`): the model is drawn from 16
solved cameras and each size is moved, one at a time, to where its silhouette sits closest to photo edges running the
same way (`v2s/edges.py`, the measure stage 9 judges with). On the sample: spokes 5.2 cm, hub radius 32 cm, rim radius
130.0 cm (the scale anchor's own 2.60 m, found independently). The held-out photos never enter the fit.

**Writes**, for the clip it's built on:

| File | What |
|---|---|
| `scene.glb` | glTF (metres, +Y up): a node `part:<id>` per part; moving parts under `joint:<id>` on their axis |
| `parts.json` | every part: name, joint, how it was made, the numbers it came from, colour, bounds |
| `mechanism.json` | joints: axis point and direction (glTF frame), the parts they carry; speeds come in stage 6 |
| `part-checks.json` | per part: the dense points it explains and their distance to it |
| `context-points.ply` | the dense cloud thinned to 1 cm, +Y up, for the viewer's surroundings |
| `overlay.jpg` | six frames, each beside the model drawn from its solved camera |
| `report.md` | the gate, a table of parts and how each was made, the overlay |

**Colour:** a part without one takes the median colour of the dense points on it (sampled from the footage; a stand-in
for stage 5).

**Gate:**

| Check | Passes when |
|---|---|
| part `<id>` | the dense points it explains (within 5 cm, nearer it than any other part) sit a median ≤ 3 cm from its surface |
| parts stereo didn't see | UNPROVEN, listing each part with under 150 dense points on it and how it was placed |

On the sample: 51 parts; the 33 stereo saw are all within 3 cm (the rim 0.85 cm, the spokes mostly about 1 cm); the
18 it didn't (the wheel's lower half, below the stage) are listed.

**Not yet:** clash checks between parts, the inventory passes and records research of the plan, a person's sign-off
on identities.

**A person:** looks at `overlay.jpg`: does every part sit on what the frame shows?
