# Stage 4 · parts (build)

The machine as named, true-size parts, each checked against what stereo measured and drawn over the footage.

**Reads:** `work/02-cameras`, `work/03-reconstruction`, the frames, and the project's **build script**
(`capture.json` → `"build": "model/build.py"`).

**The build script** is where the modelling happens, written for this machine by an agent or a person: it defines
`build(ctx) -> Model` using the part library (`v2s/parts/library.py`: tubes, bars, rings, discs, tori, boxes, spokes),
the measuring helpers (`v2s/parts/measure.py`: cylindrical coordinates round a fitted axis, the phase of a repeating
pattern, colour masks, robust spreads) and `ctx` (stage 2's world, stage 3's dense cloud and dimensions, picks
triangulated or fitted as circles in metres). Each part records how it was made. The sample's
[`model/build.py`](../../../samples/de-kat-winding-wheel/model/build.py) is the worked example.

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
