# Stage 6 · mechanism

How fast the moving part turns, measured on a clip of the machine running.

**Reads:** stage 4's `mechanism.json` (each joint's axis, point and how far its parts reach), the walk's solve
(stage 2), and the frames (stage 1) of every clip with `"role": "running"` in `capture.json`:

```json
{"id": "running", "file": "media/running.mov", "kind": "clip", "role": "running",
 "register_to": "walk", "joint": "wheel", "band_m": [0.10, 0.30]}
```

`register_to` names the walk it's registered into, `joint` the joint it measures; `band_m` (optional) the radii to
sample (default: 35–92% of the joint's reach).

**Writes:** `mechanism.json` (stage 4's, with each measured joint's `rpm`, `rpm_basis` (`measured` or `assumed`)
and `rpm_source`), and per running clip `speed.json` (every registered frame, every run, the angle track),
`speed.png` (angle against time), `band-run*.jpg` (the sampled band drawn on a frame), `strips-run*.png` (the
polar strips, top to bottom in time), and `report.md`.

**How:**

1. **Register.** Frames every 0.25 s are registered into the walk's solve (SIFT against one descriptor per solved
   point, COLMAP's LO-RANSAC absolute pose): the machine's surroundings hold still while it turns, so its moving part
   falls out as outliers. On the sample's own frames: 0.4–0.7 px, within 3 mm of the solved path.
2. **Runs.** Stretches where the camera holds still (within 1.5 cm and 0.75° between registrations: the phone
   braced), at least 1.5 s; the frames between registrations take interpolated cameras.
3. **Strips.** Each frame's view of the joint's plane of rotation, sampled as a polar strip through the solved camera
   and its lens. The per-pixel median over time is what stands still (the room, a fan's cage); what's left turns.
4. **Turn.** The turn between frames is the peak of the strips' circular correlation, followed window by window.
5. **Look-alikes.** N identical blades or spokes repeat every 360/N degrees, so a turn of s and of s + 360/N look the
   same from frame to frame. The speed reported is the smallest turn that fits, unless the part says otherwise:
   undoing each look-alike turn, the one under which the part holds steadiest (in colour) is the one a mark backs.
   **Measured** when the pattern doesn't repeat, when the steadiest turn is the smallest (×1.5 steadier than any
   other), or when a mark leads by ×5 and overrides it. Otherwise **assumed**, said so, with the look-alike speeds.
   That's why the capture guide asks for a tab of tape on the moving part, and Slo-mo for fast parts.

**Gate:**

| Check | Passes when |
|---|---|
| registered `<clip>` | at least half the sampled frames register (≥ 40 inliers, ≤ 1.5 px) |
| speed `<clip>` run `<n>` | measured (above), seen at least half face-on, under 120° a frame; UNPROVEN if assumed |

**Tested** on synthetic clips (`tests/test_motion.py`: a six-bladed rotor seen at an angle through a lens, behind a
static cage; `tools/synthetic_running.py`: the sample's own model turned over a frame of its walk): a marked part is
measured within 1% (forwards, backwards, slowing down, and at 40° a frame where the smallest look-alike runs
backwards); with no mark, the speed is never claimed as measured, and the true one is among the look-alikes listed.

**Not yet:** gear ratios from tooth counts, drivers and a simulation; clash checks across the cycle; phase against
the footage side by side (stage 9).

**A person:** looks at `strips-run*.png` and `band-run*.jpg`, and, when the speed is assumed, checks it against the
footage.
