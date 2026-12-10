# video-to-scene

**Film a real machine on your phone. Get back a working 3D model of it:** true-size parts with names and
measurements, materials taken from the footage, the mechanism moving the way you filmed it, in a scene you can open on
a phone.

`v2s` is an open pipeline for that, built on what we learned recreating De Kat, a working 18th-century windmill in
Zaanse Schans, from a visitor's phone footage: every beam, gear and millstone at true size, turning in the wind. The
windmill's own repo is open too.

The method, in one line: **reconstruct to measure, build to ship, gates first.** The 3D reconstruction is a measuring
instrument, not the model. The model is made of parts, and every stage ends in a gate that says, in numbers, how far
off it is. A check that couldn't be made is printed as UNPROVEN, never as a pass.

## Where it stands

Built in the open, one stage at a time. This table is the truth on the day it was last edited.

| Stage | What it does | Status |
|---|---|---|
| 0 · capture | checks your clips and photos, scores them, says what to film again | **works** |
| 1 · frames | decodes every frame by its exact presentation time (phone video is variable frame rate) | **works** |
| 2 · cameras | solves where the phone was, measures the lens, sets true metres and up from what you measured | **works** |
| 3 · reconstruction | dense points (OpenMVS, run separately), checked against the solve and the floor; a sheet of measured dimensions | **works** (a gaussian splat and fitted axes: planned) |
| 4 · parts | the machine as named, true-size parts, written as a build script from the measurements; every part checked against the dense points and drawn over the footage; glTF out | **works** (the inventory pass: planned) |
| 5 · materials and light | textures from the footage, light only from sources the footage shows, baked | planned |
| 6 · mechanism | how fast each joint turns, measured on a clip of it running (registered into the walk) | **works** for speeds (gear ratios: planned) |
| 7 · scene | ground, surroundings and sky | planned |
| 8 · app | a three.js viewer: tour, tap a part for its numbers, exploded view, the machine running | planned |
| 9 · QA | the model against what it never saw: a held-out taped length, a part measured with a tape, and held-out photos registered into the solve with the model drawn from their cameras and scored against the photo's edges | **works** (clash and load: planned) |

`v2s run` passes over a stage that isn't built yet, says so, and lists it as UNPROVEN at the end. It never writes
placeholder output.

## Try it

Needs Python 3.10+ and FFmpeg (`ffmpeg` and `ffprobe` on your PATH). CPU only; macOS, Linux or Windows.

```sh
pip install -e .
v2s stages                       # the ten stages and what each one writes
v2s run path/to/project          # walks the stages in order; skips any whose inputs haven't changed
v2s status path/to/project       # each stage's verdict, and what is still UNPROVEN
```

A project is a folder with your media and a `capture.json` that lists them and the lengths you measured:

```json
{
  "version": 1,
  "id": "my-machine",
  "media": [{"id": "walk", "file": "media/walk.mov", "kind": "clip"}],
  "lengths": [
    {"id": "tape-floor", "role": "scale", "kind": "distance", "length_m": 1.0, "sigma_m": 0.002,
     "source": "tape on the floor, 8 Dec", "points": {"a": {"12": [[812, 1630]], "30": [[640, 1702]]}, "b": {"12": [[2204, 1655]], "30": [[2010, 1748]]}}},
    {"id": "tape-table", "role": "check", "kind": "distance", "length_m": 0.75, "sigma_m": 0.002,
     "source": "tape on the table", "points": {"a": {"40": [[1022, 990]], "55": [[870, 1031]]}, "b": {"40": [[1950, 1011]], "55": [[1795, 1064]]}}}
  ],
  "up": {"method": "plane-region", "what": "the floor", "regions": [{"frame": 12, "polygon": [[0, 1500], [3840, 1500], [3840, 2160], [0, 2160]]}]},
  "notes": [{"id": "link", "said": "8 Dec", "text": "The two top pins are joined inside and always move together."}]
}
```

**Notes** are what you know that the video doesn't show, in your own words: how something hidden is joined, what a
part is made of, which way it turns. They are an input like the footage: wherever one is used, the model and the QA
report cite it as `notes:<id>`, so every fact says whether it was measured from the frames or taken from what you said.

Each end of a length is picked on two or more frames, in pixels of the original video, keyed by frame number. One
length sets the scale; the other is held out and only checked. How to film for it: [docs/capture-guide.md](docs/capture-guide.md).

The sample in [samples/de-kat-winding-wheel](samples/de-kat-winding-wheel) is 3.9 s of De Kat's winding wheel, with
its rim as the scale and the far horizon for up. On it, stage 2 registers all 39 keyframes at 0.75 px mean
reprojection, fits the rim to 1.3 px across 39 frames (scale ±3.1%), and puts the phone's 0.5× lens at 15.83–15.89 mm
(36 mm-equivalent) on every seed. Stage 4 builds the wheel as 51 parts sized to the footage; from a held-out frame's
camera its silhouette sits about 4 mm from the photo's edges. It doesn't pass, and says why: a second held-out frame,
blurred by the phone turning, misses the bar (about 6 mm); the clip was filmed from one spot, so the lens starts from
the windmill project's measurement of it on other clips (on its own, this clip lands anywhere from 15.6 to 17.7 mm);
and there is no held-out length to check the scale against.

## How it works

Each stage reads the files the stages before it wrote, writes its own folder under `work/`, and ends in a gate
(`stage.json` and `gate.txt`): PASS, FAIL, or UNPROVEN with the reason. The stages and their contracts are in
[v2s/stages](v2s/stages), one README each. The design rules come from the windmill and are written down in
[docs/lessons.md](docs/lessons.md); the main ones:

- **The capture decides more than any algorithm.** Stage 0 runs first and tells you to re-shoot while you still can.
- **True metres need two independent readings:** one sets the scale, a second, held out, checks it.
- **Every number has a source and a confidence:** taped, measured from footage, or from records.
- **Never align the world to the model under test.** Anchor on settled structure; check on what you held out.
- **Judge against the footage, from the camera that filmed it.**

Coding agents (Claude Code, Codex and others) can drive the whole pipeline: see [AGENTS.md](AGENTS.md).

## Built on

| Tool | Licence | Used for |
|---|---|---|
| [COLMAP 4](https://colmap.github.io) via pycolmap | BSD-3-Clause | camera solve, matching, mapping |
| [FFmpeg](https://ffmpeg.org) | LGPL-2.1+ (called as a program) | decoding, exact frame times |
| [OpenCV](https://opencv.org) | Apache-2.0 | images, sharpness, drawing |
| NumPy, SciPy | BSD-3-Clause | geometry and fitting |
| Pillow | MIT-CMU | image metadata checks |

Later stages add Blender (GPL; our scripts inside it are MIT), three.js (MIT), Brush and gsplat (Apache-2.0),
KTX-Software (Apache-2.0) and meshoptimizer (MIT). Models with non-commercial licences stay out of the defaults.

## Privacy

Phone video carries GPS and device details. Frames and outputs never copy them, and the capture stage reports whether
your originals carry any. Footage published as a sample has its metadata stripped and shows no people.

## Licence

MIT, © 2026 Imaginative Prompting. See [LICENSE](LICENSE). Contributions welcome: [CONTRIBUTING.md](CONTRIBUTING.md).
