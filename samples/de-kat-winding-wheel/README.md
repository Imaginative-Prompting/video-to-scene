# Sample: De Kat's winding wheel

3.9 seconds of phone video of the winding wheel on the stage of De Kat, a working windmill in Zaanse Schans, filmed on
30 Nov 2026 by Imaginative Prompting. It's the footage the windmill project was built from: an iPhone's 0.5× lens at
4K, trimmed here to its first 116 frames (before anyone walks into frame) and scaled to 1080p, with its metadata and
sound removed.

It is a hard clip on purpose, and a short one: it shows what the pipeline does with footage that wasn't filmed for it.
The phone mostly tilts up and down from one spot, so there is little sideways movement to measure depth from, and
nothing was taped on the day.

- **Scale:** the wheel's red rim, 2.60 ± 0.08 m across, from the windmill project's records (`from_records`). Its rim
  picks (`anchors/rim-picks.json`) were made by `tools/rim_picks.py` on the published file, on the frames stage 2
  chooses as keyframes, and checked on its overlays.
- **Up:** the horizon, picked on frames 0, 8 and 107 (the bases of buildings 1–2 km away). The stage's deck isn't
  reconstructed in these frames (the frames that looked down at it come after a visitor walks in), so a floor outline
  has nothing to fit: the gate says so if you try.
- **Lens:** the solve starts from the windmill project's own solves of eight other clips from the same phone and lens
  (15.58–15.80 mm, 36 mm-equivalent) and refines it freely, to 15.83–15.89 mm. This clip can't measure its lens on its
  own: started from 16, 27 and 43 mm it ends anywhere from 15.6 to 17.7 mm, and the gate says so. (Remove
  `lens_reference` from `capture.json` to see it.)
- **No check length:** nothing was taped on the day, so the scale stays UNPROVEN. A capture filmed by
  [the guide](../../docs/capture-guide.md) has one.
- **Held out:** two frames of the original 4K clip that the pipeline never uses (`media/heldout/`): frame 60, between
  two of the solve's keyframes, and frame 117, past the 116 frames it reads, blurred by the phone turning.

## What the pipeline gets from it

- **Stage 3:** 464k dense points from 39 views; the solve's points sit a median 1.0 cm from them.
- **Stage 4:** the winding wheel as 51 named parts (rim, hub, boss, 16 spokes, 16 handles, 16 Y-braces), placed from
  the dense points and sized by fitting their silhouettes to 16 of the solved frames. The rim's radius comes out at
  130.0 cm, the scale anchor's own 2.60 m, found independently by the fit. The 35 parts stereo saw are each within
  3 cm of it.
- **Stage 9:** both held-out frames register into the solve (0.49 and 0.84 px). From frame 60's camera, the model's
  silhouette sits a median 2.3 px (about 4 mm at 1.4 m) from the photo's edges, against 7.5 px when moved 8 px:
  PASS. Frame 117 scores 4.7 px (about 6 mm): FAIL, partly its blur. The run ends FAIL and UNPROVEN, and says why.

## Run it

```sh
# put the media file in media/ (see sample.json for where it is published), then:
v2s sample verify samples/de-kat-winding-wheel
v2s run samples/de-kat-winding-wheel
```

Each stage's report is `work/<stage>/…/report.md`; stage 9's pictures are `work/09-qa/heldout-*.jpg`. Stage 3 needs
OpenMVS (see the main README).

The footage is © 2026 Imaginative Prompting, licensed CC BY 4.0 (the code is MIT).
