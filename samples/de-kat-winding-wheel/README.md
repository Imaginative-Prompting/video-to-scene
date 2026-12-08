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

## Run it

```sh
# put the media file in media/ (see sample.json for where it is published), then:
v2s sample verify samples/de-kat-winding-wheel
v2s run samples/de-kat-winding-wheel
```

Stage 2's report is `work/02-cameras/wheel/report.md`.

The footage is © 2026 Imaginative Prompting, licensed CC BY 4.0 (the code is MIT).
