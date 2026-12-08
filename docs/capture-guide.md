# How to film for video-to-scene

About ten minutes. What you film decides more than any algorithm: a guide like this one, followed on the day, is worth
more than any later fix. Stage 0 scores what you filmed against it and tells you what to film again.

**You need:** your phone, a tape measure, painter's tape (four small tabs) and a pen.

## Pick the thing

One machine with a part that moves, that you can stop and start, standing somewhere with texture around it (not against
a blank wall). A bike on a stand, a desk fan, a stand mixer, a record player, a winding wheel.

Leave it exactly where it is for the whole capture. Spinning it is fine; moving it isn't.

## Before you film

1. **Camera:** the normal 1× lens, video, 4K at 30 fps. Not Cinematic or Action mode. Lock exposure and focus (on an
   iPhone, press and hold until AE/AF LOCK shows). Steady light.
2. **Scale length:** two tape tabs on a flat surface next to the machine (the floor or a table), about 1 m apart. Dot
   each tab with the pen and measure dot to dot. Write it down.
3. **Check length:** two more tabs on a different surface at a different angle (a wall, if the scale is on the floor),
   50–100 cm apart, dotted and measured the same way. Keep this number apart: it is only used to check the result.
4. **Optional, a part:** measure one thing on the machine (a wheel rim, a fan tip to tip).
5. **Clear the frame** of people, pets, screens, and anything with an address or a face on it.

## Film

- **Clip 1, stopped (about 90 s).** The machine still. Start with a slow look from where you stand. Walk slowly all the
  way round it at chest height, then once more lower down, keeping it in frame. Show both pairs of dots clearly for a
  few seconds each, from two positions. Go close to each part for 2–3 s. Finish where you started.
- **Clip 2, running (about 20 s).** Start it. Brace the phone: 10 s face-on to the moving part, then 10 s from the
  side.
- **Photos (6–10):** each part close up, both pairs of dots, the whole machine from a few sides.
- **Held out (2 photos):** from two spots you didn't walk. They and the check length score the model later.

**Walk, don't just turn.** A clip filmed from one spot, turning the phone, gives the solve too little to measure depth
with. The De Kat sample was filmed that way: it solves, and the rim (a known circle, picked on 39 frames) still gives
the scale, but its deck never reconstructs well enough to stand the model on.

Avoid: zooming, the ultra-wide lens, fast pans, pointing at a bright window, mirrors, anyone walking through.

## Write it into capture.json

List the clips and photos under `media`, and each length under `lengths` with its role (`scale` or `check`), the taped
value, its uncertainty (`sigma_m`, about 2 mm for a careful tape), where it came from (`source`), and the dots picked on
two or more frames each. Outline the floor or table on a frame or two under `up`. See the README for the format.

## Privacy

Phone clips carry the place they were filmed and the phone's details. `v2s` never copies them into its outputs. If
you publish your footage, strip them first (`ffmpeg -i in.mov -map_metadata -1 -c copy out.mov`, then check with
`exiftool` that no location or device tags remain).
