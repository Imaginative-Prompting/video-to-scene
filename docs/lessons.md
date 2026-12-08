# What the windmill taught

video-to-scene is built on one project: recreating De Kat, a working pigment windmill in Zaanse Schans, from about 35
minutes of a visitor's phone footage, at part level and true size, turning in a simulated wind, on a phone. These are
the lessons from that work that became rules in this pipeline. In one line: **reconstruct to measure, build to ship,
gates first.**

1. **The capture decides more than any algorithm.** The windmill's footage was a running mill, visitors walking
   through, the ultra-wide lens, dim light and no tape. Its walk-throughs broke into pieces: only 29–34% of frames
   joined the largest one. So stage 0 is a capture guide and a score, and it runs first.
2. **Reconstruct to measure, build to ship.** Splats and meshes fail on moving parts and on surfaces filmed once, and
   they can't be taken apart into parts that move. The model is built from parts, to measured dimensions, and then
   gated against the reconstruction.
3. **Every value has a source and a confidence.** Measured from footage, taped, or from records. The windmill's 137
   dimensions are auditable because each one says where it came from.
4. **True metres need two independent readings.** One sets the scale; a second, held out, checks it. The windmill's
   interior scale from posts (1.053 ± 0.014) was checked from outside against glazing bars (1.033 ± 0.018).
5. **Orientation needs asymmetric features.** A wheel rim, a round bed or an octagon solves in the wrong rotation or as
   a mirror. One part sat on the wrong side of the mill for a day.
6. **Moving parts and people are masked out of the solve,** and measured instead: speeds come straight from the video
   (the sails turned at 5.8 rpm).
7. **Never align the world to the model under test.** Anchor on settled structure, hold controls out. The gravity error
   fell from 3.9° to 0.9° when a segment was anchored on a deck plane instead.
8. **Measure the lens per clip, and lock it once it agrees.** The windmill's clips read 15.58–15.80 mm (36 mm
   equivalent) across eight solves. Phone video is variable frame rate: frames are named by their presentation order and
   exact timestamp, never by a time alone.
9. **Judge against the footage, from the camera that filmed it.** Labels picked on the model's own overlay gave false
   passes: re-picked on the original frame alone, 9 of 39 flipped to fail.
10. **Keep part identity end to end** (`part:<id>` from the build to the app), or exploded views, labels and motion
    can't work.
11. **A gate that says "ok" on an empty folder is worse than none.** Gates count what they expected. UNPROVEN is not a
    pass. Known failures are a list that may only shrink.
12. **Light only from sources the footage shows,** baked for the phone.

13. **Check a count by projecting it back from a solved camera.** The windmill's record said 24 spokes, counted on one
    photo; drawn from the solved camera, 16 radial lines sat on the spokes and 24 fell in the gaps (the Y-braces' rim
    joints had been counted as spokes). v2s's dry run on the sample found it.
14. **A few bad points can take a whole machine down.** After a re-solve, a few solved points sat within 1 cm of a
    camera (one at 0.0000). OpenMVS takes each view's depth range from the solved points it sees, and went from 1 GB to
    40 GB in under a second, 119 GB by the time the GPU queue stopped it. Stage 3 now leaves out points nearer a view
    than 2% of its median depth (50 of 5,469 on the sample) and says how many. Run heavy tools under a memory ceiling;
    when one blows up, measure it (footprint every 0.2 s) before blaming the ceiling.
15. **Place from the points, size from the frames, judge on photos the fit never saw.** Sized from dense-point spreads,
    the sample's wheel looked right from the solved cameras it was checked on (green on green) and wrong from a frame
    between them: every section too big. A half-maximum width went the other way (too small). Fitting sizes to the
    solved frames' silhouettes took a held-out frame from 11.0 px to 2.3 px (~4 mm). Two traps on the way: grey edges
    miss a green part on a green-grey ground, and measuring from the inside boundary pixels made every size a pixel a
    side too big.
