# Driving video-to-scene as a coding agent

For Claude Code, Codex, or any agent that runs commands. The pipeline is built to be driven this way: every stage is one
command, writes a machine-readable verdict, and says what still needs a person.

## The loop

```sh
v2s stages                          # what exists, what each stage reads and writes
v2s run <project> [--from N] [--to N] [--force]
v2s status <project>                # every stage's verdict and the UNPROVEN list
```

After each run, read `work/NN-<stage>/stage.json` (verdict, checks, outputs, settings, timings) and the stage's
`report.md`. Then look at the pictures the report links: the anchor sheets and the horizon overlay are there for eyes,
yours and the person's.

## Rules

1. **Report only what a gate printed.** A stage passed if its `stage.json` says PASS. UNPROVEN is not a pass: say
   what is unproven and why, in the gate's words.
2. **Never move the goalposts.** Don't loosen a stage's limits to make a run pass. If a limit is wrong, say so and
   change it in its own commit, with the reason.
3. **Never align the world to the thing being measured.** Scale and up come from lengths and surfaces declared in
   `capture.json`, picked on the footage. Held-out checks are never fitted.
4. **Pick on the footage, at native resolution.** Picks are pixel positions on the original video's frames, keyed by
   frame number (`ordinal`, counted from 0 in presentation order). Never pick on an overlay of the model.
5. **Privacy.** Never copy GPS, device serials or any metadata into outputs. A sample published from someone's footage
   has its metadata stripped (check: `exiftool -a -G1 <file>` shows no location or device tags) and shows no people.
6. **Heavy work is declared.** Solves run on the CPU and take minutes; dense stereo, splats and Blender bakes (later
   stages) want a GPU. Run them where the person running you says heavy work goes.

## Where a person decides

| Stage | The call |
|---|---|
| 0 | films, and measures the two lengths on the day |
| 2 | the anchors sit on the right physical feature (anchor sheets); the horizon line runs along the real horizon |
| 4 | inventory disagreements; what a part is |
| 5 | projected surfaces carry no people or ghosts; every bright pool matches a real window or lamp |
| 6 | the motion matches the footage |
| 8–9 | the final side by side, and the phone |

## Adding to it

See [CONTRIBUTING.md](CONTRIBUTING.md). A stage is a folder `v2s/stages/sNN_<slug>/` with a `README.md` (its contract),
`stage.py` with a `SETTINGS` dict and `run(project, out_dir, settings, log)` that returns
`{"gate": Gate, "outputs": [...], "summary": [...]}`.
