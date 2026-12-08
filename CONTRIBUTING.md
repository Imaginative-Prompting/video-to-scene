# Contributing

Thank you for helping. The bar is the windmill's: true size, from the footage, gated. Three things matter more than
anything else here.

1. **Every stage ends in a gate.** It prints PASS, FAIL or UNPROVEN for each check, with the number and the limit.
   A gate on an empty folder must fail (count what you expected). UNPROVEN is never a pass.
2. **Every number has a source.** Measured from footage (with the frames), taped on the day, or from records (cited).
3. **Only footage you own.** Samples are your own capture, metadata stripped, no people in frame.

## Setting up

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pytest
```

FFmpeg (`ffmpeg`, `ffprobe`) must be on your PATH.

## Adding or finishing a stage

Each stage lives in `v2s/stages/sNN_<slug>/`:

- `README.md`: its contract. What it reads, what it writes (file by file), its settings, every gate check with its
  limit, and where a person looks. Write this first.
- `stage.py`: a `SETTINGS` dict (every tunable number, with a comment saying what it does) and
  `run(project, out_dir, settings, log) -> {"gate", "outputs", "summary"}`. Outputs are paths relative to `out_dir`;
  the runner checks they exist.
- Mark it built in `v2s/stages/__init__.py`.

The runner records the settings, the code version and a digest of everything upstream in `stage.json`, so a stage
re-runs only when something it depends on changed.

Rules for stage code:

- Write atomically (`v2s.project.write_json`, `write_text`); a reader never sees half a file.
- Frames are named by presentation ordinal; never by a time alone (phone video is variable frame rate).
- No network access, no telemetry, no metadata copied from the originals.
- Heavy dependencies are optional and named in the stage README with their licence. Nothing with a non-commercial
  licence goes in the defaults.

## Adding a sample

A sample is a folder under `samples/` with `capture.json`, `sample.json` (each media file's name, size and SHA-256, and
where to download it) and any pick files. Media files are not committed; `v2s sample verify <folder>` checks a
download against the manifest. Before publishing footage: strip its metadata (`ffmpeg -map_metadata -1`, then check
with `exiftool` that no location or device tags are left) and make sure no person is visible.

## Style

Python 3.10+, standard library first, type hints on public functions, docstrings that say what and why. Plain words in
reports: a reader should understand a gate line without reading the code.

By contributing you agree that your contribution is licensed under the MIT licence of this project.
