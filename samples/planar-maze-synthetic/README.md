# Sample: Synthetic 3×5 Twin-Slider Planar Maze

A completely synthetic, self-contained planar-mechanism sample generated deterministically by [generate.py](generate.py) so anyone can run the planar state-space search, laser-cut ply builder, and Stage-8 interactive viewer directly from this repository with no external downloads or binaries in git.

## Mechanism Design

- **Grid:** two independent `3 × 5` sliding birch maze plies (`10.0 mm` pitch, `5.0 mm` channel width, `0.2 mm/px` binary label rasters).
- **Coupled 4D state `(rL, rR, cT, cB)`:**
  - `maze_left_y` and `maze_right_y` each slide vertically across 3 stops (`r ∈ {0, 1, 2}`, `20.0 mm` total travel).
  - Two linked pairs of steel follower pins (`Ø 3.0 mm` shaft / `r = 1.5 mm`, `Ø 8.0 mm` cap, `40.0 mm` horizontal link offset, `20.0 mm` vertical row spacing) ride in horizontal stadium slots (`top_x`, `bot_x`, `20.0 mm` travel).
  - A `check_latch` ply sits behind the sliders with vertical column-2 slots and an integral top latch handle (`latch_rise = +12.0 mm`) that unlocks once all four pins reach column `2` and both sliders reach row `0`.
- **4-ply watertight CAD stack (`13` parts):** `back_plate` (`3.0 mm`), `check_latch` (`3.0 mm`), `maze_left` & `maze_right` (`4.0 mm`), `front_frame` (`100 × 84 mm` rounded rectangle, `3.0 mm`), `4` follower pins, and `4` corner rivets.
- **State-space solve (`v2s.mechanism.StateSpaceSearch` on `RasterChannel` at `r = 1.5 mm`):**
  - Start `(2, 2, 0, 0)` → Goal `(0, 0, 2, 2)`: **12 moves** (continuous segment-checked, `68 / 81` reachable states).

## What Is Committed vs Generated

- **In git:** `generate.py`, `sample.json` (expected byte sizes and SHA-256 checksums for all 9 generated files), and this `README.md`.
- **Generated locally (gitignored):** `maps/maze_{left,right}_{grid.json,labels.png}` and `model/{scene.glb,parts.json,mechanism.json,sequence.json,search_result.json}`. Running `generate.py` reproduces every file byte-for-byte against `sample.json`.

## Run It

```sh
# 1. Generate maps/ and model/ (byte-identical to sample.json) and package the Stage-8 viewer:
python samples/planar-maze-synthetic/generate.py --package-viewer /tmp/planar-maze-app

# 2. Verify the generated rasters against sample.json:
v2s sample verify samples/planar-maze-synthetic

# 3. Open the interactive viewer on 127.0.0.1:
python -m http.server 8000 --bind 127.0.0.1 --directory /tmp/planar-maze-app
```

## Licence

The generated sample assets (`maps/`, `model/`, `sample.json`) are © 2026 Imaginative Prompting, licensed **CC BY 4.0**. The generator script (`generate.py`) and pipeline code are **MIT**.
