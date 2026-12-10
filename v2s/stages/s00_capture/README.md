# Stage 0 · capture

Checks what you filmed before anything else runs, and says what to film again while you can still go back.

**Reads:** `capture.json` and the media it lists.

**Writes** (in `work/00-capture/`):

| File | What |
|---|---|
| `inventory.json` | every media file: size, SHA-256, codec, stored and displayed size, rotation, frame rate, declared and decoded frame counts, sharpness and brightness per sample, whether the original carries GPS or device tags (yes/no only) |
| `capture-score.md` | the same for a person, ending in a "Film again" list |

**Settings:** `samples_per_s` (4: frames scored per second), `blur_ratio` (0.35: a frame under this share of the clip's
median sharpness counts as blurred), `blurred_share_max` (0.4), `exposure_jump` (0.12: a brightness change between
samples that counts as an exposure jump).

**Gate:**

| Check | Passes when |
|---|---|
| each file | present, its SHA-256 matches `capture.json` if given, decodable, decoded frames = declared frames |
| slomo rate (for `role: "slomo"`) | true rate from PTS ≥ 120 fps, constant, not duplicated (FAILs a ~30 fps re-timed export and asks for the original with All Photos Data) |
| slomo light (for `role: "slomo"`) | median brightness and temporal sensor noise within bounds (UNPROVEN otherwise) |
| slomo flicker (for `role: "slomo"`) | no 100/120 Hz temporal brightness pulsing or rolling-shutter horizontal bands (UNPROVEN if detected) |
| slomo flag (for `role: "slomo"`) | bright tape flag found on sampled frames (UNPROVEN if missing) |
| scale length | at least one length with role `scale` (UNPROVEN without: sizes then come from records or stay unscaled) |
| check length | at least one length with role `check` (UNPROVEN without: nothing can confirm the scale) |
| privacy (info) | says when an original carries GPS or device tags; they are never copied |
| from records (info) | names lengths that come from records rather than a tape on the day |

**A person:** films by [the capture guide](../../../docs/capture-guide.md) and measures the two lengths on the day.
