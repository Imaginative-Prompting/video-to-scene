# Stage 1 · frames

Decodes every frame of every clip, named by its presentation order, with its exact time. Phone video is variable frame
rate, so a time alone never names a frame.

**Reads:** the clips in `capture.json`.

**Writes** (in `work/01-frames/frames/<clip>/`):

| File | What |
|---|---|
| `f000000.jpg` … | every frame, at most `max_size` px on the long side, upright (the container's rotation applied), no EXIF |
| `frames.json` | the clip's time base, displayed and proxy size, `proxy_scale` (proxy px per native px), declared frame count, and per frame: `ordinal` (0, 1, 2 … in presentation order), `pts`, `time_s`, `file`, `sharpness` |

Decoding is FFmpeg with `-fps_mode passthrough` and its `showinfo` filter: every decoded frame's PTS is compared with the
container's own list (ffprobe), and any difference stops the stage. Decoded frames are cached by the source's SHA-256
and the settings.

**Settings:** `max_size` (1920), `jpeg_quality` (95), `threads` (0 = FFmpeg decides), `decoder` (a version tag: changing it
re-decodes).

**Gate:**

| Check | Passes when |
|---|---|
| each clip | decoded frames = declared frames; PTS strictly increasing and equal to the container's |
| metadata | the written frames carry no EXIF |

**A person:** nothing.
