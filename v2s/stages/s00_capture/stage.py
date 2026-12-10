"""Stage 0: score the capture before anything is reconstructed, while there's still time to film again."""
from __future__ import annotations

import numpy as np

from v2s import video
from v2s.gate import Gate
from v2s.motion.capture_check import SLOMO_DEFAULTS, check_slomo_clip
from v2s.project import Project, sha256_file, write_json, write_text

SETTINGS = dict(
    samples_per_s=4,          # frames sampled for sharpness and exposure
    blur_ratio=0.35,          # a sample under this share of the clip's median sharpness counts as blurred
    blurred_share_max=0.4,    # more blurred than this and the clip should be filmed again, slower
    exposure_jump=0.12,       # a jump in mean brightness over this share between samples means exposure wasn't locked
    **SLOMO_DEFAULTS,
)


def score_clip(path, settings) -> dict:
    info = video.probe(path)
    step = max(1, round((info["nominal_fps"] or 30) / settings["samples_per_s"]))
    sharp, luma, pts = [], [], []
    count = 0
    for i, p, tb, img in video.frames(path, max_size=960):
        count += 1
        pts.append(p)
        if i % step == 0:
            sharp.append(video.sharpness(img))
            luma.append(video.mean_luma(img))
    deltas = np.diff(pts) if len(pts) > 1 else np.array([1])
    med = float(np.median(sharp)) if sharp else 0.0
    blurred = float(np.mean([s < settings["blur_ratio"] * med for s in sharp])) if sharp else 1.0
    jumps = int(sum(abs(b - a) / max(a, 1.0) > settings["exposure_jump"] for a, b in zip(luma, luma[1:])))
    info.update(
        decoded_frames=count,
        variable_frame_rate=bool(deltas.max() > 1.5 * deltas.min()),
        frame_interval_ticks=dict(min=int(deltas.min()), median=float(np.median(deltas)), max=int(deltas.max())),
        sharpness=dict(samples=len(sharp), median=round(med, 1), p10=round(float(np.percentile(sharp, 10)), 1) if sharp else None),
        blurred_share=round(blurred, 3),
        exposure_jumps=jumps,
    )
    return info


def run(project: Project, out, settings, log) -> dict:
    gate = Gate()
    rows, reshoot = [], []
    for item in project.media():
        path = project.media_path(item)
        name = f"media {item['id']}"
        if not path.is_file():
            gate.failed(name, f"file not found: {item['file']}")
            continue
        sha = sha256_file(path)
        if item.get("sha256") and item["sha256"] != sha:
            gate.failed(name, f"sha256 differs from capture.json ({sha[:12]}… vs {item['sha256'][:12]}…)")
            continue
        row = dict(id=item["id"], kind=item["kind"], role=item.get("role", "walk" if item["kind"] == "clip" else "photo"),
                   file=item["file"], sha256=sha, bytes=path.stat().st_size)
        if item["kind"] == "clip":
            is_slomo = item.get("role") == "slomo"
            log(f"   scoring {item['id']}" + (" (slomo)" if is_slomo else "") + " …")
            try:
                if is_slomo:
                    row.update(check_slomo_clip(path, settings, flag_spec=item.get("flag")))
                else:
                    row.update(score_clip(path, settings))
            except Exception as exc:
                gate.failed(name, f"can't be decoded: {exc}")
                continue
            if row["declared_frames"] and row["declared_frames"] != row["decoded_frames"]:
                gate.failed(name, f"decoded {row['decoded_frames']} frames, the container declares {row['declared_frames']}")
            else:
                gate.passed(name, f"{row['decoded_frames']} frames, {row['duration_s']:.1f} s, "
                                  f"{row['display_size'][0]}×{row['display_size'][1]}"
                                  f"{', variable frame rate' if row['variable_frame_rate'] else ''}")
            if row.get("hdr"):
                gate.unproven(f"{item['id']} dynamic range",
                              f"HDR video ({row['color_transfer']}, {row['pix_fmt']}): frames are decoded without tone "
                              "mapping, so colours come out flat and colour masks unreliable. Film with HDR Video off, "
                              "or convert to SDR first")
            if is_slomo:
                sl = row["slomo"]
                rt = sl["rate"]
                if rt["ok"]:
                    gate.passed(f"slomo rate {item['id']}",
                                f"{rt['true_fps']:.1f} fps (constant, {rt['n_frames']} frames, {rt['duration_s']:.2f} s)")
                else:
                    gate.failed(f"slomo rate {item['id']}", rt["reason"])
                    reshoot.append(f"{item['id']}: {rt['reason']}")
                lt = sl["light"]
                if lt["ok"]:
                    gate.passed(f"slomo light {item['id']}",
                                f"median brightness {lt['median_luma']:.0f}/255, noise sigma {lt['noise_sigma']:.1f}")
                else:
                    gate.unproven(f"slomo light {item['id']}", lt["reason"])
                    reshoot.append(f"{item['id']}: {lt['reason']}; add daylight or steady lighting")
                fl = sl["flicker"]
                if fl["detected"]:
                    gate.unproven(f"slomo flicker {item['id']}",
                                  f"{fl['detail']}; film in daylight or steady non-flickering light")
                    reshoot.append(f"{item['id']}: {fl['detail']}; film in daylight")
                else:
                    gate.passed(f"slomo flicker {item['id']}", fl["detail"])
                fg = sl["flag"]
                if fg["found"]:
                    gate.passed(f"slomo flag {item['id']}",
                                f"found in {fg['frames_found']}/{fg['frames_checked']} sampled frames "
                                f"(near {fg['median_xy']}, area ~{fg['median_area_px']} px²)")
                else:
                    gate.unproven(f"slomo flag {item['id']}",
                                  f"{fg['reason']}; check tape flag visibility or pass a flag colour/pick")
                    reshoot.append(f"{item['id']}: tape flag not found ({fg['reason']})")
            if row["blurred_share"] > settings["blurred_share_max"]:
                reshoot.append(f"{item['id']}: {row['blurred_share']:.0%} of samples blurred; film slower, more light")
            if row["exposure_jumps"] > 2:
                reshoot.append(f"{item['id']}: {row['exposure_jumps']} exposure jumps; hold to AE/AF LOCK before filming")
        else:
            gate.passed(name, "photo present")
        if row.get("has_gps") or row.get("has_device_tags"):
            gate.info(f"privacy {item['id']}", "GPS or device tags present in the original; never copied into outputs")
        rows.append(row)
    if not any(r["kind"] == "clip" for r in rows):
        gate.failed("clips", "no clip could be read")

    scale, check = project.lengths("scale"), project.lengths("check")
    if scale:
        gate.passed("scale length", ", ".join(f"{ln['id']} ({ln['kind']}, ±{ln['sigma_m'] * 100:.1f} cm)" for ln in scale))
    else:
        gate.unproven("scale length", "none declared: sizes can only come from records, or stay unscaled")
        reshoot.append("no SCALE length: tape two dots about 1 m apart and measure them")
    if check:
        gate.passed("check length", ", ".join(ln["id"] for ln in check))
    else:
        gate.unproven("check length", "none declared: the scale can't be checked independently")
        reshoot.append("no CHECK length: a second measured length on another surface, kept out of the fit")
    for ln in project.lengths():
        if ln.get("from_records"):
            gate.info(f"length {ln['id']}", f"from records, not measured on site: {ln['source']}")

    inv = dict(capture=project.id, media=rows, reshoot=reshoot)
    write_json(out / "inventory.json", inv)
    md = [f"# Capture score: {project.id}", "", "| Media | Frames | Length | Size | VFR | Sharpness (median) | Blurred | Exposure jumps |",
          "|---|---:|---:|---|---|---:|---:|---:|"]
    for r in rows:
        if r["kind"] == "clip":
            md.append(f"| {r['id']} | {r['decoded_frames']} | {r['duration_s']:.1f} s | {r['display_size'][0]}×{r['display_size'][1]} "
                      f"| {'yes' if r['variable_frame_rate'] else 'no'} | {r['sharpness']['median']} | {r['blurred_share']:.0%} | {r['exposure_jumps']} |")
        else:
            md.append(f"| {r['id']} (photo) | | | | | | | |")
    slomo_rows = [r for r in rows if r.get("slomo")]
    if slomo_rows:
        md += ["", "## Slo-mo checks", "",
               "| Clip | True fps | Constant | Brightness | Noise σ | Flicker | Flag |",
               "|---|---:|---|---:|---:|---|---|"]
        for r in slomo_rows:
            sl = r["slomo"]
            rt, lt, fl, fg = sl["rate"], sl["light"], sl["flicker"], sl["flag"]
            fl_s = f"YES ({fl['kind']} {fl['peak_to_peak_pct']:.1f}% pp)" if fl["detected"] else "no"
            fg_s = f"yes ({fg['frames_found']}/{fg['frames_checked']})" if fg["found"] else "NO"
            md.append(f"| {r['id']} | {rt['true_fps']:.1f} | {'yes' if rt['constant_rate'] else 'no'} "
                      f"| {lt['median_luma']:.0f}/255 | {lt['noise_sigma']:.1f} | {fl_s} | {fg_s} |")
    md += ["", "## Film again", ""] + ([f"- {x}" for x in reshoot] or ["- nothing: the capture covers what this stage can check"])
    write_text(out / "capture-score.md", "\n".join(md) + "\n")
    summary = [f"{len(rows)} media checked; {len(reshoot)} things to film again" if reshoot else f"{len(rows)} media checked"]
    return dict(gate=gate, outputs=["inventory.json", "capture-score.md"], summary=summary)
