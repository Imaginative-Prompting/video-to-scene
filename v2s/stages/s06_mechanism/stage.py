"""Stage 6: how fast the moving part turns, measured on the clip of the machine running.

The running clip is registered into the walk's solve (the machine's surroundings hold still while it turns), so each
of its frames has a camera in the same world as the model. Where the camera holds still (braced), the joint's plane of
rotation is sampled frame by frame as a polar strip and the turn between frames is measured (v2s.motion). The result
goes into mechanism.json as the joint's rpm, with how it was measured.
"""
from __future__ import annotations

import shutil

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation, Slerp

from v2s import motion
from v2s.gate import Gate
from v2s.parts.library import basis
from v2s.project import Project, read_json, write_json, write_text
from v2s.register import PointIndex, register

SETTINGS = dict(
    register_every_s=0.25,      # register a frame this often; the frames between take interpolated cameras
    max_registered=200,
    min_inliers=40,
    max_error_px=1.5,           # median reprojection error of a registered frame's inliers
    still_cm=1.5,               # a run: consecutive registrations this close (camera centre) ...
    still_deg=0.75,             # ... and this little turned, i.e. the phone braced
    min_run_s=1.5,
    band=(0.35, 0.92),          # the strip spans this share of the joint's reach (from its parts)
    n_theta=720,
    n_r=32,
    window=15,                  # frames per window when following the turn
    confirm_lead=1.5,           # blades that repeat: the part must hold this much steadier under the smallest turn
    override_lead=5.0,          # ... or this much under another for a mark to override the smallest
    max_deg_per_frame=120.0,
    min_face_on=0.5,            # |cos| between the view and the axis; edge-on views don't measure a turn
)

OKABE = [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (0, 114, 178), (213, 94, 0), (204, 121, 167)]


def _camera_for(rec: pc.Reconstruction, size: tuple[int, int]) -> tuple[pc.Camera, bool]:
    """The walk's camera, scaled to the running clip's frame size; True if the size differs (then focal is refined)."""
    cam = rec.cameras[next(iter(rec.images.values())).camera_id]
    w, h = size
    if (w, h) == (cam.width, cam.height):
        return cam, False
    k = w / cam.width
    params = np.array(cam.params, float)
    params[:3] *= k  # f, cx, cy for SIMPLE_RADIAL / SIMPLE_PINHOLE
    return pc.Camera(model=cam.model, width=w, height=h, params=params), True


def _runs(regs: list[tuple[int, float, object]], still_cm: float, still_deg: float, min_s: float):
    """Split registered frames (ordinal, time, Registration) into runs where the camera holds still."""
    out, cur = [], []
    for item in regs:
        if not item[2].ok:
            if cur:
                out.append(cur)
            cur = []
            continue
        if cur:
            a, b = cur[-1][2], item[2]
            dc = np.linalg.norm(a.center - b.center) * 100
            R = a.cam_from_world.rotation.matrix().T @ b.cam_from_world.rotation.matrix()
            dr = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
            if dc > still_cm or dr > still_deg:
                out.append(cur)
                cur = []
        cur.append(item)
    if cur:
        out.append(cur)
    return [r for r in out if len(r) >= 2 and r[-1][1] - r[0][1] >= min_s]


def _poses(run, frames) -> dict[int, pc.Rigid3d]:
    """A camera for every frame between a run's first and last registration (interpolated)."""
    t = np.array([x[1] for x in run])
    rots = Rotation.from_quat([np.asarray(x[2].cam_from_world.rotation.quat) for x in run])
    trans = np.array([x[2].cam_from_world.translation for x in run])
    slerp = Slerp(t, rots)
    out = {}
    for f in frames:
        if t[0] <= f["time_s"] <= t[-1]:
            q = slerp([f["time_s"]]).as_quat()[0]
            tr = np.array([np.interp(f["time_s"], t, trans[:, i]) for i in range(3)])
            out[f["ordinal"]] = pc.Rigid3d(pc.Rotation3d(q), tr)
    return out


def _plot(runs_out, path):
    """Angle against time, one line per run, with the fit's rpm: a small chart drawn with OpenCV."""
    W, H, m = 1200, 520, 70
    img = np.full((H, W, 3), 250, np.uint8)
    good = [r for r in runs_out if r["times"]]
    if not good:
        cv2.imwrite(str(path), img)
        return
    t0 = min(r["times"][0] for r in good)
    t1 = max(r["times"][-1] for r in good)
    a_all = np.concatenate([np.asarray(r["angles_deg"]) for r in good])
    lo, hi = float(a_all.min()), float(a_all.max())
    hi = hi if hi > lo else lo + 1
    X = lambda t: int(m + (t - t0) / max(t1 - t0, 1e-6) * (W - 2 * m))
    Y = lambda a: int(H - m - (a - lo) / (hi - lo) * (H - 2 * m))
    cv2.rectangle(img, (m, m), (W - m, H - m), (180, 180, 180), 1)
    for i, r in enumerate(good):
        col = OKABE[i % len(OKABE)][::-1]
        pts = np.array([[X(t), Y(a)] for t, a in zip(r["times"], r["angles_deg"])], np.int32)
        cv2.polylines(img, [pts], False, col, 3, cv2.LINE_AA)
        label = f"run {i + 1}: {r['rpm']:+.1f} rpm" + ("" if r["ok"] else " (not claimed)")
        cv2.putText(img, label, (m + 10, m + 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    cv2.putText(img, f"turned (deg), {lo:.0f} to {hi:.0f}", (m, m - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2)
    cv2.putText(img, f"time (s), {t0:.1f} to {t1:.1f}", (W - m - 260, H - m + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (60, 60, 60), 2)
    cv2.imwrite(str(path), img)


def _band_view(gray_bgr, cam, pose, center, normal, r_in, r_out):
    """The frame with the sampled band drawn on it (inner and outer circle, and the zero angle)."""
    img = gray_bgr.copy()
    u, v, _ = basis(normal, (0.0, 0.0, 1.0))
    for r, col in ((r_in, OKABE[1]), (r_out, OKABE[0])):
        th = np.linspace(0, 2 * np.pi, 180)
        P = np.asarray(center) + r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
        Pc = pose * P
        keep = Pc[:, 2] > 1e-3
        px = cam.img_from_cam(Pc[keep]) - 0.5
        cv2.polylines(img, [np.round(px).astype(np.int32)], False, col[::-1], 3, cv2.LINE_AA)
    a, b = np.asarray(center) + r_in * u, np.asarray(center) + r_out * u
    pa, pb = (cam.img_from_cam(pose * np.array([a, b])) - 0.5).astype(int)
    cv2.line(img, tuple(int(x) for x in pa), tuple(int(x) for x in pb), OKABE[2][::-1], 3, cv2.LINE_AA)
    return img


def run(project: Project, out, settings, log) -> dict:
    gate = Gate()
    outputs, summary = [], []
    running = project.clips("running")
    mech_path = project.work / "04-parts"
    walks = [m["id"] for m in project.clips("walk")]
    src = next((mech_path / w / "mechanism.json" for w in walks if (mech_path / w / "mechanism.json").exists()), None)
    if src is None:
        gate.failed("model", "no mechanism.json from stage 4")
        return dict(gate=gate, outputs=outputs, summary=summary)
    mech = read_json(src)
    joints = {j["id"]: j for j in mech["joints"]}
    if not running:
        gate.unproven("speeds", "no running clip in capture.json (a clip with role \"running\"): every joint keeps "
                                "rpm null, so the viewer can only turn it at a chosen speed")
        write_json(out / "mechanism.json", mech)
        return dict(gate=gate, outputs=["mechanism.json"], summary=["no running clip"])

    scores: dict[str, float] = {}
    for item in running:
        clip, jid = item["id"], item["joint"]
        cdir = out / clip
        if cdir.exists():
            shutil.rmtree(cdir)
        cdir.mkdir(parents=True)
        if jid not in joints:
            gate.failed(f"joint {clip}", f"{jid!r} is not a joint of the model ({sorted(joints)})")
            continue
        j = joints[jid]
        meta = read_json(project.work / "01-frames" / "frames" / clip / "frames.json")
        frames = meta["frames"]
        fdir = project.work / "01-frames" / "frames" / clip
        wdir = project.work / "02-cameras" / item["register_to"]
        rec = pc.Reconstruction(str(wdir / "sparse"))
        first = cv2.imread(str(fdir / frames[0]["file"]), cv2.IMREAD_GRAYSCALE)
        cam, refocus = _camera_for(rec, (first.shape[1], first.shape[0]))
        index = PointIndex.build(rec, wdir / "solve" / "database.db")

        # ---- register
        dur = frames[-1]["time_s"] - frames[0]["time_s"]
        every = max(settings["register_every_s"], dur / settings["max_registered"])
        picks, nxt = [], frames[0]["time_s"]
        for f in frames:
            if f["time_s"] >= nxt - 1e-6:
                picks.append(f)
                nxt = f["time_s"] + every
        regs = []
        for f in picks:
            g = cv2.imread(str(fdir / f["file"]), cv2.IMREAD_GRAYSCALE)
            r = register(g, index, cam, min_inliers=settings["min_inliers"], refine_focal=refocus)
            if r.ok and r.error_px > settings["max_error_px"]:
                r.ok, r.why = False, f"reprojection {r.error_px:.2f} px"
            regs.append((f["ordinal"], f["time_s"], r))
        if refocus:  # a different frame size (e.g. Slo-mo): use the median refined focal for the run
            fs = [r.camera.params[0] for _, _, r in regs if r.ok]
            if fs:
                params = np.array(cam.params, float)
                params[0] = float(np.median(fs))
                cam = pc.Camera(model=cam.model, width=cam.width, height=cam.height, params=params)
        n_ok = sum(r.ok for _, _, r in regs)
        share = n_ok / max(len(regs), 1)
        errs = [r.error_px for _, _, r in regs if r.ok]
        name = f"registered {clip}"
        detail = (f"{n_ok} of {len(regs)} frames sampled every {every:.2f} s registered into {item['register_to']}'s "
                  f"solve" + (f", median {np.median(errs):.2f} px" if errs else ""))
        if n_ok:
            gate.limit(name, share, 0.5, detail, below=False)
        else:
            gate.failed(name, detail)
        runs = _runs(regs, settings["still_cm"], settings["still_deg"], settings["min_run_s"])
        if not runs:
            gate.unproven(f"speed {clip}", "the camera never held still for "
                          f"{settings['min_run_s']} s with every frame registered (brace the phone)")
            continue

        # ---- measure, run by run
        center = np.asarray(j["point_world"], float)
        normal = np.asarray(j["axis_world"], float)
        normal = normal / np.linalg.norm(normal)
        reach = (j.get("radius_m") or [0.0, 0.0])[1]
        if item.get("band_m"):
            r_in, r_out = item["band_m"]
        else:
            r_in, r_out = settings["band"][0] * reach, settings["band"][1] * reach
        along = (j.get("along_m") or [0, 0, 0])[1]
        plane_c = center + along * normal
        by_ord = {f["ordinal"]: f for f in frames}
        runs_out, best = [], None
        for ri, rn in enumerate(runs):
            poses = _poses(rn, frames)
            ords = sorted(poses)
            mid = poses[ords[len(ords) // 2]]
            view = plane_c - mid.inverse().translation
            face = abs(float(view @ normal / np.linalg.norm(view)))
            strips, colour, valid = [], [], None
            for o in ords:
                maps = motion.polar_maps(cam, poses[o], plane_c, normal, r_in, r_out, settings["n_theta"],
                                         settings["n_r"])
                bgr = cv2.imread(str(fdir / by_ord[o]["file"]))
                strips.append(motion.strip(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), maps))
                lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
                colour.append(np.concatenate([motion.strip(lab[..., c], maps) for c in range(3)], axis=0))
                valid = maps[2] if valid is None else (valid & maps[2])
            strips = np.stack(strips)
            colour = np.stack(colour)          # L, a, b strips stacked as rows: a coloured tab counts as one
            for c in range(3):
                rows = slice(c * settings["n_r"], (c + 1) * settings["n_r"])
                blk = colour[:, rows][:, valid]
                colour[:, rows] = (colour[:, rows] - blk.mean()) / max(float(blk.std()), 1e-6)
            R, sees = motion.turning(strips, valid)
            times = np.array([by_ord[o]["time_s"] for o in ords])
            sp = motion.measure(R, sees, times, settings["window"], settings["confirm_lead"],
                                settings["override_lead"], settings["max_deg_per_frame"], strips=colour,
                                inside=np.tile(valid, (3, 1)))
            ok = sp.ok and face >= settings["min_face_on"]
            why = sp.why or ("" if face >= settings["min_face_on"] else
                             f"seen nearly edge-on (|cos| {face:.2f} < {settings['min_face_on']})")
            rec_run = dict(run=ri + 1, t0=float(times[0]), t1=float(times[-1]), frames=len(ords), face_on=round(face, 3),
                           seen=round(float(sees.mean()), 3), ok=ok, why=why, rpm=round(sp.rpm, 3),
                           rpm_start=round(sp.rpm_start, 3), rpm_end=round(sp.rpm_end, 3),
                           deg_per_frame=round(sp.deg_per_frame, 3), repeat=sp.repeat, mark=round(sp.mark, 3),
                           mark_lead=None if not np.isfinite(sp.mark_lead) else round(sp.mark_lead, 2),
                           fit_rms_deg=round(sp.fit_rms_deg, 3), candidates_rpm=sp.candidates_rpm, basis=sp.basis,
                           times=[round(float(t), 4) for t in times],
                           angles_deg=[round(float(a), 3) for a in sp.angles])
            runs_out.append(rec_run)
            if ok and (best is None or (face * (times[-1] - times[0]) > best[0])):
                best = (face * (times[-1] - times[0]), rec_run, ords, poses, strips)
            # the strips, for a person to see the mark go round
            if ri == 0 or (best and best[1] is rec_run):
                step = max(1, len(ords) // 12)
                tiles = [cv2.normalize(strips[i], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                         for i in range(0, len(ords), step)][:12]
                sheet = np.vstack([cv2.resize(t, (settings["n_theta"], 40), interpolation=cv2.INTER_NEAREST)
                                   for t in tiles])
                cv2.imwrite(str(cdir / f"strips-run{ri + 1}.png"), sheet)
                g = cv2.imread(str(fdir / by_ord[ords[len(ords) // 2]]["file"]))
                cv2.imwrite(str(cdir / f"band-run{ri + 1}.jpg"),
                            _band_view(g, cam, mid, plane_c, normal, r_in, r_out), [cv2.IMWRITE_JPEG_QUALITY, 85])

        write_json(cdir / "speed.json", dict(clip=clip, joint=jid, band_m=[r_in, r_out], plane_offset_m=along,
                                             camera=dict(model=str(cam.model), width=cam.width, height=cam.height,
                                                         params=[float(x) for x in cam.params]),
                                             registered=[dict(ordinal=o, time_s=t, ok=r.ok, inliers=r.inliers,
                                                              error_px=None if not r.ok else round(r.error_px, 3),
                                                              why=r.why) for o, t, r in regs],
                                             runs=runs_out))
        _plot(runs_out, cdir / "speed.png")
        outputs += [f"{clip}/speed.json", f"{clip}/speed.png"]
        for rr in runs_out:
            label = f"speed {clip} run {rr['run']} ({rr['t0']:.1f}–{rr['t1']:.1f} s)"
            text = (f"{rr['rpm']:+.2f} rpm ({rr['rpm_start']:+.1f} → {rr['rpm_end']:+.1f}), {rr['deg_per_frame']:.1f}° a "
                    f"frame, {rr['repeat']}-fold; " + (rr["basis"] if rr["ok"] else "") +
                    f"{'; ' if rr['ok'] else ''}face-on {rr['face_on']:.2f}, fit {rr['fit_rms_deg']:.2f}° rms")
            if rr["ok"]:
                gate.passed(label, text)
            else:
                gate.unproven(label, f"{rr['why']}; {text}" + (f"; could be any of {rr['candidates_rpm']} rpm"
                                                                if rr["candidates_rpm"] else ""))
        if best is None and runs_out and j.get("rpm_basis") != "measured":
            # nothing confirmed: the viewer still needs a speed, so the assumed one, said so
            pick = max(runs_out, key=lambda r: r["face_on"] * (r["t1"] - r["t0"]) if r["repeat"] > 1 else -1)
            if pick["repeat"] > 1 and pick["face_on"] >= settings["min_face_on"]:
                j["rpm"] = pick["rpm"]
                j["rpm_source"] = (f"ASSUMED on clip {clip}, run {pick['run']}: the smallest turn that fits "
                                   f"{pick['repeat']} identical blades or spokes ({pick['rpm']:+.2f} rpm); look-alikes "
                                   f"{pick['candidates_rpm'][1:5]} rpm; check it against the footage")
                j["rpm_basis"] = "assumed"
                summary.append(f"{clip}: joint {jid} at {pick['rpm']:+.2f} rpm, ASSUMED (see the gate)")
        if best is not None and best[0] > scores.get(jid, -1.0):   # the most face-on, longest measured run wins
            scores[jid] = best[0]
            b = best[1]
            j["rpm_basis"] = "measured"
            j["rpm"] = b["rpm"]
            j["rpm_source"] = (f"measured on clip {clip}, run {b['run']} ({b['t0']:.1f}–{b['t1']:.1f} s, "
                               f"{b['frames']} frames): {b['rpm_start']:+.1f} → {b['rpm_end']:+.1f} rpm, mean "
                               f"{b['rpm']:+.2f}; {b['basis']}; + is right-handed about the axis")
            summary.append(f"{clip}: joint {jid} at {b['rpm']:+.2f} rpm (run {b['run']} of {len(runs_out)})")
        elif best is None and not j.get("rpm_basis"):
            summary.append(f"{clip}: joint {jid}: no run measured its speed")
    write_json(out / "mechanism.json", mech)
    outputs.append("mechanism.json")
    write_text(out / "report.md", _report(mech, gate, running, out))
    outputs.append("report.md")
    return dict(gate=gate, outputs=outputs, summary=summary)


def _report(mech, gate, running, out) -> str:
    lines = ["# Stage 6 · mechanism", "", "```", *gate.lines(), "```", ""]
    for j in mech["joints"]:
        lines.append(f"- **{j['id']}**: rpm {j['rpm']}" + (f" ({j['rpm_source']})" if j.get("rpm_source") else ""))
    for item in running:
        c = item["id"]
        if (out / c / "speed.png").exists():
            lines += ["", f"## {c}", "", f"![angle against time]({c}/speed.png)", ""]
            for p in sorted((out / c).glob("band-run*.jpg")):
                lines.append(f"![the sampled band]({c}/{p.name})")
            for p in sorted((out / c).glob("strips-run*.png")):
                lines.append(f"![the strips, top to bottom in time]({c}/{p.name})")
    return "\n".join(lines) + "\n"
