"""Stage 2's outputs: cameras.json, world.json, the plan drawing, the anchor and horizon sheets, report.md.

Colours are the Okabe-Ito set (colour-blind safe): blue for cameras and fitted shapes, orange for picks, sky blue for
the horizon, vermillion for what was left out.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from v2s import geometry as geo
from v2s.project import write_text

BLUE = (178, 114, 0)        # BGR
ORANGE = (0, 159, 230)
SKY = (233, 180, 86)
VERMILLION = (0, 94, 213)
GREY = (150, 150, 150)
INK = (235, 235, 235)
PAPER = (27, 27, 27)


def _r(x, n=4):
    return [round(float(v), n) for v in np.ravel(x)]


def cameras_json(rec, views: dict, rows: list[dict], meta: dict, clip: dict, offered: list[str], dropped: list[dict],
                 up: np.ndarray) -> dict:
    by_file = {r["file"]: r for r in rows}
    cam = next(iter(rec.cameras.values()))
    out = []
    for name in sorted(views):
        v, row = views[name], by_file[name]
        fwd = v.R.T @ np.array([0.0, 0.0, 1.0])
        right = v.R.T @ np.array([1.0, 0.0, 0.0])
        out.append(dict(ordinal=row["ordinal"], file=name, pts=row["pts"], time_s=row["time_s"],
                        center_m=_r(v.center), cam_from_world=dict(R=[_r(r, 6) for r in v.R], t=_r(v.t, 6)),
                        pitch_deg=round(float(np.degrees(np.arcsin(np.clip(fwd @ up, -1, 1)))), 2),
                        roll_deg=round(float(np.degrees(np.arcsin(np.clip(right @ up, -1, 1)))), 2)))
    return dict(clip=clip, units="m", axes="+Z up, right-handed; cam_from_world maps world metres to the camera "
                                          "(x right, y down, z forward, COLMAP's convention), in proxy-frame pixels",
                camera=dict(model=cam.model.name, width=cam.width, height=cam.height, params=_r(cam.params, 6),
                            focal_px=round(float(cam.focal_length), 3),
                            focal_36mm_eq=round(36 * float(cam.focal_length) / max(cam.width, cam.height), 3),
                            proxy_scale=meta["proxy_scale"], native_size=meta["display_size"]),
                offered=len(offered), registered=len(out),
                not_registered=sorted(set(offered) - set(views) - {d["file"] for d in dropped}),
                dropped_as_pose_outliers=dropped, frames=out)


# ------------------------------------------------------------------ drawings

def _panel(points, cams, shapes, axes, size, title, scale_bar=1.0, unit="m"):
    """One orthographic panel: axes picks which world coordinates go across and up."""
    w, h = size
    img = np.full((h, w, 3), PAPER, np.uint8)
    a, b = axes
    allp = np.concatenate([cams[:, [a, b]]] + [s[0][:, [a, b]] for s in shapes]) if len(cams) else points[:, [a, b]]
    core = np.concatenate([allp, points[:, [a, b]]])
    lo = np.percentile(core, 2, axis=0)
    hi = np.percentile(core, 98, axis=0)
    lo = np.minimum(lo, allp.min(0))
    hi = np.maximum(hi, allp.max(0))
    span = (hi - lo).max() * 1.12
    mid = (hi + lo) / 2
    k = (min(w, h) - 80) / span

    def px(p):
        q = (p[:, [a, b]] - mid) * k
        return np.stack([w / 2 + q[:, 0], h / 2 + 20 - q[:, 1]], 1).astype(int)

    for x, y in px(points):
        if 0 <= x < w and 0 <= y < h:
            img[y, x] = GREY
    for pts, colour, closed in shapes:
        cv2.polylines(img, [px(pts).reshape(-1, 1, 2)], closed, colour, 2, cv2.LINE_AA)
    for x, y in px(cams):
        cv2.circle(img, (int(x), int(y)), 4, BLUE, -1, cv2.LINE_AA)
    cv2.putText(img, title, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, INK, 2, cv2.LINE_AA)
    bar = int(scale_bar * k)
    cv2.line(img, (20, h - 30), (20 + bar, h - 30), INK, 3)
    cv2.putText(img, f"{scale_bar:g} {unit}", (26 + bar, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, INK, 2, cv2.LINE_AA)
    return img, px


def draw_plan(rec, views: dict, circles: list[dict], path: Path, unscaled: bool, z0_label: str = "level surface") -> None:
    pts = np.array([p.xyz for p in rec.points3D.values()])
    if len(pts) > 60000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 60000, replace=False)]
    cams = np.array([v.center for v in views.values()])
    shapes = [(geo._circle_points(c["center"], c["normal"], c["radius"], 360), ORANGE, True) for c in circles]
    bar, unit = (1.0, "m") if not unscaled else (round(float(np.ptp(cams, 0).max() / 4 or 1), 2), "units")
    top, _ = _panel(pts, cams, shapes, (0, 1), (900, 900), "from above (x right, y ahead)", bar, unit)
    side, px = _panel(pts, cams, shapes, (0, 2), (900, 900), "from the side (x right, z up)", bar, unit)
    y0 = int(px(np.zeros((1, 3)))[0, 1])  # z = 0: the level surface, or the anchor's centre when up came from the horizon
    if 0 <= y0 < side.shape[0]:
        cv2.line(side, (0, y0), (side.shape[1], y0), SKY, 1, cv2.LINE_AA)
        label = f"{z0_label} (z = 0)"
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(side, label, (side.shape[1] - tw - 16, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, SKY, 1,
                    cv2.LINE_AA)
    cv2.imwrite(str(path), np.hstack([top, np.full((900, 6, 3), 60, np.uint8), side]))


def _frame(frames_dir: Path, name: str):
    img = cv2.imread(str(frames_dir / name))
    return (img * 0.55).astype(np.uint8)


def anchor_sheets(views: dict, lengths: list[dict], measured: dict, by_ord: dict, frames_dir: Path, k: float,
                  out: Path, horizon_up: np.ndarray | None) -> list[str]:
    """For each circle anchor: the fitted circle (blue) over six of its frames, the picks used (orange) and the picks
    left out (vermillion). Then the horizon (sky blue) the solved up predicts, over four frames: it should run along
    the true horizon, or just above a hazy one."""
    written = []
    for ln in lengths:
        m = measured.get(ln["id"])
        if not m or ln["kind"] != "circle":
            continue
        fit = m.get("fit_world") or dict(center=m["center"], normal=m["normal"], radius=m["radius"])
        curve = geo._circle_points(fit["center"], fit["normal"], fit["radius"], 720)
        ords = sorted(int(o) for o, p in ln["picks"].items() if len(p) and by_ord.get(int(o), {}).get("file") in views)
        pick = [ords[int(i)] for i in np.linspace(0, len(ords) - 1, min(6, len(ords)))]
        tiles = []
        for o in pick:
            name = by_ord[o]["file"]
            v = views[name]
            img = _frame(frames_dir, name)
            poly, front = v.project(curve)
            seg = [tuple(int(c) for c in q) for q, f in zip(poly, front) if f]
            for p0, p1 in zip(seg, seg[1:]):
                if abs(p0[0] - p1[0]) + abs(p0[1] - p1[1]) < 300:
                    cv2.line(img, p0, p1, BLUE, 3, cv2.LINE_AA)
            p = np.asarray(ln["picks"][str(o)] if str(o) in ln["picks"] else ln["picks"][o], float) * k
            res = geo.circle_residuals([(v, p)], fit["center"], fit["normal"], fit["radius"])
            for (x, y), r in zip(p, res):
                good = r <= m["cut_px"]
                cv2.circle(img, (int(x), int(y)), 7 if good else 10, ORANGE if good else VERMILLION, -1 if good else 3,
                           cv2.LINE_AA)
            cv2.putText(img, f"frame {o}: median {np.median(res):.1f} px", (24, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        INK, 3, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
        while len(tiles) % 2:
            tiles.append(np.full_like(tiles[0], 0))
        sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        fn = f"anchor-{ln['id']}.jpg"
        cv2.imwrite(str(out / fn), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append(fn)
    if horizon_up is not None:
        names = sorted(views)
        pick = [names[int(i)] for i in np.linspace(0, len(names) - 1, min(4, len(names)))]
        e1 = np.cross(horizon_up, [1.0, 0.0, 0.0] if abs(horizon_up[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(horizon_up, e1)
        a = np.linspace(0, 2 * np.pi, 3600)
        dirs = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
        tiles = []
        for name in pick:
            v = views[name]
            img = _frame(frames_dir, name)
            poly, front = v.project(v.center + dirs * 1e5)
            seg = [tuple(int(c) for c in q) for q, f in zip(poly, front)
                   if f and -50 < q[0] < img.shape[1] + 50 and -50 < q[1] < img.shape[0] + 50]
            for p0, p1 in zip(seg, seg[1:]):
                if abs(p0[0] - p1[0]) < 200:
                    cv2.line(img, p0, p1, SKY, 4, cv2.LINE_AA)
            cv2.putText(img, name, (24, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.4, INK, 3, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
        while len(tiles) % 2:
            tiles.append(np.full_like(tiles[0], 0))
        sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(out / "horizon.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append("horizon.jpg")
    return written


def write_md(path: Path, clip: str, world: dict, gate, sheets: list[str]) -> None:
    s = world["scale"]
    lines = [f"# Stage 2 · cameras · {clip}", "", f"**{gate.verdict}**", "", "```", *gate.lines(), "```", "",
             "| | |", "|---|---|",
             f"| keyframes | {world['solve']['registered']} registered of {world['solve']['offered']} offered |",
             f"| points | {world['solve']['points']} |",
             f"| reprojection | {world['solve']['mean_reprojection_px']:.3f} px (mean) |",
             f"| focal | {world['camera']['focal_px']:.1f} px = {world['camera']['focal_36mm_eq']:.2f} mm (36 mm-eq.) |",
             ("| scale | " + (f"{s['m_per_unit']:.5f} m per solve unit, ±{s['relative_sigma'] * 100:.1f}% (1σ) |"
                              if s["source"] else "none: the solve's own units |")),
             f"| up | {world['up']['method']} |"]
    for c in world.get("circles", []):
        lines.append(f"| {c['id']} | " + (f"centre {c['center_height_m']:.3f} m above the origin; "
                                           if abs(c['center_height_m']) > 1e-6 else "") + "axis "
                     f"{c['axis_elevation_deg']:.1f}° from level; diameter {c['diameter_m']:.3f} m "
                     f"({'the scale anchor, so equal by construction' if c['role'] == 'scale' else 'a check'}) |")
    lines += ["", "![plan](plan.png)", ""] + [f"![{fn}]({fn})" for fn in sheets] + [""]
    write_text(path, "\n".join(lines))
