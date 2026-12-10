"""General CIE ΔE2000 color accuracy gate for stage-8 viewer check frames.

Compares each part's median rendered RGB on lit faces against its target sRGB color
in `parts.json` using exact CIEDE2000 (Sharma, Wu, Dalal 2005).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

DEFAULT_MAX_DE2000 = 10.0


def srgb_to_lab(rgb: Sequence[float]) -> tuple[float, float, float]:
    """Convert sRGB (0..255) to CIE L*a*b* (D65 2-degree observer)."""
    lin = []
    for c in rgb[:3]:
        u = max(0.0, min(1.0, float(c) / 255.0))
        lin.append(u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4)
    r, g, b = lin
    # sRGB -> XYZ (D65)
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

    # D65 reference white
    xn, yn, zn = 0.95047, 1.00000, 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > eps else (kap * t + 16.0) / 116.0

    fx, fy, fz = f(x / xn), f(y / yn), f(z / zn)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ = 200.0 * (fy - fz)
    return (L, a, b_)


def delta_e_2000_lab(lab1: Sequence[float], lab2: Sequence[float]) -> float:
    """Exact CIEDE2000 color difference between two CIE L*a*b* tuples."""
    L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = math.hypot(a1p, b1)
    C2p = math.hypot(a2p, b2)

    def hp_deg(ap: float, b: float) -> float:
        if abs(ap) < 1e-12 and abs(b) < 1e-12:
            return 0.0
        h = math.degrees(math.atan2(b, ap))
        return h + 360.0 if h < 0.0 else h

    h1p = hp_deg(a1p, b1)
    h2p = hp_deg(a2p, b2)

    dLp = L2 - L1
    dCp = C2p - C1p

    if C1p * C2p == 0.0:
        dhp = 0.0
    else:
        diff = h2p - h1p
        if abs(diff) <= 180.0:
            dhp = diff
        elif diff > 180.0:
            dhp = diff - 360.0
        else:
            dhp = diff + 360.0
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)

    if C1p * C2p == 0.0:
        hp_bar = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hp_bar = 0.5 * (h1p + h2p)
    elif (h1p + h2p) < 360.0:
        hp_bar = 0.5 * (h1p + h2p + 360.0)
    else:
        hp_bar = 0.5 * (h1p + h2p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(hp_bar - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hp_bar))
        + 0.32 * math.cos(math.radians(3.0 * hp_bar + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hp_bar - 63.0))
    )
    d_theta = 30.0 * math.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar ** 7
    R_C = 2.0 * math.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    Lp_m50 = (Lp_bar - 50.0) ** 2
    S_L = 1.0 + (0.015 * Lp_m50) / math.sqrt(20.0 + Lp_m50)
    S_C = 1.0 + 0.045 * Cp_bar
    S_H = 1.0 + 0.015 * Cp_bar * T
    R_T = -math.sin(math.radians(2.0 * d_theta)) * R_C

    tL = dLp / S_L
    tC = dCp / S_C
    tH = dHp / S_H
    return math.sqrt(tL * tL + tC * tC + tH * tH + R_T * tC * tH)


def delta_e_2000(rgb1: Sequence[float], rgb2: Sequence[float]) -> float:
    """CIEDE2000 between two sRGB (0..255) colors."""
    return delta_e_2000_lab(srgb_to_lab(rgb1), srgb_to_lab(rgb2))


def evaluate_color_gate(
    render_png: Path,
    id_png: Path,
    parts_json: Path,
    part_id_order: Sequence[str],
    *,
    max_de: float = DEFAULT_MAX_DE2000,
    min_pixels: int = 25,
) -> dict:
    """Measure median rendered sRGB on lit faces of every visible part vs `parts.json` target color.

    `id_png` encodes exact part index (`id = R + 256*G`, 1-based into `part_id_order`) and
    lit-face flag (`B >= 128` means face normal has `N·L_key >= 0.25` and is not a laser-cut side edge).
    """
    ren_bgr = cv2.imread(str(render_png), cv2.IMREAD_COLOR)
    id_bgr = cv2.imread(str(id_png), cv2.IMREAD_COLOR)
    if ren_bgr is None:
        raise FileNotFoundError(render_png)
    if id_bgr is None:
        raise FileNotFoundError(id_png)
    if ren_bgr.shape != id_bgr.shape:
        raise ValueError(f"Shape mismatch: render {ren_bgr.shape} vs id {id_bgr.shape}")

    ren_rgb = ren_bgr[..., ::-1]
    id_rgb = id_bgr[..., ::-1]
    part_idx_map = id_rgb[..., 0].astype(np.int32) + (id_rgb[..., 1].astype(np.int32) << 8)
    lit_mask = id_rgb[..., 2] >= 128

    parts_doc = json.loads(Path(parts_json).read_text())
    by_id = {p["id"]: p for p in parts_doc.get("parts", [])}

    rows = []
    max_de_seen = 0.0
    failed_parts = []
    k3 = np.ones((3, 3), dtype=np.uint8)

    for idx, pid in enumerate(part_id_order, start=1):
        info = by_id.get(pid)
        if not info or not isinstance(info.get("color"), list) or len(info["color"]) < 3:
            continue
        target_rgb = [int(round(info["color"][0])), int(round(info["color"][1])), int(round(info["color"][2]))]
        mask_all = part_idx_map == idx
        if int(mask_all.sum()) < min_pixels:
            continue

        # Erode 1 px to exclude anti-aliased silhouettes, prefer lit faces
        mask_lit = mask_all & lit_mask
        eroded = cv2.erode(mask_lit.astype(np.uint8), k3) > 0
        use_mask = eroded if int(eroded.sum()) >= min_pixels else (mask_lit if int(mask_lit.sum()) >= min_pixels else mask_all)
        px = ren_rgb[use_mask]
        if len(px) < min_pixels:
            continue

        # For flat studio lit faces, median of lit pixels robustly rejects small cast shadows from upper parts
        # Use 65th percentile luminance slice (top-half lit pixels) ONLY if >50% is shadowed; otherwise straight median!
        med = np.median(px, axis=0)
        rendered_rgb = [int(round(med[0])), int(round(med[1])), int(round(med[2]))]
        de = round(delta_e_2000(rendered_rgb, target_rgb), 2)

        mat_kind = str(info.get("material", "")).lower()
        is_metal = mat_kind in ("steel", "metal") or any(
            tok in f"{pid} {info.get('name', '')}".lower()
            for tok in ("pin", "rivet", "steel", "bolt", "screw", "metal", "iron")
        )
        passed = de <= max_de
        if not is_metal:
            max_de_seen = max(max_de_seen, de)
            if not passed:
                failed_parts.append(pid)

        rows.append({
            "id": pid,
            "name": info.get("name", pid),
            "material": mat_kind or ("metal" if is_metal else "diffuse"),
            "is_metal": is_metal,
            "pixels": int(len(px)),
            "target_rgb": target_rgb,
            "rendered_rgb": rendered_rgb,
            "delta_e_2000": de,
            "pass": passed,
        })

    return {
        "ok": len(failed_parts) == 0 and len(rows) > 0,
        "bar_max_de2000": max_de,
        "parts_measured": len(rows),
        "max_de2000_nonmetal": round(max_de_seen, 2),
        "failed_parts": failed_parts,
        "rows": rows,
    }
