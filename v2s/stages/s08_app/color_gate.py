"""General CIE ΔE2000 + LCh hue (ΔH) color accuracy gate for stage-8 viewer check frames.

Compares each part's median rendered RGB on lit, unoccluded, unshadowed faces against its
target sRGB color in `parts.json` using exact CIEDE2000 (Sharma, Wu, Dalal 2005) and
CIE LCh hue-angle difference.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

DEFAULT_MAX_DE2000 = 10.0
DEFAULT_MAX_DH_DEG = 5.0
DEFAULT_CHROMA_MIN = 12.0
DEFAULT_MIN_PIXELS = 500


def srgb_to_lab(rgb: Sequence[float]) -> tuple[float, float, float]:
    """Convert sRGB (0..255) to CIE L*a*b* (D65 2-degree observer)."""
    lin = []
    for c in rgb[:3]:
        u = max(0.0, min(1.0, float(c) / 255.0))
        lin.append(u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4)
    r, g, b = lin
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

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


def srgb_to_lch(rgb: Sequence[float]) -> tuple[float, float, float]:
    """Convert sRGB (0..255) to CIE L*C*h° (h in [0, 360))."""
    L, a, b = srgb_to_lab(rgb)
    C = math.hypot(a, b)
    h = math.degrees(math.atan2(b, a)) % 360.0 if C > 1e-12 else 0.0
    return (L, C, h)


def delta_h_deg(rgb1: Sequence[float], rgb2: Sequence[float]) -> float:
    """Hue-angle difference in degrees in CIE LCh ([0, 180])."""
    _, _, h1 = srgb_to_lch(rgb1)
    _, _, h2 = srgb_to_lch(rgb2)
    dh = abs(h1 - h2)
    return 360.0 - dh if dh > 180.0 else dh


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
    shadow_png: Path | None = None,
    max_de: float = DEFAULT_MAX_DE2000,
    max_dh_deg: float = DEFAULT_MAX_DH_DEG,
    chroma_min: float = DEFAULT_CHROMA_MIN,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    erode_px: int = 2,
) -> dict:
    """Measure median rendered sRGB on lit, unoccluded, unshadowed faces vs `parts.json`.

    - Erodes each part's ID mask by `erode_px` (default 2 px) to drop MSAA silhouette edges.
    - Excludes pixels in cast shadow when `shadow_png` is provided (from key-only shadow mask pass).
    - Reports parts with `< min_pixels` (default 500) judged pixels as `status="too_few_pixels"`
      (neither pass nor fail).
    - Enforces `ΔE2000 <= max_de` (10.0) AND `ΔH° <= max_dh_deg` (5.0° for chromatic targets `C* >= 12`).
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
    # B channel encodes lit-face N·L_key (0 if unlit or split side edge, 64..255 for N·L >= 0.25)
    lit_ndl_byte = id_rgb[..., 2].astype(np.float32)
    lit_mask = lit_ndl_byte >= 64.0

    unshadowed_mask = np.ones(ren_rgb.shape[:2], dtype=bool)
    if shadow_png is not None and Path(shadow_png).is_file():
        sh_gray = cv2.imread(str(shadow_png), cv2.IMREAD_GRAYSCALE)
        if sh_gray is not None and sh_gray.shape == ren_rgb.shape[:2]:
            # shadow_png renders pure white diffuse under key light only (linear/sRGB).
            # Unshadowed pixels have brightness near expected key N·L (sh_gray >= 115 for N·L >= 0.25).
            # More accurately, compare linear sh against N·L encoded in id_rgb[..., 2]/255:
            sh_u = sh_gray.astype(np.float32) / 255.0
            sh_lin = np.where(sh_u <= 0.04045, sh_u / 12.92, ((sh_u + 0.055) / 1.055) ** 2.4)
            expected_ndl = np.maximum(lit_ndl_byte / 255.0, 0.25)
            # In shadow_pass, unshadowed white pixel has linear radiance == expected_ndl (tolerance 0.72)
            unshadowed_mask = sh_lin >= (0.72 * expected_ndl)

    parts_doc = json.loads(Path(parts_json).read_text())
    by_id = {p["id"]: p for p in parts_doc.get("parts", [])}

    rows = []
    max_de_seen = 0.0
    max_dh_seen = 0.0
    failed_parts = []
    too_few_parts = []
    k_sz = 2 * max(0, int(erode_px)) + 1
    kernel = np.ones((k_sz, k_sz), dtype=np.uint8)

    for idx, pid in enumerate(part_id_order, start=1):
        info = by_id.get(pid)
        if not info or not isinstance(info.get("color"), list) or len(info["color"]) < 3:
            continue
        target_rgb = [int(round(info["color"][0])), int(round(info["color"][1])), int(round(info["color"][2]))]
        mask_part = part_idx_map == idx
        if int(mask_part.sum()) == 0:
            continue

        # 1. Erode part ID mask by erode_px (2 px) to drop MSAA silhouette edges
        interior = cv2.erode(mask_part.astype(np.uint8), kernel) > 0 if erode_px > 0 else mask_part
        # 2. Keep only lit, unshadowed pixels
        judged_mask = interior & lit_mask & unshadowed_mask
        n_px = int(judged_mask.sum())

        mat_kind = str(info.get("material", "")).lower()
        is_metal = mat_kind in ("steel", "metal") or any(
            tok in f"{pid} {info.get('name', '')}".lower()
            for tok in ("pin", "rivet", "steel", "bolt", "screw", "metal", "iron")
        )

        if n_px < min_pixels:
            too_few_parts.append(pid)
            rows.append({
                "id": pid,
                "name": info.get("name", pid),
                "material": mat_kind or ("metal" if is_metal else "diffuse"),
                "is_metal": is_metal,
                "pixels": n_px,
                "target_rgb": target_rgb,
                "rendered_rgb": None,
                "delta_e_2000": None,
                "delta_h_deg": None,
                "status": "too_few_pixels",
                "pass": None,
            })
            continue

        px = ren_rgb[judged_mask]
        med = np.median(px, axis=0)
        rendered_rgb = [int(round(med[0])), int(round(med[1])), int(round(med[2]))]
        de = round(delta_e_2000(rendered_rgb, target_rgb), 2)
        _, c_target, _ = srgb_to_lch(target_rgb)
        dh = round(delta_h_deg(rendered_rgb, target_rgb), 2) if c_target >= chroma_min else None

        de_ok = de <= max_de
        dh_ok = (dh is None) or (dh <= max_dh_deg)
        passed = de_ok and dh_ok

        if not is_metal:
            max_de_seen = max(max_de_seen, de)
            if dh is not None:
                max_dh_seen = max(max_dh_seen, dh)
            if not passed:
                failed_parts.append(pid)

        rows.append({
            "id": pid,
            "name": info.get("name", pid),
            "material": mat_kind or ("metal" if is_metal else "diffuse"),
            "is_metal": is_metal,
            "pixels": n_px,
            "target_rgb": target_rgb,
            "rendered_rgb": rendered_rgb,
            "delta_e_2000": de,
            "delta_h_deg": dh,
            "target_chroma": round(c_target, 1),
            "status": "pass" if passed else "fail",
            "pass": passed,
        })

    judged_count = sum(1 for r in rows if r["status"] in ("pass", "fail"))
    return {
        "ok": len(failed_parts) == 0 and judged_count > 0,
        "bar_max_de2000": max_de,
        "bar_max_dh_deg": max_dh_deg,
        "min_pixels": min_pixels,
        "erode_px": erode_px,
        "parts_judged": judged_count,
        "parts_too_few_pixels": len(too_few_parts),
        "too_few_parts": too_few_parts,
        "max_de2000_nonmetal": round(max_de_seen, 2),
        "max_dh_deg_nonmetal": round(max_dh_seen, 2),
        "failed_parts": failed_parts,
        "rows": rows,
    }
