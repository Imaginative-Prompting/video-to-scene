"""De Kat's winding wheel, built from what stages 2 and 3 measured on this clip.

The rim circle (centre, axis, 2.60 m across) is stage 2's scale anchor. Everything else is measured here in the dense
cloud, in the wheel's own cylindrical coordinates (radius from the axis, offset along it, angle round it):

- the rim band: the red points' radial and axial spread at the rim;
- the spokes: their count and phase from the repeating pattern of green points (16, every 22.5°: see the sample's
  README), their section from the points' spread across each spoke;
- the handle tips: the white points beyond the rim; the Y-braces: green points near the rim between the spokes;
- the hub and its boss: the green and red points near the axis, and how far they stand in front of the rim.

What this clip can't show (the back of the wheel, the drum behind it) is left out, not guessed.
"""
import numpy as np

from v2s.parts import library as L
from v2s.parts.measure import colour, comb_phase, cylindrical, spread
from v2s.parts.model import Model


def build(ctx):
    rim = next(c for c in ctx.world["circles"] if c["id"] == "winding-wheel-rim")
    C, n, R = np.array(rim["center_m"]), np.array(rim["normal"]), rim["diameter_m"] / 2
    up = [0.0, 0.0, 1.0]
    X, rgb = ctx.dense
    r, a, th = cylindrical(X, C, n, ref=up)
    slab = (np.abs(a) < 0.25) & (r < R + 0.3)
    red, green, white = colour(rgb, "red") & slab, colour(rgb, "green") & slab, colour(rgb, "white") & slab

    # the rim band
    on_rim = red & (r > R - 0.12) & (r < R + 0.05)
    r_lo, r_hi, n_rim = spread(r[on_rim], 2, 98)
    a_lo, a_hi, _ = spread(a[on_rim], 5, 95)
    rim_radial, rim_axial, rim_mid = r_hi - r_lo, a_hi - a_lo, (a_hi + a_lo) / 2

    # spokes: count and phase from the pattern, section from the spread across one
    sp = green & (r > 0.55) & (r < R - 0.15)
    count = max((12, 16, 20, 24, 32), key=lambda k: comb_phase(th[sp], k)[1])
    phase, strength = comb_phase(th[sp], count)
    step = 2 * np.pi / count
    off = (th[sp] - np.radians(phase) + step / 2) % step - step / 2   # angle from the nearest spoke
    tang = np.abs(off) * r[sp]
    width = float(np.clip(2 * np.percentile(tang[tang < 0.06], 80), 0.03, 0.12))
    s_lo, s_hi, _ = spread(a[sp][tang < 0.04], 5, 95)
    depth = float(np.clip(s_hi - s_lo, 0.03, 0.12))
    spoke_mid = (s_hi + s_lo) / 2

    # handle tips beyond the rim
    tip = white & (r > R) & (r < R + 0.3)
    t_lo, t_hi, n_tip = spread(r[tip], 5, 95)
    tip_r = float(np.clip(t_hi, R + 0.05, R + 0.25))

    # Y-braces: green points just inside the rim, between spokes; which side and how far round
    yb = green & (r > R - 0.2) & (r < R - 0.04)
    offs = ((th[yb] - np.radians(phase) + step / 2) % step - step / 2)
    offs = offs[np.abs(offs) > np.radians(3)]
    brace = float(np.median(offs)) if len(offs) > 50 else None

    # hub: radius from the green/red points near the axis, standing in front of the rim
    hubpts = (green | red) & (r < 0.45) & (np.abs(a) < 0.25)
    h_lo, h_hi, n_hub = spread(r[hubpts], 5, 97)
    hub_r = float(np.clip(h_hi, 0.2, 0.42))
    hub_face = float(np.median(a[hubpts & (r > 0.15) & (r < hub_r)]))
    boss = (r < 0.12) & (np.abs(a) < 0.4)
    boss_face = float(np.percentile(a[boss], 90)) if boss.sum() > 50 else hub_face + 0.1

    m = Model("De Kat's winding wheel (sample)")
    m.revolute("wheel", C, n, note="the rim circle's axis (stage 2); turns by hand, so no speed in this clip")
    m.add("rim", "Rim (iron band)", L.ring(C + rim_mid * n, n, r_hi, rim_radial, rim_axial),
          joint="wheel", numbers=["wheel:winding-wheel-rim"],
          how=f"outer radius and section from {n_rim:,} red dense points at the rim "
              f"({rim_radial * 100:.1f} × {rim_axial * 100:.1f} cm); centre and axis from stage 2's circle")
    m.dimension("rim-outer-diameter", 2 * r_hi, f"twice the rim's outer radius ({n_rim:,} red dense points)")
    m.dimension("handle-tip-diameter", 2 * tip_r, f"across the handle tips ({n_tip:,} white dense points)")
    m.dimension("hub-diameter", 2 * hub_r, f"twice the hub's radius ({n_hub:,} dense points near the axis)")
    hub_c = C + hub_face / 2 * n
    m.add("hub", "Hub", L.disc(hub_c, n, hub_r, max(hub_face, 0.04) + depth), joint="wheel",
          how=f"radius {hub_r * 100:.0f} cm from {n_hub:,} dense points near the axis; face {hub_face * 100:.1f} cm "
              "in front of the rim plane")
    m.add("boss", "Boss (painted nut)", L.disc(C + (hub_face + boss_face) / 2 * n, n, 0.11,
                                                max(boss_face - hub_face, 0.04), sections=8),
          joint="wheel", how=f"an octagon, its face {boss_face * 100:.1f} cm in front of the rim plane (dense points "
                             "within 12 cm of the axis); its 11 cm radius read off the frames")
    for k, bar in enumerate(L.spokes(C + spoke_mid * n, n, hub_r * 0.9, R - rim_radial / 2, count, width, depth,
                                     phase_deg=phase, ref=up)):
        m.add(f"spoke-{k + 1:02d}", f"Spoke {k + 1}", bar, joint="wheel",
              how=f"{count} spokes every {360 / count:g}° (pattern strength {strength:.2f} in the dense points), "
                  f"{width * 100:.1f} × {depth * 100:.1f} cm")
    for k, bar in enumerate(L.spokes(C + spoke_mid * n, n, R, tip_r, count, width * 0.9, depth * 0.9,
                                     phase_deg=phase, ref=up)):
        m.add(f"handle-{k + 1:02d}", f"Handle {k + 1}", bar, color=(232, 232, 228), joint="wheel",
              how=f"to {tip_r:.2f} m from the axis: {n_tip:,} white dense points beyond the rim")
    if brace is not None:
        u, v, _ = L.basis(n, up)
        for k in range(count):
            t0 = np.radians(phase) + k * step
            p0 = C + spoke_mid * n + (R - 0.32) * (np.cos(t0) * u + np.sin(t0) * v)
            t1 = t0 + brace
            p1 = C + spoke_mid * n + (R - rim_radial) * (np.cos(t1) * u + np.sin(t1) * v)
            m.add(f"brace-{k + 1:02d}", f"Y-brace {k + 1}", L.bar(p0, p1, width * 0.8, depth * 0.8, depth_dir=n),
                  joint="wheel",
                  how=f"meets the rim {np.degrees(brace):+.1f}° from its spoke (median of {len(offs):,} green points "
                      "inside the rim, between spokes); where it leaves the spoke read off the frames")
    return m
