"""Parametric parts, in metres, placed in the world stage 2 set up (+Z up).

Each generator returns a trimesh.Trimesh already in place. A part is made from measured numbers (dimensions.json, a
fitted circle, triangulated picks); the build script that calls these says where each number came from.
"""
from __future__ import annotations

import numpy as np
import trimesh


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def basis(normal, ref=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """u, v, n: a right-handed frame with n along normal; u is ref projected off n (or any perpendicular, also when
    ref is nearly along n)."""
    n = _unit(normal)
    if ref is not None and np.linalg.norm(np.cross(np.asarray(ref, float), n)) < 0.05 * np.linalg.norm(ref):
        ref = None
    if ref is None:
        ref = [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]
    u = np.asarray(ref, float) - (np.asarray(ref, float) @ n) * n
    u = _unit(u)
    return u, np.cross(n, u), n


def _place(mesh: trimesh.Trimesh, center, normal, ref=None) -> trimesh.Trimesh:
    """Move a mesh built around the origin with its axis on +Z: axis → normal, origin → center."""
    u, v, n = basis(normal, ref)
    T = np.eye(4)
    T[:3, :3] = np.c_[u, v, n]
    T[:3, 3] = center
    mesh.apply_transform(T)
    return mesh


def tube(p0, p1, radius: float, sections: int = 24) -> trimesh.Trimesh:
    """A round rod or tube between two points."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    m = trimesh.creation.cylinder(radius=radius, height=float(np.linalg.norm(p1 - p0)), sections=sections)
    return _place(m, (p0 + p1) / 2, p1 - p0)


def bar(p0, p1, width: float, depth: float, depth_dir=None) -> trimesh.Trimesh:
    """A rectangular bar (a spoke, a beam) between two points: width across, depth along depth_dir."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    axis = p1 - p0
    m = trimesh.creation.box(extents=[width, depth, float(np.linalg.norm(axis))])
    return _place(m, (p0 + p1) / 2, axis, ref=np.cross(depth_dir, axis) if depth_dir is not None else None)


def ring(center, normal, radius_out: float, radial: float, axial: float, sections: int = 192) -> trimesh.Trimesh:
    """A flat-sided ring (a wheel's rim): outer radius, radial thickness, axial width."""
    m = trimesh.creation.annulus(r_min=radius_out - radial, r_max=radius_out, height=axial, sections=sections)
    return _place(m, center, normal)


def disc(center, normal, radius: float, thickness: float, sections: int = 96) -> trimesh.Trimesh:
    """A solid disc or short cylinder (a hub, a pulley, a fan's spinner)."""
    m = trimesh.creation.cylinder(radius=radius, height=thickness, sections=sections)
    return _place(m, center, normal)


def torus(center, normal, major: float, minor: float, sections: int = 128) -> trimesh.Trimesh:
    """A round-section ring (a tyre, a wire guard's hoop)."""
    m = trimesh.creation.torus(major_radius=major, minor_radius=minor, major_sections=sections, minor_sections=24)
    return _place(m, center, normal)


def box(center, axes, size) -> trimesh.Trimesh:
    """A box: axes are its three unit edge directions (columns or rows), size its three lengths."""
    A = np.asarray(axes, float)
    if A.shape != (3, 3):
        raise ValueError("axes must be 3×3")
    T = np.eye(4)
    T[:3, :3] = A.T if np.allclose(A @ A.T, np.eye(3), atol=1e-6) else A
    T[:3, 3] = center
    m = trimesh.creation.box(extents=size)
    m.apply_transform(T)
    return m


def spokes(center, normal, r_in: float, r_out: float, count: int, width: float, depth: float, phase_deg: float = 0.0,
           ref=None, axial_offset: float = 0.0) -> list[trimesh.Trimesh]:
    """`count` radial bars from r_in to r_out, evenly spaced, the first at phase_deg from u."""
    u, v, n = basis(normal, ref)
    c = np.asarray(center, float) + axial_offset * n
    out = []
    for k in range(count):
        a = np.radians(phase_deg) + 2 * np.pi * k / count
        d = np.cos(a) * u + np.sin(a) * v
        out.append(bar(c + r_in * d, c + r_out * d, width, depth, depth_dir=n))
    return out


def merge(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    return trimesh.util.concatenate(meshes)


# ---------------------------------------------------------------------------------------------- lofted and turned parts

def loft(sections: list) -> trimesh.Trimesh:
    """A closed solid through a run of cross-sections (each k×3, the same k, in the same winding order): a tapered arm,
    a twisted blade. The two end sections are capped."""
    S = [np.asarray(s, float) for s in sections]
    k, m = len(S[0]), len(S)
    if any(len(s) != k for s in S) or m < 2 or k < 3:
        raise ValueError("loft needs two or more sections of three or more points each, all the same size")
    V = np.vstack(S + [S[0].mean(0)[None], S[-1].mean(0)[None]])
    c0, c1 = m * k, m * k + 1
    F = []
    for i in range(m - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            F += [[a, b, b + k], [a, b + k, a + k]]
    for j in range(k):
        F.append([c0, (j + 1) % k, j])
        F.append([c1, (m - 1) * k + j, (m - 1) * k + (j + 1) % k])
    mesh = trimesh.Trimesh(V, np.array(F), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def blades(center, normal, r_in: float, r_out: float, count: int, chord_in: float, chord_out: float,
           pitch_in_deg: float, pitch_out_deg: float, thickness: float, phase_deg: float = 0.0, sweep_deg: float = 0.0,
           ref=None, stations: int = 12) -> list[trimesh.Trimesh]:
    """`count` fan or propeller blades: thin plates from r_in to r_out, their chord tapering from chord_in to
    chord_out, pitched about their radial line (pitch_in → pitch_out: the twist; 0° lies flat in the plane of turning,
    positive tilts the leading edge toward +normal), swept forward by sweep_deg at the tip. The first at phase_deg."""
    u, v, n = basis(normal, ref)
    c = np.asarray(center, float)
    out = []
    for k in range(count):
        secs = []
        for t in np.linspace(0.0, 1.0, stations):
            r = r_in + t * (r_out - r_in)
            a = np.radians(phase_deg + sweep_deg * t) + 2 * np.pi * k / count
            radial = np.cos(a) * u + np.sin(a) * v
            tangent = -np.sin(a) * u + np.cos(a) * v
            p = np.radians(pitch_in_deg + t * (pitch_out_deg - pitch_in_deg))
            chord_dir = np.cos(p) * tangent + np.sin(p) * n
            thick_dir = -np.sin(p) * tangent + np.cos(p) * n
            half_c = (chord_in + t * (chord_out - chord_in)) / 2
            mid = c + r * radial
            secs.append(np.array([mid + half_c * chord_dir + thickness / 2 * thick_dir,
                                  mid - half_c * chord_dir + thickness / 2 * thick_dir,
                                  mid - half_c * chord_dir - thickness / 2 * thick_dir,
                                  mid + half_c * chord_dir - thickness / 2 * thick_dir]))
        out.append(loft(secs))
    return out


def lathe(center, normal, profile, sections: int = 96, ref=None) -> trimesh.Trimesh:
    """A turned solid (a knob, a bowl, a motor housing, a fan's spinner): `profile` is [(radius, height along the
    axis), …] from the axis back to the axis, so the solid is closed."""
    pts = np.asarray(profile, float)
    if pts[0, 0] > 1e-9 or pts[-1, 0] > 1e-9:
        raise ValueError("a lathe profile starts and ends on the axis (radius 0), so the solid is closed")
    m = trimesh.creation.revolve(pts, sections=sections)
    trimesh.repair.fix_normals(m)
    return _place(m, center, normal, ref)


def radial_prism(center, normal, r_outer, thickness: float, r_inner: float = 0.0, phase_deg: float = 0.0,
                 ref=None) -> trimesh.Trimesh:
    """A flat part whose outline is star-shaped round its centre: `r_outer` gives the outline's radius at evenly
    spaced angles (a gear's teeth, a cam, a lobed knob); a hole of r_inner, or none."""
    r = np.asarray(r_outer, float)
    N = len(r)
    ang = np.radians(phase_deg) + 2 * np.pi * np.arange(N) / N
    ring_o = np.c_[r * np.cos(ang), r * np.sin(ang)]
    ring_i = np.c_[r_inner * np.cos(ang), r_inner * np.sin(ang)] if r_inner > 0 else np.zeros((1, 2))
    h = thickness / 2
    V, F = [], []
    for z in (-h, h):
        V += [[x, y, z] for x, y in ring_o]
    no = len(V)
    for z in (-h, h):
        V += [[x, y, z] for x, y in ring_i]
    ni = len(ring_i)
    o = lambda s, j: s * N + j % N                       # outer ring, side s (0 bottom, 1 top)
    i_ = lambda s, j: no + s * ni + (j % ni)              # inner ring (one point at the centre when no hole)
    for j in range(N):
        F += [[o(0, j), o(0, j + 1), o(1, j + 1)], [o(0, j), o(1, j + 1), o(1, j)]]          # outer wall
        if r_inner > 0:
            F += [[i_(0, j), i_(1, j + 1), i_(0, j + 1)], [i_(0, j), i_(1, j), i_(1, j + 1)]]  # hole wall
            F += [[o(1, j), o(1, j + 1), i_(1, j + 1)], [o(1, j), i_(1, j + 1), i_(1, j)]]   # top
            F += [[o(0, j), i_(0, j + 1), o(0, j + 1)], [o(0, j), i_(0, j), i_(0, j + 1)]]   # bottom
        else:
            F += [[o(1, j), o(1, j + 1), i_(1, 0)], [o(0, j), i_(0, 0), o(0, j + 1)]]
    m = trimesh.Trimesh(np.array(V, float), np.array(F), process=True)
    trimesh.repair.fix_normals(m)
    return _place(m, center, normal, ref)


def gear(center, normal, root_radius: float, tip_radius: float, teeth: int, thickness: float, bore: float = 0.0,
         phase_deg: float = 0.0, top_share: float = 0.35, ref=None, per_tooth: int = 16) -> trimesh.Trimesh:
    """A gear, sprocket or chainring: trapezoid teeth from root_radius to tip_radius, `top_share` of each pitch flat
    at the tip, a bore of radius `bore`. The first tooth's centre at phase_deg."""
    if not 0 < top_share < 0.5:
        raise ValueError("top_share is the flat share of each pitch at the tip (and at the root): between 0 and 0.5")
    t = (np.arange(teeth * per_tooth) / per_tooth) % 1.0          # position within each tooth's pitch, 0..1
    d = np.abs(t - 0.5) * 2                                       # 0 at the tooth's centre, 1 midway between teeth
    rise = np.clip((1 - top_share - d) / (1 - 2 * top_share), 0, 1)   # flat tip, straight flanks, flat root
    r = root_radius + (tip_radius - root_radius) * rise
    return radial_prism(center, normal, r, thickness, r_inner=bore,
                        phase_deg=phase_deg - 180.0 / teeth, ref=ref)


def _triangulate(poly: np.ndarray) -> list[list[int]]:
    """Ear clipping for a simple polygon (counter-clockwise or not, no holes)."""
    P = np.asarray(poly, float)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    idx = list(range(len(P))) if area > 0 else list(range(len(P)))[::-1]
    tris = []

    def inside(p, a, b, c):
        d1 = (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1])
        d2 = (p[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (p[1] - c[1])
        d3 = (p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1])
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = P[i0], P[i1], P[i2]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 0:
                continue                                          # reflex corner: not an ear
            if any(inside(P[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append([i0, i1, i2])
            idx.pop(k)
            break
        else:
            raise ValueError("outline is not a simple polygon")
    tris.append(idx)
    return tris


def extrude(outline, center, normal, thickness: float, ref=None) -> trimesh.Trimesh:
    """A flat plate (a bracket, a crank arm, a blade guard's strap) from a 2D outline [(x, y), …] in metres, in the
    plane through `center` across `normal` (x along basis u, y along v), `thickness` thick, centred on that plane."""
    P = np.asarray(outline, float)
    if np.allclose(P[0], P[-1]):
        P = P[:-1]
    N = len(P)
    tris = _triangulate(P)
    h = thickness / 2
    V = np.vstack([np.c_[P, np.full(N, -h)], np.c_[P, np.full(N, h)]])
    F = [[a + N, b + N, c + N] for a, b, c in tris] + [[a, c, b] for a, b, c in tris]
    for j in range(N):
        a, b = j, (j + 1) % N
        F += [[a, b, b + N], [a, b + N, a + N]]
    m = trimesh.Trimesh(V, np.array(F), process=True)
    trimesh.repair.fix_normals(m)
    return _place(m, center, normal, ref)
