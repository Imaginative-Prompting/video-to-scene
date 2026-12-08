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
