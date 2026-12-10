"""A model: named parts, the joints that move them, and where every number came from. Exports glTF for the viewer.

World frame in: stage 2's (+Z up, metres). glTF out: +Y up (x, y, z) → (x, z, −y), as glTF expects. Each part is a node
`part:<id>`; parts that move hang under a node `joint:<id>` placed on the joint's axis, so a viewer turns the joint
node about `mechanism.json`'s axis and everything on it follows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

Z_UP_TO_Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)


def to_gltf(p) -> list[float]:
    """A world point or direction in glTF's frame."""
    p = np.asarray(p, float)
    return [round(float(p[0]), 6), round(float(p[2]), 6), round(float(-p[1]), 6)]


@dataclass
class Part:
    id: str
    name: str
    mesh: trimesh.Trimesh
    color: tuple[int, int, int] | None = None   # sRGB 0–255; None: sampled from the footage by stage 4
    joint: str | None = None
    numbers: list[str] = field(default_factory=list)  # the dimension ids or picks it was built from
    how: str = ""                                     # one line: measured, fitted, counted, from records…
    provenance: str = ""                              # "seen", "notes:<id>", or "inferred"


@dataclass
class Joint:
    id: str
    kind: str          # "revolute" | "prismatic"
    point: np.ndarray  # a point on the axis (world)
    axis: np.ndarray   # unit direction (world); positive rotation (revolute) or translation (prismatic)
    limits: tuple[float, float] | None = None
    rpm: float | None = None
    rpm_source: str | None = None
    note: str = ""
    parent: str | None = None


class Model:
    def __init__(self, title: str):
        self.title = title
        self.parts: list[Part] = []
        self.joints: dict[str, Joint] = {}
        self.dimensions: dict[str, dict] = {}
        self.notes: list[str] = []   # how the build went, for the report (e.g. a silhouette fit's before and after)

    def revolute(self, jid: str, point, axis, note: str = "", limits: tuple[float, float] | None = None,
                 parent: str | None = None) -> Joint:
        a = np.asarray(axis, float)
        j = Joint(jid, "revolute", np.asarray(point, float), a / np.linalg.norm(a), limits=limits, note=note, parent=parent)
        self.joints[jid] = j
        return j

    def prismatic(self, jid: str, point, axis, limits: tuple[float, float] | None = None, note: str = "",
                  parent: str | None = None) -> Joint:
        a = np.asarray(axis, float)
        j = Joint(jid, "prismatic", np.asarray(point, float), a / np.linalg.norm(a), limits=limits, note=note, parent=parent)
        self.joints[jid] = j
        return j

    def add(self, pid: str, name: str, mesh: trimesh.Trimesh, *, how: str, numbers=(), color=None,
            joint: str | None = None, provenance: str = "") -> Part:
        if any(p.id == pid for p in self.parts):
            raise ValueError(f"part id {pid} used twice")
        if joint is not None and joint not in self.joints:
            raise ValueError(f"part {pid}: no joint {joint}")
        p = Part(pid, name, mesh, color, joint, list(numbers), how, provenance=provenance)
        self.parts.append(p)
        return p

    # ------------------------------------------------------------------ export

    def scene(self) -> trimesh.Scene:
        """Joint nodes sit on their axis point (a translation only); their parts are stored relative to it."""
        sc = trimesh.Scene()
        for jid, j in self.joints.items():
            if j.parent is not None:
                if j.parent not in self.joints:
                    raise ValueError(f"joint {jid}: unknown parent joint {j.parent}")
                rel = np.asarray(to_gltf(j.point)) - np.asarray(to_gltf(self.joints[j.parent].point))
                sc.graph.update(frame_to=f"joint:{jid}", frame_from=f"joint:{j.parent}", matrix=_translate(rel))
            else:
                sc.graph.update(frame_to=f"joint:{jid}", frame_from=sc.graph.base_frame, matrix=_translate(to_gltf(j.point)))
        for p in self.parts:
            m = p.mesh.copy()
            m.apply_transform(Z_UP_TO_Y_UP)
            if p.joint:
                m.apply_translation(-np.asarray(to_gltf(self.joints[p.joint].point)))
            rgba = list(p.color or (200, 200, 200)) + [255]
            m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.tile(rgba, (len(m.faces), 1)))
            sc.add_geometry(m, node_name=f"part:{p.id}", geom_name=f"part:{p.id}",
                            parent_node_name=f"joint:{p.joint}" if p.joint else None)
        return sc

    def dimension(self, key: str, value_m: float, how: str) -> float:
        """Declare a named dimension of the model (e.g. "blade-span"), so QA can hold it against a length measured on
        the real machine that the build never saw (capture.json part_checks). Returns the value."""
        self.dimensions[key] = dict(value_m=round(float(value_m), 5), how=how)
        return value_m

    def _reach(self, j) -> dict:
        return _reach_of(self.parts, j)

    def export(self, out: Path) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        glb = out / "scene.glb"
        glb.write_bytes(self.scene().export(file_type="glb"))
        parts = [dict(id=p.id, name=p.name, joint=p.joint, how=p.how,
                      **({"provenance": p.provenance} if p.provenance else {}),
                      numbers=p.numbers,
                      color=list(p.color) if p.color else None, triangles=int(len(p.mesh.faces)),
                      bounds_m=[[round(float(x), 4) for x in b] for b in p.mesh.bounds]) for p in self.parts]
        mech = dict(frame="glTF: metres, +Y up; world (+Z up) points map as (x, y, z) → (x, z, −y); *_world: "
                          "the pipeline's world (+Z up)",
                    joints=[dict(id=j.id, kind=j.kind, node=f"joint:{j.id}", point=to_gltf(j.point),
                                 axis=to_gltf(j.axis),
                                 **({"limits": [round(float(j.limits[0]), 6), round(float(j.limits[1]), 6)]} if j.limits is not None else {}),
                                 rpm=j.rpm, rpm_source=j.rpm_source, note=j.note,
                                 parts=[p.id for p in self.parts if p.joint == j.id],
                                 point_world=[round(float(x), 6) for x in j.point],
                                 axis_world=[round(float(x), 6) for x in j.axis], **self._reach(j))
                            for j in self.joints.values()])
        record = dict(title=self.title, parts=parts, dimensions=self.dimensions, notes=self.notes)
        (out / "parts.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
        (out / "mechanism.json").write_text(json.dumps(mech, indent=1, ensure_ascii=False) + "\n")
        return dict(glb=glb, parts=parts, mechanism=mech)


def _reach_of(parts, j) -> dict:
    """How far a joint's parts reach from its axis (radius) and along it (from its point), in metres."""
    V = [p.mesh.vertices for p in parts if p.joint == j.id]
    if not V:
        return {}
    V = np.concatenate(V) - np.asarray(j.point, float)
    n = np.asarray(j.axis, float) / np.linalg.norm(j.axis)
    a = V @ n
    r = np.linalg.norm(V - a[:, None] * n, axis=1)
    return dict(radius_m=[round(float(r.min()), 4), round(float(r.max()), 4)],
                along_m=[round(float(a.min()), 4), round(float(np.median(a)), 4), round(float(a.max()), 4)])


def _translate(t) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = t
    return T
