"""Point clouds in PLY: read the vertex element of binary or ASCII files (OpenMVS, COLMAP, Brush), write binary.

Only what the stages need: vertex properties as numpy arrays, by name. Faces and other elements are skipped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
          "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
          "double": "f8", "float64": "f8"}


def read_ply(path: Path | str) -> dict[str, np.ndarray]:
    """The vertex element's properties: {"x": …, "y": …, "red": …}. Raises ValueError on a file it can't read."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        fmt, elements, current = None, [], None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: header has no end_header")
            words = line.decode("ascii", "replace").split()
            if not words or words[0] in ("comment", "obj_info"):
                continue
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                current = dict(name=words[1], count=int(words[2]), props=[])
                elements.append(current)
            elif words[0] == "property":
                if words[1] == "list":
                    current["props"].append((words[4], "list", _TYPES[words[2]], _TYPES[words[3]]))
                else:
                    current["props"].append((words[2], _TYPES[words[1]]))
            elif words[0] == "end_header":
                break
        if fmt not in ("binary_little_endian", "binary_big_endian", "ascii"):
            raise ValueError(f"{path}: unsupported PLY format {fmt}")
        for el in elements:
            has_list = any(len(p) == 4 for p in el["props"])
            if el["name"] != "vertex":
                if has_list or fmt == "ascii":
                    break  # vertices come first in every file the stages read; stop at anything else
                endian = "<" if fmt == "binary_little_endian" else ">"
                f.seek(np.dtype([(p[0], endian + p[1]) for p in el["props"]]).itemsize * el["count"], 1)
                continue
            if has_list:
                if fmt == "ascii":
                    raise ValueError(f"{path}: ASCII list properties on vertices are not supported")
                return _read_with_lists(f, el, "<" if fmt == "binary_little_endian" else ">")
            if fmt == "ascii":
                rows = np.loadtxt(f, max_rows=el["count"], ndmin=2)
                return {p[0]: rows[:, i].astype(p[1]) for i, p in enumerate(el["props"])}
            endian = "<" if fmt == "binary_little_endian" else ">"
            dt = np.dtype([(p[0], endian + p[1]) for p in el["props"]])
            data = np.frombuffer(f.read(dt.itemsize * el["count"]), dt, el["count"])
            return {name: np.asarray(data[name]) for name in dt.names}
    raise ValueError(f"{path}: no vertex element")


def _read_with_lists(f, el: dict, endian: str, chunk: int = 400_000) -> dict[str, np.ndarray]:
    """Vertices whose scalar properties come first and lists after (OpenMVS writes each point's view indices and
    weights so): the scalars are read, the lists skipped."""
    props = el["props"]
    n_scalar = next((i for i, p in enumerate(props) if len(p) == 4), len(props))
    if any(len(p) != 4 for p in props[n_scalar:]):
        raise ValueError("vertex lists must come after every scalar property")
    dt = np.dtype([(p[0], endian + p[1]) for p in props[:n_scalar]])
    lists = [(np.dtype(endian + p[2]).itemsize, np.dtype(endian + p[3]).itemsize, p[2]) for p in props[n_scalar:]]
    buf = np.frombuffer(f.read(), np.uint8)
    n = el["count"]
    starts = np.empty(n, np.int64)
    pos = 0
    for i in range(n):  # rows differ in length: walk them once to find where each starts
        starts[i] = pos
        pos += dt.itemsize
        for csize, isize, ctype in lists:
            if csize == 1:
                cnt = int(buf[pos])
            else:
                cnt = int(np.frombuffer(buf[pos:pos + csize].tobytes(), endian + ctype)[0])
            pos += csize + cnt * isize
    out = np.empty(n, dt)
    cols = np.arange(dt.itemsize)
    for a in range(0, n, chunk):
        idx = starts[a:a + chunk, None] + cols
        out[a:a + chunk] = buf[idx].reshape(-1).view(dt)
    return {name: np.asarray(out[name]) for name in dt.names}


def xyz_rgb(ply: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
    xyz = np.c_[ply["x"], ply["y"], ply["z"]].astype(np.float64)
    rgb = np.c_[ply["red"], ply["green"], ply["blue"]].astype(np.uint8) if "red" in ply else None
    return xyz, rgb


def write_ply(path: Path | str, xyz: np.ndarray, rgb: np.ndarray | None = None) -> None:
    """Binary little-endian PLY: float32 x, y, z and, if given, uchar red, green, blue."""
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + ([("red", "u1"), ("green", "u1"), ("blue", "u1")]
                                                          if rgb is not None else [])
    data = np.empty(len(xyz), dtype=fields)
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None:
        data["red"], data["green"], data["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}",
            "property float x", "property float y", "property float z"]
    if rgb is not None:
        head += ["property uchar red", "property uchar green", "property uchar blue"]
    with open(path, "wb") as f:
        f.write(("\n".join(head + ["end_header"]) + "\n").encode("ascii"))
        f.write(data.tobytes())
