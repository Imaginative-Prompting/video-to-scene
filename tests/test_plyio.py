import numpy as np

from v2s.plyio import read_ply, write_ply, xyz_rgb


def test_binary_roundtrip(tmp_path):
    X = np.random.default_rng(0).normal(size=(500, 3))
    C = np.random.default_rng(1).integers(0, 255, (500, 3)).astype(np.uint8)
    write_ply(tmp_path / "a.ply", X, C)
    Y, D = xyz_rgb(read_ply(tmp_path / "a.ply"))
    assert np.allclose(X, Y, atol=1e-6) and (C == D).all()


def test_ascii_with_normals(tmp_path):
    (tmp_path / "b.ply").write_text("ply\nformat ascii 1.0\ncomment x\nelement vertex 2\nproperty float x\n"
                                    "property float y\nproperty float z\nproperty float nx\nproperty float ny\n"
                                    "property float nz\nend_header\n0 1 2 0 0 1\n3 4 5 0 1 0\n")
    X, rgb = xyz_rgb(read_ply(tmp_path / "b.ply"))
    assert rgb is None and np.allclose(X, [[0, 1, 2], [3, 4, 5]])


def test_openmvs_vertex_lists(tmp_path):
    import struct
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
            "property list uint8 uint32 view_indices\nproperty list uint8 float32 view_weights\nend_header\n")
    body = b""
    for i, views in enumerate(([1, 2], [], [3, 4, 5])):
        body += struct.pack("<fffBBB", i, i + 0.5, -i, 10 * i, 20, 30)
        body += struct.pack("<B", len(views)) + struct.pack(f"<{len(views)}I", *views)
        body += struct.pack("<B", len(views)) + struct.pack(f"<{len(views)}f", *[0.5] * len(views))
    (tmp_path / "c.ply").write_bytes(head.encode() + body)
    X, rgb = xyz_rgb(read_ply(tmp_path / "c.ply"))
    assert np.allclose(X, [[0, 0.5, 0], [1, 1.5, -1], [2, 2.5, -2]]) and rgb[:, 0].tolist() == [0, 10, 20]
