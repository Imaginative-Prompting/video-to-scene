"""The part library's newer shapes: closed solids of the right size."""
import numpy as np
import pytest

from v2s.parts import library as L


def test_loft_of_two_squares_is_a_box():
    sq = lambda z: [[0, 0, z], [1, 0, z], [1, 1, z], [0, 1, z]]
    m = L.loft([sq(0), sq(0.5), sq(2)])
    assert m.is_volume and abs(m.volume - 2.0) < 1e-9


def test_blades_are_closed_and_reach_their_radius():
    bl = L.blades([0, 0, 0], [0, 0, 1], 0.05, 0.20, 5, 0.06, 0.09, 35, 20, 0.003, sweep_deg=10)
    assert len(bl) == 5
    for b in bl:
        assert b.is_volume
        r = np.hypot(b.vertices[:, 0], b.vertices[:, 1])
        assert 0.045 < r.min() and r.max() < 0.21
        assert np.ptp(b.vertices[:, 2]) > 0.02          # pitched, not flat


def test_lathe_cylinder_volume():
    m = L.lathe([0, 0, 0], [0, 0, 1], [(0, 0), (0.1, 0), (0.1, 0.3), (0, 0.3)], sections=256)
    assert m.is_volume and abs(m.volume - np.pi * 0.01 * 0.3) / (np.pi * 0.01 * 0.3) < 0.01
    with pytest.raises(ValueError):
        L.lathe([0, 0, 0], [0, 0, 1], [(0.05, 0), (0.1, 0.3)])


def test_gear_teeth_and_bore():
    g = L.gear([0, 0, 0], [0, 0, 1], 0.09, 0.10, 32, 0.004, bore=0.05)
    assert g.is_volume
    r = np.hypot(g.vertices[:, 0], g.vertices[:, 1])
    assert abs(r.max() - 0.10) < 1e-6 and abs(r.min() - 0.05) < 1e-6
    tips = np.isclose(r, 0.10)
    assert len(np.unique(np.round(np.degrees(np.arctan2(g.vertices[tips, 1], g.vertices[tips, 0])) / (360 / 32)))) >= 32


def test_extrude_an_l_shape():
    L_shape = [(0, 0), (0.3, 0), (0.3, 0.1), (0.1, 0.1), (0.1, 0.4), (0, 0.4)]
    m = L.extrude(L_shape, [0, 0, 0], [0, 0, 1], 0.01)
    area = 0.3 * 0.1 + 0.1 * 0.3
    assert m.is_volume and abs(m.volume - area * 0.01) < 1e-9
