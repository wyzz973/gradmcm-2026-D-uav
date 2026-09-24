"""几何内核：网格穿越、视距、投影。"""
import numpy as np
import pytest
from pyproj import Geod

from uavr.checker.reference import cells_by_gridlines
from uavr.geo.dem import DEM
from uavr.geo.los import line_of_sight
from uavr.geo.projection import horizontal_distance
from uavr.geo.traverse import traverse, traverse_frac


def test_traverse_horizontal():
    p = traverse_frac(0.5, 0.5, 3.5, 0.5)
    assert list(zip(p.rows, p.cols, strict=True)) == [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert np.allclose(p.t_in, [0, 1 / 6, 1 / 2, 5 / 6]) and np.allclose(p.t_out, [1 / 6, 1 / 2, 5 / 6, 1])


def test_traverse_corner_supercover():
    p = traverse_frac(0.5, 0.5, 2.5, 2.5)          # 穿过 (1,1)、(2,2) 两个角点
    cells = p.unique_cells()
    assert {(0, 0), (1, 1), (2, 2)} <= cells
    assert {(0, 1), (1, 0), (1, 2), (2, 1)} <= cells  # 角点两侧像元（零长度）


def test_traverse_reverse_same_cells():
    a = traverse_frac(0.3, 0.7, 7.9, 4.2).unique_cells()
    b = traverse_frac(7.9, 4.2, 0.3, 0.7).unique_cells()
    assert a == b


def test_traverse_endpoint_on_boundary():
    p = traverse_frac(0.5, 0.5, 2.0, 0.5)
    assert (0, 2) in p.unique_cells()


def test_two_implementations_agree(scn):
    """主程序（Amanatides–Woo）与校验器（网格线交点排序）对全部 240 条航段给出相同像元集合。"""
    ids = [scn.depot_id] + scn.area_ids
    for i in ids:
        for j in ids:
            if i == j:
                continue
            a, b = scn.nodes[i], scn.nodes[j]
            assert traverse(scn.dem, a.lon, a.lat, b.lon, b.lat).unique_cells() == \
                cells_by_gridlines(scn.dem, a.lon, a.lat, b.lon, b.lat)


def test_los_wall():
    z = np.zeros((1, 10))
    z[0, 5] = 100.0
    dem = DEM(z=z, x0=0.0, y0=1.0, px=1.0, nodata=-9999)
    blocked = line_of_sight(dem, 0.5, 0.5, 50, 9.5, 0.5, 50)
    clear = line_of_sight(dem, 0.5, 0.5, 150, 9.5, 0.5, 150)
    assert blocked.blocked and not clear.blocked
    # 对称
    assert line_of_sight(dem, 9.5, 0.5, 50, 0.5, 0.5, 50).blocked


def test_arc_distance_is_geodesic_and_utm_close(scn, arcs):
    """航段水平距离 = WGS84 测地线；UTM 49N 平面距离与之相差 ≤ 30 ppm（口径 §2.1）。"""
    g = Geod(ellps="WGS84")
    ids = [scn.depot_id] + scn.area_ids
    for i in ids:
        for j in ids:
            if i < j:
                a, b = scn.nodes[i], scn.nodes[j]
                _, _, dg = g.inv(a.lon, a.lat, b.lon, b.lat)
                assert arcs[(i, j)].d_m == pytest.approx(dg, abs=1e-9)
                d_utm = horizontal_distance(a.lon, a.lat, b.lon, b.lat)
                assert abs(d_utm - dg) / dg < 3.5e-5
